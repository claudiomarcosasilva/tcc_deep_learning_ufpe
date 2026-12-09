#!/usr/bin/env python3
"""Reorganiza e balanceia o dataset NER BIOES com isolamento estrito por CNJ-20.

Fluxo em duas passadas em streaming (baixa RAM, compatível com `bioes/` de 2,6 GB):
1. Indexa registros de `segregados/*.jsonl` ou `{train,validation,test}.jsonl` via
   leitura binária (`rb`) e ponteiro `(file_idx, offset)`, extraindo os 20 primeiros
   dígitos do CNJ (`cnj20`).
2. Cruza em streaming com `corpus_deduplicado/profiling_corpus.jsonl` (e opcionalmente
   `corpus_total/profiling_corpus.jsonl`) para anexar `tipo_documento`, complexidade
   (`faixa_curriculum`, `classe_densidade`, `peso_intra`) e gerar simultaneamente
   `ids_cnj20_livres.jsonl` com os documentos cujo `cnj20` não aparece em `train`,
   `validation` nem `test`.
3. Aplica Stratified Group Split por `cnj20` (80% / 10% / 10%), garantindo interseção
   vazia de CNJ-20 entre todos os splits e contra os IDs livres.
4. Constrói `train_balanceado.jsonl` aplicando deduplicação assistida (preservando
   entidades/tags raras), teto por CNJ-20 (`--cap-cnj-treino`), amostragem por
   temperatura XLM (`--alpha-tipo`) e equilíbrio de complexidade.
5. Materializa via `seek(offset)` e grava `mapa_cnj20_splits.json` e
   `manifesto_bioes_cnj20.json` de forma atômica.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import re
import sys
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_BASE_COMUM = Path(__file__).resolve().parents[2] / "base_comum"
if str(_BASE_COMUM) not in sys.path:
    sys.path.insert(1, str(_BASE_COMUM))

from protocolo import REPO, em_demiurgo  # noqa: E402


def _hosts():
    import sys

    raiz = str(REPO / "scripts_experimentos")
    if raiz not in sys.path:
        sys.path.insert(0, raiz)
    from _comum.hosts import acervo, deposito, deposito_workspace

    return acervo, deposito, deposito_workspace

ENTIDADES_RARAS = frozenset({"VALOR_CAUSA", "ORGAO_JULGADOR", "TERCEIRO", "PRAZO"})
FAIXAS_CURRICULUM = ("facil", "intermediario", "dificil")
LIMITE_SONDA_DEMIURGO = 20_000
RX_DIGITOS = re.compile(r"\d+")


@dataclass(slots=True)
class RegistroDoc:
    """Índice leve de um registro BIOES em disco."""

    doc_id: str
    cnj20: str
    file_idx: int
    offset: int
    n_tokens: int
    entidades: frozenset[str]
    tags_unicas: frozenset[str]
    tem_entidade_rara: bool
    tem_tag_s: bool
    tipo_segregado: str | None
    eh_deduplicado: bool = False
    tipo_documento: str = "__sem_cat"
    faixa_curriculum: str = "intermediario"
    classe_densidade: str = "medio"
    peso_intra: float = 0.5
    tokens_estimados_mlm: float = 0.0
    palavras_totais: int = 0
    tem_profiling: bool = False
    tags_contagem: dict[str, int] = field(default_factory=dict)


def extrair_cnj20(processo: str | None, doc_id: str) -> str:
    """Extrai os 20 primeiros dígitos numéricos do processo (fallback no id)."""
    for candidato in (processo or "", doc_id):
        digitos = "".join(RX_DIGITOS.findall(candidato))
        if len(digitos) >= 20:
            return digitos[:20]
    raise ValueError(f"Não foi possível extrair CNJ-20 de processo={processo!r}, id={doc_id!r}")


def _faixa_por_tokens(n_tokens: int) -> str:
    if n_tokens <= 180:
        return "facil"
    if n_tokens <= 450:
        return "intermediario"
    return "dificil"


def _classe_densidade_fallback(n_tokens: int) -> str:
    if n_tokens <= 120:
        return "baixo"
    if n_tokens <= 300:
        return "medio"
    if n_tokens <= 700:
        return "alto"
    return "altissimo"


def _validar_seguranca_caminhos(
    origem: Path,
    saida: Path,
    fonte: str,
    limite_docs: int,
    confirmar: bool,
    permitir_demiurgo: bool,
) -> None:
    saida_str = str(saida.resolve())
    for proibido in ("/dados_experimentos", "/datasets"):
        if proibido in saida_str:
            raise SystemExit(
                f"ERRO: destino proibido ({saida}). Nunca grave em dados_experimentos/ ou /datasets/."
            )

    if em_demiurgo():
        eh_menor = "bioes_menor" in str(origem)
        if not eh_menor and not (confirmar and permitir_demiurgo):
            raise SystemExit(
                "No Demiurgo-dev use --origem .../bioes_menor para sonda. "
                "O passe integral em dados_experimentos/ner/bioes roda no Neuron (192.168.15.15) "
                "ou exige explicitamente --confirmar --permitir-demiurgo."
            )
        if fonte == "segregados" and (limite_docs <= 0 or limite_docs > LIMITE_SONDA_DEMIURGO):
            if not (confirmar and permitir_demiurgo):
                raise SystemExit(
                    f"No Demiurgo-dev, --fonte segregados sem --limite-docs <= {LIMITE_SONDA_DEMIURGO} "
                    "exige --confirmar --permitir-demiurgo (ou execute no Neuron 192.168.15.15)."
                )


def _descobrir_arquivos_entrada(origem: Path, fonte: str) -> tuple[str, list[tuple[Path, str | None]]]:
    """Resolve lista de `(arquivo_jsonl, tipo_segregado)` para leitura."""
    seg_dir = origem / "segregados"
    if fonte == "auto":
        if "bioes_menor" in str(origem):
            fonte_efetiva = "raiz"
        elif seg_dir.is_dir():
            fonte_efetiva = "segregados"
        else:
            fonte_efetiva = "raiz"
    else:
        fonte_efetiva = fonte

    arquivos: list[tuple[Path, str | None]] = []
    if fonte_efetiva == "segregados":
        if not seg_dir.is_dir():
            raise FileNotFoundError(f"Diretório segregados não encontrado em {origem}")
        sufixos = ("_train.jsonl", "_validation.jsonl", "_test.jsonl")
        for p in sorted(seg_dir.glob("*.jsonl")):
            nome = p.name
            tipo_seg: str | None = None
            for suf in sufixos:
                if nome.endswith(suf):
                    tipo_seg = nome[: -len(suf)]
                    break
            arquivos.append((p, tipo_seg))
        if not arquivos:
            raise FileNotFoundError(f"Nenhum .jsonl encontrado em {seg_dir}")
        return fonte_efetiva, arquivos

    candidatos_padrao = ["train.jsonl", "validation.jsonl", "test.jsonl"]
    candidatos_base = ["base_train.jsonl", "base_validation.jsonl", "base_test.jsonl"]
    if all((origem / c).is_file() for c in candidatos_padrao):
        escolhidos = candidatos_padrao
    elif all((origem / c).is_file() for c in candidatos_base):
        escolhidos = candidatos_base
    else:
        raise FileNotFoundError(
            f"Não encontrados train/validation/test.jsonl nem base_*.jsonl em {origem}"
        )
    for nome in escolhidos:
        arquivos.append((origem / nome, None))
    return fonte_efetiva, arquivos


def _checar_transicoes_bioes(tags: list[str], illegal_counter: Counter[str]) -> tuple[frozenset[str], frozenset[str], bool, bool, dict[str, int]]:
    """Audita máquina de estados BIOES e coleta resumo de entidades/tags do documento."""
    entidades: set[str] = set()
    tags_unicas: set[str] = set()
    tags_cnt: dict[str, int] = {}
    tem_rara = False
    tem_s = False

    prev_p = "O"
    prev_l: str | None = None

    for t in tags:
        tags_unicas.add(t)
        tags_cnt[t] = tags_cnt.get(t, 0) + 1
        if t == "O":
            tp, tl = "O", None
        else:
            tp, tl = t.split("-", 1)
            entidades.add(tl)
            if tl in ENTIDADES_RARAS:
                tem_rara = True
            if tp == "S":
                tem_s = True

        if prev_p in ("O", "E", "S"):
            if tp in ("I", "E"):
                illegal_counter[f"{prev_p}->{tp}"] += 1
        elif prev_p in ("B", "I"):
            if not (tp in ("I", "E") and tl == prev_l):
                illegal_counter[f"{prev_p}({prev_l})->{tp}({tl})"] += 1
        prev_p, prev_l = tp, tl

    if prev_p in ("B", "I"):
        illegal_counter[f"EOF_open_{prev_p}"] += 1

    return frozenset(entidades), frozenset(tags_unicas), tem_rara, tem_s, tags_cnt


def _aplicar_perfil_linha(reg: RegistroDoc, prof: dict[str, Any], eh_dedup: bool) -> None:
    if eh_dedup:
        reg.eh_deduplicado = True
    if reg.tem_profiling:
        return
    reg.tem_profiling = True
    tipo = prof.get("tipo_documento") or reg.tipo_segregado or "__sem_cat"
    reg.tipo_documento = str(tipo)
    faixa = prof.get("faixa_curriculum")
    reg.faixa_curriculum = str(faixa) if faixa in FAIXAS_CURRICULUM else _faixa_por_tokens(reg.n_tokens)
    dens = prof.get("classe_densidade")
    reg.classe_densidade = str(dens) if dens else _classe_densidade_fallback(reg.n_tokens)
    peso = prof.get("peso_intra")
    reg.peso_intra = float(peso) if peso is not None else 0.5
    tok_mlm = prof.get("tokens_estimados_mlm") or prof.get("tokens_estimados")
    reg.tokens_estimados_mlm = float(tok_mlm) if tok_mlm is not None else float(reg.n_tokens) * 1.3
    pal = prof.get("palavras_totais")
    reg.palavras_totais = int(pal) if pal is not None else reg.n_tokens


def _gravar_json_atomico(caminho: Path, payload: Any) -> None:
    caminho.parent.mkdir(parents=True, exist_ok=True)
    tmp = caminho.with_name(f".{caminho.name}.{os.getpid()}.tmp")
    try:
        with tmp.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
        os.replace(tmp, caminho)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


def _passada1_indexar_e_cruzar(
    arquivos: list[tuple[Path, str | None]],
    profiling_dedup: Path,
    profiling_total: Path | None,
    saida: Path,
    limite_docs: int,
) -> tuple[list[RegistroDoc], dict[str, Any], dict[str, int]]:
    """Indexa offsets em modo binário, cruza profiling e grava `ids_cnj20_livres.jsonl`."""
    registros: list[RegistroDoc] = []
    por_id: dict[str, RegistroDoc] = {}
    illegal_counter: Counter[str] = Counter()
    duplicados_id = 0
    len_mismatch = 0

    for file_idx, (caminho, tipo_seg) in enumerate(arquivos):
        with caminho.open("rb") as fh:
            while True:
                if limite_docs > 0 and len(registros) >= limite_docs:
                    break
                offset = fh.tell()
                raw = fh.readline()
                if not raw:
                    break
                if not raw.strip():
                    continue
                d = json.loads(raw)
                doc_id = str(d["id"])
                if doc_id in por_id:
                    duplicados_id += 1
                    continue
                toks = d["tokens"]
                tags = d["ner_tags"]
                if len(toks) != len(tags):
                    len_mismatch += 1
                    continue
                cnj20 = extrair_cnj20(d.get("processo"), doc_id)
                entidades, tags_unicas, tem_rara, tem_s, tags_cnt = _checar_transicoes_bioes(
                    tags, illegal_counter
                )
                reg = RegistroDoc(
                    doc_id=doc_id,
                    cnj20=cnj20,
                    file_idx=file_idx,
                    offset=offset,
                    n_tokens=len(toks),
                    entidades=entidades,
                    tags_unicas=tags_unicas,
                    tem_entidade_rara=tem_rara,
                    tem_tag_s=tem_s,
                    tipo_segregado=tipo_seg,
                    tipo_documento=tipo_seg or "__sem_cat",
                    faixa_curriculum=_faixa_por_tokens(len(toks)),
                    classe_densidade=_classe_densidade_fallback(len(toks)),
                    tokens_estimados_mlm=float(len(toks)) * 1.3,
                    palavras_totais=len(toks),
                    tags_contagem=tags_cnt,
                )
                por_id[doc_id] = reg
                registros.append(reg)
        if limite_docs > 0 and len(registros) >= limite_docs:
            break

    all_ner_cnj20 = {r.cnj20 for r in registros}

    # Streaming em profiling_deduplicado: anexa perfil ao NER e grava ids_cnj20_livres.jsonl
    dedup_hits = 0
    livres_count = 0
    livres_cnj20: set[str] = set()
    livres_tipos: Counter[str] = Counter()
    livres_path = saida / "ids_cnj20_livres.jsonl"
    livres_tmp = livres_path.with_name(f".{livres_path.name}.{os.getpid()}.tmp")
    saida.mkdir(parents=True, exist_ok=True)

    if profiling_dedup.is_file():
        try:
            with profiling_dedup.open("r", encoding="utf-8") as f_in, livres_tmp.open(
                "w", encoding="utf-8"
            ) as f_out:
                for line in f_in:
                    if not line.strip():
                        continue
                    prof = json.loads(line)
                    fname = str(prof["nome_do_arquivo"])
                    doc_id = fname[:-5] if fname.endswith(".json") else fname
                    reg = por_id.get(doc_id)
                    if reg is not None:
                        _aplicar_perfil_linha(reg, prof, eh_dedup=True)
                        dedup_hits += 1
                        continue
                    cnj_prof = extrair_cnj20(prof.get("processo_id"), doc_id)
                    if cnj_prof not in all_ner_cnj20:
                        assert cnj_prof not in all_ner_cnj20
                        tipo_p = str(prof.get("tipo_documento") or "__sem_cat")
                        livres_cnj20.add(cnj_prof)
                        livres_tipos[tipo_p] += 1
                        livres_count += 1
                        item_livre = {
                            "id": doc_id,
                            "nome_do_arquivo": fname,
                            "cnj20": cnj_prof,
                            "tipo_documento": tipo_p,
                            "faixa_curriculum": prof.get("faixa_curriculum"),
                            "classe_densidade": prof.get("classe_densidade"),
                            "peso_intra": prof.get("peso_intra"),
                            "tokens_estimados_mlm": prof.get("tokens_estimados_mlm")
                            or prof.get("tokens_estimados"),
                        }
                        f_out.write(json.dumps(item_livre, ensure_ascii=False) + "\n")
            os.replace(livres_tmp, livres_path)
        except Exception:
            livres_tmp.unlink(missing_ok=True)
            raise
    else:
        _gravar_json_atomico(livres_path, [])

    # Streaming opcional em profiling_total para docs do NER fora do dedup
    total_hits = 0
    faltantes_perfil = sum(1 for r in registros if not r.tem_profiling)
    if profiling_total is not None and profiling_total.is_file() and faltantes_perfil > 0:
        with profiling_total.open("r", encoding="utf-8") as f_tot:
            for line in f_tot:
                if not line.strip():
                    continue
                prof = json.loads(line)
                fname = str(prof["nome_do_arquivo"])
                doc_id = fname[:-5] if fname.endswith(".json") else fname
                reg = por_id.get(doc_id)
                if reg is not None and not reg.tem_profiling:
                    _aplicar_perfil_linha(reg, prof, eh_dedup=False)
                    total_hits += 1

    fallback_count = sum(1 for r in registros if not r.tem_profiling)
    stats_passada1 = {
        "docs_indexados": len(registros),
        "duplicados_id_ignorados": duplicados_id,
        "len_mismatch_ignorados": len_mismatch,
        "cnj20_unicos_ner": len(all_ner_cnj20),
        "hits_profiling_dedup": dedup_hits,
        "hits_profiling_total": total_hits,
        "fallback_sem_profiling": fallback_count,
        "transicoes_bioes_ilegais": dict(illegal_counter),
        "livres_fora_ner": {
            "arquivo": livres_path.name,
            "docs": livres_count,
            "cnj20_unicos": len(livres_cnj20),
            "top_tipos": dict(livres_tipos.most_common(15)),
            "colisoes_cnj20_com_ner": len(livres_cnj20 & all_ner_cnj20),
        },
    }
    return registros, stats_passada1, {k: v for k, v in Counter(r.tipo_documento for r in registros).items()}


def _stratified_group_split_cnj20(
    registros: list[RegistroDoc],
    frac_train: float,
    frac_val: float,
    frac_test: float,
    seed: int,
) -> tuple[dict[str, str], dict[str, list[RegistroDoc]]]:
    """Divide os CNJ-20 entre train/validation/test com estratificação e zero colisão."""
    soma = frac_train + frac_val + frac_test
    if not math.isclose(soma, 1.0, rel_tol=1e-6, abs_tol=1e-6):
        raise ValueError(f"Frações devem somar 1.0 (recebido {soma})")

    por_cnj: dict[str, list[RegistroDoc]] = defaultdict(list)
    tipo_freq = Counter(r.tipo_documento for r in registros)
    top_tipos = {t for t, _ in tipo_freq.most_common(8)}

    for r in registros:
        por_cnj[r.cnj20].append(r)

    estratos: dict[tuple[str, str, int, str], list[str]] = defaultdict(list)
    for cnj, docs in por_cnj.items():
        tipos_cnj = Counter(d.tipo_documento if d.tipo_documento in top_tipos else "_outros" for d in docs)
        tipo_dom = tipos_cnj.most_common(1)[0][0]
        if any(d.faixa_curriculum == "dificil" or d.n_tokens > 400 for d in docs):
            comp = "dificil"
        elif any(d.faixa_curriculum == "intermediario" for d in docs):
            comp = "intermediario"
        else:
            comp = "facil"
        tem_rara = 1 if any(d.tem_entidade_rara for d in docs) else 0
        n_docs = len(docs)
        faixa_n = "1" if n_docs == 1 else ("2-3" if n_docs <= 3 else "4+")
        estratos[(tipo_dom, comp, tem_rara, faixa_n)].append(cnj)

    rng = random.Random(seed)
    mapa_cnj: dict[str, str] = {}
    splits_docs: dict[str, list[RegistroDoc]] = {"train": [], "validation": [], "test": []}

    # Acumuladores fracionários para evitar desvio em estratos pequenos
    rem_val = 0.0
    rem_test = 0.0
    for chave in sorted(estratos.keys()):
        cnjs = sorted(estratos[chave])
        rng.shuffle(cnjs)
        m = len(cnjs)

        if m == 1:
            n_val = 0
            n_test = 0
            rem_val += frac_val
            rem_test += frac_test
            if rem_val >= 1.0:
                n_val = 1
                rem_val -= 1.0
            elif rem_test >= 1.0:
                n_test = 1
                rem_test -= 1.0
        elif m == 2:
            n_val = 0
            n_test = 0
            rem_val += m * frac_val
            rem_test += m * frac_test
            if rem_val >= 1.0:
                n_val = 1
                rem_val -= 1.0
            if rem_test >= 1.0 and n_val < m:
                n_test = 1
                rem_test -= 1.0
        else:
            alvo_val = m * frac_val + rem_val
            n_val = min(m - 1, int(math.floor(alvo_val + 0.5)))
            rem_val = alvo_val - n_val

            alvo_test = m * frac_test + rem_test
            n_test = min(m - n_val - 1, int(math.floor(alvo_test + 0.5)))
            rem_test = alvo_test - n_test

        val_cnjs = cnjs[:n_val]
        test_cnjs = cnjs[n_val : n_val + n_test]
        train_cnjs = cnjs[n_val + n_test :]

        for c in train_cnjs:
            mapa_cnj[c] = "train"
            splits_docs["train"].extend(por_cnj[c])
        for c in val_cnjs:
            mapa_cnj[c] = "validation"
            splits_docs["validation"].extend(por_cnj[c])
        for c in test_cnjs:
            mapa_cnj[c] = "test"
            splits_docs["test"].extend(por_cnj[c])

    cnj_tr = {d.cnj20 for d in splits_docs["train"]}
    cnj_va = {d.cnj20 for d in splits_docs["validation"]}
    cnj_te = {d.cnj20 for d in splits_docs["test"]}
    assert len(cnj_tr & cnj_va) == 0, "Colisão CNJ-20 train/validation"
    assert len(cnj_tr & cnj_te) == 0, "Colisão CNJ-20 train/test"
    assert len(cnj_va & cnj_te) == 0, "Colisão CNJ-20 validation/test"
    return mapa_cnj, splits_docs


def _calcular_cotas_temperatura(
    contagens: dict[str, int],
    orcamento: int,
    alpha: float,
) -> dict[str, int]:
    """Aloca orçamento por temperatura XLM com piso 1 e teto `n_disponivel`."""
    if not contagens:
        return {}
    total_disp = sum(contagens.values())
    if orcamento <= 0 or orcamento >= total_disp:
        return dict(contagens)

    if orcamento <= len(contagens):
        # Caso extremo (sonda muito pequena): 1 dos maiores tipos até o orçamento
        cotas = {k: 0 for k in contagens}
        for k, _ in sorted(contagens.items(), key=lambda kv: (-kv[1], kv[0]))[:orcamento]:
            cotas[k] = 1
        return cotas

    # Piso 1 para cada classe presente
    cotas = {k: 1 for k in contagens}
    restante = orcamento - len(contagens)
    capacidades = {k: contagens[k] - 1 for k in contagens}

    while restante > 0:
        elegiveis = [k for k, cap in capacidades.items() if cap > 0]
        if not elegiveis:
            break
        pesos = {k: (contagens[k] ** alpha) for k in elegiveis}
        soma_pesos = sum(pesos.values())
        alocados_rodada = 0
        fras: list[tuple[float, str]] = []
        for k in elegiveis:
            bruto = restante * (pesos[k] / soma_pesos)
            inteiro = min(capacidades[k], int(math.floor(bruto)))
            if inteiro > 0:
                cotas[k] += inteiro
                capacidades[k] -= inteiro
                alocados_rodada += inteiro
            fras.append((bruto - math.floor(bruto), k))
        restante -= alocados_rodada
        if restante <= 0:
            break
        fras.sort(key=lambda x: (-x[0], x[1]))
        progrediu = False
        for _, k in fras:
            if restante <= 0:
                break
            if capacidades[k] > 0:
                cotas[k] += 1
                capacidades[k] -= 1
                restante -= 1
                progrediu = True
        if not progrediu:
            break
    return cotas


def _selecionar_e_balancear_treino(
    docs_train: list[RegistroDoc],
    docs_val: list[RegistroDoc],
    docs_test: list[RegistroDoc],
    deduplicar_treino: bool,
    cap_cnj_treino: int,
    alpha_tipo: float,
    alvo_treino: int,
    ordem_treino: str,
    seed: int,
) -> tuple[list[RegistroDoc], dict[str, Any]]:
    """Filtra, aplica teto por CNJ-20, rebalanceia por tipo/complexidade e ordena o treino."""
    rng = random.Random(seed)

    # Identifica tags presentes em val/test e tags raras no treino para jamais perdê-las
    tags_eval: set[str] = set()
    for d in docs_val:
        tags_eval.update(d.tags_unicas)
    for d in docs_test:
        tags_eval.update(d.tags_unicas)

    freq_tags_train: Counter[str] = Counter()
    for d in docs_train:
        for t, c in d.tags_contagem.items():
            freq_tags_train[t] += c
    tags_baixa_freq = {t for t, c in freq_tags_train.items() if c <= 500 or t.startswith("S-")}

    # Passo 1: cap por CNJ-20 dentro do treino (mantendo diversidade de tipos no processo)
    if cap_cnj_treino > 0:
        por_cnj: dict[str, list[RegistroDoc]] = defaultdict(list)
        for d in docs_train:
            por_cnj[d.cnj20].append(d)
        apos_cap: list[RegistroDoc] = []
        for cnj, grupo in por_cnj.items():
            if len(grupo) <= cap_cnj_treino:
                apos_cap.extend(grupo)
                continue
            candidatos = sorted(
                grupo,
                key=lambda x: (
                    1 if (x.tags_unicas & tags_baixa_freq) else 0,
                    1 if x.tem_entidade_rara else 0,
                    1 if x.eh_deduplicado else 0,
                    x.peso_intra,
                    x.n_tokens,
                    x.doc_id,
                ),
                reverse=True,
            )
            escolhidos: list[RegistroDoc] = []
            tipos_vistos: set[str] = set()
            # 1a passada: prioriza tipos ainda não vistos no processo
            restantes: list[RegistroDoc] = []
            for cand in candidatos:
                if len(escolhidos) >= cap_cnj_treino:
                    break
                if cand.tipo_documento not in tipos_vistos:
                    escolhidos.append(cand)
                    tipos_vistos.add(cand.tipo_documento)
                else:
                    restantes.append(cand)
            for cand in restantes:
                if len(escolhidos) >= cap_cnj_treino:
                    break
                escolhidos.append(cand)
            apos_cap.extend(escolhidos)
    else:
        apos_cap = list(docs_train)

    # Passo 2: deduplicação assistida (preserva entidades/tags raras e peças longas raras)
    if deduplicar_treino:
        pool_dedup = [
            d
            for d in apos_cap
            if d.eh_deduplicado or d.tem_entidade_rara or bool(d.tags_unicas & tags_baixa_freq)
        ]
        # Garante que todas as tags presentes em val/test continuem representadas no treino
        tags_no_pool: set[str] = set()
        for d in pool_dedup:
            tags_no_pool.update(d.tags_unicas)
        faltantes = tags_eval - tags_no_pool
        if faltantes:
            ids_pool = {d.doc_id for d in pool_dedup}
            for d in apos_cap:
                if d.doc_id not in ids_pool and (d.tags_unicas & faltantes):
                    pool_dedup.append(d)
                    ids_pool.add(d.doc_id)
                    tags_no_pool.update(d.tags_unicas)
                    faltantes = tags_eval - tags_no_pool
                    if not faltantes:
                        break
        pool = pool_dedup
    else:
        pool = apos_cap

    # Passo 3: definição do orçamento por tipo via temperatura XLM (alpha_tipo)
    por_tipo: dict[str, list[RegistroDoc]] = defaultdict(list)
    for d in pool:
        por_tipo[d.tipo_documento].append(d)

    contagens_tipo = {t: len(v) for t, v in por_tipo.items()}
    if alvo_treino > 0:
        orcamento = min(alvo_treino, len(pool))
    elif alpha_tipo < 1.0 and len(contagens_tipo) > 1:
        # Subamostragem suave por temperatura preservando ~85% do pool deduplicado
        # (suaviza classes hiper-dominantes sem comprimir por classes unitárias).
        orcamento = max(len(contagens_tipo), int(round(0.85 * len(pool))))
    else:
        orcamento = len(pool)

    cotas = _calcular_cotas_temperatura(contagens_tipo, orcamento, alpha_tipo)

    # Passo 4: dentro de cada tipo, equilibrar por faixa_curriculum + peso_intra + entidades raras
    selecionados: list[RegistroDoc] = []
    tags_selecionadas: set[str] = set()

    for tipo in sorted(por_tipo.keys()):
        grupo = por_tipo[tipo]
        cota = cotas.get(tipo, 0)
        if cota <= 0:
            continue
        if cota >= len(grupo):
            selecionados.extend(grupo)
            for d in grupo:
                tags_selecionadas.update(d.tags_unicas)
            continue

        # Baldes de complexidade dentro do tipo (equilibrando fácil / intermediário / difícil)
        baldes: dict[str, list[RegistroDoc]] = {f: [] for f in FAIXAS_CURRICULUM}
        for d in grupo:
            baldes.setdefault(d.faixa_curriculum, []).append(d)
        for f in baldes:
            baldes[f].sort(
                key=lambda x: (
                    1 if (x.tags_unicas & tags_baixa_freq) else 0,
                    1 if x.tem_entidade_rara else 0,
                    1 if x.n_tokens > 400 else 0,
                    x.peso_intra,
                    rng.random(),
                ),
                reverse=True,
            )

        escolhidos_tipo: list[RegistroDoc] = []
        idx_f = {f: 0 for f in FAIXAS_CURRICULUM}
        # Round-robin entre faixas de complexidade para preservar perfil equilibrado
        while len(escolhidos_tipo) < cota:
            avancou = False
            for f in FAIXAS_CURRICULUM:
                if len(escolhidos_tipo) >= cota:
                    break
                lista_f = baldes[f]
                if idx_f[f] < len(lista_f):
                    item = lista_f[idx_f[f]]
                    idx_f[f] += 1
                    escolhidos_tipo.append(item)
                    avancou = True
            if not avancou:
                break
        selecionados.extend(escolhidos_tipo)
        for d in escolhidos_tipo:
            tags_selecionadas.update(d.tags_unicas)

    # Passo 5: garantia absoluta de zero tags OOV (cobre todas as tags de eval e do train)
    tags_obrigatorias = tags_eval | set(freq_tags_train.keys())
    faltantes_final = tags_obrigatorias - tags_selecionadas
    if faltantes_final:
        ids_sel = {d.doc_id for d in selecionados}
        for d in docs_train:
            if d.doc_id not in ids_sel and (d.tags_unicas & faltantes_final):
                selecionados.append(d)
                ids_sel.add(d.doc_id)
                tags_selecionadas.update(d.tags_unicas)
                faltantes_final = tags_obrigatorias - tags_selecionadas
                if not faltantes_final:
                    break

    # Passo 6: ordenação final do JSONL de treino
    if ordem_treino == "curriculum_easy_to_hard":
        rank_faixa = {"facil": 0, "intermediario": 1, "dificil": 2}
        selecionados.sort(key=lambda d: (rank_faixa.get(d.faixa_curriculum, 1), d.n_tokens, d.doc_id))
    elif ordem_treino == "aleatoria":
        rng.shuffle(selecionados)
    else:
        # Intercalada por tipo_documento (com embaralhamento interno por seed)
        por_t_sel: dict[str, list[RegistroDoc]] = defaultdict(list)
        for d in selecionados:
            por_t_sel[d.tipo_documento].append(d)
        for t in por_t_sel:
            rng.shuffle(por_t_sel[t])
        intercalada: list[RegistroDoc] = []
        # Escalonamento proporcional por tipo (Bresenham-like) para manter a mistura homogênea
        fila_tipos = sorted(por_t_sel.keys())
        totais_t = {t: len(por_t_sel[t]) for t in fila_tipos}
        cursors = {t: 0 for t in fila_tipos}
        total_sel = len(selecionados)
        acum = {t: 0.0 for t in fila_tipos}
        while len(intercalada) < total_sel:
            for t in fila_tipos:
                if cursors[t] >= totais_t[t]:
                    continue
                acum[t] += totais_t[t] / max(total_sel, 1)
                if acum[t] >= 1.0 - 1e-12:
                    intercalada.append(por_t_sel[t][cursors[t]])
                    cursors[t] += 1
                    acum[t] -= 1.0
            if not any(acum[t] >= 1.0 - 1e-12 and cursors[t] < totais_t[t] for t in fila_tipos):
                # Emite o tipo com maior razão restante
                rest_tipos = [t for t in fila_tipos if cursors[t] < totais_t[t]]
                if not rest_tipos:
                    break
                best_t = max(rest_tipos, key=lambda t: (totais_t[t] - cursors[t]) / totais_t[t])
                intercalada.append(por_t_sel[best_t][cursors[best_t]])
                cursors[best_t] += 1
                acum[best_t] = max(0.0, acum[best_t] - 1.0)
        selecionados = intercalada

    info = {
        "docs_train_bruto": len(docs_train),
        "docs_apos_cap_cnj": len(apos_cap),
        "docs_apos_dedup_e_raras": len(pool),
        "docs_train_balanceado": len(selecionados),
        "cnj20_train_balanceado": len({d.cnj20 for d in selecionados}),
        "tags_eval_ausentes_no_train_balanceado": sorted(tags_eval - tags_selecionadas),
    }
    return selecionados, info


def _resumir_split(docs: list[RegistroDoc]) -> dict[str, Any]:
    n = len(docs)
    if n == 0:
        return {"docs": 0}
    tipos = Counter(d.tipo_documento for d in docs)
    faixas = Counter(d.faixa_curriculum for d in docs)
    dens = Counter(d.classe_densidade for d in docs)
    ent_cnt = Counter()
    tags_set: set[str] = set()
    for d in docs:
        for e in d.entidades:
            ent_cnt[e] += 1
        tags_set.update(d.tags_unicas)
    n_dedup = sum(1 for d in docs if d.eh_deduplicado)
    n_gt400 = sum(1 for d in docs if d.n_tokens > 400)
    n_gt510 = sum(1 for d in docs if d.n_tokens > 510)
    # Entropia normalizada de Shannon sobre tipos (0 = concentrado num tipo, 1 = uniforme)
    probs = [c / n for c in tipos.values() if c > 0]
    entropia = -sum(p * math.log2(p) for p in probs)
    entropia_norm = entropia / math.log2(len(probs)) if len(probs) > 1 else 1.0
    return {
        "docs": n,
        "cnj20_unicos": len({d.cnj20 for d in docs}),
        "docs_deduplicados": n_dedup,
        "pct_deduplicados": round(100.0 * n_dedup / n, 2),
        "docs_gt_400_tokens": n_gt400,
        "pct_gt_400_tokens": round(100.0 * n_gt400 / n, 2),
        "docs_gt_510_tokens": n_gt510,
        "pct_gt_510_tokens": round(100.0 * n_gt510 / n, 2),
        "n_tipos_documento": len(tipos),
        "entropia_normalizada_tipos": round(entropia_norm, 4),
        "top_tipos": dict(tipos.most_common(15)),
        "faixa_curriculum": dict(faixas),
        "classe_densidade": dict(dens),
        "docs_com_entidade": dict(ent_cnt.most_common()),
        "n_tags_bioes_unicas": len(tags_set),
    }


def _materializar_split(
    docs: list[RegistroDoc],
    arquivos: list[tuple[Path, str | None]],
    destino: Path,
    incluir_metadados_extras: bool,
) -> None:
    """Materializa um split JSONL via `seek(offset)` em ordem exata da lista `docs`."""
    destino.parent.mkdir(parents=True, exist_ok=True)
    tmp = destino.with_name(f".{destino.name}.{os.getpid()}.tmp")
    handles: dict[int, Any] = {}
    try:
        for idx, (caminho, _) in enumerate(arquivos):
            handles[idx] = caminho.open("rb")
        with tmp.open("w", encoding="utf-8") as out:
            for reg in docs:
                fh = handles[reg.file_idx]
                fh.seek(reg.offset)
                raw = fh.readline()
                obj = json.loads(raw)
                if incluir_metadados_extras:
                    obj["cnj20"] = reg.cnj20
                    obj["tipo_documento"] = reg.tipo_documento
                    obj["eh_deduplicado"] = reg.eh_deduplicado
                    obj["faixa_curriculum"] = reg.faixa_curriculum
                    obj["classe_densidade"] = reg.classe_densidade
                    obj["peso_intra"] = reg.peso_intra
                out.write(json.dumps(obj, ensure_ascii=False) + "\n")
        os.replace(tmp, destino)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise
    finally:
        for fh in handles.values():
            fh.close()


def construir_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Reorganiza e balanceia BIOES de NER por CNJ-20 com exportação de IDs livres."
    )
    p.add_argument("--origem", type=Path, default=None, help="Padrão: $TCC_ACERVO/ner/bioes")
    p.add_argument(
        "--fonte",
        choices=("auto", "segregados", "raiz"),
        default="auto",
        help="Ler de segregados/*.jsonl ou {train,validation,test}.jsonl",
    )
    p.add_argument(
        "--deposito",
        type=Path,
        default=None,
        help="Pasta corpus_dapt de m3_dapt/adaptacao. Padrão: $TCC_DEPOSITO/m3_dapt/adaptacao/corpus_dapt.",
    )
    p.add_argument("--profiling-dedup", type=Path, default=None)
    p.add_argument("--profiling-total", type=Path, default=None)
    p.add_argument("--sem-profiling-total", action="store_true", help="Não ler profiling de corpus_total")
    p.add_argument("--saida", type=Path, default=None, help="Padrão: $TCC_DEPOSITO/<fase>/<experimento>")

    p.add_argument("--frac-train", type=float, default=0.80)
    p.add_argument("--frac-val", type=float, default=0.10)
    p.add_argument("--frac-test", type=float, default=0.10)
    p.add_argument("--seed", type=int, default=42)

    p.add_argument(
        "--sem-deduplicar-treino",
        action="store_true",
        help="Não filtrar o treino balanceado por corpus_deduplicado",
    )
    p.add_argument("--cap-cnj-treino", type=int, default=3, help="Máximo de docs por CNJ-20 no treino balanceado (0=sem cap)")
    p.add_argument("--alpha-tipo", type=float, default=0.5, help="Expoente de temperatura XLM por tipo_documento")
    p.add_argument("--alvo-treino", type=int, default=0, help="Número alvo de docs em train_balanceado.jsonl (0=automático)")
    p.add_argument(
        "--ordem-treino",
        choices=("intercalada", "curriculum_easy_to_hard", "aleatoria"),
        default="intercalada",
    )
    p.add_argument(
        "--apenas-train-balanceado",
        action="store_true",
        help="Não gravar train_completo.jsonl (grava apenas train_balanceado.jsonl)",
    )
    p.add_argument(
        "--sem-metadados-extras",
        action="store_true",
        help="Mantém apenas id, processo, tokens, ner_tags nos JSONLs de saída",
    )
    p.add_argument("--limite-docs", type=int, default=0, help="Limita docs lidos na entrada (para sonda)")
    p.add_argument("--confirmar", action="store_true", help="Confirma execução fora do modo sonda")
    p.add_argument("--permitir-demiurgo", action="store_true", help="Permite passe grande no Demiurgo-dev")
    return p


def main() -> None:
    t0 = time.monotonic()
    args = construir_parser().parse_args()
    acervo, deposito, deposito_workspace = _hosts()
    if args.origem is None:
        args.origem = acervo("ner", "bioes")
    if args.deposito is None:
        args.deposito = deposito("m3_dapt", "adaptacao", "corpus_dapt")
    if args.profiling_dedup is None:
        args.profiling_dedup = args.deposito / "corpus_deduplicado" / "profiling_corpus.jsonl"
    if args.profiling_total is None:
        args.profiling_total = args.deposito / "corpus_total" / "profiling_corpus.jsonl"
    if args.saida is None:
        args.saida = deposito_workspace(Path(__file__))
    origem = args.origem.resolve()
    saida = args.saida.resolve()

    fonte_efetiva, arquivos = _descobrir_arquivos_entrada(origem, args.fonte)
    _validar_seguranca_caminhos(
        origem=origem,
        saida=saida,
        fonte=fonte_efetiva,
        limite_docs=args.limite_docs,
        confirmar=args.confirmar,
        permitir_demiurgo=args.permitir_demiurgo,
    )

    prof_total = None if args.sem_profiling_total else args.profiling_total
    registros, stats_p1, _ = _passada1_indexar_e_cruzar(
        arquivos=arquivos,
        profiling_dedup=args.profiling_dedup,
        profiling_total=prof_total,
        saida=saida,
        limite_docs=args.limite_docs,
    )

    mapa_cnj, splits = _stratified_group_split_cnj20(
        registros=registros,
        frac_train=args.frac_train,
        frac_val=args.frac_val,
        frac_test=args.frac_test,
        seed=args.seed,
    )

    train_bal, info_bal = _selecionar_e_balancear_treino(
        docs_train=splits["train"],
        docs_val=splits["validation"],
        docs_test=splits["test"],
        deduplicar_treino=not args.sem_deduplicar_treino,
        cap_cnj_treino=args.cap_cnj_treino,
        alpha_tipo=args.alpha_tipo,
        alvo_treino=args.alvo_treino,
        ordem_treino=args.ordem_treino,
        seed=args.seed,
    )

    # Asserts finais de não-colisão CNJ-20 antes de gravar JSONLs
    cnj_tr_bal = {d.cnj20 for d in train_bal}
    cnj_tr_full = {d.cnj20 for d in splits["train"]}
    cnj_va = {d.cnj20 for d in splits["validation"]}
    cnj_te = {d.cnj20 for d in splits["test"]}
    assert cnj_tr_bal <= cnj_tr_full
    assert len(cnj_tr_full & cnj_va) == 0
    assert len(cnj_tr_full & cnj_te) == 0
    assert len(cnj_va & cnj_te) == 0

    incluir_extras = not args.sem_metadados_extras
    _materializar_split(splits["validation"], arquivos, saida / "validation.jsonl", incluir_extras)
    _materializar_split(splits["test"], arquivos, saida / "test.jsonl", incluir_extras)
    _materializar_split(train_bal, arquivos, saida / "train_balanceado.jsonl", incluir_extras)
    if not args.apenas_train_balanceado:
        _materializar_split(splits["train"], arquivos, saida / "train_completo.jsonl", incluir_extras)

    _gravar_json_atomico(saida / "mapa_cnj20_splits.json", mapa_cnj)

    manifesto = {
        "criado_em_utc": datetime.now(timezone.utc).isoformat(),
        "duracao_segundos": round(time.monotonic() - t0, 2),
        "origem": str(origem),
        "fonte_efetiva": fonte_efetiva,
        "n_arquivos_entrada": len(arquivos),
        "saida": str(saida),
        "parametros": {
            "seed": args.seed,
            "frac_train": args.frac_train,
            "frac_val": args.frac_val,
            "frac_test": args.frac_test,
            "deduplicar_treino": not args.sem_deduplicar_treino,
            "cap_cnj_treino": args.cap_cnj_treino,
            "alpha_tipo": args.alpha_tipo,
            "alvo_treino": args.alvo_treino,
            "ordem_treino": args.ordem_treino,
            "limite_docs": args.limite_docs,
            "incluir_metadados_extras": incluir_extras,
        },
        "garantias_zero_colisao_cnj20": {
            "colisoes_train_validation": len(cnj_tr_full & cnj_va),
            "colisoes_train_test": len(cnj_tr_full & cnj_te),
            "colisoes_validation_test": len(cnj_va & cnj_te),
            "colisoes_livres_vs_ner": stats_p1["livres_fora_ner"]["colisoes_cnj20_com_ner"],
        },
        "passada1": stats_p1,
        "balanceamento_treino": info_bal,
        "splits": {
            "train_completo": _resumir_split(splits["train"]),
            "train_balanceado": _resumir_split(train_bal),
            "validation": _resumir_split(splits["validation"]),
            "test": _resumir_split(splits["test"]),
        },
        "sha256_mapa_cnj20_splits": hashlib.sha256(
            (saida / "mapa_cnj20_splits.json").read_bytes()
        ).hexdigest(),
    }
    _gravar_json_atomico(saida / "manifesto_bioes_cnj20.json", manifesto)

    print(
        json.dumps(
            {
                "saida": str(saida),
                "duracao_s": manifesto["duracao_segundos"],
                "garantias_zero_colisao_cnj20": manifesto["garantias_zero_colisao_cnj20"],
                "train_completo": manifesto["splits"]["train_completo"]["docs"],
                "train_balanceado": manifesto["splits"]["train_balanceado"]["docs"],
                "validation": manifesto["splits"]["validation"]["docs"],
                "test": manifesto["splits"]["test"]["docs"],
                "livres_fora_ner": stats_p1["livres_fora_ner"]["docs"],
                "tags_eval_ausentes_no_train_balanceado": info_bal[
                    "tags_eval_ausentes_no_train_balanceado"
                ],
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
