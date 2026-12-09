#!/usr/bin/env python3
"""SEG-D01. Prepara dataset canonico de segmentacao estrutural com isolamento por CNJ-20.

Combina:
  1. Subamostragem fiel (ex.: `dapt_mlm_200000/` ou `dapt_mlm_250000/`) contendo
     `corpus.jsonl` (com texto integral vindo de `textos_limpos_total`) e
     `profiling_corpus.jsonl` (metadados de nivel e complexidade).
  2. Gabarito estrutural pos-reparo em `dados_experimentos/segmentados/posicoes/{id}.json`
     (`cabecalho`, `corpo`, `assinatura_rodape`).

Gera splits estritamente disjuntos por `cnj20` (modo 2: `train`/`test` ou modo 3:
`train`/`validation`/`test`), estratificados por niveis (`tipo_documento`,
`faixa_curriculum`, `classe_densidade`), e organiza o conjunto de treino conforme
`--ordem-treino` (`intercalada`, `curriculum` ou `aleatoria`), mantendo o formato
compativel com `01_baseline_ancoras.py` (`texto`, `spans`, `fronteiras_char`).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import sys
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_BASE_COMUM = Path(__file__).resolve().parents[2] / "base_comum"
if str(_BASE_COMUM) not in sys.path:
    sys.path.insert(1, str(_BASE_COMUM))

from protocolo import REPO, em_demiurgo, gravar  # noqa: E402


def _hosts():
    import sys

    raiz = str(REPO / "scripts_experimentos")
    if raiz not in sys.path:
        sys.path.insert(0, raiz)
    from _comum.hosts import acervo, deposito, deposito_workspace

    return acervo, deposito, deposito_workspace


def saida_padrao() -> Path:
    _, _, deposito_workspace = _hosts()
    return deposito_workspace(Path(__file__))


LIMITE_SONDA_DEMIURGO = 20_000
RX_DIGITOS = re.compile(r"\d+")


@dataclass(slots=True)
class RegistroSeg:
    """Indice leve em memoria de um documento alinhado com `posicoes/`."""

    doc_id: str
    cnj20: str
    offset: int
    tipo_documento: str
    tamanho_chars: int
    corpo_start: int
    assinatura_start: int
    faixa_curriculum: str
    classe_densidade: str
    bucket_mlm_64: str
    score_dificuldade: float
    tokens_estimados_mlm: float


def gravar_json_atomico(caminho: Path, payload: Any) -> None:
    caminho.parent.mkdir(parents=True, exist_ok=True)
    tmp = caminho.with_name(f".{caminho.name}.{os.getpid()}.tmp")
    try:
        with tmp.open("w", encoding="utf-8") as fh:
            json.dump(payload, fh, ensure_ascii=False, indent=2)
            fh.write("\n")
        os.replace(tmp, caminho)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


def extrair_cnj20(processo: str | None, doc_id: str) -> str:
    """Extrai os 20 primeiros digitos do numero CNJ a partir do processo ou id."""
    for cand in (processo or "", doc_id):
        digitos = "".join(RX_DIGITOS.findall(cand))
        if len(digitos) >= 20:
            return digitos[:20]
    raise ValueError(f"Nao foi possivel extrair CNJ-20 de processo={processo!r}, id={doc_id!r}")


def _faixa_fallback(tamanho_chars: int) -> str:
    if tamanho_chars <= 900:
        return "facil"
    if tamanho_chars <= 2400:
        return "intermediario"
    return "dificil"


def _densidade_fallback(tamanho_chars: int) -> str:
    if tamanho_chars <= 700:
        return "baixo"
    if tamanho_chars <= 1600:
        return "medio"
    if tamanho_chars <= 3500:
        return "alto"
    return "altissimo"


def _bucket_fallback(tokens_est: float) -> str:
    b = int(tokens_est // 64) * 64
    if b >= 2048:
        return "02048_mais"
    return f"{b:05d}_{b + 64:05d}"


def carregar_profiling_leve(caminho: Path) -> dict[str, dict[str, Any]]:
    """Carrega metadados de nivel a partir de `profiling_corpus.jsonl`."""
    mapa: dict[str, dict[str, Any]] = {}
    if not caminho.is_file():
        return mapa
    with caminho.open("r", encoding="utf-8") as fh:
        for linha in fh:
            bruta = linha.strip()
            if not bruta:
                continue
            item = json.loads(bruta)
            nome = str(item.get("nome_do_arquivo") or item.get("id") or "")
            if not nome:
                continue
            mapa[nome] = {
                "processo_id": str(item.get("processo_id") or ""),
                "tipo_documento": str(item.get("tipo_documento") or "__sem_cat"),
                "faixa_curriculum": str(item.get("faixa_curriculum") or "intermediario"),
                "classe_densidade": str(item.get("classe_densidade") or "medio"),
                "bucket_mlm_64": str(item.get("bucket_mlm_64") or ""),
                "score_dificuldade": float(item.get("score_dificuldade") or 0.5),
                "tokens_estimados_mlm": float(
                    item.get("tokens_estimados_mlm") or item.get("tokens_estimados") or 0.0
                ),
            }
    return mapa


def carregar_exclusao_cnj20(caminho: Path | None, splits_alvo: str) -> set[str]:
    if caminho is None:
        return set()
    if not caminho.is_file():
        raise FileNotFoundError(f"Arquivo de exclusao CNJ-20 nao encontrado: {caminho}")
    dados = json.loads(caminho.read_text(encoding="utf-8"))
    alvos = {s.strip() for s in splits_alvo.split(",") if s.strip()}
    incluir_todos = "*" in alvos or "all" in alvos
    excluir: set[str] = set()
    for cnj, sp in dados.items():
        if incluir_todos or str(sp) in alvos:
            excluir.add(str(cnj))
    return excluir


def validar_seguranca(args: argparse.Namespace) -> None:
    if args.modo_split not in (2, 3):
        raise SystemExit(f"--modo-split deve ser 2 ou 3, recebido: {args.modo_split}")
    if em_demiurgo():
        if args.limite <= 0 or args.limite > LIMITE_SONDA_DEMIURGO:
            if not args.forcar_local:
                raise SystemExit(
                    f"No Demiurgo-dev, informe --limite <= {LIMITE_SONDA_DEMIURGO} para sonda "
                    f"(ou rode no Neuron 192.168.15.15; ou use --forcar-local)."
                )
        try:
            res_saida = args.saida.resolve()
            res_padrao = saida_padrao().resolve()
            em_deposito = res_saida == res_padrao or res_padrao in res_saida.parents
        except (OSError, SystemExit):
            em_deposito = False
        if em_deposito and not args.confirmar:
            raise SystemExit(
                f"No Demiurgo-dev, grave sondas em /tmp/... ou passe --confirmar explicitamente para {args.saida}."
            )


def _normalizar_fracoes(args: argparse.Namespace) -> dict[str, float]:
    if args.modo_split == 2:
        ft = args.frac_train
        fte = args.frac_test
        if ft == 0.80 and fte == 0.10 and args.frac_val == 0.10:
            ft, fte = 0.85, 0.15
        soma = ft + fte
        if soma <= 0 or ft <= 0 or fte <= 0:
            raise SystemExit("Para --modo-split 2, --frac-train e --frac-test devem ser positivos.")
        return {"train": ft / soma, "test": fte / soma}
    soma = args.frac_train + args.frac_val + args.frac_test
    if soma <= 0 or args.frac_train <= 0 or args.frac_val <= 0 or args.frac_test <= 0:
        raise SystemExit("Para --modo-split 3, todas as fracoes (train/val/test) devem ser positivas.")
    return {
        "train": args.frac_train / soma,
        "validation": args.frac_val / soma,
        "test": args.frac_test / soma,
    }


def indexar_massa_e_posicoes(
    corpus_path: Path,
    profiling_path: Path,
    posicoes_dir: Path,
    excluir_cnj: set[str],
    limite: int,
) -> tuple[list[RegistroSeg], dict[str, Any]]:
    """Varre `corpus.jsonl` em leitura binaria indexando offsets e validando `posicoes/`."""
    prof = carregar_profiling_leve(profiling_path)
    registros: list[RegistroSeg] = []
    vistas_ids: set[str] = set()

    lidos = 0
    duplicados_id = 0
    excluidos_cnj = 0
    ausentes_posicoes = 0
    invalidos_geometria = 0
    sem_profiling = 0
    gaps_entre_secoes = 0
    diff_tamanho_chars = 0

    with corpus_path.open("rb") as fb:
        while True:
            offset = fb.tell()
            raw = fb.readline()
            if not raw:
                break
            bruta = raw.strip()
            if not bruta:
                continue
            lidos += 1
            rec = json.loads(bruta.decode("utf-8"))
            doc_id = str(rec.get("id") or rec.get("nome_do_arquivo") or "")
            if not doc_id:
                continue
            if doc_id in vistas_ids:
                duplicados_id += 1
                continue

            texto = rec.get("text")
            if texto is None:
                texto = rec.get("texto") or ""
            tam_texto = len(texto)

            info_p = prof.get(doc_id)
            if info_p is None:
                sem_profiling += 1
                proc_hint = ""
                tipo = str(rec.get("tipo_documento") or "__sem_cat")
                curr = _faixa_fallback(tam_texto)
                dens = str(rec.get("classe_densidade") or _densidade_fallback(tam_texto))
                tok_est = round(tam_texto / 4.8, 1)
                b_mlm = _bucket_fallback(tok_est)
                score_dif = 0.5
            else:
                proc_hint = info_p["processo_id"]
                tipo = str(rec.get("tipo_documento") or info_p["tipo_documento"])
                curr = info_p["faixa_curriculum"]
                dens = str(rec.get("classe_densidade") or info_p["classe_densidade"])
                tok_est = info_p["tokens_estimados_mlm"]
                b_mlm = info_p["bucket_mlm_64"] or _bucket_fallback(tok_est)
                score_dif = info_p["score_dificuldade"]

            cnj20 = extrair_cnj20(proc_hint, doc_id)
            if cnj20 in excluir_cnj:
                excluidos_cnj += 1
                continue

            pos_path = posicoes_dir / f"{doc_id}.json"
            if not pos_path.is_file():
                ausentes_posicoes += 1
                continue

            pos = json.loads(pos_path.read_text(encoding="utf-8"))
            spans = pos.get("spans") or {}
            cab = spans.get("cabecalho") or {}
            cor = spans.get("corpo") or {}
            ass = spans.get("assinatura_rodape") or {}
            if not (cab and cor and ass):
                invalidos_geometria += 1
                continue

            try:
                c0, c1 = int(cab["start"]), int(cab["end"])
                b0, b1 = int(cor["start"]), int(cor["end"])
                a0, a1 = int(ass["start"]), int(ass["end"])
            except (KeyError, TypeError, ValueError):
                invalidos_geometria += 1
                continue

            if not (0 <= c0 <= c1 <= b0 <= b1 <= a0 <= a1 <= tam_texto and b0 < a0):
                invalidos_geometria += 1
                continue

            if c0 != 0 or c1 != b0 or b1 != a0 or a1 != tam_texto:
                gaps_entre_secoes += 1
            if int(pos.get("tamanho_chars") or tam_texto) != tam_texto:
                diff_tamanho_chars += 1

            vistas_ids.add(doc_id)
            registros.append(
                RegistroSeg(
                    doc_id=doc_id,
                    cnj20=cnj20,
                    offset=offset,
                    tipo_documento=tipo,
                    tamanho_chars=tam_texto,
                    corpo_start=b0,
                    assinatura_start=a0,
                    faixa_curriculum=curr,
                    classe_densidade=dens,
                    bucket_mlm_64=b_mlm,
                    score_dificuldade=score_dif,
                    tokens_estimados_mlm=tok_est,
                )
            )
            if limite and len(registros) >= limite:
                break

    stats = {
        "lidos_corpus": lidos,
        "validos_alinhados": len(registros),
        "duplicados_id": duplicados_id,
        "excluidos_por_cnj20": excluidos_cnj,
        "ausentes_posicoes": ausentes_posicoes,
        "desalinhamentos_posicoes": invalidos_geometria,
        "gaps_ou_bordas_nao_residuais": gaps_entre_secoes,
        "diff_tamanho_chars": diff_tamanho_chars,
        "sem_profiling_fallback": sem_profiling,
        "cnj20_unicos": len({r.cnj20 for r in registros}),
    }
    return registros, stats


def dividir_estratificado_por_cnj20(
    registros: list[RegistroSeg],
    fracoes: dict[str, float],
    seed: int,
) -> tuple[dict[str, list[RegistroSeg]], dict[str, str]]:
    """Atribui cada grupo `cnj20` inteiro a um unico split preservando todos os niveis."""
    grupos_idx: dict[str, list[int]] = defaultdict(list)
    g_tipo: Counter[str] = Counter()
    g_curr: Counter[str] = Counter()
    g_dens: Counter[str] = Counter()

    for idx, reg in enumerate(registros):
        grupos_idx[reg.cnj20].append(idx)
        g_tipo[reg.tipo_documento] += 1
        g_curr[reg.faixa_curriculum] += 1
        g_dens[reg.classe_densidade] += 1

    n_total = len(registros)
    splits_nomes = list(fracoes.keys())

    # Prepara descritores leves por CNJ-20
    grupos = []
    for cnj, idxs in grupos_idx.items():
        ct = Counter(registros[i].tipo_documento for i in idxs)
        cc = Counter(registros[i].faixa_curriculum for i in idxs)
        cd = Counter(registros[i].classe_densidade for i in idxs)
        grupos.append((len(idxs), cnj, idxs, ct, cc, cd))

    rng = random.Random(seed)
    rng.shuffle(grupos)
    # Processos com mais documentos vao primeiro para equilibrar rapidamente blocos grandes
    grupos.sort(key=lambda item: item[0], reverse=True)

    alvo_n = {s: max(n_total * fracoes[s], 1.0) for s in splits_nomes}
    alvo_tipo = {s: {k: max(v * fracoes[s], 1.0) for k, v in g_tipo.items()} for s in splits_nomes}
    alvo_curr = {s: {k: max(v * fracoes[s], 1.0) for k, v in g_curr.items()} for s in splits_nomes}
    alvo_dens = {s: {k: max(v * fracoes[s], 1.0) for k, v in g_dens.items()} for s in splits_nomes}

    cur_n = {s: 0.0 for s in splits_nomes}
    cur_tipo: dict[str, Counter[str]] = {s: Counter() for s in splits_nomes}
    cur_curr: dict[str, Counter[str]] = {s: Counter() for s in splits_nomes}
    cur_dens: dict[str, Counter[str]] = {s: Counter() for s in splits_nomes}

    mapa_cnj: dict[str, str] = {}
    splits_docs: dict[str, list[RegistroSeg]] = {s: [] for s in splits_nomes}

    W_VOL = 4.0
    W_CURR = 2.5
    W_DENS = 2.0
    W_TIPO = 2.5

    for n_g, cnj, idxs, ct, cc, cd in grupos:
        melhor_s = splits_nomes[0]
        melhor_custo = float("inf")

        for s in splits_nomes:
            # Variacao de erro quadratico normalizado ao somar este grupo ao split `s`
            t_n = alvo_n[s]
            c_vol = ((2.0 * (cur_n[s] - t_n) * n_g) + (n_g * n_g)) / t_n

            c_curr = 0.0
            a_c = alvo_curr[s]
            cur_c = cur_curr[s]
            for k, d in cc.items():
                tk = a_c.get(k, 1.0)
                c_curr += ((2.0 * (cur_c[k] - tk) * d) + (d * d)) / tk

            c_dens = 0.0
            a_d = alvo_dens[s]
            cur_d = cur_dens[s]
            for k, d in cd.items():
                tk = a_d.get(k, 1.0)
                c_dens += ((2.0 * (cur_d[k] - tk) * d) + (d * d)) / tk

            c_tipo = 0.0
            a_t = alvo_tipo[s]
            cur_t = cur_tipo[s]
            for k, d in ct.items():
                tk = a_t.get(k, 1.0)
                c_tipo += ((2.0 * (cur_t[k] - tk) * d) + (d * d)) / tk

            custo = (
                W_VOL * c_vol
                + W_CURR * c_curr
                + W_DENS * c_dens
                + W_TIPO * c_tipo
                + rng.random() * 1e-7
            )
            if custo < melhor_custo:
                melhor_custo = custo
                melhor_s = s

        mapa_cnj[cnj] = melhor_s
        cur_n[melhor_s] += n_g
        cur_tipo[melhor_s].update(ct)
        cur_curr[melhor_s].update(cc)
        cur_dens[melhor_s].update(cd)
        for i in idxs:
            splits_docs[melhor_s].append(registros[i])

    # Asserts estritos de zero colisao entre todos os pares de splits
    conjuntos_cnj = {s: {r.cnj20 for r in docs} for s, docs in splits_docs.items()}
    for i, s1 in enumerate(splits_nomes):
        for s2 in splits_nomes[i + 1 :]:
            inter = conjuntos_cnj[s1] & conjuntos_cnj[s2]
            assert len(inter) == 0, f"Colisao CNJ-20 entre {s1} e {s2}: {len(inter)}"

    return splits_docs, mapa_cnj


def ordenar_split_por_niveis(
    docs: list[RegistroSeg],
    modo: str,
    seed: int,
) -> list[RegistroSeg]:
    """Ordena o conjunto de treino para leitura sequencial/curriculum/intercalada."""
    rng = random.Random(seed)
    copia = list(docs)
    rng.shuffle(copia)
    if modo == "aleatoria":
        return copia
    if modo == "curriculum":
        ordem_curr = {"facil": 0, "intermediario": 1, "dificil": 2}
        copia.sort(key=lambda r: (ordem_curr.get(r.faixa_curriculum, 1), r.score_dificuldade))
        return copia
    # modo == "intercalada": round-robin estratificado por (faixa_curriculum, classe_densidade, tipo_documento)
    filas: dict[tuple[str, str, str], list[RegistroSeg]] = defaultdict(list)
    for r in copia:
        filas[(r.faixa_curriculum, r.classe_densidade, r.tipo_documento)].append(r)
    chaves = sorted(filas.keys())
    rng.shuffle(chaves)
    saida: list[RegistroSeg] = []
    ativos = [k for k in chaves if filas[k]]
    pos = {k: 0 for k in ativos}
    while ativos:
        prox_ativos = []
        for k in ativos:
            p = pos[k]
            lista = filas[k]
            if p < len(lista):
                saida.append(lista[p])
                pos[k] = p + 1
                if pos[k] < len(lista):
                    prox_ativos.append(k)
        ativos = prox_ativos
    return saida


def tv_contadores(c1: Counter[str], c2: Counter[str]) -> float:
    t1 = sum(c1.values())
    t2 = sum(c2.values())
    if t1 <= 0 or t2 <= 0:
        return 0.0
    chaves = set(c1) | set(c2)
    return round(0.5 * sum(abs(c1.get(k, 0) / t1 - c2.get(k, 0) / t2) for k in chaves), 6)


def resumir_split(docs: list[RegistroSeg]) -> dict[str, Any]:
    n = len(docs)
    if n == 0:
        return {"docs": 0}
    cnjs = {r.cnj20 for r in docs}
    tipos = Counter(r.tipo_documento for r in docs)
    currs = Counter(r.faixa_curriculum for r in docs)
    dens = Counter(r.classe_densidade for r in docs)
    buckets = Counter(r.bucket_mlm_64 for r in docs)
    tams = sorted(r.tamanho_chars for r in docs)
    toks = sorted(r.tokens_estimados_mlm for r in docs)
    return {
        "docs": n,
        "cnj20_unicos": len(cnjs),
        "n_tipos": len(tipos),
        "tamanho_chars_medio": round(sum(tams) / n, 1),
        "tamanho_chars_mediana": tams[n // 2],
        "tokens_mlm_medio": round(sum(toks) / n, 1),
        "faixa_curriculum": dict(currs),
        "classe_densidade": dict(dens),
        "top_10_tipos": dict(tipos.most_common(10)),
        "n_buckets_mlm_64": len(buckets),
    }


def materializar_split(
    docs: list[RegistroSeg],
    corpus_path: Path,
    destino: Path,
) -> dict[str, int]:
    """Le os textos via seek(offset) e grava o JSONL atomico de segmentacao."""
    destino.parent.mkdir(parents=True, exist_ok=True)
    tmp = destino.with_name(f".{destino.name}.{os.getpid()}.tmp")
    gravados = 0
    bytes_totais = 0
    try:
        with corpus_path.open("rb") as fb, tmp.open("w", encoding="utf-8") as out:
            for reg in docs:
                fb.seek(reg.offset)
                raw = fb.readline()
                rec = json.loads(raw.decode("utf-8"))
                texto = rec.get("text")
                if texto is None:
                    texto = rec.get("texto") or ""
                if len(texto) != reg.tamanho_chars:
                    raise RuntimeError(
                        f"Offset divergente para {reg.doc_id}: esperado {reg.tamanho_chars} chars, lido {len(texto)}"
                    )
                linha_out = {
                    "id": reg.doc_id,
                    "cnj20": reg.cnj20,
                    "tipo_documento": reg.tipo_documento,
                    "eh_deduplicado": True,
                    "tamanho_chars": reg.tamanho_chars,
                    "faixa_curriculum": reg.faixa_curriculum,
                    "classe_densidade": reg.classe_densidade,
                    "bucket_mlm_64": reg.bucket_mlm_64,
                    "score_dificuldade": round(reg.score_dificuldade, 6),
                    "tokens_estimados_mlm": round(reg.tokens_estimados_mlm, 1),
                    "texto": texto,
                    "spans": [
                        {"label": "CABECALHO", "start": 0, "end": reg.corpo_start},
                        {"label": "CORPO", "start": reg.corpo_start, "end": reg.assinatura_start},
                        {"label": "ASSINATURA", "start": reg.assinatura_start, "end": reg.tamanho_chars},
                    ],
                    "fronteiras_char": {
                        "corpo": reg.corpo_start,
                        "assinatura": reg.assinatura_start,
                    },
                }
                s = json.dumps(linha_out, ensure_ascii=False) + "\n"
                out.write(s)
                bytes_totais += len(s.encode("utf-8"))
                gravados += 1
        os.replace(tmp, destino)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise
    return {"docs": gravados, "bytes": bytes_totais}


def executar_preparacao(args: argparse.Namespace) -> dict[str, Any]:
    t0 = time.monotonic()
    validar_seguranca(args)

    corpus_path = args.massa_dir / "corpus.jsonl"
    profiling_path = args.massa_dir / "profiling_corpus.jsonl"
    if not corpus_path.is_file():
        raise FileNotFoundError(f"corpus.jsonl nao encontrado em {args.massa_dir}")
    if not args.posicoes_dir.is_dir():
        raise FileNotFoundError(f"Diretorio de posicoes nao encontrado: {args.posicoes_dir}")

    fracoes = _normalizar_fracoes(args)
    excluir_cnj = carregar_exclusao_cnj20(args.excluir_cnj20_json, args.excluir_splits)

    registros, stats = indexar_massa_e_posicoes(
        corpus_path=corpus_path,
        profiling_path=profiling_path,
        posicoes_dir=args.posicoes_dir,
        excluir_cnj=excluir_cnj,
        limite=args.limite,
    )
    if not registros:
        raise RuntimeError("Nenhum documento valido encontrado apos alinhar corpus.jsonl e posicoes/.")

    splits_docs, mapa_cnj = dividir_estratificado_por_cnj20(
        registros=registros,
        fracoes=fracoes,
        seed=args.seed,
    )
    splits_docs["train"] = ordenar_split_por_niveis(splits_docs["train"], args.ordem_treino, args.seed)
    for sp_eval in ("validation", "test"):
        if sp_eval in splits_docs:
            splits_docs[sp_eval] = ordenar_split_por_niveis(splits_docs[sp_eval], "aleatoria", args.seed + 7)

    args.saida.mkdir(parents=True, exist_ok=True)
    info_arquivos: dict[str, dict[str, int]] = {}
    for nome_sp, docs_sp in splits_docs.items():
        info_arquivos[nome_sp] = materializar_split(docs_sp, corpus_path, args.saida / f"{nome_sp}.jsonl")

    gravar_json_atomico(args.saida / "mapa_cnj20_splits.json", mapa_cnj)
    sha_mapa = hashlib.sha256((args.saida / "mapa_cnj20_splits.json").read_bytes()).hexdigest()

    c_train_tipo = Counter(r.tipo_documento for r in splits_docs["train"])
    c_test_tipo = Counter(r.tipo_documento for r in splits_docs["test"])
    c_train_curr = Counter(r.faixa_curriculum for r in splits_docs["train"])
    c_test_curr = Counter(r.faixa_curriculum for r in splits_docs["test"])
    c_train_dens = Counter(r.classe_densidade for r in splits_docs["train"])
    c_test_dens = Counter(r.classe_densidade for r in splits_docs["test"])
    c_train_mlm = Counter(r.bucket_mlm_64 for r in splits_docs["train"])
    c_test_mlm = Counter(r.bucket_mlm_64 for r in splits_docs["test"])

    tvs = {
        "train_vs_test": {
            "tipo_documento": tv_contadores(c_train_tipo, c_test_tipo),
            "faixa_curriculum": tv_contadores(c_train_curr, c_test_curr),
            "classe_densidade": tv_contadores(c_train_dens, c_test_dens),
            "bucket_mlm_64": tv_contadores(c_train_mlm, c_test_mlm),
        }
    }
    if "validation" in splits_docs:
        c_val_tipo = Counter(r.tipo_documento for r in splits_docs["validation"])
        c_val_curr = Counter(r.faixa_curriculum for r in splits_docs["validation"])
        c_val_dens = Counter(r.classe_densidade for r in splits_docs["validation"])
        c_val_mlm = Counter(r.bucket_mlm_64 for r in splits_docs["validation"])
        tvs["train_vs_validation"] = {
            "tipo_documento": tv_contadores(c_train_tipo, c_val_tipo),
            "faixa_curriculum": tv_contadores(c_train_curr, c_val_curr),
            "classe_densidade": tv_contadores(c_train_dens, c_val_dens),
            "bucket_mlm_64": tv_contadores(c_train_mlm, c_val_mlm),
        }

    # Calculo explicito das colisoes por par
    cnjs_sp = {s: {r.cnj20 for r in docs} for s, docs in splits_docs.items()}
    col_tr_te = len(cnjs_sp["train"] & cnjs_sp["test"])
    col_tr_va = len(cnjs_sp["train"] & cnjs_sp["validation"]) if "validation" in cnjs_sp else 0
    col_va_te = len(cnjs_sp["validation"] & cnjs_sp["test"]) if "validation" in cnjs_sp else 0
    col_total = col_tr_te + col_tr_va + col_va_te

    manifesto = {
        "criado_em_utc": datetime.now(timezone.utc).isoformat(),
        "duracao_segundos": round(time.monotonic() - t0, 2),
        "massa_dir": str(args.massa_dir),
        "posicoes_dir": str(args.posicoes_dir),
        "saida": str(args.saida),
        "parametros": {
            "modo_split": args.modo_split,
            "fracoes": {k: round(v, 4) for k, v in fracoes.items()},
            "ordem_treino": args.ordem_treino,
            "seed": args.seed,
            "limite": args.limite,
            "excluir_cnj20_json": None if args.excluir_cnj20_json is None else str(args.excluir_cnj20_json),
        },
        "indexacao": stats,
        "garantias_zero_colisao_cnj20": {
            "colisoes_train_test": col_tr_te,
            "colisoes_train_validation": col_tr_va,
            "colisoes_validation_test": col_va_te,
            "colisoes_cnj20_total": col_total,
        },
        "preservacao_niveis_tv": tvs,
        "splits": {s: resumir_split(docs) for s, docs in splits_docs.items()},
        "arquivos": info_arquivos,
        "sha256_mapa_cnj20_splits": sha_mapa,
    }
    gravar_json_atomico(args.saida / "manifesto_segmentacao_cnj20.json", manifesto)

    if args.confirmar:
        metricas_ret = {
            "colisoes_cnj20_total": col_total,
            "desalinhamentos_posicoes": stats["desalinhamentos_posicoes"],
            "tv_tipo_train_vs_test": tvs["train_vs_test"]["tipo_documento"],
            "tv_curriculum_train_vs_test": tvs["train_vs_test"]["faixa_curriculum"],
            "docs_validos_segmentacao": stats["validos_alinhados"],
            "cnj20_unicos_segmentacao": stats["cnj20_unicos"],
            "docs_train_seg": len(splits_docs["train"]),
            "docs_validation_seg": len(splits_docs.get("validation") or []),
            "docs_test_seg": len(splits_docs["test"]),
            "duracao_segundos": manifesto["duracao_segundos"],
        }
        gravar(
            args.saida,
            {
                "id": "SEG-D01",
                "categoria": "segmentacao",
                "experimento": "dataset_segmentacao_cnj20",
                "ponto": "experimento_01",
                "nome": "Dataset de segmentacao CNJ-20 com posicoes e niveis",
                "grupo": "segmentacao",
                "fase": "resultado",
                "massa_dir": str(args.massa_dir),
                "modo_split": args.modo_split,
                "metricas": metricas_ret,
            },
        )

    return manifesto


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="SEG-D01: Prepara dataset de segmentacao CNJ-20 disjunto a partir de dapt_mlm_* e posicoes/."
    )
    parser.add_argument("--origem", type=Path, default=None, help="Padrão: $TCC_ACERVO/segmentados/posicoes")
    parser.add_argument(
        "--deposito",
        type=Path,
        default=None,
        help="Subamostra de m2_dataset/dataset_creator. Padrão: $TCC_DEPOSITO/m2_dataset/dataset_creator/dapt_mlm_200000.",
    )
    parser.add_argument("--massa-dir", type=Path, default=None, help="Sobrepõe --deposito.")
    parser.add_argument("--posicoes-dir", type=Path, default=None, help="Sobrepõe --origem.")
    parser.add_argument("--saida", type=Path, default=None, help="Padrão: $TCC_DEPOSITO/<fase>/<experimento>.")
    parser.add_argument("--modo-split", type=int, choices=[2, 3], default=3, help="3 = train/validation/test; 2 = train/test.")
    parser.add_argument("--frac-train", type=float, default=0.80)
    parser.add_argument("--frac-val", type=float, default=0.10)
    parser.add_argument("--frac-test", type=float, default=0.10)
    parser.add_argument(
        "--ordem-treino",
        choices=["intercalada", "curriculum", "aleatoria"],
        default="intercalada",
        help="Ordenacao do train.jsonl por niveis.",
    )
    parser.add_argument(
        "--excluir-cnj20-json",
        type=Path,
        default=None,
        help="Opcional: mapa_cnj20_splits.json externo cujos CNJ-20 devem ser excluidos.",
    )
    parser.add_argument(
        "--excluir-splits",
        default="validation,test",
        help="Splits do JSON externo a excluir (ex.: 'validation,test' ou '*').",
    )
    parser.add_argument("--limite", type=int, default=0, help="Limite opcional de documentos para sonda.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--forcar-local", action="store_true", help="Libera leitura completa mesmo no Demiurgo-dev.")
    parser.add_argument("--confirmar", action="store_true", help="Grava protocolo e retorno em resumo_experimentos/.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    acervo, deposito, _ = _hosts()
    if args.origem is None:
        args.origem = acervo("segmentados", "posicoes")
    if args.posicoes_dir is None:
        args.posicoes_dir = args.origem
    if args.deposito is None:
        args.deposito = deposito("m2_dataset", "dataset_creator", "dapt_mlm_200000")
    if args.massa_dir is None:
        args.massa_dir = args.deposito
    if args.saida is None:
        args.saida = saida_padrao()
    manifesto = executar_preparacao(args)
    resumo = {
        "saida": manifesto["saida"],
        "duracao_s": manifesto["duracao_segundos"],
        "validos_alinhados": manifesto["indexacao"]["validos_alinhados"],
        "ausentes_posicoes": manifesto["indexacao"]["ausentes_posicoes"],
        "desalinhamentos_posicoes": manifesto["indexacao"]["desalinhamentos_posicoes"],
        "cnj20_unicos": manifesto["indexacao"]["cnj20_unicos"],
        "garantias_zero_colisao_cnj20": manifesto["garantias_zero_colisao_cnj20"],
        "preservacao_niveis_tv": manifesto["preservacao_niveis_tv"],
        "splits": {k: {"docs": v["docs"], "cnj20_unicos": v["cnj20_unicos"], "n_tipos": v["n_tipos"]} for k, v in manifesto["splits"].items()},
    }
    print(json.dumps(resumo, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

