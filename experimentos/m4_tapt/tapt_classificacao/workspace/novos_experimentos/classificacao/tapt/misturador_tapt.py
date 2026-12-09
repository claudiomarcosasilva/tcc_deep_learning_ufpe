#!/usr/bin/env python3
"""Misturador/redutor de `profiling_corpus.jsonl` para TAPT MLM de classificação (`secoes.corpo`).

Recebe um `profiling_corpus.jsonl` (ex.: `dapt_mlm_250000` ou `dapt_mlm_200000`) e um
orçamento `--limit N` (padrão 50.000), aplicando estratégias voltadas a:
  - cauda longa de classes (`--alpha` suavizado + piso de cobertura);
  - diversidade estrutural via teto por template `md5` (`--max-docs-por-md5`);
  - presença controlada de documentos longos (`> 512` tokens estimados);
  - exclusão estrita de processos/arquivos do split de validação/teste (`zero leakage`).

Pode ser executado via CLI ou importado por `dataset_creator_mlm.py`.
"""

from __future__ import annotations

import argparse
import heapq
import json
import math
import os
import random
import re
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

_AQUI = Path(__file__).resolve().parent
_BASE_COMUM = _AQUI.parent.parent / "base_comum"
if str(_BASE_COMUM) not in sys.path:
    sys.path.insert(1, str(_BASE_COMUM))

try:
    from protocolo import REPO  # noqa: E402
except Exception:
    REPO = Path(os.environ.get("TCC_REPO") or Path(__file__).resolve().parents[3])

def _hosts():
    import sys

    raiz = str(REPO / "scripts_experimentos")
    if raiz not in sys.path:
        sys.path.insert(0, raiz)
    from _comum.hosts import deposito

    return deposito


def pasta_dataset_creator() -> Path:
    return _hosts()("m2_dataset", "dataset_creator")


def pasta_classificacao() -> Path:
    return _hosts()("m5_classificacao", "preparacao")

ESTRATEGIAS_TAPT: tuple[str, ...] = (
    "long_tail_equilibrada",
    "long_tail_extrema",
    "documentos_longos_mista",
    "proporcional_fiel",
    "hibrida_tapt_classificacao",
)

_RE_PROCESSO_ID = re.compile(r"^(\d{20})")


# ---------------------------------------------------------------------------
# Utilitários de I/O, segurança e identificação
# ---------------------------------------------------------------------------

def gravar_json_atomico(caminho: Path, payload: Any, indent: int | None = 2) -> None:
    caminho.parent.mkdir(parents=True, exist_ok=True)
    tmp = caminho.with_name(f".{caminho.name}.{os.getpid()}.tmp")
    try:
        with tmp.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=indent, ensure_ascii=False)
            handle.write("\n")
        os.replace(tmp, caminho)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


def gravar_jsonl_atomico(caminho: Path, registros: Iterable[dict[str, Any]]) -> int:
    caminho.parent.mkdir(parents=True, exist_ok=True)
    tmp = caminho.with_name(f".{caminho.name}.{os.getpid()}.tmp")
    total = 0
    try:
        with tmp.open("w", encoding="utf-8") as handle:
            for item in registros:
                handle.write(json.dumps(item, ensure_ascii=False) + "\n")
                total += 1
        os.replace(tmp, caminho)
        return total
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


def validar_destino_seguro(caminho: Path) -> None:
    resolvido = str(caminho.resolve())
    for proibido in ("dados_experimentos", "/datasets", "/volume/sdb2"):
        if proibido in resolvido:
            raise SystemExit(
                "Destino proibido ({caminho}). Grave em $TCC_DEPOSITO/<fase>/<experimento> ou em /tmp.".format(caminho=caminho)
            )


def extrair_processo_id(reg: dict[str, Any]) -> str:
    pid = reg.get("processo_id")
    if isinstance(pid, str) and pid.strip():
        return pid.strip()
    nome = str(reg.get("nome_do_arquivo") or "")
    m = _RE_PROCESSO_ID.match(nome)
    if m:
        return m.group(1)
    return Path(nome).stem


def resolver_profiling_e_massa(
    massa: str | None,
    profiling: Path | None,
    dir_dataset_creator: Path | None = None,
) -> tuple[Path, str | None]:
    if dir_dataset_creator is None:
        dir_dataset_creator = pasta_dataset_creator()
    if profiling is not None:
        if not profiling.is_file():
            raise FileNotFoundError(f"Profiling não encontrado: {profiling}")
        nome_pai = profiling.parent.name
        sufixo = nome_pai.replace("dapt_mlm_", "") if nome_pai.startswith("dapt_mlm_") else None
        return profiling, sufixo

    if not massa:
        raise SystemExit("Informe --massa (ex: 250000) ou --profiling.")

    cand = Path(massa)
    if cand.is_file():
        return cand, None

    sufixo = massa.replace("dapt_mlm_", "") if massa.startswith("dapt_mlm_") else massa
    nome_dir = massa if massa.startswith("dapt_mlm_") else f"dapt_mlm_{massa}"
    caminho = dir_dataset_creator / nome_dir / "profiling_corpus.jsonl"
    if not caminho.is_file():
        raise FileNotFoundError(f"Profiling da massa não encontrado: {caminho}")
    return caminho, sufixo


def localizar_mapa_md5_auto(
    sufixo_massa: str | None,
    dir_classificacao: Path | None = None,
) -> Path | None:
    if dir_classificacao is None:
        dir_classificacao = pasta_classificacao()
    if not sufixo_massa:
        return None
    for versao in ("agressivo", "base"):
        cand = dir_classificacao / f"template_{sufixo_massa}" / versao / "mapa_documento_para_md5.jsonl"
        if cand.is_file():
            return cand
    return None


def carregar_conjunto_exclusao(caminho: Path | None, campos: tuple[str, ...]) -> set[str]:
    if caminho is None:
        return set()
    if not caminho.is_file():
        raise FileNotFoundError(f"Arquivo de exclusão não encontrado: {caminho}")
    itens: set[str] = set()
    with caminho.open("r", encoding="utf-8") as fh:
        for ln in fh:
            s = ln.strip()
            if not s:
                continue
            if s.startswith("{"):
                try:
                    obj = json.loads(s)
                except json.JSONDecodeError:
                    continue
                for c in campos:
                    val = obj.get(c)
                    if isinstance(val, str) and val.strip():
                        itens.add(val.strip())
                        break
            else:
                itens.add(s)
    return itens


def carregar_mapa_md5(mapa_path: Path | None) -> dict[str, str]:
    if mapa_path is None:
        return {}
    if not mapa_path.is_file():
        raise FileNotFoundError(f"Mapa documento->md5 não encontrado: {mapa_path}")
    mapa: dict[str, str] = {}
    with mapa_path.open("r", encoding="utf-8") as fh:
        for ln in fh:
            s = ln.strip()
            if not s:
                continue
            reg = json.loads(s)
            nome = reg.get("nome_do_arquivo")
            md5 = reg.get("md5")
            if isinstance(nome, str) and nome and isinstance(md5, str) and md5:
                mapa[nome] = md5
    return mapa


def carregar_labels_llm(labels_path: Path | None) -> dict[str, str]:
    if labels_path is None:
        return {}
    if not labels_path.is_file():
        raise FileNotFoundError(f"Arquivo de labels LLM não encontrado: {labels_path}")
    if labels_path.suffix.lower() == ".jsonl":
        out: dict[str, str] = {}
        with labels_path.open("r", encoding="utf-8") as fh:
            for ln in fh:
                s = ln.strip()
                if not s:
                    continue
                obj = json.loads(s)
                k, v = obj.get("md5"), obj.get("label")
                if isinstance(k, str) and isinstance(v, str) and v.strip():
                    out[k] = v.strip()
        return out
    raw = json.loads(labels_path.read_text(encoding="utf-8"))
    return {
        str(k): str(v).strip()
        for k, v in raw.items()
        if isinstance(k, str) and isinstance(v, str) and str(v).strip()
    }


# ---------------------------------------------------------------------------
# Matemática de alocação, cap por MD5 e seleção intra-classe
# ---------------------------------------------------------------------------

def _alocar_hamilton(pesos: dict[str, float], total: int, tetos: dict[str, int]) -> dict[str, int]:
    """Aloca `total` vagas proporcionalmente a `pesos` respeitando `tetos`, via maiores restos."""
    elegiveis = {c: max(0.0, float(w)) for c, w in pesos.items() if tetos.get(c, 0) > 0}
    if not elegiveis or total <= 0:
        return {}

    cap_total = sum(tetos[c] for c in elegiveis)
    if total >= cap_total:
        return {c: tetos[c] for c in elegiveis}

    aloc = {c: 0 for c in elegiveis}
    restante = total
    ativos = set(elegiveis.keys())

    while restante > 0 and ativos:
        soma_pesos = sum(elegiveis[c] for c in ativos)
        if soma_pesos <= 0.0:
            ordenados = sorted(ativos)
            for c in ordenados:
                if restante <= 0:
                    break
                if aloc[c] < tetos[c]:
                    aloc[c] += 1
                    restante -= 1
            break

        quotas = {c: (elegiveis[c] / soma_pesos) * restante for c in ativos}
        ganhou = False
        restos: list[tuple[float, str]] = []
        for c in ativos:
            folga = tetos[c] - aloc[c]
            inteiro = min(folga, int(math.floor(quotas[c])))
            if inteiro > 0:
                aloc[c] += inteiro
                restante -= inteiro
                ganhou = True
            if aloc[c] < tetos[c]:
                restos.append((quotas[c] - math.floor(quotas[c]), c))

        if restante <= 0:
            break
        if not ganhou:
            restos.sort(key=lambda kv: (-kv[0], kv[1]))
            for _frac, c in restos:
                if restante <= 0:
                    break
                if aloc[c] < tetos[c]:
                    aloc[c] += 1
                    restante -= 1
            break

        ativos = {c for c in ativos if aloc[c] < tetos[c]}

    return {c: q for c, q in aloc.items() if q > 0}


def _distribuir_com_tetos(
    pesos: dict[str, float],
    total: int,
    tetos: dict[str, int],
    garantir_piso_um: bool,
) -> dict[str, int]:
    elegiveis = {c: max(0.0, float(w)) for c, w in pesos.items() if tetos.get(c, 0) > 0}
    if not elegiveis or total <= 0:
        return {}
    piso = 1 if (garantir_piso_um and total >= len(elegiveis)) else 0
    base = {c: min(tetos[c], piso) for c in elegiveis}
    falta = total - sum(base.values())
    if falta <= 0:
        return base
    folga = {c: tetos[c] - base[c] for c in elegiveis if tetos[c] > base[c]}
    if folga:
        extra = _alocar_hamilton({c: elegiveis[c] for c in folga}, falta, folga)
        for c, q in extra.items():
            base[c] += q
    return {c: q for c, q in base.items() if q > 0}


def _score_riqueza_doc(reg: dict[str, Any]) -> float:
    peso = float(reg.get("peso_intra_guiraud") or reg.get("peso_intra") or 1.0)
    guiraud = float(reg.get("guiraud_doc") or 0.0)
    if guiraud <= 0.0:
        pg3 = float(reg.get("palavras_gt3") or 0.0)
        ug3 = float(reg.get("unicas_gt3") or 0.0)
        guiraud = ug3 / math.sqrt(pg3 + 1e-6) if pg3 > 0 else 1.0
    return max(1e-6, peso * (1.0 + 0.15 * min(10.0, guiraud)))


def _chave_assinatura_doc(reg: dict[str, Any]) -> str:
    md5 = reg.get("tapt_md5")
    if isinstance(md5, str) and md5:
        return f"md5:{md5}"
    return (
        f"morf:{reg.get('tipo_documento')}|"
        f"{reg.get('palavras_gt3')}|{reg.get('unicas_gt3')}"
    )


def _aplicar_cap_global_md5(
    registros: list[dict[str, Any]],
    max_docs_por_md5: int,
    rng: random.Random,
) -> list[dict[str, Any]]:
    """Mantém até `max_docs_por_md5` melhores exemplares por MD5 (preservando diversidade de classes)."""
    if max_docs_por_md5 <= 0:
        return list(registros)

    por_md5: dict[str, list[dict[str, Any]]] = defaultdict(list)
    sem_md5: list[dict[str, Any]] = []
    for reg in registros:
        md5 = reg.get("tapt_md5")
        if isinstance(md5, str) and md5:
            por_md5[md5].append(reg)
        else:
            sem_md5.append(reg)

    filtrados: list[dict[str, Any]] = list(sem_md5)
    for md5 in sorted(por_md5.keys()):
        grupo = por_md5[md5]
        if len(grupo) <= max_docs_por_md5:
            filtrados.extend(grupo)
            continue
        # Round-robin entre classes diferentes dentro do mesmo MD5, priorizando riqueza
        por_cls: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for g in grupo:
            por_cls[g["tapt_classe_alvo"]].append(g)
        for cls in por_cls:
            por_cls[cls].sort(
                key=lambda r: (-_score_riqueza_doc(r), rng.random(), r["nome_do_arquivo"])
            )
        chaves_cls = sorted(por_cls.keys(), key=lambda c: (-len(por_cls[c]), c))
        pos = {c: 0 for c in chaves_cls}
        pegos = 0
        while pegos < max_docs_por_md5:
            avancou = False
            for c in chaves_cls:
                if pegos >= max_docs_por_md5:
                    break
                i = pos[c]
                if i < len(por_cls[c]):
                    filtrados.append(por_cls[c][i])
                    pos[c] = i + 1
                    pegos += 1
                    avancou = True
            if not avancou:
                break
    return filtrados


def _selecionar_intraclasse_diverso(
    docs_classe: list[dict[str, Any]],
    quantidade: int,
    rng: random.Random,
) -> list[dict[str, Any]]:
    """Seleciona `quantidade` documentos alternando assinaturas (`md5`/morfologia) para evitar clones."""
    if quantidade <= 0 or not docs_classe:
        return []
    if quantidade >= len(docs_classe):
        return list(docs_classe)

    por_ass: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for d in docs_classe:
        por_ass[_chave_assinatura_doc(d)].append(d)

    for chave in por_ass:
        por_ass[chave].sort(
            key=lambda r: (-_score_riqueza_doc(r), rng.random(), r["nome_do_arquivo"])
        )

    chaves = list(por_ass.keys())
    rng.shuffle(chaves)
    chaves.sort(key=lambda ch: -_score_riqueza_doc(por_ass[ch][0]))

    selecionados: list[dict[str, Any]] = []
    idx_ass = {ch: 0 for ch in chaves}
    while len(selecionados) < quantidade:
        progrediu = False
        for ch in chaves:
            if len(selecionados) >= quantidade:
                break
            i = idx_ass[ch]
            if i < len(por_ass[ch]):
                selecionados.append(por_ass[ch][i])
                idx_ass[ch] = i + 1
                progrediu = True
        if not progrediu:
            break
    return selecionados


def _selecionar_por_temperatura(
    pool: list[dict[str, Any]],
    quantidade: int,
    alpha: float,
    garantir_piso: bool,
    rng: random.Random,
) -> list[dict[str, Any]]:
    if quantidade <= 0 or not pool:
        return []
    if quantidade >= len(pool):
        return list(pool)

    por_classe: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in pool:
        por_classe[r["tapt_classe_alvo"]].append(r)

    pesos = {c: float(len(lst)) ** alpha for c, lst in por_classe.items()}
    tetos = {c: len(lst) for c, lst in por_classe.items()}
    cotas = _distribuir_com_tetos(
        pesos=pesos,
        total=quantidade,
        tetos=tetos,
        garantir_piso_um=garantir_piso,
    )
    escolhidos: list[dict[str, Any]] = []
    for c in sorted(cotas.keys()):
        escolhidos.extend(_selecionar_intraclasse_diverso(por_classe[c], cotas[c], rng))
    return escolhidos


def _intercalar_por_classe(
    registros: list[dict[str, Any]],
    rng: random.Random,
) -> list[dict[str, Any]]:
    """Intercala suavemente as classes mantendo representação estável ao longo do arquivo."""
    if len(registros) <= 1:
        return list(registros)
    por_classe: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in registros:
        por_classe[r["tapt_classe_alvo"]].append(r)

    heap: list[tuple[float, float, str]] = []
    passos: dict[str, float] = {}
    pos_idx: dict[str, int] = {}
    for c, lista in por_classe.items():
        rng.shuffle(lista)
        passo = len(registros) / len(lista)
        passos[c] = passo
        pos_idx[c] = 0
        heapq.heappush(heap, (passo * rng.random(), rng.random(), c))

    saida: list[dict[str, Any]] = []
    while heap:
        pos, _tie, c = heapq.heappop(heap)
        i = pos_idx[c]
        saida.append(por_classe[c][i])
        pos_idx[c] = i + 1
        if pos_idx[c] < len(por_classe[c]):
            heapq.heappush(heap, (pos + passos[c], rng.random(), c))
    return saida


def _entropia_shannon(contagens: Counter[str]) -> float:
    total = sum(contagens.values())
    if total <= 0 or len(contagens) <= 1:
        return 0.0
    return round(-sum((v / total) * math.log(v / total) for v in contagens.values() if v > 0), 4)


def _entropia_normalizada(contagens: Counter[str], n_classes_ref: int | None = None) -> float:
    denom_classes = n_classes_ref if (n_classes_ref is not None and n_classes_ref > 1) else len(contagens)
    if denom_classes <= 1:
        return 0.0
    return round(_entropia_shannon(contagens) / math.log(denom_classes), 4)


# ---------------------------------------------------------------------------
# Pipeline principal do misturador
# ---------------------------------------------------------------------------

def executar_mistura_tapt(
    *,
    profiling_path: Path,
    saida_dir: Path,
    limit: int = 50_000,
    estrategia: str = "long_tail_equilibrada",
    alpha: float | None = None,
    max_docs_por_md5: int = 10,
    limiar_tokens_longo: int = 512,
    limiar_classe_rara: int = 500,
    fracao_longos: float = 0.50,
    peso_long_tail: float = 0.40,
    peso_longos: float = 0.30,
    peso_proporcional: float = 0.30,
    min_palavras_corpo: int = 10,
    mapa_md5_path: Path | None = None,
    labels_json_path: Path | None = None,
    campo_classe: str = "auto",
    excluir_processos_path: Path | None = None,
    excluir_arquivos_path: Path | None = None,
    seed: int = 42,
    gravar_arquivos: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Seleciona e mistura uma subamostra TAPT a partir de `profiling_corpus.jsonl`."""
    t0 = time.time()
    if estrategia not in ESTRATEGIAS_TAPT:
        raise ValueError(f"Estratégia inválida: {estrategia}")
    if gravar_arquivos:
        validar_destino_seguro(saida_dir)

    rng = random.Random(seed)
    proc_excluidos = carregar_conjunto_exclusao(excluir_processos_path, ("processo_id",))
    arq_excluidos = carregar_conjunto_exclusao(excluir_arquivos_path, ("nome_do_arquivo",))
    mapa_md5 = carregar_mapa_md5(mapa_md5_path)
    labels_llm = carregar_labels_llm(labels_json_path)

    usar_label_llm = (
        campo_classe == "label_llm"
        or (campo_classe == "auto" and bool(mapa_md5) and bool(labels_llm))
    )

    pool_bruto: list[dict[str, Any]] = []
    total_lidos = 0
    descartados_exclusao = 0
    descartados_corpo_curto = 0

    with profiling_path.open("r", encoding="utf-8") as fh:
        for ln in fh:
            s = ln.strip()
            if not s:
                continue
            total_lidos += 1
            reg = json.loads(s)
            nome = str(reg.get("nome_do_arquivo") or "")
            if not nome:
                continue

            pid = extrair_processo_id(reg)
            if pid in proc_excluidos or nome in arq_excluidos:
                descartados_exclusao += 1
                continue

            pal_corpo = reg.get("palavras_corpo")
            if pal_corpo is not None and int(pal_corpo) < min_palavras_corpo:
                descartados_corpo_curto += 1
                continue

            if reg.get("elegivel_so_corpo") is False and (pal_corpo is None or int(pal_corpo) < min_palavras_corpo):
                descartados_corpo_curto += 1
                continue

            md5 = mapa_md5.get(nome)
            if usar_label_llm and md5 and md5 in labels_llm and labels_llm[md5] != "template_invalido":
                classe_alvo = labels_llm[md5]
            elif campo_classe == "tipo_bruto":
                classe_alvo = str(reg.get("tipo_documento") or "__sem_classe")
            else:
                classe_alvo = str(
                    reg.get("tipo_documento_agrupado")
                    or reg.get("tipo_documento")
                    or "__sem_classe"
                )

            tokens_mlm = float(
                reg.get("tokens_estimados_mlm")
                or reg.get("tokens_estimados")
                or (float(pal_corpo or 0) * 1.45)
            )
            eh_longo = tokens_mlm > limiar_tokens_longo or (
                pal_corpo is not None and int(pal_corpo) >= 350
            )

            reg_enr = dict(reg)
            reg_enr["processo_id"] = pid
            reg_enr["tapt_classe_alvo"] = classe_alvo
            reg_enr["tapt_md5"] = md5
            reg_enr["tapt_eh_longo"] = bool(eh_longo)
            reg_enr["tapt_estrategia"] = estrategia
            pool_bruto.append(reg_enr)

    if not pool_bruto:
        raise SystemExit("Nenhum documento elegível após filtros em misturador_tapt.")

    # Estatísticas antes da redução
    cls_antes = Counter(r["tapt_classe_alvo"] for r in pool_bruto)
    longos_antes = sum(1 for r in pool_bruto if r["tapt_eh_longo"])

    # Define alpha efetivo e cap de MD5 por estratégia
    if alpha is not None:
        alpha_eff = float(alpha)
    elif estrategia == "long_tail_extrema":
        alpha_eff = 0.35
    elif estrategia == "proporcional_fiel":
        alpha_eff = 1.0
    else:
        alpha_eff = 0.50

    cap_md5_eff = (
        min(3, max_docs_por_md5) if (estrategia == "long_tail_extrema" and max_docs_por_md5 > 0) else max_docs_por_md5
    )

    pool_capado = (
        _aplicar_cap_global_md5(pool_bruto, cap_md5_eff, rng)
        if estrategia != "proporcional_fiel" or cap_md5_eff > 0
        else list(pool_bruto)
    )

    if limit <= 0:
        selecionados = list(pool_capado)
    elif len(pool_capado) <= limit:
        selecionados = list(pool_capado)
        if len(selecionados) < limit and len(pool_bruto) > len(selecionados):
            vistos = {r["nome_do_arquivo"] for r in selecionados}
            extras = [r for r in pool_bruto if r["nome_do_arquivo"] not in vistos]
            rng.shuffle(extras)
            selecionados.extend(extras[: limit - len(selecionados)])
    else:
        if estrategia in ("long_tail_equilibrada", "long_tail_extrema"):
            selecionados = _selecionar_por_temperatura(
                pool=pool_capado,
                quantidade=limit,
                alpha=alpha_eff,
                garantir_piso=True,
                rng=rng,
            )
        elif estrategia == "proporcional_fiel":
            selecionados = _selecionar_por_temperatura(
                pool=pool_capado,
                quantidade=limit,
                alpha=1.0,
                garantir_piso=False,
                rng=rng,
            )
        elif estrategia == "documentos_longos_mista":
            pool_longos = [r for r in pool_capado if r["tapt_eh_longo"]]
            pool_curtos = [r for r in pool_capado if not r["tapt_eh_longo"]]
            cota_longos = min(len(pool_longos), int(round(limit * fracao_longos)))
            cota_curtos = min(len(pool_curtos), limit - cota_longos)
            if cota_longos + cota_curtos < limit:
                cota_longos = min(len(pool_longos), limit - cota_curtos)
            sel_l = _selecionar_por_temperatura(pool_longos, cota_longos, alpha_eff, True, rng)
            sel_c = _selecionar_por_temperatura(pool_curtos, cota_curtos, alpha_eff, True, rng)
            selecionados = sel_l + sel_c
        else:  # hibrida_tapt_classificacao
            soma_p = max(1e-6, peso_long_tail + peso_longos + peso_proporcional)
            q_lt = int(round(limit * (peso_long_tail / soma_p)))
            q_lg = int(round(limit * (peso_longos / soma_p)))
            q_pr = max(0, limit - q_lt - q_lg)

            usados: set[str] = set()
            # Fatia 1: Cauda longa (prioriza classes com < limiar_classe_rara e depois alpha=0.35)
            pool_raras = [r for r in pool_capado if cls_antes[r["tapt_classe_alvo"]] < limiar_classe_rara]
            sel_lt = _selecionar_por_temperatura(pool_raras, min(q_lt, len(pool_raras)), 0.35, True, rng)
            if len(sel_lt) < q_lt:
                vistos_lt = {r["nome_do_arquivo"] for r in sel_lt}
                resto_lt = [r for r in pool_capado if r["nome_do_arquivo"] not in vistos_lt]
                sel_lt.extend(
                    _selecionar_por_temperatura(resto_lt, q_lt - len(sel_lt), 0.35, True, rng)
                )
            usados.update(r["nome_do_arquivo"] for r in sel_lt)

            # Fatia 2: Documentos longos
            cand_lg = [
                r for r in pool_capado if r["tapt_eh_longo"] and r["nome_do_arquivo"] not in usados
            ]
            sel_lg = _selecionar_por_temperatura(cand_lg, min(q_lg, len(cand_lg)), 0.65, False, rng)
            usados.update(r["nome_do_arquivo"] for r in sel_lg)

            # Fatia 3: Proporcional fiel no restante
            cand_pr = [r for r in pool_capado if r["nome_do_arquivo"] not in usados]
            falta = limit - (len(sel_lt) + len(sel_lg))
            sel_pr = _selecionar_por_temperatura(cand_pr, min(falta, len(cand_pr)), 1.0, False, rng)
            selecionados = sel_lt + sel_lg + sel_pr

    ordenados = _intercalar_por_classe(selecionados, rng)

    cls_depois = Counter(r["tapt_classe_alvo"] for r in ordenados)
    longos_depois = sum(1 for r in ordenados if r["tapt_eh_longo"])
    md5_depois = Counter(r["tapt_md5"] for r in ordenados if r.get("tapt_md5"))
    classes_raras_antes = {c for c, n in cls_antes.items() if n < limiar_classe_rara}
    raras_cobertas_depois = sum(1 for c in classes_raras_antes if cls_depois.get(c, 0) > 0)
    docs_raras_antes = sum(cls_antes[c] for c in classes_raras_antes)
    docs_raras_depois = sum(cls_depois[c] for c in classes_raras_antes)

    relatorio = {
        "criado_em": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "profiling_origem": str(profiling_path),
        "mapa_md5_origem": str(mapa_md5_path) if mapa_md5_path else None,
        "labels_llm_origem": str(labels_json_path) if labels_json_path else None,
        "parametros": {
            "limit": limit,
            "estrategia_tapt": estrategia,
            "alpha_efetivo": alpha_eff,
            "max_docs_por_md5_efetivo": cap_md5_eff,
            "limiar_tokens_longo": limiar_tokens_longo,
            "limiar_classe_rara": limiar_classe_rara,
            "min_palavras_corpo": min_palavras_corpo,
            "campo_classe": "label_llm" if usar_label_llm else campo_classe,
            "seed": seed,
        },
        "filtragem": {
            "total_linhas_profiling": total_lidos,
            "descartados_exclusao": descartados_exclusao,
            "descartados_corpo_curto": descartados_corpo_curto,
            "pool_elegivel": len(pool_bruto),
            "pool_pos_cap_md5": len(pool_capado),
            "zero_overlap_exclusao_ok": not any(
                (r["processo_id"] in proc_excluidos or r["nome_do_arquivo"] in arq_excluidos)
                for r in ordenados
            ),
        },
        "comparativo": {
            "antes": {
                "docs": len(pool_bruto),
                "classes_ativas": len(cls_antes),
                "classes_raras": len(classes_raras_antes),
                "pct_docs_em_classes_raras": round(
                    (docs_raras_antes / max(1, len(pool_bruto))) * 100.0, 2
                ),
                "docs_longos": longos_antes,
                "pct_docs_longos": round((longos_antes / max(1, len(pool_bruto))) * 100.0, 2),
                "entropia_shannon": _entropia_shannon(cls_antes),
                "entropia_classes_norm": _entropia_normalizada(cls_antes, len(cls_antes)),
            },
            "depois": {
                "docs": len(ordenados),
                "classes_ativas": len(cls_depois),
                "classes_raras_cobertas": raras_cobertas_depois,
                "pct_docs_em_classes_raras": round(
                    (docs_raras_depois / max(1, len(ordenados))) * 100.0, 2
                ),
                "docs_longos": longos_depois,
                "pct_docs_longos": round((longos_depois / max(1, len(ordenados))) * 100.0, 2),
                "entropia_shannon": _entropia_shannon(cls_depois),
                "entropia_classes_norm": _entropia_normalizada(cls_depois, len(cls_antes)),
                "md5_unicos": len(md5_depois) if md5_depois else None,
                "max_docs_por_md5_observado": max(md5_depois.values()) if md5_depois else None,
            },
        },
        "top_25_classes_selecionadas": cls_depois.most_common(25),
        "tempo_segundos": round(time.time() - t0, 2),
    }

    if gravar_arquivos:
        saida_dir.mkdir(parents=True, exist_ok=True)
        gravar_jsonl_atomico(saida_dir / "profiling_tapt.jsonl", ordenados)
        perfil_cls = {
            c: {
                "n_selecionado": n,
                "n_pool": cls_antes[c],
                "proporcao_selecionada": round(n / max(1, len(ordenados)), 6),
            }
            for c, n in cls_depois.most_common()
        }
        gravar_json_atomico(saida_dir / "perfil_classes.json", perfil_cls)
        gravar_json_atomico(saida_dir / "relatorio_mistura_tapt.json", relatorio)
        print(
            f"[misturador_tapt:{estrategia}] docs={len(ordenados):,}/{len(pool_bruto):,} "
            f"| classes={len(cls_depois)}/{len(cls_antes)} "
            f"| longos={relatorio['comparativo']['depois']['pct_docs_longos']}% "
            f"| entropia={relatorio['comparativo']['depois']['entropia_classes_norm']} "
            f"| max_md5={relatorio['comparativo']['depois']['max_docs_por_md5_observado']} "
            f"-> {saida_dir}"
        )

    return ordenados, relatorio


def construir_parser_misturador() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Misturador/redutor de profiling_corpus.jsonl para TAPT MLM de classificação."
    )
    parser.add_argument("--massa", default="250000", help="Ex: 250000, 200000, 150000 ou dapt_mlm_250000.")
    parser.add_argument("--profiling", type=Path, default=None, help="Sobrepõe --massa com caminho direto.")
    parser.add_argument("--saida", type=Path, required=True, help="Diretório de saída do profiling TAPT.")
    parser.add_argument("--limit", type=int, default=50_000, help="Orçamento de docs (0 = todos).")
    parser.add_argument(
        "--estrategia-tapt",
        choices=ESTRATEGIAS_TAPT,
        default="long_tail_equilibrada",
    )
    parser.add_argument("--alpha", type=float, default=None)
    parser.add_argument("--max-docs-por-md5", type=int, default=10)
    parser.add_argument("--limiar-tokens-longo", type=int, default=512)
    parser.add_argument("--limiar-classe-rara", type=int, default=500)
    parser.add_argument("--fracao-longos", type=float, default=0.50)
    parser.add_argument("--peso-long-tail", type=float, default=0.40)
    parser.add_argument("--peso-longos", type=float, default=0.30)
    parser.add_argument("--peso-proporcional", type=float, default=0.30)
    parser.add_argument("--min-palavras-corpo", type=int, default=10)
    parser.add_argument("--mapa-md5", type=Path, default=None)
    parser.add_argument("--sem-auto-mapa-md5", action="store_true")
    parser.add_argument("--labels-json", type=Path, default=None)
    parser.add_argument(
        "--campo-classe",
        choices=("auto", "tipo_agrupado", "tipo_bruto", "label_llm"),
        default="auto",
    )
    parser.add_argument("--excluir-processos", type=Path, default=None)
    parser.add_argument("--excluir-arquivos", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=42)
    return parser


def main() -> int:
    args = construir_parser_misturador().parse_args()
    profiling_path, sufixo = resolver_profiling_e_massa(args.massa, args.profiling)
    mapa_md5 = args.mapa_md5
    if mapa_md5 is None and not args.sem_auto_mapa_md5:
        mapa_md5 = localizar_mapa_md5_auto(sufixo)
    executar_mistura_tapt(
        profiling_path=profiling_path,
        saida_dir=args.saida,
        limit=args.limit,
        estrategia=args.estrategia_tapt,
        alpha=args.alpha,
        max_docs_por_md5=args.max_docs_por_md5,
        limiar_tokens_longo=args.limiar_tokens_longo,
        limiar_classe_rara=args.limiar_classe_rara,
        fracao_longos=args.fracao_longos,
        peso_long_tail=args.peso_long_tail,
        peso_longos=args.peso_longos,
        peso_proporcional=args.peso_proporcional,
        min_palavras_corpo=args.min_palavras_corpo,
        mapa_md5_path=mapa_md5,
        labels_json_path=args.labels_json,
        campo_classe=args.campo_classe,
        excluir_processos_path=args.excluir_processos,
        excluir_arquivos_path=args.excluir_arquivos,
        seed=args.seed,
        gravar_arquivos=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
