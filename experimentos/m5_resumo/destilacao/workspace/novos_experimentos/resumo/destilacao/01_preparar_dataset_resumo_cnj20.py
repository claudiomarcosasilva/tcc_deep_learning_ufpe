#!/usr/bin/env python3
"""RES-D01: Curadoria e split CNJ-20 disjunto para destilacao de resumo.

Combina os resumos do Teacher (`resumo_maior/`) com os JSONs segmentados
(`dados_experimentos/segmentados/json/`), utilizando exclusivamente `secoes.corpo`
(e opcionalmente `tipo_documento` normalizado).

Filtros aplicados:
  1. Pareamento valido com `segmentados/json/<id>.json`.
  2. `len(resumo) >= --min-resumo` (padrao 40 chars).
  3. `len(secoes.corpo) >= --min-corpo` (padrao 200 chars).
  4. `len(resumo) < len(secoes.corpo)` (remove expansoes em pecas minimas).
  5. Exclusao de meta-recusas do Teacher e vazamento de `<think>`.
  6. Deduplicacao exata por SHA-1 de `secoes.corpo` normalizado (padrao ativo).

Split:
  - Estritamente disjunto por `cnj20` (nenhum processo aparece em mais de um split).
  - Estratificado por `(tipo_legivel_predominante, faixa_comprimento_mediana)`.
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
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_PASTA_ATUAL = Path(__file__).resolve().parent
if str(_PASTA_ATUAL) not in sys.path:
    sys.path.insert(0, str(_PASTA_ATUAL))

from telemetria_resumo import (  # noqa: E402
    escrever_jsonl,
    extrair_cnj20,
    faixa_comprimento_chars,
    gravar_json_atomico,
    normalizar_tipo_legivel,
    remover_acentos,
)

REPO_PADRAO = Path(os.environ.get("TCC_REPO") or Path(__file__).resolve().parents[3])


def _hosts():
    import sys

    raiz = str(REPO_PADRAO / "scripts_experimentos")
    if raiz not in sys.path:
        sys.path.insert(0, raiz)
    from _comum.hosts import acervo, deposito_workspace

    return acervo, deposito_workspace

RX_META_RECUSA = re.compile(
    r"(?:nao\s+e\s+possivel\s+resumir|"
    r"texto\s+insuficiente|"
    r"texto\s+disponivel\s+contem\s+apenas|"
    r"como\s+modelo\s+de\s+linguagem|"
    r"nao\s+ha\s+conteudo\s+suficiente\s+para\s+resum|"
    r"<\s*/?\s*think\s*>)",
    re.IGNORECASE,
)


def recusar_destino_proibido(caminho: Path) -> None:
    texto = str(Path(caminho).resolve())
    for proibido in ("dados_experimentos", "/datasets", "/volume/sdb2"):
        if proibido in texto:
            raise SystemExit(
                f"Destino proibido ({caminho}). Grave em resumo_experimentos/ ou /tmp."
            )


def parsear_split(texto: str) -> tuple[float, float, float]:
    partes = [float(p.strip()) for p in texto.split("/") if p.strip()]
    if len(partes) != 3 or any(p <= 0 for p in partes):
        raise SystemExit(f"Formato invalido de --split ({texto!r}). Use ex.: 80/10/10 ou 85/7.5/7.5.")
    soma = sum(partes)
    return (partes[0] / soma, partes[1] / soma, partes[2] / soma)


def carregar_cnj20_excluidos(caminho: Path | None) -> set[str]:
    if caminho is None:
        return set()
    if not caminho.is_file():
        raise SystemExit(f"Arquivo --excluir-cnj20-json nao encontrado: {caminho}")
    bruto = json.loads(caminho.read_text(encoding="utf-8"))
    candidatos: list[str] = []
    if isinstance(bruto, list):
        candidatos = [str(x) for x in bruto]
    elif isinstance(bruto, dict):
        for chave in ("cnj20", "train", "treino", "ids", "processos"):
            val = bruto.get(chave)
            if isinstance(val, list):
                candidatos.extend(str(x) for x in val)
        if not candidatos:
            for val in bruto.values():
                if isinstance(val, list):
                    candidatos.extend(str(x) for x in val)
    saida: set[str] = set()
    for item in candidatos:
        try:
            saida.add(extrair_cnj20(item))
        except ValueError:
            continue
    return saida


def hash_corpo_normalizado(corpo: str) -> str:
    norm = re.sub(r"\s+", " ", corpo.lower()).strip()
    return hashlib.sha1(norm.encode("utf-8", errors="ignore")).hexdigest()


def split_estratificado_cnj20(
    docs: list[dict[str, Any]],
    proporcoes: tuple[float, float, float],
    cnj_fora_teste: set[str],
    seed: int,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, set[str]], dict[str, int]]:
    """Agrupa por `cnj20` e distribui processos estratificando por tipo e faixa."""
    por_proc: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for d in docs:
        por_proc[d["cnj20"]].append(d)

    # Estrato de cada processo: (tipo mais frequente, faixa do maior corpo)
    estratos: dict[tuple[str, str], list[str]] = defaultdict(list)
    forcados_treino: list[str] = []
    for cnj, lista in por_proc.items():
        if cnj in cnj_fora_teste:
            forcados_treino.append(cnj)
            continue
        tipos = Counter(x["tipo_legivel"] for x in lista)
        tipo_top = tipos.most_common(1)[0][0]
        maior_corpo = max(int(x["len_corpo"]) for x in lista)
        faixa_top = faixa_comprimento_chars(maior_corpo)
        estratos[(tipo_top, faixa_top)].append(cnj)

    rng = random.Random(seed)
    p_tr, p_val, p_te = proporcoes
    cnj_por_split: dict[str, set[str]] = {
        "train": set(forcados_treino),
        "validation": set(),
        "test": set(),
    }

    # Alocacao estratificada mantendo proporcao global considerando os forcados no treino
    for chave in sorted(estratos.keys()):
        cnjs = estratos[chave]
        rng.shuffle(cnjs)
        n = len(cnjs)
        if n == 1:
            # Distribui processos solitarios conforme roleta nas proporcoes
            r = rng.random()
            if r < p_tr:
                cnj_por_split["train"].add(cnjs[0])
            elif r < p_tr + p_val:
                cnj_por_split["validation"].add(cnjs[0])
            else:
                cnj_por_split["test"].add(cnjs[0])
            continue

        n_val = max(0, int(round(n * p_val)))
        n_te = max(0, int(round(n * p_te)))
        if n >= 3:
            n_val = max(1, n_val)
            n_te = max(1, n_te)
        while n_val + n_te >= n:
            if n_val >= n_te and n_val > 0:
                n_val -= 1
            elif n_te > 0:
                n_te -= 1
            else:
                break
        n_tr = n - n_val - n_te
        cnj_por_split["train"].update(cnjs[:n_tr])
        cnj_por_split["validation"].update(cnjs[n_tr : n_tr + n_val])
        cnj_por_split["test"].update(cnjs[n_tr + n_val :])

    assert len(cnj_por_split["train"] & cnj_por_split["validation"]) == 0
    assert len(cnj_por_split["train"] & cnj_por_split["test"]) == 0
    assert len(cnj_por_split["validation"] & cnj_por_split["test"]) == 0

    splits_docs: dict[str, list[dict[str, Any]]] = {"train": [], "validation": [], "test": []}
    for split_nome, conjunto in cnj_por_split.items():
        for cnj in conjunto:
            splits_docs[split_nome].extend(por_proc[cnj])
        rng.shuffle(splits_docs[split_nome])

    info_extra = {
        "processos_totais": len(por_proc),
        "processos_forcados_fora_teste": len(forcados_treino),
    }
    return splits_docs, cnj_por_split, info_extra


def executar_curadoria(args: argparse.Namespace) -> dict[str, Any]:
    t0 = time.time()
    resumos_dir = Path(args.resumos)
    seg_dir = Path(args.segmentados)
    saida_dir = Path(args.saida)
    recusar_destino_proibido(saida_dir)

    if not resumos_dir.is_dir():
        raise SystemExit(f"Diretorio de resumos nao encontrado: {resumos_dir}")
    if not seg_dir.is_dir():
        raise SystemExit(f"Diretorio de segmentados nao encontrado: {seg_dir}")

    proporcoes = parsear_split(args.split)
    cnj_fora_teste = carregar_cnj20_excluidos(args.excluir_cnj20_json)

    arquivos = [e.name for e in os.scandir(resumos_dir) if e.is_file() and e.name.endswith(".txt")]
    arquivos.sort()
    total_arquivos = len(arquivos)

    if args.limite_sonda > 0 and args.limite_sonda < len(arquivos):
        rng_sonda = random.Random(args.seed)
        arquivos = rng_sonda.sample(arquivos, args.limite_sonda)
        arquivos.sort()

    motivos_descarte: Counter = Counter()
    tipos_brutos: Counter = Counter()
    tipos_retidos: Counter = Counter()
    faixas_retidas: Counter = Counter()
    hashes_vistos: set[str] = set()
    aceitos: list[dict[str, Any]] = []

    for fn in arquivos:
        stem = fn[:-4]
        p_res = resumos_dir / fn
        p_seg = seg_dir / f"{stem}.json"

        if not p_seg.is_file():
            motivos_descarte["sem_segmentado_json"] += 1
            continue

        try:
            resumo = p_res.read_text(encoding="utf-8", errors="replace").strip()
            seg = json.loads(p_seg.read_text(encoding="utf-8", errors="replace"))
        except Exception:
            motivos_descarte["erro_leitura_json"] += 1
            continue

        secoes = seg.get("secoes") if isinstance(seg, dict) else None
        if not isinstance(secoes, dict):
            motivos_descarte["sem_secoes"] += 1
            continue

        corpo = (secoes.get("corpo") or "").strip()
        tipo_doc = str(seg.get("tipo_documento") or "")
        tipo_leg = normalizar_tipo_legivel(tipo_doc, nome_arquivo=fn)
        tipos_brutos[tipo_leg] += 1

        if len(resumo) < args.min_resumo:
            motivos_descarte["resumo_menor_minimo"] += 1
            continue
        if len(corpo) < args.min_corpo:
            motivos_descarte["corpo_menor_minimo"] += 1
            continue
        if len(resumo) >= len(corpo):
            motivos_descarte["resumo_maior_ou_igual_corpo"] += 1
            continue

        resumo_sem_acento = remover_acentos(resumo)
        if RX_META_RECUSA.search(resumo_sem_acento):
            motivos_descarte["meta_recusa_ou_think"] += 1
            continue

        if args.deduplicar_corpo:
            h = hash_corpo_normalizado(corpo)
            if h in hashes_vistos:
                motivos_descarte["duplicado_corpo"] += 1
                continue
            hashes_vistos.add(h)

        try:
            cnj20 = extrair_cnj20(stem)
        except ValueError:
            motivos_descarte["sem_cnj20"] += 1
            continue

        faixa = faixa_comprimento_chars(len(corpo))
        tipos_retidos[tipo_leg] += 1
        faixas_retidas[faixa] += 1
        aceitos.append(
            {
                "id": stem,
                "cnj20": cnj20,
                "tipo_documento": tipo_doc,
                "tipo_legivel": tipo_leg,
                "corpo": corpo,
                "resumo": resumo,
                "len_corpo": len(corpo),
                "len_resumo": len(resumo),
                "faixa_comprimento": faixa,
                "incluir_tipo_cabecalho": bool(args.incluir_tipo_cabecalho),
            }
        )

    splits_docs, cnj_por_split, info_split = split_estratificado_cnj20(
        aceitos,
        proporcoes=proporcoes,
        cnj_fora_teste=cnj_fora_teste,
        seed=args.seed,
    )

    resumo_splits: dict[str, Any] = {}
    for nome in ("train", "validation", "test"):
        lista = splits_docs[nome]
        resumo_splits[nome] = {
            "n_docs": len(lista),
            "n_cnj20": len(cnj_por_split[nome]),
            "fracao_docs": round(len(lista) / max(len(aceitos), 1), 4),
            "media_len_corpo": round(sum(x["len_corpo"] for x in lista) / max(len(lista), 1), 1),
            "media_len_resumo": round(sum(x["len_resumo"] for x in lista) / max(len(lista), 1), 1),
        }

    relatorio = {
        "criado_em_utc": datetime.now(timezone.utc).isoformat(),
        "modo": "confirmar" if args.confirmar else "conferir",
        "entradas": {
            "resumos": str(resumos_dir),
            "segmentados": str(seg_dir),
            "total_arquivos_resumos": total_arquivos,
            "arquivos_processados": len(arquivos),
            "limite_sonda": int(args.limite_sonda),
        },
        "parametros": {
            "split": args.split,
            "min_corpo": int(args.min_corpo),
            "min_resumo": int(args.min_resumo),
            "deduplicar_corpo": bool(args.deduplicar_corpo),
            "incluir_tipo_cabecalho": bool(args.incluir_tipo_cabecalho),
            "excluir_cnj20_json": str(args.excluir_cnj20_json) if args.excluir_cnj20_json else None,
            "seed": int(args.seed),
        },
        "curadoria": {
            "retidos": len(aceitos),
            "taxa_retencao": round(len(aceitos) / max(len(arquivos), 1), 4),
            "descartes": dict(motivos_descarte),
            "faixas_retidas": dict(faixas_retidas),
            "top_tipos_retidos": dict(tipos_retidos.most_common(25)),
        },
        "splits": resumo_splits,
        "integridade_cnj20": {
            **info_split,
            "intersecao_train_val": len(cnj_por_split["train"] & cnj_por_split["validation"]),
            "intersecao_train_test": len(cnj_por_split["train"] & cnj_por_split["test"]),
            "intersecao_val_test": len(cnj_por_split["validation"] & cnj_por_split["test"]),
        },
        "duracao_s": round(time.time() - t0, 2),
    }

    if args.confirmar:
        saida_dir.mkdir(parents=True, exist_ok=True)
        for nome in ("train", "validation", "test"):
            escrever_jsonl(saida_dir / f"{nome}.jsonl", splits_docs[nome])
        gravar_json_atomico(
            saida_dir / "ids_por_split.json",
            {
                "cnj20": {k: sorted(v) for k, v in cnj_por_split.items()},
                "doc_ids": {k: [x["id"] for x in splits_docs[k]] for k in ("train", "validation", "test")},
            },
        )
        gravar_json_atomico(saida_dir / "relatorio_curadoria.json", relatorio)
        relatorio["arquivos_gravados"] = [
            str(saida_dir / "train.jsonl"),
            str(saida_dir / "validation.jsonl"),
            str(saida_dir / "test.jsonl"),
            str(saida_dir / "ids_por_split.json"),
            str(saida_dir / "relatorio_curadoria.json"),
        ]
    else:
        relatorio["aviso"] = "Modo --conferir ativo: nenhum JSONL foi gravado. Use --confirmar para gerar."

    print(json.dumps(relatorio, ensure_ascii=False, indent=2))
    return relatorio


def construir_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="RES-D01: Curadoria e split CNJ-20 disjunto para resumo")
    p.add_argument("--conferir", action="store_true", help="Audita e imprime relatorio sem gravar JSONLs.")
    p.add_argument("--confirmar", action="store_true", help="Grava train/validation/test.jsonl e relatorios.")
    p.add_argument("--origem", type=Path, default=None, help="Padrão: $TCC_ACERVO/segmentados/json")
    p.add_argument(
        "--deposito",
        type=Path,
        default=None,
        help="Pasta de resumos já extraídos. Padrão: $TCC_DEPOSITO/<fase>/<experimento>/resumo_maior.",
    )
    p.add_argument("--resumos", type=Path, default=None, help="Sobrepõe --deposito.")
    p.add_argument("--segmentados", type=Path, default=None, help="Sobrepõe --origem.")
    p.add_argument("--saida", type=Path, default=None, help="Padrão: $TCC_DEPOSITO/<fase>/<experimento>/dataset_cnj20")
    p.add_argument("--split", default="80/10/10", help="Proporcao train/validation/test, ex.: 80/10/10")
    p.add_argument("--min-corpo", type=int, default=200)
    p.add_argument("--min-resumo", type=int, default=40)

    p.add_argument("--deduplicar-corpo", dest="deduplicar_corpo", action="store_true")
    p.add_argument("--sem-deduplicar-corpo", dest="deduplicar_corpo", action="store_false")
    p.set_defaults(deduplicar_corpo=True)

    p.add_argument("--incluir-tipo-cabecalho", dest="incluir_tipo_cabecalho", action="store_true")
    p.add_argument("--sem-tipo-cabecalho", dest="incluir_tipo_cabecalho", action="store_false")
    p.set_defaults(incluir_tipo_cabecalho=True)

    p.add_argument("--excluir-cnj20-json", type=Path, default=None)
    p.add_argument("--limite-sonda", type=int, default=0, help="0 = processa todo o acervo.")
    p.add_argument("--seed", type=int, default=42)
    return p


def main() -> None:
    parser = construir_parser()
    args = parser.parse_args()
    acervo, deposito_workspace = _hosts()
    if args.origem is None:
        args.origem = acervo("segmentados", "json")
    if args.segmentados is None:
        args.segmentados = args.origem
    if args.deposito is None:
        args.deposito = deposito_workspace(Path(__file__), "resumo_maior")
    if args.resumos is None:
        args.resumos = args.deposito
    if args.saida is None:
        args.saida = deposito_workspace(Path(__file__), "dataset_cnj20")
    if args.conferir and args.confirmar:
        raise SystemExit("Use --conferir OU --confirmar, nao ambos juntos.")
    executar_curadoria(args)


if __name__ == "__main__":
    main()
