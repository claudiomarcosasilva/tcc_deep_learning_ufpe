#!/usr/bin/env python3
"""Monta classificação do tipo de peça para um encoder bidirecional.

O rótulo sai do último parêntese do nome. A entrada é o cabeçalho mais o
começo do corpo quando o JSON segmentado existe; senão, os primeiros
caracteres do texto limpo. A métrica de treino deve ser o F1 macro: ato
ordinatório sozinho é cerca de 26% do acervo.

    python scripts_experimentos/classificacao/01_montar_dataset_classificacao.py \\
        --json-segmentado /datasets/dados_experimentos/segmentados/json \\
        --saida /datasets_experimentos/entrada_ner/datasets_modelos/classificacao
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))

from _comum.splits import split_por_processo  # noqa: E402
from _comum.tipo_documento import familia, tipo_canonico  # noqa: E402

ENTRADA_MAX = 1800


def texto_de_json(objeto: dict) -> str:
    secoes = objeto.get("secoes") or {}
    cabecalho = (secoes.get("cabecalho") or "").strip()
    corpo = (secoes.get("corpo") or "").strip()
    if cabecalho or corpo:
        return (cabecalho + "\n" + corpo[:700]).strip()[:ENTRADA_MAX]
    return ""


def main() -> None:
    parser = argparse.ArgumentParser(description="Monta dataset de classificação de tipo de peça")
    parser.add_argument("--json-segmentado", type=Path, required=True)
    parser.add_argument("--saida", type=Path, required=True)
    parser.add_argument("--limite", type=int, default=0)
    parser.add_argument(
        "--rotulo",
        choices=("familia", "tipo"),
        default="familia",
        help="familia agrupa sentença/acórdão/decisão/despacho/ato/certidão. tipo usa a classe PJe.",
    )
    args = parser.parse_args()

    arquivos = sorted(args.json_segmentado.glob("*.json"))
    if args.limite:
        arquivos = arquivos[: args.limite]

    args.saida.mkdir(parents=True, exist_ok=True)
    handles = {nome: (args.saida / f"{nome}.jsonl").open("w", encoding="utf-8") for nome in ("train", "validation", "test")}
    stats: Counter = Counter()
    rotulos: Counter = Counter()
    try:
        for caminho in arquivos:
            objeto = json.loads(caminho.read_text(encoding="utf-8"))
            ident = objeto.get("id") or caminho.stem
            tipo = tipo_canonico(ident)
            if tipo == "_sem_cat":
                stats["sem_cat"] += 1
                continue
            texto = texto_de_json(objeto)
            if len(texto) < 40:
                stats["curtos"] += 1
                continue
            rotulo = familia(tipo) if args.rotulo == "familia" else tipo
            split = split_por_processo(ident)
            registro = {
                "id": ident,
                "split": split,
                "texto": texto,
                "label": rotulo,
                "tipo_canonico": tipo,
                "familia": familia(tipo),
            }
            handles[split].write(json.dumps(registro, ensure_ascii=False) + "\n")
            stats[split] += 1
            rotulos[rotulo] += 1
    finally:
        for handle in handles.values():
            handle.close()

    pesos = {rotulo: round(1.0 / max(conta, 1), 6) for rotulo, conta in rotulos.items()}
    manifesto = {
        "rotulo": args.rotulo,
        "contagens": dict(stats),
        "rotulos": dict(rotulos),
        "peso_inverso": pesos,
    }
    (args.saida / "manifesto.json").write_text(json.dumps(manifesto, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(manifesto, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
