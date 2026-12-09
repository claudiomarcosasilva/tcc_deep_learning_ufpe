#!/usr/bin/env python3
"""NER-06. Fatia dos matches parciais.

O primeiro relatório conta 26.510 parciais. O segundo, sobre 279.326 documentos
com Base64, conta 6.110. O ganho dessa fatia entra como condição à parte, com
a lista de ids que o split atual realmente tiver. Este ponto não varre
`batimento_label/`. Ele só filtra o JSONL de vistas por uma lista de ids.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(1, str(Path(__file__).resolve().parents[2] / "base_comum"))

from protocolo import gravar  # noqa: E402

PONTO = {
    "id": "NER-06",
    "nome": "Fatia de batimento parcial",
    "grupo": "ner",
    "hipotese": (
        "Os parciais são o conjunto duro. O F1 do melhor encoder, medido só nesta fatia, "
        "é o número do primeiro relatório, separado do micro dos 279 mil."
    ),
}


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="NER-06 fatia de parciais")
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--ids", type=Path, required=True, help="Um id por linha.")
    parser.add_argument("--saida", type=Path, required=True)
    args = parser.parse_args()
    desejados = {linha.strip() for linha in args.ids.read_text(encoding="utf-8").splitlines() if linha.strip()}
    args.saida.mkdir(parents=True, exist_ok=True)
    destino = args.saida / "parciais.jsonl"
    mantidos = 0
    with args.dataset.open(encoding="utf-8") as origem, destino.open("w", encoding="utf-8") as saida:
        for linha in origem:
            bruto = linha.strip()
            if not bruto:
                continue
            registro = json.loads(bruto)
            if str(registro.get("id", "")) in desejados:
                saida.write(bruto + "\n")
                mantidos += 1
    registro = dict(PONTO)
    registro.update(
        {
            "dataset": str(args.dataset),
            "ids": str(args.ids),
            "ids_informados": len(desejados),
            "mantidos": mantidos,
            "arquivo": str(destino),
        }
    )
    gravar(args.saida, registro)
    print(json.dumps({"ids": len(desejados), "mantidos": mantidos}, ensure_ascii=False))


if __name__ == "__main__":
    main()
