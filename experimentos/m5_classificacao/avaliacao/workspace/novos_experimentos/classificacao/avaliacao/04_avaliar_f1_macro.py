#!/usr/bin/env python3
"""CLS-04. F1 macro das predições do classificador.

O JSONL traz `label` e `pred`. Compara com o piso gravado pelo CLS-01.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(1, str(Path(__file__).resolve().parents[2] / "base_comum"))

from metricas import f1_macro_rotulos  # noqa: E402
from protocolo import gravar  # noqa: E402

PONTO = {
    "id": "CLS-04",
    "nome": "F1 macro",
    "grupo": "classificacao",
    "hipotese": "O CLS-02 supera o F1 macro do CLS-01. A acurácia sozinha não decide.",
}


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="CLS-04 F1 macro")
    parser.add_argument("--predicoes", type=Path, required=True)
    parser.add_argument("--saida", type=Path, required=True)
    args = parser.parse_args()
    pares = []
    with args.predicoes.open(encoding="utf-8") as handle:
        for linha in handle:
            linha = linha.strip()
            if not linha:
                continue
            registro = json.loads(linha)
            pares.append((str(registro["label"]), str(registro["pred"])))
    metricas = f1_macro_rotulos(pares)
    args.saida.mkdir(parents=True, exist_ok=True)
    destino = args.saida / "metricas.json"
    destino.write_text(json.dumps(metricas, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    gravar(args.saida, dict(PONTO, documentos=len(pares), f1_macro=metricas["f1_macro"]))
    print(json.dumps({"documentos": len(pares), "f1_macro": metricas["f1_macro"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
