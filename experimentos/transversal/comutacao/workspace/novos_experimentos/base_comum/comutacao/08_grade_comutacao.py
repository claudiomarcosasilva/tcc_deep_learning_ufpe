#!/usr/bin/env python3
"""BC-08. Grava a grade de comutação. Não treina.

Cada célula muda um fator: tokenizer, adaptação ou backbone. O passe nos
1.042.000 e o BERT do zero saem com status bloqueada ou fora_do_ciclo.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(1, str(Path(__file__).resolve().parents[1]))

from grade import materializar  # noqa: E402
from protocolo import gravar  # noqa: E402

PONTO = {
    "id": "BC-08",
    "nome": "Grade de comutação",
    "grupo": "base_comum",
    "hipotese": (
        "O efeito do tokenizer e o efeito do TAPT no acervo só são legíveis "
        "se cada comparação mudar um fator."
    ),
}


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="BC-08 grade de comutação")
    parser.add_argument("--saida", type=Path, required=True)
    args = parser.parse_args()
    celulas = materializar()
    args.saida.mkdir(parents=True, exist_ok=True)
    destino = args.saida / "grade.json"
    destino.write_text(json.dumps(celulas, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    contagem: dict[str, int] = {}
    for celula in celulas:
        contagem[celula["status"]] = contagem.get(celula["status"], 0) + 1
    gravar(args.saida, dict(PONTO, celulas=len(celulas), por_status=contagem, arquivo=str(destino)))
    print(json.dumps({"celulas": len(celulas), "por_status": contagem, "arquivo": str(destino)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
