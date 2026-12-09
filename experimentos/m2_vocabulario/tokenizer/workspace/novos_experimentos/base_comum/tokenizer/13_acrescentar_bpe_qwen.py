#!/usr/bin/env python3
"""BC-13. Acrescenta termos ao BPE do Qwen.

Cada string nova só entra se o BPE de Qwen/Qwen2.5-1.5B-Instruct ainda a
parte. A linha nova é a média desses ids. Não lê a queda contra o BERTimbau
e não grava o QLoRA: o portão é a fertilidade posterior.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(1, str(Path(__file__).resolve().parents[1]))

from bpe_trilha import executar_acrescimo  # noqa: E402

PONTO = {
    "id": "BC-13",
    "nome": "Acréscimo ao BPE do Qwen",
    "grupo": "base_comum",
    "modelo":  "Qwen/Qwen3-4B-Base", #"Qwen/Qwen2.5-1.5B-Instruct",
    "classe_tokenizer": "Qwen3", # "Qwen2",
    "max_novos": 4000,
    "min_contagem": 20,
    "exige_confirmar": True,
    "hipotese": (
        "Termos repetidos no PJe, ainda partidos por este BPE, entram como "
        "token único com vetor inicial na média dos ids antigos."
    ),
}


def main() -> None:
    executar_acrescimo(PONTO)


if __name__ == "__main__":
    main()
