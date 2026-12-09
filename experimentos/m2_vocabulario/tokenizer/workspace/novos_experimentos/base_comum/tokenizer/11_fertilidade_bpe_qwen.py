#!/usr/bin/env python3
"""BC-11. Fertilidade do BPE que o Qwen já tem.

Mede tokens por palavra de Qwen/Qwen2.5-1.5B-Instruct. Não carrega o
vocab.txt do WordPiece PJe. A queda do portão só entra na segunda chamada,
com --tokenizer no BPE estendido, --referencia neste BPE e --ids-treino.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(1, str(Path(__file__).resolve().parents[1]))

from bpe_trilha import executar_fertilidade  # noqa: E402

PONTO = {
    "id": "BC-11",
    "nome": "Fertilidade do BPE do Qwen",
    "grupo": "base_comum",
    "modelo": "Qwen/Qwen3-4B-Base", #"Qwen/Qwen2.5-1.5B-Instruct",
    "classe_tokenizer": "Qwen3",
    "chave_taxa": "tokens_por_palavra_bpe_qwen",
    "chave_taxa_estendida": "tokens_por_palavra_bpe_qwen_estendido",
    "chave_queda": "queda_relativa_bpe_qwen",
    "hipotese": (
        "O portão é a queda do BPE estendido contra este BPE, no held-out. "
        "A taxa já medida contra o BERTimbau não é essa queda."
    ),
}


def main() -> None:
    executar_fertilidade(PONTO)


if __name__ == "__main__":
    main()
