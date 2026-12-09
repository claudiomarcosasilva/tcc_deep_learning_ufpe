#!/usr/bin/env python3
"""BC-12. Fertilidade do BPE que a RoBERTa já tem.

Mede tokens por palavra de rdenadai/BR_BERTo. Não carrega o vocab.txt do
WordPiece PJe. A queda do portão só entra na segunda chamada, com
--tokenizer no BPE estendido, --referencia neste BPE e --ids-treino.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(1, str(Path(__file__).resolve().parents[1]))

from bpe_trilha import executar_fertilidade  # noqa: E402

PONTO = {
    "id": "BC-12",
    "nome": "Fertilidade do BPE da RoBERTa",
    "grupo": "base_comum",
    "modelo": "rdenadai/BR_BERTo",
    "classe_tokenizer": "Roberta",
    "chave_taxa": "tokens_por_palavra_bpe_roberta",
    "chave_taxa_estendida": "tokens_por_palavra_bpe_roberta_estendido",
    "chave_queda": "queda_relativa_bpe_roberta",
    "hipotese": (
        "O portão é a queda do BPE estendido contra este BPE, no held-out. "
        "A taxa já medida contra o BERTimbau não é essa queda."
    ),
}


def main() -> None:
    executar_fertilidade(PONTO)


if __name__ == "__main__":
    main()
