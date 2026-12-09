#!/usr/bin/env python3
"""Treina o segmentador como classificação de tokens CABECALHO / CORPO / ASSINATURA.

Usa o mesmo alinhamento BIO do NER sobre o JSONL de
`01_montar_dataset_segmentacao.py`. Cada exemplo já é uma vista de cabeça ou
de cauda, então a sequência cabe em 512 tokens do BERTimbau-base.

    python scripts_experimentos/segmentacao/02_treino_encoder_segmentacao.py \\
        --train .../segmentacao/train.jsonl \\
        --validation .../segmentacao/validation.jsonl
"""

from __future__ import annotations

import runpy
import sys
from pathlib import Path

ALVO = Path(__file__).resolve().parents[1] / "ner" / "02_treino_encoder_ner.py"


if __name__ == "__main__":
    # Mesmo laço de treino: o JSONL tem `texto` e `spans` com rótulos de seção.
    sys.argv[0] = str(ALVO)
    runpy.run_path(str(ALVO), run_name="__main__")
