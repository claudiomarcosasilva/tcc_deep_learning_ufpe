#!/usr/bin/env python3
"""NER-03. STJ IRIS large com LoRA, sem DAPT. Baseline da tese.

Tem de existir antes do NER-04. Sem este par, a adaptação de domínio não
aparece na monografia. Batch 1, acúmulo 16, sequência 512, semente 42.
Repita com --seed 19 e --seed 43 só se este for o encoder do soup.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(1, str(Path(__file__).resolve().parents[2] / "base_comum"))

from protocolo import executar_finetune_encoder  # noqa: E402

PONTO = {
    "id": "NER-03",
    "nome": "Fine-tuning STJ IRIS sem DAPT",
    "grupo": "ner",
    "hipotese": "O STJ IRIS large sem MLM no TRF3 é o controle do DAPT.",
    "modelo": "stjiris/bert-large-portuguese-cased-legal-mlm",
    "script": "ner/02_treino_encoder_ner.py",
    "max_length": 512,
    "epochs": 3,
    "batch": 1,
    "accum": 16,
    "lr": 2e-4,
    "lora_r": 16,
    "seed": 42,
}

if __name__ == "__main__":
    executar_finetune_encoder(PONTO)
