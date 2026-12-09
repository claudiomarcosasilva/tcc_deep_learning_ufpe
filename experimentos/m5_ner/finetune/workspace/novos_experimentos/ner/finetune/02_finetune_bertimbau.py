#!/usr/bin/env python3
"""NER-02. BERTimbau-base com LoRA. Controle barato, sequência 512.

Três sementes entram no soup só se este encoder vencer o STJ IRIS na cauda.
A corrida de referência usa a semente 42.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(1, str(Path(__file__).resolve().parents[2] / "base_comum"))

from protocolo import executar_finetune_encoder  # noqa: E402

PONTO = {
    "id": "NER-02",
    "nome": "Fine-tuning BERTimbau-base",
    "grupo": "ner",
    "hipotese": "O controle barato de NER cabe em LoRA r=16, batch 4, acúmulo 8, sequência 512.",
    "modelo": "neuralmind/bert-base-portuguese-cased",
    "script": "ner/02_treino_encoder_ner.py",
    "max_length": 512,
    "epochs": 3,
    "batch": 4,
    "accum": 8,
    "lr": 2e-4,
    "lora_r": 16,
    "seed": 42,
}

if __name__ == "__main__":
    executar_finetune_encoder(PONTO)
