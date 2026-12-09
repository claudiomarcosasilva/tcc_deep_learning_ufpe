#!/usr/bin/env python3
"""NER-05. Ablação RoBERTa em português, no mesmo JSONL do BERTimbau.

O id no Hub ainda precisa ser conferido. O padrão é o candidato BR-BERTo.
`--executar` exige `--confirmar` para não baixar outro modelo no lugar.
Batch e sequência iguais aos do BERTimbau-base.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(1, str(Path(__file__).resolve().parents[2] / "base_comum"))

from protocolo import executar_finetune_encoder  # noqa: E402

PONTO = {
    "id": "NER-05",
    "nome": "Ablação RoBERTa",
    "grupo": "ner",
    "hipotese": "O objetivo dinâmico do RoBERTa muda o F1 em relação ao BERTimbau no mesmo JSONL.",
    "modelo": "rdenadai/BR_BERTo",
    "script": "ner/02_treino_encoder_ner.py",
    "max_length": 512,
    "epochs": 3,
    "batch": 4,
    "accum": 8,
    "lr": 2e-4,
    "lora_r": 16,
    "seed": 42,
    "exige_confirmar": True,
}

if __name__ == "__main__":
    executar_finetune_encoder(PONTO)
