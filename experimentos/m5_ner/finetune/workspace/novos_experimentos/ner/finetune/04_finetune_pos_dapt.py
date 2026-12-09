#!/usr/bin/env python3
"""NER-04. O mesmo ajuste fino do NER-03, em cima do encoder do BC-05.

Passe em --modelo o diretório gravado pelo DAPT. Hiperparâmetros iguais
aos do NER-03. A única troca é o peso inicial.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(1, str(Path(__file__).resolve().parents[2] / "base_comum"))

from protocolo import executar_finetune_encoder  # noqa: E402

PONTO = {
    "id": "NER-04",
    "nome": "Fine-tuning depois do DAPT",
    "grupo": "ner",
    "hipotese": "O mesmo LoRA, partindo do BC-05, sobe o F1 de magistrado, polo e advogado na vista de cauda.",
    "modelo": "DIRETORIO_DO_BC05",
    "script": "ner/02_treino_encoder_ner.py",
    "max_length": 512,
    "epochs": 3,
    "batch": 1,
    "accum": 16,
    "lr": 2e-4,
    "lora_r": 16,
    "seed": 42,
    "exige_confirmar": True,
}

if __name__ == "__main__":
    executar_finetune_encoder(PONTO)
