#!/usr/bin/env python3
"""CLS-02. Família da peça com BERTimbau-base, sequência 256, F1 macro.

É o teste do pipeline e o roteamento que o primeiro relatório chama de
classificação condicionada à fase. Passe o manifesto em --pesos.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(1, str(Path(__file__).resolve().parents[2] / "base_comum"))

from protocolo import executar_finetune_classificador  # noqa: E402

PONTO = {
    "id": "CLS-02",
    "nome": "Fine-tuning da família",
    "grupo": "classificacao",
    "hipotese": "BERTimbau-base em bf16, sequência 256, supera o F1 macro do chute majoritário.",
    "modelo": "neuralmind/bert-base-portuguese-cased",
    "script": "classificacao/02_treino_classificador.py",
    "max_length": 256,
    "epochs": 3,
    "batch": 16,
    "lr": 2e-5,
    "seed": 42,
}

if __name__ == "__main__":
    executar_finetune_classificador(PONTO)
