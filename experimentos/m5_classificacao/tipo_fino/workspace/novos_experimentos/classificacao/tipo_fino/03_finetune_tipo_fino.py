#!/usr/bin/env python3
"""CLS-03. Tipo fino do PJe, depois que a família do CLS-02 estiver estável.

O JSONL tem de ter sido montado com `--rotulo tipo` (44 classes). O encoder
e a sequência continuam os do CLS-02. Exige --confirmar.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(1, str(Path(__file__).resolve().parents[2] / "base_comum"))

from protocolo import executar_finetune_classificador  # noqa: E402

PONTO = {
    "id": "CLS-03",
    "nome": "Fine-tuning do tipo fino",
    "grupo": "classificacao",
    "hipotese": "Com a família estável, o mesmo encoder separa o tipo PJe no JSONL de --rotulo tipo.",
    "modelo": "neuralmind/bert-base-portuguese-cased",
    "script": "classificacao/02_treino_classificador.py",
    "max_length": 256,
    "epochs": 3,
    "batch": 16,
    "lr": 2e-5,
    "seed": 42,
    "exige_confirmar": True,
}

if __name__ == "__main__":
    executar_finetune_classificador(PONTO)
