#!/usr/bin/env python3
"""SEG-02. Fine-tuning do segmentador. BERTimbau-base, rótulos de seção, sequência 512.

O JSONL é o de vistas cabeça/cauda, com spans CABECALHO, CORPO e ASSINATURA.
Mesmo laço do NER, apontado pelo script de segmentação já existente.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(1, str(Path(__file__).resolve().parents[2] / "base_comum"))

from protocolo import executar_finetune_encoder  # noqa: E402

PONTO = {
    "id": "SEG-02",
    "nome": "Fine-tuning do segmentador",
    "grupo": "segmentacao",
    "hipotese": "Classificação de tokens nas vistas supera o piso de âncoras do SEG-01 na fronteira de corpo e assinatura.",
    "modelo": "neuralmind/bert-base-portuguese-cased",
    "script": "segmentacao/02_treino_encoder_segmentacao.py",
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
