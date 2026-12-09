#!/usr/bin/env python3
"""SEG-03. O mesmo segmentador, partindo do encoder do BC-05.

O DAPT é BERT-large. Batch 1 e acúmulo 16. Passe o diretório do BC-05 em
--modelo e confirme. Só entra se o SEG-02 ainda perder fronteira por truncamento.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(1, str(Path(__file__).resolve().parents[2] / "base_comum"))

from protocolo import executar_finetune_encoder  # noqa: E402

PONTO = {
    "id": "SEG-03",
    "nome": "Segmentador depois do DAPT",
    "grupo": "segmentacao",
    "hipotese": "Se decisão e intimação ainda perderem fronteira depois do SEG-02, o encoder do DAPT recupera essa fatia.",
    "modelo": "DIRETORIO_DO_BC05",
    "script": "segmentacao/02_treino_encoder_segmentacao.py",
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
