#!/usr/bin/env python3
"""RES-03. Segunda corrida, Qwen2.5-3B, só se o 1.5B sobrar memória e perder do piso.

Exige --confirmar. Qwen 7B fica para uma corrida única depois desta, no mesmo
script de treino, com o id `Qwen/Qwen2.5-7B-Instruct`, sequência 2048 e batch 1.
Qwen 14B não entra.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(1, str(Path(__file__).resolve().parents[2] / "base_comum"))

from protocolo import executar_finetune_resumo  # noqa: E402

PONTO = {
    "id": "RES-03",
    "nome": "Ablação Qwen 3B",
    "grupo": "resumo",
    "hipotese": "Se o 1.5B ficar abaixo do piso e ainda couber na 5060 Ti, o 3B é a segunda corrida.",
    "modelo": "Qwen/Qwen2.5-3B-Instruct",
    "script": "resumo/02_treino_qlora_resumo.py",
    "max_length": 2048,
    "epochs": 2,
    "lr": 1e-4,
    "seed": 42,
    "exige_confirmar": True,
}

if __name__ == "__main__":
    executar_finetune_resumo(PONTO)
