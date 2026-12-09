#!/usr/bin/env python3
"""RES-02. QLoRA do resumo no Qwen2.5-1.5B-Instruct.

Perda só nos tokens do resumo. Sequência 2048, nf4, batch 1, acúmulo 16.
O alvo é a ementa ou o tópico síntese. O corpo já vem cortado pelo segmentador.
Pegasus e LongT5 permanecem o nome da proposta; nesta placa o contrato treina aqui.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(1, str(Path(__file__).resolve().parents[2] / "base_comum"))

from protocolo import executar_finetune_resumo  # noqa: E402

PONTO = {
    "id": "RES-02",
    "nome": "QLoRA Qwen 1.5B",
    "grupo": "resumo",
    "hipotese": "O Qwen 1.5B em QLoRA supera o piso das três primeiras frases no alvo prata.",
    "modelo": "Qwen/Qwen2.5-1.5B-Instruct",
    "script": "resumo/02_treino_qlora_resumo.py",
    "max_length": 2048,
    "epochs": 2,
    "lr": 1e-4,
    "seed": 42,
}

if __name__ == "__main__":
    executar_finetune_resumo(PONTO)
