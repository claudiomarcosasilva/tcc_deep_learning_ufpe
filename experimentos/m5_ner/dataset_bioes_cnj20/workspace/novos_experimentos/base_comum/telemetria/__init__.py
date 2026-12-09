"""Telemetria do experimento: ambiente, splits, dinâmica, teste e o JSON final.

O relatório é `experiment_report.json`. Ele não substitui o jsonl de retorno.
Rode a partir de `novos_experimentos/base_comum`:

    python3 -m telemetria validar CAMINHO/experiment_report.json
    python3 -m unittest telemetria.test_telemetria
"""

from .ambiente import fixar_semente, hash_commit, ler_pico_vram_mb, perfil_hardware
from .avaliacao import avaliar_sequencias, bloco_sem_sequencia, entidades, transicoes_invalidas
from .benchmark import contar_parametros, medir_latencia, tamanho_mb
from .dataset import perfil_dataset
from .erros import RelatorioInvalido
from .manifesto import (
    ManifestoExperimento,
    callback_trainer,
    etapa_cpt,
    etapa_finetune,
    etapa_finetune_ausente,
    validar_relatorio,
)

__all__ = [
    "ManifestoExperimento",
    "RelatorioInvalido",
    "avaliar_sequencias",
    "bloco_sem_sequencia",
    "callback_trainer",
    "contar_parametros",
    "entidades",
    "etapa_cpt",
    "etapa_finetune",
    "etapa_finetune_ausente",
    "fixar_semente",
    "hash_commit",
    "ler_pico_vram_mb",
    "medir_latencia",
    "perfil_dataset",
    "perfil_hardware",
    "tamanho_mb",
    "transicoes_invalidas",
    "validar_relatorio",
]
