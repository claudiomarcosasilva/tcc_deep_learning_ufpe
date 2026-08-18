"""Processamento do corpus HTML PJe (profiling, extração, etc.)."""

__all__ = [
    "inferir_tipo",
    "inferir_tipo_path",
    "fingerprint_documento",
    "agregar_por_tipo",
    "descobrir_padroes",
]

from processamento.index_filenames import inferir_tipo, inferir_tipo_path
from processamento.perfil_estrutura import (
    agregar_por_tipo,
    descobrir_padroes,
    fingerprint_documento,
)
