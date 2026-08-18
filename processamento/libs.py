"""Utilitários leves de processamento (categorização por nome de arquivo)."""

from __future__ import annotations

import re
from pathlib import Path

# Mesma regra do index_filenames / cli_perfil_estrutura:
# última ocorrência de ..._(Tipo).txt no basename.
_TIPO_FILE_RE = re.compile(r"_\(([^()/\\]+)\)\.txt$", re.IGNORECASE)


def categorizar_nome_arquivo(nome_arquivo: str) -> str:
    """
    Extrai a categoria do documento a partir do nome do arquivo.

    Algoritmo (igual ao ``inferir_tipo`` / CLI de profiling):
    pega a **última** ocorrência de ``_(Tipo).txt`` no basename.

    Exemplos
    --------
    >>> categorizar_nome_arquivo(
    ...     '00008077120034036183008ID:_345843820_-_2024-11-18_13:43:16.694_-_Ato_Ordinatório_(Certidão).txt'
    ... )
    'Certidão'
    >>> categorizar_nome_arquivo('foo_-_Despacho_(Despacho).txt')
    'Despacho'
    >>> categorizar_nome_arquivo('sem_tipo.txt')
    'desconhecido'
    """
    base = Path(nome_arquivo).name
    matches = _TIPO_FILE_RE.findall(base)
    if not matches:
        return "desconhecido"

    tipo = matches[-1].strip()
    if not tipo or "(" in tipo or ")" in tipo:
        return "desconhecido"
    return tipo
