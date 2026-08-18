"""Módulo de profiling estatístico e seleção balanceada de amostras por tipo de peça."""

from __future__ import annotations

import json
import logging
import os
import shutil
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from configurador.paths import (
    DIR_AMOSTRAS,
    DIR_DOCUMENTOS,
    garantir_diretorios,
    PROJETO_ROOT,
)

logger = logging.getLogger("dataset.amostragem")


def extrair_tipo_documento(nome_arquivo: str) -> str:
    """Extrai a classe do documento com base no padrão '_-_' ou '_(' do PJe."""
    nome_limpo = nome_arquivo.replace(".json", "").replace(".txt", "")
    if "_-_" in nome_limpo:
        tipo = nome_limpo.split("_-_")[-1].strip()
        if "_(" in tipo and tipo.endswith(")"):
            return tipo.split("_(")[-1].rstrip(")")
        return tipo
    return "Desconhecido"


def selecionar_amostra_balanceada(
    arquivos_com_tamanho: List[Tuple[str, int]], target_n: int = 220
) -> List[str]:
    """Seleciona uma amostra representativa de tamanho target_n.

    Inclui edge-cases (maiores e menores em bytes) e distribui o restante uniformemente.
    """
    if len(arquivos_com_tamanho) <= target_n:
        return [arq[0] for arq in arquivos_com_tamanho]

    arquivos_ordenados = sorted(arquivos_com_tamanho, key=lambda x: x[1])
    amostras: List[str] = []
    amostras_set = set()

    edge_count = min(10, len(arquivos_ordenados) // 4)
    for i in range(edge_count):
        for idx in (i, -(i + 1)):
            nome = arquivos_ordenados[idx][0]
            if nome not in amostras_set:
                amostras_set.add(nome)
                amostras.append(nome)

    vagas = target_n - len(amostras)
    pool_meio = arquivos_ordenados[edge_count:-edge_count]

    if vagas > 0 and pool_meio:
        passo = len(pool_meio) / vagas
        for i in range(vagas):
            idx = int(i * passo)
            if idx < len(pool_meio):
                nome = pool_meio[idx][0]
                if nome not in amostras_set:
                    amostras_set.add(nome)
                    amostras.append(nome)

    return amostras


def gerar_perfil_amostras(
    dir_origem: Path = DIR_DOCUMENTOS,
    target_por_tipo: int = 220,
) -> Dict[str, Any]:
    """Varre documentos_processos, agrupa por tipo e seleciona amostras balanceadas."""
    dados_agrupados: Dict[str, List[Tuple[str, int]]] = defaultdict(list)

    for arq in dir_origem.iterdir():
        if arq.is_file() and arq.suffix in (".txt", ".html"):
            tipo = extrair_tipo_documento(arq.name)
            dados_agrupados[tipo].append((arq.name, arq.stat().st_size))

    relatorio: Dict[str, Any] = {}
    for tipo, lista in dados_agrupados.items():
        tamanhos = [t for _, t in lista]
        amostras_sel = selecionar_amostra_balanceada(lista, target_n=target_por_tipo)
        relatorio[tipo] = {
            "total_documentos": len(lista),
            "tamanho_min_bytes": min(tamanhos),
            "tamanho_max_bytes": max(tamanhos),
            "tamanho_medio_bytes": sum(tamanhos) / len(tamanhos),
            "total_amostras_selecionadas": len(amostras_sel),
            "amostras": amostras_sel,
        }

    return relatorio


def materializar_micro_dataset(
    perfil: Dict[str, Any],
    dir_origem: Path = DIR_DOCUMENTOS,
    dir_destino: Path = DIR_AMOSTRAS,
) -> int:
    """Copia os arquivos selecionados para o diretório de micro-dataset organizado por tipo."""
    garantir_diretorios(dir_destino)
    copiados = 0

    for tipo, dados in perfil.items():
        pasta_tipo = dir_destino / tipo.replace(" ", "_").replace("/", "_")
        garantir_diretorios(pasta_tipo)

        for nome_arq in dados.get("amostras", []):
            origem = dir_origem / nome_arq
            destino = pasta_tipo / nome_arq
            if origem.is_file() and not destino.is_file():
                shutil.copy2(origem, destino)
                copiados += 1

    logger.info("Materialização concluída: %d arquivos copiados para %s", copiados, dir_destino)
    return copiados
