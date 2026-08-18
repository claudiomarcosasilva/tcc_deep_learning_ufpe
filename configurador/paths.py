"""Configuração centralizada de caminhos do projeto trabalho_tcc_deep.

Detecta dinamicamente a raiz do projeto e mapeia todos os diretórios de dados,
evitando caminhos absolutos fixos ou caminhos relativos frágeis.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

# Raiz do projeto (detectada a partir da localização deste arquivo)
PROJETO_ROOT = Path(
    os.getenv("PJE_DATA_ROOT", str(Path(__file__).resolve().parents[1]))
).resolve()

# Diretórios de Dados Brutos (PJe)
DIR_METADADOS = PROJETO_ROOT / "metadados_processos"
DIR_DOCUMENTOS = PROJETO_ROOT / "documentos_processos"
DIR_PROCESSOS_VAZIOS = PROJETO_ROOT / "processos_vazios"
DIR_MASSAS = PROJETO_ROOT / "massas"

# Diretórios da Frente NER / Pseudo-Labeling / Batimento
DIR_DESCOBERTA = PROJETO_ROOT / "descoberta"
DIR_DESCOBERTA_TEM = DIR_DESCOBERTA / "tem"
DIR_DESCOBERTA_NAO_TEM = DIR_DESCOBERTA / "nao_tem"
DIR_PSEUDO_LABEL = PROJETO_ROOT / "pseudo_label"
DIR_VALIDA_PARSER = PROJETO_ROOT / "valida_parser_documento"
DIR_VALIDA_OK = DIR_VALIDA_PARSER / "ok"
DIR_VALIDA_FALHA = DIR_VALIDA_PARSER / "falha"
DIR_VALIDA_CONSOLIDADO = DIR_VALIDA_PARSER / "consolidado"

# Diretórios de Batimento e Auditoria
DIR_BATIMENTO = PROJETO_ROOT / "batimento_label"
DIR_BATIMENTO_COMPLEMENTO = PROJETO_ROOT / "batimento_label_complemento"
DIR_BATIMENTO_CONTRA = PROJETO_ROOT / "batimento_label_contra"
DIR_BATIMENTO_REVALIDADO = PROJETO_ROOT / "batimento_label_revalidado"
DIR_BATIMENTO_REVALIDADO_ATAQUE = PROJETO_ROOT / "batimento_label_revalidado_ataque"
DIR_BATIMENTO_REVALIDADO_ATAQUE_LIST = PROJETO_ROOT / "batimento_label_revalidado_ataque_list"

# Diretórios de Amostras e Processamento
DIR_AMOSTRAS = PROJETO_ROOT / "amostra_dataset"
DIR_CORPUS_PROCESSADO = PROJETO_ROOT / "corpus_processado"
DIR_RELATORIOS = DIR_CORPUS_PROCESSADO / "relatorios"
DIR_PROFILING_ESTRUTURA = PROJETO_ROOT / "profiling_estrutura"
DIR_TEMP = PROJETO_ROOT / "temp"


def garantir_diretorios(*diretorios: Path) -> None:
    """Cria os diretórios fornecidos se não existirem."""
    for d in diretorios:
        d.mkdir(parents=True, exist_ok=True)


def resolver_caminho(caminho_relativo_ou_absoluto: str | Path) -> Path:
    """Resolve um caminho relativo à raiz do projeto ou retorna o caminho absoluto."""
    p = Path(caminho_relativo_ou_absoluto)
    if p.is_absolute():
        return p
    return (PROJETO_ROOT / p).resolve()


def obter_metadado_path(processo: str) -> Path:
    """Retorna o caminho do arquivo JSON de metadado de um processo."""
    return DIR_METADADOS / f"{processo}.json"


def obter_processo_vazio_path(processo: str) -> Path:
    """Retorna o caminho do arquivo JSON de processo vazio."""
    return DIR_PROCESSOS_VAZIOS / f"{processo}.json"
