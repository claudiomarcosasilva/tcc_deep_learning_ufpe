"""Pacote de parsers do projeto trabalho_tcc_deep."""

from parsers.parser_pje import (
    PjeParser,
    montar_payload_pesquisa,
    extrair_resultados_pesquisa,
    aplicar_mascara_cnj,
)
from parsers.parser_documentos import parse_detalhe_processo
from parsers.html_limpeza import extrair_texto_limpo_html, extrair_secoes_basicas

__all__ = [
    "PjeParser",
    "montar_payload_pesquisa",
    "extrair_resultados_pesquisa",
    "aplicar_mascara_cnj",
    "parse_detalhe_processo",
    "extrair_texto_limpo_html",
    "extrair_secoes_basicas",
]
