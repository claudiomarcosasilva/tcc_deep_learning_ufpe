"""Módulo legado mantido para compatibilidade retroativa.

Importa e expõe parse_detalhe_processo de parsers.parser_documentos.
"""

from parsers.parser_documentos import parse_detalhe_processo

__all__ = ["parse_detalhe_processo"]