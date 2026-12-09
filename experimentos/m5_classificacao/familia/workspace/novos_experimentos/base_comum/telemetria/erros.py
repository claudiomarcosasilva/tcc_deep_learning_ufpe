"""Erro de relatório que não pode ser gravado."""

from __future__ import annotations


class RelatorioInvalido(ValueError):
    """O manifesto fere o schema ou traz um número que a medição não sustenta."""

    def __init__(self, problemas: str | list[str]):
        if isinstance(problemas, str):
            problemas = [problemas]
        self.problemas = list(problemas)
        texto = "\n".join(self.problemas)
        super().__init__(texto)
