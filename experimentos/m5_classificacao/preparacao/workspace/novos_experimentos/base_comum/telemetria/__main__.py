#!/usr/bin/env python3
"""Valida um experiment_report.json já gravado."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from .manifesto import validar_relatorio
from .erros import RelatorioInvalido


def main(argv: list[str]) -> int:
    if len(argv) != 3 or argv[1] != "validar":
        print("uso: python -m telemetria validar experiment_report.json", file=sys.stderr)
        return 2
    dados = json.loads(Path(argv[2]).read_text(encoding="utf-8"))
    try:
        validar_relatorio(dados)
    except RelatorioInvalido as erro:
        print(erro, file=sys.stderr)
        return 1
    print("valido")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
