"""Leitura e escrita de JSONL em fluxo, sem carregar o arquivo inteiro."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterator


def ler_jsonl(caminho: Path) -> Iterator[dict]:
    with caminho.open(encoding="utf-8") as handle:
        for linha in handle:
            linha = linha.strip()
            if linha:
                yield json.loads(linha)


def escrever_jsonl(caminho: Path, registros: Iterator[dict]) -> int:
    caminho.parent.mkdir(parents=True, exist_ok=True)
    total = 0
    with caminho.open("w", encoding="utf-8") as handle:
        for registro in registros:
            handle.write(json.dumps(registro, ensure_ascii=False) + "\n")
            total += 1
    return total
