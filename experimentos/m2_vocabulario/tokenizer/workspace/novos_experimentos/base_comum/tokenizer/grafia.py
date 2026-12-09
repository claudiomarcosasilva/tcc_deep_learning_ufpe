"""Grafia de superfície e chave tratada, iguais para o cache e para a diferença.

A chave some com caixa e acento. A superfície guarda a palavra como ela
está no texto. O tokenizer cased só encontra a superfície.
"""

from __future__ import annotations

import unicodedata

SECOES = ("cabecalho", "corpo", "assinatura_rodape")
PESOS = {"corpo": 1.5, "cabecalho": 1.0, "assinatura_rodape": 0.5}


def trata_palavra(palavra: str) -> str:
    """Minúsculas, sem acento, só letras e dígitos."""

    base = unicodedata.normalize("NFKD", palavra).lower()
    return "".join(
        caractere
        for caractere in base
        if not unicodedata.combining(caractere) and caractere.isascii() and caractere.isalnum()
    )


def superficie(token: str) -> list[str]:
    """Pedaços de um token do split() que ainda têm caixa e acento."""

    palavras: list[str] = []
    atual: list[str] = []
    for caractere in token:
        if caractere.isdecimal() or unicodedata.category(caractere).startswith("L"):
            atual.append(caractere)
        elif atual:
            palavras.append("".join(atual))
            atual = []
    if atual:
        palavras.append("".join(atual))
    return palavras


def parece_numero(tratada: str) -> bool:
    if not tratada or tratada.isdigit():
        return True
    digitos = sum(caractere.isdigit() for caractere in tratada)
    return len(tratada) >= 8 and digitos / len(tratada) > 0.6
