"""Split estável por processo.

Os 20 dígitos do CNJ colocam o ano nas posições 9 a 12. Um resto sobre os
primeiros 12 dígitos cai sempre no mesmo balde para processos de 2020 a 2029.
O corte usa o hash SHA-256 do número do processo, o mesmo para todas as peças
daquele processo.
"""

from __future__ import annotations

import hashlib


def split_por_processo(ident: str) -> str:
    digitos = "".join(ch for ch in ident if ch.isdigit())
    chave = digitos[:20] if len(digitos) >= 20 else ident
    valor = int(hashlib.sha256(chave.encode()).hexdigest()[:8], 16) % 100
    if valor < 80:
        return "train"
    if valor < 90:
        return "validation"
    return "test"
