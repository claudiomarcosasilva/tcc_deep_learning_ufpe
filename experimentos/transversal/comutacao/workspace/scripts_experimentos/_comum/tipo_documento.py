"""Tipo documental pelo último parêntese do nome do arquivo PJe.

`libs.separadores.trata_tipo_arquivo` usa o primeiro parêntese. Títulos como
`Expedição de requisição (retificação) (Ato Ordinatório)` viram `_retificacao`.
A classe canônica está no último parêntese.
"""

from __future__ import annotations

import re
import unicodedata


_NAO_ALNUM = re.compile(r"[^a-z0-9]+")

# Prefixos mais longos primeiro. A chave é o slug sem acento.
_FAMILIAS: tuple[tuple[str, str], ...] = (
    ("sentencatipo", "sentenca"),
    ("sentenca", "sentenca"),
    ("acordao", "acordao"),
    ("voto", "acordao"),
    ("decisaomonocratica", "acordao"),
    ("decisao", "decisao"),
    ("despacho", "despacho"),
    ("atoordinatorio", "ato"),
    ("atodeimpulso", "ato"),
    ("certidao", "certidao"),
    ("intimacao", "intimacao"),
    ("termodeaudiencia", "audiencia"),
    ("planilha", "calculo"),
    ("informacaodeirregularidade", "calculo"),
)


def slug(texto: str) -> str:
    base = unicodedata.normalize("NFKD", texto)
    base = "".join(ch for ch in base if not unicodedata.combining(ch))
    base = base.lower().replace(" ", "_")
    return _NAO_ALNUM.sub("", base)


def tipo_canonico(nome: str) -> str:
    partes = nome.split("(")
    miolo = partes[-1].split(")")[0] if len(partes) > 1 else ""
    miolo = miolo.strip()
    if len(miolo) < 2:
        return "_sem_cat"
    return "_" + slug(miolo)


def tipo_primeiro_parentese(nome: str) -> str:
    partes = nome.split("(")
    miolo = partes[1].split(")")[0] if len(partes) > 1 else ""
    miolo = miolo.strip()
    if len(miolo) < 2:
        return "_sem_cat"
    return "_" + slug(miolo)


def familia(tipo: str) -> str:
    chave = tipo[1:] if tipo.startswith("_") else tipo
    for prefixo, nome in _FAMILIAS:
        if chave.startswith(prefixo):
            return nome
    return "outros"
