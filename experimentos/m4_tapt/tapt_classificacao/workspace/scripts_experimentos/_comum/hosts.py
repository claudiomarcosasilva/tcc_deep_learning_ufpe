"""Caminhos de leitura e gravação do TCC.

`acervo()` lê a variável TCC_ACERVO.
`deposito(fase, experimento)` lê TCC_DEPOSITO/<fase>/<experimento>.
Sem a variável, a função encerra nomeando a que falta.

Não há escolha de disco por hostname, IP ou existência de volume.
A recusa de treino no Demiurgo (hostname demiurgo ou IP 192.168.15.27)
permanece em `protocolo.py`.
"""

from __future__ import annotations

import os
from pathlib import Path

REPO = Path(os.environ.get("TCC_REPO") or Path(__file__).resolve().parents[2])

FASES = frozenset(
    {
        "m2_vocabulario",
        "m2_dataset",
        "m3_dapt",
        "m4_tapt",
        "m5_ner",
        "m5_classificacao",
        "m5_segmentacao",
        "m5_resumo",
        "m6_orquestracao",
        "transversal",
    }
)


def _exigir(nome: str) -> Path:
    valor = os.environ.get(nome, "").strip()
    if not valor:
        raise SystemExit(f"Defina a variável {nome}.")
    return Path(valor)


def acervo(*partes: str) -> Path:
    """Pasta de leitura. Partes extras são subpastas fixas do acervo."""
    base = _exigir("TCC_ACERVO")
    return base.joinpath(*partes) if partes else base


def raiz_deposito() -> Path:
    """Raiz gravável. O layout interno é <fase>/<experimento>/."""
    return _exigir("TCC_DEPOSITO")


def deposito(fase: str, experimento: str, *partes: str) -> Path:
    """TCC_DEPOSITO/<fase>/<experimento>, com subpastas opcionais."""
    base = raiz_deposito() / fase / experimento
    return base.joinpath(*partes) if partes else base


class _Adiado:
    """Path calculado na primeira leitura, para o import não exigir as variáveis."""

    def __init__(self, fabrica):
        self._fabrica = fabrica
        self._valor = None
        self._pronto = False

    def _resolver(self):
        if not self._pronto:
            self._valor = self._fabrica()
            self._pronto = True
        return self._valor

    def __truediv__(self, outro):
        return _Adiado(lambda: self._resolver() / outro)

    @property
    def parent(self):
        return _Adiado(lambda: self._resolver().parent)

    def __fspath__(self):
        return os.fspath(self._resolver())

    def __str__(self):
        return str(self._resolver())

    def __repr__(self):
        return repr(self._resolver())

    def __getattr__(self, nome):
        return getattr(self._resolver(), nome)


def adiado(fabrica):
    return _Adiado(fabrica)


def deposito_workspace(ancora: Path, *partes: str) -> Path:
    """Depósito do workspace que contém `ancora`.

    No repositório o caminho é experimentos/<fase>/<experimento>/workspace.
    No workspace copiado para outro diretório, passe --saida.
    """
    nomes = Path(ancora).resolve().parts
    for i, nome in enumerate(nomes):
        if nome != "workspace" or i < 2:
            continue
        fase, experimento = nomes[i - 2], nomes[i - 1]
        if fase in FASES:
            return deposito(fase, experimento, *partes)
    if not os.environ.get("TCC_DEPOSITO", "").strip():
        raise SystemExit("Defina a variável TCC_DEPOSITO.")
    raise SystemExit(
        "Passe --saida. O padrão é TCC_DEPOSITO/<fase>/<experimento>."
    )
