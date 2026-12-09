"""Caminhos de leitura e gravação nos dois servidores do TCC.

Leitura do acervo: disco local `/datasets` no servidor de treino, NFS somente
leitura no Demiurgo. Gravação de datasets preparados: volume
`/datasets_experimentos/entrada_ner` (356 GB livres em 2026-11-05). Checkpoints
grandes: `/volume/sdb1` no treino, visto como `/mnt2` no Demiurgo.
"""

from __future__ import annotations

import os
import socket
from pathlib import Path


REPO = Path(os.environ.get("TCC_REPO") or Path(__file__).resolve().parents[2])


def _ip_local() -> str:
    try:
        return socket.gethostbyname(socket.gethostname())
    except OSError:
        return ""


def em_servidor_de_treino() -> bool:
    host = socket.gethostname().split(".")[0].lower()
    ip = _ip_local()
    if host.startswith("demiurgo"):
        return False
    if host == "neuron" or host.startswith("neuron"):
        return True
    if ip == "192.168.15.15":
        return True
    return os.path.isdir("/volume/sdb1") and not (REPO / "dados_experimentos").is_dir()


def caminhos() -> dict[str, Path]:
    if em_servidor_de_treino():
        return {
            "acervo": Path("/datasets/dados_experimentos"),
            "datasets": Path("/datasets_experimentos/entrada_ner/datasets_modelos"),
            "checkpoints": Path("/volume/sdb1/checkpoints_tcc"),
            "mini": Path("/datasets/dados_experimentos_mini"),
        }
    return {
        "acervo": REPO / "dados_experimentos",
        "datasets": REPO / "dados_integracao" / "ner_entrada" / "datasets_modelos",
        "checkpoints": Path("/mnt2/checkpoints_tcc"),
        "mini": REPO / "dados_experimentos_mini",
    }
