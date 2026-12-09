"""Latência com batch 1. O aquecimento fica de fora da conta."""

from __future__ import annotations

import math
import time
from pathlib import Path


def percentil(valores: list[float], probabilidade: float) -> float:
    """Percentil linear (tipo 7). `probabilidade` em [0, 1]."""

    if not valores:
        raise ValueError("Percentil sem amostra.")
    ordenado = sorted(valores)
    if len(ordenado) == 1:
        return ordenado[0]
    posicao = (len(ordenado) - 1) * probabilidade
    baixo = math.floor(posicao)
    alto = math.ceil(posicao)
    peso = posicao - baixo
    return ordenado[baixo] * (1.0 - peso) + ordenado[alto] * peso


def medir_latencia(prever, documentos: list, *, aquecimento: int = 1) -> dict:
    """Chama `prever` uma vez por documento e devolve p50, p95, p99 e docs/s.

    `batch_size_eval` fica em 1. As primeiras chamadas, até `aquecimento`,
    não entram na conta. O coletor de lixo permanece ligado: a latência de
    produção inclui essa pausa.
    """

    if not documentos:
        raise ValueError("A amostra de inferência está vazia.")
    aquecer = min(aquecimento, max(len(documentos) - 1, 0))
    for documento in documentos[:aquecer]:
        prever(documento)
    duracoes_ms = []
    inicio_total = time.perf_counter()
    for documento in documentos[aquecer:]:
        inicio = time.perf_counter()
        prever(documento)
        duracoes_ms.append((time.perf_counter() - inicio) * 1000.0)
    decorrido = time.perf_counter() - inicio_total
    return {
        "batch_size_eval": 1,
        "latency_p50_ms": percentil(duracoes_ms, 0.50),
        "latency_p95_ms": percentil(duracoes_ms, 0.95),
        "latency_p99_ms": percentil(duracoes_ms, 0.99),
        "throughput_docs_per_sec": len(duracoes_ms) / decorrido if decorrido > 0 else 0.0,
    }


def tamanho_mb(caminho: Path) -> float:
    caminho = Path(caminho)
    if caminho.is_file():
        return caminho.stat().st_size / (1024.0 ** 2)
    total = 0
    for item in caminho.rglob("*"):
        if item.is_file():
            total += item.stat().st_size
    return total / (1024.0 ** 2)


def contar_parametros(modelo) -> tuple[int, int]:
    total = 0
    treinaveis = 0
    for parametro in modelo.parameters():
        quantidade = int(parametro.numel())
        total += quantidade
        if parametro.requires_grad:
            treinaveis += quantidade
    return total, treinaveis
