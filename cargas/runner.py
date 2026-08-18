"""Orquestrador multi-processo para execução paralela de workers de coleta PJe."""

from __future__ import annotations

import argparse
import logging
from multiprocessing import Process
from typing import List, Optional

from cargas.worker import carregar_massa_padrao, executar_worker_coleta

logger = logging.getLogger("cargas.runner")


def rodar_multi_workers(
    num_workers: int = 4,
    proxy_base: str = "socks5h://192.168.15.15",
    porta_inicio: int = 1081,
    massa_nome: str = "filtro",
    limite_por_worker: Optional[int] = None,
    delay: float = 1.0,
) -> None:
    """Divide a massa de processos e dispara múltiplos workers em processos separados."""
    massa = carregar_massa_padrao(massa_nome)
    total = len(massa)
    tamanho_fatia = total // num_workers

    processos: List[Process] = []

    logger.info(
        "Iniciando orquestrador: %d workers para %d processos da massa '%s'",
        num_workers,
        total,
        massa_nome,
    )

    for i in range(num_workers):
        slice_inicio = i * tamanho_fatia
        slice_fim = (i + 1) * tamanho_fatia if i < num_workers - 1 else total
        porta = porta_inicio + i
        proxy_url = f"{proxy_base}:{porta}" if proxy_base else None

        p = Process(
            target=executar_worker_coleta,
            kwargs={
                "worker_id": i + 1,
                "slice_inicio": slice_inicio,
                "slice_fim": slice_fim,
                "proxy_url": proxy_url,
                "massa_nome": massa_nome,
                "limite": limite_por_worker,
                "delay": delay,
            },
        )
        processos.append(p)
        p.start()

    for p in processos:
        p.join()

    logger.info("Todos os %d workers finalizaram a execução.", num_workers)


def main() -> None:
    parser = argparse.ArgumentParser(description="Orquestrador Multi-Worker PJe.")
    parser.add_argument("--num-workers", type=int, default=4, help="Número de workers paralelos")
    parser.add_argument("--proxy-base", type=str, default="socks5h://192.168.15.15", help="Host base do proxy SOCKS5")
    parser.add_argument("--port-start", type=int, default=1081, help="Porta inicial do pool de proxies")
    parser.add_argument("--massa", type=str, default="filtro", help="Nome da massa (filtro, base_1, base_2)")
    parser.add_argument("--limite", type=int, default=None, help="Limite de processos por worker (para testes)")
    parser.add_argument("--delay", type=float, default=1.0, help="Delay entre requisições (s)")

    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")

    rodar_multi_workers(
        num_workers=args.num_workers,
        proxy_base=args.proxy_base,
        porta_inicio=args.port_start,
        massa_nome=args.massa,
        limite_por_worker=args.limite,
        delay=args.delay,
    )


if __name__ == "__main__":
    main()
