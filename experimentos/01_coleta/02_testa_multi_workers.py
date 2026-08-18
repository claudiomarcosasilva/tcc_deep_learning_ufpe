"""Runner para testar o orquestrador multi-processo de coleta com limites baixos."""

import argparse
import logging
from cargas.runner import rodar_multi_workers

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Teste Multi-Worker Coleta PJe.")
    parser.add_argument("--num-workers", type=int, default=2, help="Número de workers")
    parser.add_argument("--limite", type=int, default=2, help="Limite de processos por worker")
    parser.add_argument("--massa", type=str, default="filtro", help="Nome da massa")

    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

    rodar_multi_workers(
        num_workers=args.num_workers,
        massa_nome=args.massa,
        limite_por_worker=args.limite,
    )
