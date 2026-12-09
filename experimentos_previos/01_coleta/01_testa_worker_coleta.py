"""Runner para testar a execução de um worker de coleta com parâmetros controlados."""

import argparse
import logging
from cargas.worker import executar_worker_coleta

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Teste de Worker de Coleta PJe.")
    parser.add_argument("--limite", type=int, default=5, help="Quantidade de processos a testar")
    parser.add_argument("--proxy", type=str, default="socks5h://192.168.15.15:1090", help="Proxy SOCKS5")
    parser.add_argument("--massa", type=str, default="filtro", help="Nome da massa")
    parser.add_argument("--slice-start", type=int, default=0, help="Início do slice")
    parser.add_argument("--slice-end", type=int, default=100, help="Fim do slice")

    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

    executar_worker_coleta(
        worker_id=99,
        slice_inicio=args.slice_start,
        slice_fim=args.slice_end,
        proxy_url=args.proxy,
        massa_nome=args.massa,
        limite=args.limite,
    )
