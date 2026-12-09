"""Runner para revalidação e auditoria dos 26.510 casos de MATCH_PARCIAL."""

import argparse
import logging
from valida_parser_documento.revalidador import executar_revalidacao

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Auditoria e revalidação de casos residuais de MATCH_PARCIAL.")
    parser.add_argument("--modo", choices=["dict", "list", "ataque"], default="dict", help="Estratégia de revalidação")
    parser.add_argument("--limite", type=int, default=None, help="Limite de arquivos a revalidar")
    parser.add_argument("--somente-fft", action="store_true", help="Filtra apenas casos com padrão (F,F,T)")

    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

    executar_revalidacao(
        modo=args.modo,
        limite=args.limite,
        somente_fft=args.somente_fft,
    )
