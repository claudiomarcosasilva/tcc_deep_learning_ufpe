"""Runner para descoberta de tags com Base64 útil (data-polo / data-mostrar) em documentos HTML."""

import argparse
import json
import logging
import os
from pathlib import Path
from configurador.paths import DIR_DOCUMENTOS, DIR_DESCOBERTA_TEM, DIR_DESCOBERTA_NAO_TEM, garantir_diretorios
from profiling.checa_perfil import cacador_base64_bs4 as cacador_base64_json

logger = logging.getLogger("exp.descoberta")

def main():
    parser = argparse.ArgumentParser(description="Descoberta de Base64 em HTMLs.")
    parser.add_argument("--limite", type=int, default=None, help="Limite de arquivos a processar")
    parser.add_argument("--forcar", action="store_true", help="Reprocessar arquivos existentes")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    garantir_diretorios(DIR_DESCOBERTA_TEM, DIR_DESCOBERTA_NAO_TEM)

    arquivos = [f for f in os.listdir(DIR_DOCUMENTOS) if f.endswith(".txt") or f.endswith(".html")]
    if args.limite:
        arquivos = arquivos[:args.limite]

    logger.info("Iniciando descoberta Base64 em %d arquivos...", len(arquivos))
    stats = {"tem": 0, "nao_tem": 0, "skip": 0}

    for file in arquivos:
        p_tem = DIR_DESCOBERTA_TEM / f"{file}.json"
        p_nao = DIR_DESCOBERTA_NAO_TEM / f"{file}.json"

        if not args.forcar and (p_tem.is_file() or p_nao.is_file()):
            stats["skip"] += 1
            continue

        caminho_doc = DIR_DOCUMENTOS / file
        try:
            html = caminho_doc.read_text(encoding="utf-8", errors="replace")
            processo = file.split("ID")[0] if "ID" in file else file[:20]
            respo = cacador_base64_json(html, nome=file, processo=processo)

            if respo and len(respo) > 0:
                p_tem.write_text(json.dumps(respo, indent=4, ensure_ascii=False), encoding="utf-8")
                stats["tem"] += 1
            else:
                p_nao.write_text(json.dumps(respo, indent=4, ensure_ascii=False), encoding="utf-8")
                stats["nao_tem"] += 1
        except Exception as exc:
            logger.error("Erro no arquivo %s: %s", file, exc)

    logger.info("Descoberta concluída: %s", stats)

if __name__ == "__main__":
    main()
