"""Runner para extração e decodificação de entidades pseudo-NER a partir de descoberta/tem/."""

import argparse
import logging
from pathlib import Path
from configurador.paths import DIR_DESCOBERTA_TEM, DIR_DOCUMENTOS, DIR_PSEUDO_LABEL, garantir_diretorios
from profiling.extrai_pseudo_ner import extrair_e_salvar_entidades

logger = logging.getLogger("exp.pseudo_label")

def main():
    parser = argparse.ArgumentParser(description="Extração de pseudo-labels a partir de descoberta/tem/.")
    parser.add_argument("--limite", type=int, default=None, help="Limite de arquivos a processar")
    parser.add_argument("--forcar", action="store_true", help="Reprocessar arquivos existentes")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    garantir_diretorios(DIR_PSEUDO_LABEL)

    if not DIR_DESCOBERTA_TEM.is_dir():
        logger.error("Diretório %s não encontrado.", DIR_DESCOBERTA_TEM)
        return

    arquivos = sorted([f for f in DIR_DESCOBERTA_TEM.iterdir() if f.name.endswith(".json")])
    if args.limite:
        arquivos = arquivos[:args.limite]

    logger.info("Iniciando extração de pseudo-labels para %d arquivos...", len(arquivos))
    processados = 0

    for arq_json in arquivos:
        nome_doc = arq_json.name.replace(".json", "")
        caminho_saida = DIR_PSEUDO_LABEL / f"{nome_doc}.json"

        if not args.forcar and caminho_saida.is_file():
            continue

        caminho_html = DIR_DOCUMENTOS / nome_doc
        if not caminho_html.is_file():
            continue

        try:
            html = caminho_html.read_text(encoding="utf-8", errors="replace")
            processo = nome_doc.split("ID")[0] if "ID" in nome_doc else nome_doc[:20]
            extrair_e_salvar_entidades(
                html_input=html,
                nome=nome_doc,
                processo=processo,
                pasta_saida=str(DIR_PSEUDO_LABEL),
            )
            processados += 1
        except Exception as exc:
            logger.error("Erro extraindo %s: %s", nome_doc, exc)

    logger.info("Extração concluída: %d arquivos gerados em %s", processados, DIR_PSEUDO_LABEL)

if __name__ == "__main__":
    main()
