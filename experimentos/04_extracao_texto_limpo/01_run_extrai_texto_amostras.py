"""Runner para extração de texto limpo e segmentação básica a partir de documentos HTML."""

import argparse
import json
import logging
from pathlib import Path
from configurador.paths import DIR_AMOSTRAS, DIR_CORPUS_PROCESSADO, DIR_DOCUMENTOS, garantir_diretorios
from parsers.html_limpeza import extrair_secoes_basicas, extrair_texto_limpo_html

logger = logging.getLogger("exp.extracao_texto")

def main():
    parser = argparse.ArgumentParser(description="Extração de texto limpo a partir de documentos HTML.")
    parser.add_argument("--origem", choices=["amostra", "todos"], default="amostra", help="Origem dos documentos")
    parser.add_argument("--limite", type=int, default=50, help="Quantidade máxima de documentos a extrair")
    parser.add_argument("--salvar-secoes", action="store_true", help="Salva seções identificadas em JSON")

    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

    dir_saida = DIR_CORPUS_PROCESSADO / "textos_limpos"
    garantir_diretorios(dir_saida)

    if args.origem == "amostra":
        arquivos = list(DIR_AMOSTRAS.rglob("*.txt")) + list(DIR_AMOSTRAS.rglob("*.html"))
    else:
        arquivos = list(DIR_DOCUMENTOS.glob("*.txt")) + list(DIR_DOCUMENTOS.glob("*.html"))

    if args.limite:
        arquivos = arquivos[:args.limite]

    logger.info("Iniciando extração de texto limpo para %d arquivos...", len(arquivos))
    processados = 0

    for arq in arquivos:
        try:
            html = arq.read_text(encoding="utf-8", errors="replace")
            texto_limpo = extrair_texto_limpo_html(html)

            # Salva texto limpo em .txt
            saida_txt = dir_saida / f"{arq.stem}.txt"
            saida_txt.write_text(texto_limpo, encoding="utf-8")

            if args.salvar_secoes:
                secoes = extrair_secoes_basicas(texto_limpo)
                saida_json = dir_saida / f"{arq.stem}_secoes.json"
                saida_json.write_text(json.dumps(secoes, indent=2, ensure_ascii=False), encoding="utf-8")

            processados += 1
        except Exception as exc:
            logger.error("Erro extraindo %s: %s", arq.name, exc)

    logger.info("Extração concluída: %d textos gravados em %s", processados, dir_saida)

if __name__ == "__main__":
    main()
