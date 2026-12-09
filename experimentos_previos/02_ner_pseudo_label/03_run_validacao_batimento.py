"""Runner para validação e batimento parser vs pseudo-label Base64."""

import argparse
import json
import logging
from pathlib import Path
from configurador.paths import (
    DIR_DOCUMENTOS,
    DIR_PSEUDO_LABEL,
    DIR_VALIDA_CONSOLIDADO,
    DIR_VALIDA_FALHA,
    DIR_VALIDA_OK,
    garantir_diretorios,
)
from valida_parser_documento.checa_label import parse_pje_generic
from valida_parser_documento.checa_match import validar_parser_com_label

logger = logging.getLogger("exp.validacao_batimento")

def possui_dados_no_polo(documento_json: dict) -> bool:
    data_polo = documento_json.get("data-polo")
    if not data_polo or not isinstance(data_polo, dict):
        return False
    for _, valor in data_polo.items():
        if isinstance(valor, str) and len(valor.strip()) > 0:
            return True
        elif isinstance(valor, list) and len(valor) > 0:
            return True
        elif isinstance(valor, dict) and len(valor) > 0:
            return True
    return False

def main():
    parser = argparse.ArgumentParser(description="Batimento de Ground Truth: Parser regex vs Pseudo-labels Base64.")
    parser.add_argument("--limite", type=int, default=None, help="Limite de arquivos a testar")
    parser.add_argument("--gravar-detalhe", action="store_true", help="Salva splits em ok/ e falha/")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    garantir_diretorios(DIR_VALIDA_OK, DIR_VALIDA_FALHA, DIR_VALIDA_CONSOLIDADO)

    if not DIR_PSEUDO_LABEL.is_dir():
        logger.error("Diretório %s não encontrado.", DIR_PSEUDO_LABEL)
        return

    arquivos = sorted([f for f in DIR_PSEUDO_LABEL.iterdir() if f.name.endswith(".json")])
    if args.limite:
        arquivos = arquivos[:args.limite]

    logger.info("Iniciando batimento em %d arquivos...", len(arquivos))
    stats = {"match_total": 0, "match_parcial": 0, "sem_match": 0, "ignorados": 0}

    for arq_json in arquivos:
        try:
            json_data = json.loads(arq_json.read_text(encoding="utf-8"))
            if not possui_dados_no_polo(json_data):
                stats["ignorados"] += 1
                continue

            pfile = json_data.get("nome", arq_json.name.replace(".json", ""))
            caminho_html = DIR_DOCUMENTOS / pfile
            if not caminho_html.is_file():
                continue

            html = caminho_html.read_text(encoding="utf-8", errors="replace")
            processo = pfile.split("ID")[0] if "ID" in pfile else pfile[:20]
            respo = parse_pje_generic(html, processo, pfile)
            meta = respo.get("metadata", {})

            resultado = validar_parser_com_label(meta, json_data)
            status_match = resultado.get("status")

            if status_match == "MATCH_TOTAL":
                stats["match_total"] += 1
                if args.gravar_detalhe:
                    (DIR_VALIDA_OK / arq_json.name).write_text(json.dumps(resultado, indent=2, ensure_ascii=False))
            elif status_match == "MATCH_PARCIAL":
                stats["match_parcial"] += 1
                if args.gravar_detalhe:
                    (DIR_VALIDA_OK / arq_json.name).write_text(json.dumps(resultado, indent=2, ensure_ascii=False))
            else:
                stats["sem_match"] += 1
                if args.gravar_detalhe:
                    (DIR_VALIDA_FALHA / arq_json.name).write_text(json.dumps(resultado, indent=2, ensure_ascii=False))

        except Exception as exc:
            logger.error("Erro no batimento de %s: %s", arq_json.name, exc)

    logger.info("Batimento concluído: %s", stats)

if __name__ == "__main__":
    main()
