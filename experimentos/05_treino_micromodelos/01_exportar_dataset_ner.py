"""Runner para exportar dataset anotado de NER com divisão de treino/validação em formato HuggingFace JSONL."""

import argparse
import json
import logging
import random
from pathlib import Path
from configurador.paths import DIR_CORPUS_PROCESSADO, DIR_PSEUDO_LABEL, garantir_diretorios
from dataset.corpus_item import CorpusItem
from dataset.exportador_ner import exportar_corpus_item_para_hf_json

logger = logging.getLogger("exp.export_ner")

def main():
    parser = argparse.ArgumentParser(description="Exportação de Dataset NER para treino de micro-modelos.")
    parser.add_argument("--limite", type=int, default=500, help="Limite de documentos anotados")
    parser.add_argument("--split-val", type=float, default=0.2, help="Proporção do conjunto de validação")
    parser.add_argument("--seed", type=int, default=42, help="Seed para reproducibilidade")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    random.seed(args.seed)

    dir_saida = DIR_CORPUS_PROCESSADO / "datasets_treino" / "ner"
    garantir_diretorios(dir_saida)

    if not DIR_PSEUDO_LABEL.is_dir():
        logger.error("Diretório %s não encontrado.", DIR_PSEUDO_LABEL)
        return

    arquivos_labels = sorted(list(DIR_PSEUDO_LABEL.glob("*.json")))
    if args.limite:
        arquivos_labels = arquivos_labels[:args.limite]

    logger.info("Carregando e alinhando spans para %d documentos...", len(arquivos_labels))
    dataset_records = []

    for arq in arquivos_labels:
        doc_id = arq.stem
        item = CorpusItem.carregar_do_disco(doc_id, extrair_texto=True, inferir_secoes=False)
        if not item:
            continue

        registro_hf = exportar_corpus_item_para_hf_json(item)
        if registro_hf and len(registro_hf.get("spans", [])) > 0:
            dataset_records.append(registro_hf)

    logger.info("Total de documentos com spans válidos: %d", len(dataset_records))

    if not dataset_records:
        logger.warning("Nenhum registro com spans válidos foi gerado.")
        return

    random.shuffle(dataset_records)
    n_val = int(len(dataset_records) * args.split_val)
    val_set = dataset_records[:n_val]
    train_set = dataset_records[n_val:]

    def salvar_jsonl(caminho: Path, lista: list):
        with open(caminho, "w", encoding="utf-8") as f:
            for item in lista:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")

    path_train = dir_saida / "train.jsonl"
    path_val = dir_saida / "val.jsonl"
    salvar_jsonl(path_train, train_set)
    salvar_jsonl(path_val, val_set)

    logger.info("Dataset NER exportado com sucesso:")
    logger.info("  Treino: %d exemplos -> %s", len(train_set), path_train)
    logger.info("  Validação: %d exemplos -> %s", len(val_set), path_val)

if __name__ == "__main__":
    main()
