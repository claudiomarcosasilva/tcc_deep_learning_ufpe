#!/usr/bin/env python3
"""Processador de buckets pré-processados para Encoder BERT / STJ-IRIS / BERTimbau (MLM).

Consome o cache canônico de profiling (`corpus_deduplicado/`: `protocolo.json`,
`profiling_corpus.jsonl`, `perfil_classes.json` e `bert_profiling.json`), aplica a
receita de balanceamento inter-classe/intra-classe e estratificação em buckets,
empacota janelas `[CLS] ... [SEP]` com tolerância de sobra e spillover, e grava
os shards binários `np.memmap` (`.bin` + `.len` + `.meta.json`) ou PyArrow (`.arrow`)
compatíveis com WWM e Dynamic Masking (RoBERTa) no `dataset_loader` posterior.

Exemplo (passe integral no Neuron — DAPT mista adaptativa em 8 buckets):
    python3 novos_experimentos/base_comum/dataset_creator/dataset_creator_bert_mlm.py \
      --tokenizador /srv/refator/trabalho_tcc_deep/resumo_experimentos/base_comum/tokenizer/vocab_stjiris \
      --pasta-profiling /srv/refator/trabalho_tcc_deep/resumo_experimentos/base_comum/adaptacao/corpus_dapt/corpus_deduplicado \
      --origem-jsons /datasets/dados_experimentos/json_deduplicado \
      --saida /srv/refator/trabalho_tcc_deep/resumo_experimentos/base_comum/dataset_creator/cache_bert_mlm_dapt_adaptativa \
      --num-documentos 0 --fase dapt --organizacao mista_adaptativa \
      --num-buckets 8 --max-length 512 --tolerancia-sobra 0.15 --confirmar
"""

from __future__ import annotations

import sys
from pathlib import Path

_AQUI = Path(__file__).resolve().parent
if str(_AQUI) not in sys.path:
    sys.path.insert(0, str(_AQUI))

from _motor_buckets_dataset import (  # noqa: E402
    ConfigArquitetura,
    construir_parser_padrao,
    executar_dataset_creator,
)

CONFIG_BERT_MLM = ConfigArquitetura(
    nome="bert_mlm",
    titulo="Dataset Creator BERT / STJ-IRIS / BERTimbau (MLM)",
    eh_mlm=True,
    max_length_padrao=512,
    stride_padrao=64,
    tolerancia_sobra_padrao=0.15,
    tolerancia_spillover_padrao=0.03,
    campo_tokens_perfil="tokens_estimados_mlm",
    adicionar_bos_padrao=False,
)


def main() -> None:
    parser = construir_parser_padrao(CONFIG_BERT_MLM)
    args = parser.parse_args()
    executar_dataset_creator(args=args, cfg=CONFIG_BERT_MLM)


if __name__ == "__main__":
    main()
