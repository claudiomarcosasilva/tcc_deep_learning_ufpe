#!/usr/bin/env python3
"""Processador de buckets pré-processados para Decoder Qwen (CLM — 8k / 16k).

Consome o cache canônico de profiling (`corpus_deduplicado/`: `protocolo.json`,
`profiling_corpus.jsonl`, `perfil_classes.json` e `qwen_causal1_profiling.json`
ou `qwen_causal2_profiling.json` conforme `--max-length`), aplica a receita de
balanceamento e estratificação em buckets, empacota janelas causais separadas por
EOS (`<|endoftext|>`) sem `[CLS]`, respeitando tolerância de sobra e spillover,
e grava os buckets em `np.memmap` (`.bin` + `.len` + `.meta.json`) ou `.arrow`.

Exemplo (passe integral no Neuron — Qwen 8k em 8 buckets):
    python3 novos_experimentos/base_comum/dataset_creator/dataset_creator_qwen_clm.py \
      --tokenizador Qwen/Qwen2.5-1.5B-Instruct \
      --pasta-profiling /srv/refator/trabalho_tcc_deep/resumo_experimentos/base_comum/adaptacao/corpus_dapt/corpus_deduplicado \
      --origem-jsons /datasets/dados_experimentos/json_deduplicado \
      --saida /srv/refator/trabalho_tcc_deep/resumo_experimentos/base_comum/dataset_creator/buckets_qwen_clm_8k \
      --num-documentos 0 --fase dapt --organizacao mista_adaptativa \
      --num-buckets 8 --max-length 8192 --tolerancia-sobra 0.10 --confirmar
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

CONFIG_QWEN_CLM = ConfigArquitetura(
    nome="qwen_clm",
    titulo="Dataset Creator Qwen (CLM — 8k / 16k)",
    eh_mlm=False,
    max_length_padrao=8192,
    stride_padrao=0,
    tolerancia_sobra_padrao=0.10,
    tolerancia_spillover_padrao=0.03,
    campo_tokens_perfil="tokens_estimados_clm",
    adicionar_bos_padrao=False,
)


def main() -> None:
    parser = construir_parser_padrao(CONFIG_QWEN_CLM)
    args = parser.parse_args()
    executar_dataset_creator(args=args, cfg=CONFIG_QWEN_CLM)


if __name__ == "__main__":
    main()
