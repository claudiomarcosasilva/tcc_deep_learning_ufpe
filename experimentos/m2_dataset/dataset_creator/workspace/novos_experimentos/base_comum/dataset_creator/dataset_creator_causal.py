#!/usr/bin/env python3
"""Processador de buckets pré-processados para Modelos Causais Genéricos (S5-nano / SLMs).

Suporta qualquer tokenizador HuggingFace causal (S5-nano, Llama, Mistral, Gemma, Phi, etc.),
detectando automaticamente `eos_token_id`, `pad_token_id` e opcionalmente `--adicionar-bos`.
Consome o cache canônico de profiling (`corpus_deduplicado/`), seleciona o perfil causal
compatível com `--max-length`, constrói buckets estratificados/por_classe/por_dificuldade
e persiste em formato binário `np.memmap` (`.bin` + `.len` + `.meta.json`) ou `.arrow`.

Exemplo (passe integral no Neuron — SLM causal 2048 tokens):
    python3 novos_experimentos/base_comum/dataset_creator/dataset_creator_causal.py \
      --tokenizador <CAMINHO_OU_ID_TOKENIZADOR_SLM> \
      --pasta-profiling /srv/refator/trabalho_tcc_deep/resumo_experimentos/base_comum/adaptacao/corpus_dapt/corpus_deduplicado \
      --origem-jsons /datasets/dados_experimentos/json_deduplicado \
      --saida /srv/refator/trabalho_tcc_deep/resumo_experimentos/base_comum/dataset_creator/buckets_causal_2k \
      --num-documentos 0 --fase dapt --organizacao mista_adaptativa \
      --num-buckets 8 --max-length 2048 --tolerancia-sobra 0.12 --confirmar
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

CONFIG_CAUSAL_GENERICO = ConfigArquitetura(
    nome="causal_generico",
    titulo="Dataset Creator Causal Genérico (S5-nano / SLMs)",
    eh_mlm=False,
    max_length_padrao=2048,
    stride_padrao=0,
    tolerancia_sobra_padrao=0.12,
    tolerancia_spillover_padrao=0.03,
    campo_tokens_perfil="tokens_estimados_clm",
    adicionar_bos_padrao=False,
)


def main() -> None:
    parser = construir_parser_padrao(CONFIG_CAUSAL_GENERICO)
    args = parser.parse_args()
    executar_dataset_creator(args=args, cfg=CONFIG_CAUSAL_GENERICO)


if __name__ == "__main__":
    main()
