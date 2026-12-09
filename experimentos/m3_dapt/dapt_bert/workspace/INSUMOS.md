# Insumos — `m3_dapt/dapt_bert`

## Variáveis

| variável | papel | neste experimento |
|---|---|---|
| `TCC_ACERVO` | leitura. Exemplo no Neuron: `/datasets/dados_experimentos`. | subpasta: nenhuma (lê o depósito de m2_vocabulario/tokenizer e m2_dataset/dataset_creator) |
| `TCC_DEPOSITO` | gravação em `<fase>/<experimento>/`. Exemplo no Neuron: `/volume/sdb1/tcc` ou `/resumo_experimentos`. | `m3_dapt/dapt_bert` |

Sem `TCC_ACERVO` ou `TCC_DEPOSITO`, o script de dado encerra nomeando a variável que falta.

O código deste workspace roda isolado. Para chegar aos números originais, estes insumos precisam existir na máquina alvo. Caminhos com `$TCC_REPO` são relativos à raiz deste workspace. Para usar outro lugar, passe o argumento indicado.

| Insumo | Quem produz | Argumento |
|---|---|---|
| `resumo_experimentos/base_comum/tokenizer/vocab_stjiris` (e `vocab_bertimbau_large`) | `m2_vocabulario/tokenizer` (BC-03) | `--tokenizador`, `--modelo` |
| `resumo_experimentos/base_comum/tokenizer/tokenizadores/stj_iris/original` | `m2_vocabulario/tokenizer` | `--tokenizador-base` |
| Buckets `cache_bert_mlm_dapt_adaptativa` / `buckets_stj_mlm_adaptativo` | `m2_dataset/dataset_creator` (`dataset_creator_bert_mlm.py`) | `--dataset` |
| Pasta de checkpoint com espaço em disco | Máquina de treino (`/volume/sdb1/checkpoints_tcc`) | `--cache-checkpoint` |

## Resultado original para conferir

- [`estatisticas/m3_dapt/dapt_bert/`](../../../../estatisticas/m3_dapt/dapt_bert/)
- Semente padrão dos scripts: `42`. A telemetria grava hardware, versões e hash do commit em cada corrida.

## Ordem entre experimentos

`m2_vocabulario/tokenizer` → `m2_dataset/dataset_creator` → `m3_dapt/dapt_bert` → `m4_tapt/tapt_classificacao` → `m5_*` (datasets, depois finetune) → `m6_orquestracao/pipeline`. Cada workspace roda sozinho se os insumos acima já existirem.
