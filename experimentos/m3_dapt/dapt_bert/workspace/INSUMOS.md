# Insumos — `m3_dapt/dapt_bert`

O código deste workspace roda isolado. Para chegar aos números originais, estes insumos precisam existir na máquina alvo. Caminhos com `$TCC_REPO` são relativos à raiz deste workspace. Para usar outro lugar, passe o argumento indicado.

| Insumo | Quem produz | Argumento |
|---|---|---|
| `resumo_experimentos/base_comum/tokenizer/vocab_stjiris` (e `vocab_bertimbau_large`) | `m2_vocabulario/tokenizer` (BC-03) | `--tokenizador`, `--modelo` |
| `resumo_experimentos/base_comum/tokenizer/tokenizadores/stj_iris/original` | `m2_vocabulario/tokenizer` | `--tokenizador-base` |
| Buckets `cache_bert_mlm_dapt_adaptativa` / `buckets_stj_mlm_adaptativo` | `m2_dataset/dataset_creator` (`dataset_creator_bert_mlm.py`) | `--dataset` |
| Pasta de checkpoint com espaço em disco | Máquina de treino (`/volume/sdb1/checkpoints_tcc`) | `--cache-checkpoint` |

## Resultado original para conferir

- [`transf_estatisticas/m3_dapt/dapt_bert/`](../../../../transf_estatisticas/m3_dapt/dapt_bert/)
- Semente padrão dos scripts: `42`. A telemetria grava hardware, versões e hash do commit em cada corrida.

## Ordem entre experimentos

`m2_vocabulario/tokenizer` → `m2_dataset/dataset_creator` → `m3_dapt/dapt_bert` → `m4_tapt/tapt_classificacao` → `m5_*` (datasets, depois finetune) → `m6_orquestracao/pipeline`. Cada workspace roda sozinho se os insumos acima já existirem.
