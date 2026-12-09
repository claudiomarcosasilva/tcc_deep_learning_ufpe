# Insumos — `m2_dataset/dataset_creator`

## Variáveis

| variável | papel | neste experimento |
|---|---|---|
| `TCC_ACERVO` | leitura. Exemplo no Neuron: `/datasets/dados_experimentos`. | subpasta: json_deduplicado, segmentados/json, textos_limpos_total e segmentados/posicoes |
| `TCC_DEPOSITO` | gravação em `<fase>/<experimento>/`. Exemplo no Neuron: `/volume/sdb1/tcc` ou `/resumo_experimentos`. | `m2_dataset/dataset_creator` |

Sem `TCC_ACERVO` ou `TCC_DEPOSITO`, o script de dado encerra nomeando a variável que falta.

O código deste workspace roda isolado. Para chegar aos números originais, estes insumos precisam existir na máquina alvo. Caminhos com `$TCC_REPO` são relativos à raiz deste workspace. Para usar outro lugar, passe o argumento indicado.

| Insumo | Quem produz | Argumento |
|---|---|---|
| `/datasets/dados_experimentos/segmentados/json` e `json_deduplicado` | Acervo do Neuron (`/datasets/dados_experimentos/...`, somente leitura). Não vai junto com o código. | `--origem`, `--origem-jsons` |
| `profiling_corpus.jsonl` do corpus DAPT | `m3_dapt/adaptacao` (BC-16) ou o 03 daqui | `--perfil`, `--entrada`, `--pasta-profiling` |
| Splits da `taxonomia_v1` | `m5_classificacao/preparacao` | `--splits-dir` (bert_cls) |
| `resumo_experimentos/ner/bioes_cnj20` | `m5_ner/dataset_bioes_cnj20` | `--dados` (bert_ner) |
| Vocabulários estendidos (`vocab_stjiris`, `vocab_bertimbau_large`) | `m2_vocabulario/tokenizer` | `--tokenizador` |

## Resultado original para conferir

- [`estatisticas/m2_dataset/dataset_creator/`](../../../../estatisticas/m2_dataset/dataset_creator/)
- Semente padrão dos scripts: `42`. A telemetria grava hardware, versões e hash do commit em cada corrida.

## Ordem entre experimentos

`m2_vocabulario/tokenizer` → `m2_dataset/dataset_creator` → `m3_dapt/dapt_bert` → `m4_tapt/tapt_classificacao` → `m5_*` (datasets, depois finetune) → `m6_orquestracao/pipeline`. Cada workspace roda sozinho se os insumos acima já existirem.
