# Insumos — `m5_segmentacao/dataset_cnj20`

## Variáveis

| variável | papel | neste experimento |
|---|---|---|
| `TCC_ACERVO` | leitura. Exemplo no Neuron: `/datasets/dados_experimentos`. | subpasta: segmentados/posicoes |
| `TCC_DEPOSITO` | gravação em `<fase>/<experimento>/`. Exemplo no Neuron: `/volume/sdb1/tcc` ou `/resumo_experimentos`. | `m5_segmentacao/dataset_cnj20` |

Sem `TCC_ACERVO` ou `TCC_DEPOSITO`, o script de dado encerra nomeando a variável que falta.

O código deste workspace roda isolado. Para chegar aos números originais, estes insumos precisam existir na máquina alvo. Caminhos com `$TCC_REPO` são relativos à raiz deste workspace. Para usar outro lugar, passe o argumento indicado.

| Insumo | Quem produz | Argumento |
|---|---|---|
| Massa `dapt_mlm_200000` | `m2_dataset/dataset_creator` | `--massa-dir` |
| `dados_experimentos/segmentados/posicoes` | Acervo do Neuron (`/datasets/dados_experimentos/...`, somente leitura). Não vai junto com o código. | `--posicoes-dir` |
| Vocabulários / modelos DAPT | `m3_dapt/dapt_bert` | `--modelo`, `--tokenizador` |

## Resultado original para conferir

- [`estatisticas/m5_segmentacao/dataset_cnj20/`](../../../../estatisticas/m5_segmentacao/dataset_cnj20/)
- Semente padrão dos scripts: `42`. A telemetria grava hardware, versões e hash do commit em cada corrida.

## Ordem entre experimentos

`m2_vocabulario/tokenizer` → `m2_dataset/dataset_creator` → `m3_dapt/dapt_bert` → `m4_tapt/tapt_classificacao` → `m5_*` (datasets, depois finetune) → `m6_orquestracao/pipeline`. Cada workspace roda sozinho se os insumos acima já existirem.
