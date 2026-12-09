# Insumos — `m4_tapt/tapt_classificacao`

## Variáveis

| variável | papel | neste experimento |
|---|---|---|
| `TCC_ACERVO` | leitura. Exemplo no Neuron: `/datasets/dados_experimentos`. | subpasta: json_deduplicado |
| `TCC_DEPOSITO` | gravação em `<fase>/<experimento>/`. Exemplo no Neuron: `/volume/sdb1/tcc` ou `/resumo_experimentos`. | `m4_tapt/tapt_classificacao` |

Sem `TCC_ACERVO` ou `TCC_DEPOSITO`, o script de dado encerra nomeando a variável que falta.

O código deste workspace roda isolado. Para chegar aos números originais, estes insumos precisam existir na máquina alvo. Caminhos com `$TCC_REPO` são relativos à raiz deste workspace. Para usar outro lugar, passe o argumento indicado.

| Insumo | Quem produz | Argumento |
|---|---|---|
| `resumo_experimentos/base_comum/dapt_bert/modelo_stj` | `m3_dapt/dapt_bert` | `--modelo`, `--modelo-origem` |
| `resumo_experimentos/base_comum/tokenizer/vocab_stjiris` | `m2_vocabulario/tokenizer` | `--tokenizador` |
| `/datasets/dados_experimentos/json_deduplicado` | Acervo do Neuron (`/datasets/dados_experimentos/...`, somente leitura). Não vai junto com o código. | `--origem-jsons` |
| Massa `dapt_mlm_250000` (profiling) e `template_250000/agressivo` (mapa MD5, rótulos) | `m2_dataset/dataset_creator`, `m5_classificacao/preparacao` e `prospecta_api` | `--massa` |

## Resultado original para conferir

- [`estatisticas/m4_tapt/tapt_classificacao/`](../../../../estatisticas/m4_tapt/tapt_classificacao/)
- Semente padrão dos scripts: `42`. A telemetria grava hardware, versões e hash do commit em cada corrida.

## Ordem entre experimentos

`m2_vocabulario/tokenizer` → `m2_dataset/dataset_creator` → `m3_dapt/dapt_bert` → `m4_tapt/tapt_classificacao` → `m5_*` (datasets, depois finetune) → `m6_orquestracao/pipeline`. Cada workspace roda sozinho se os insumos acima já existirem.
