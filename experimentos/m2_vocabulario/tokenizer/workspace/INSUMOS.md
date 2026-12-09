# Insumos — `m2_vocabulario/tokenizer`

## Variáveis

| variável | papel | neste experimento |
|---|---|---|
| `TCC_ACERVO` | leitura. Exemplo no Neuron: `/datasets/dados_experimentos`. | subpasta: segmentados/json |
| `TCC_DEPOSITO` | gravação em `<fase>/<experimento>/`. Exemplo no Neuron: `/volume/sdb1/tcc` ou `/resumo_experimentos`. | `m2_vocabulario/tokenizer` |

Sem `TCC_ACERVO` ou `TCC_DEPOSITO`, o script de dado encerra nomeando a variável que falta.

O código deste workspace roda isolado. Para chegar aos números originais, estes insumos precisam existir na máquina alvo. Caminhos com `$TCC_REPO` são relativos à raiz deste workspace. Para usar outro lugar, passe o argumento indicado.

| Insumo | Quem produz | Argumento |
|---|---|---|
| `/datasets/dados_experimentos/segmentados/json` | Acervo do Neuron (`/datasets/dados_experimentos/...`, somente leitura). Não vai junto com o código. | `--origem` (01.5, 09) |
| `$TCC_REPO/resumo_experimentos/base_comum/tokenizer/corpus_secoes` | Gerado aqui pelo 01.5 | `--cache` (01.6, 02) |
| Textos held-out de fertilidade (20.000 docs) | Gerado aqui pelo 01.6 | `--textos` (01) |

## Resultado original para conferir

- [`estatisticas/m2_vocabulario/tokenizer/`](../../../../estatisticas/m2_vocabulario/tokenizer/)
- Semente padrão dos scripts: `42`. A telemetria grava hardware, versões e hash do commit em cada corrida.

## Ordem entre experimentos

`m2_vocabulario/tokenizer` → `m2_dataset/dataset_creator` → `m3_dapt/dapt_bert` → `m4_tapt/tapt_classificacao` → `m5_*` (datasets, depois finetune) → `m6_orquestracao/pipeline`. Cada workspace roda sozinho se os insumos acima já existirem.
