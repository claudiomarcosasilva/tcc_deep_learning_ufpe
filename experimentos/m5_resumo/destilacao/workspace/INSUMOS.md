# Insumos — `m5_resumo/destilacao`

## Variáveis

| variável | papel | neste experimento |
|---|---|---|
| `TCC_ACERVO` | leitura. Exemplo no Neuron: `/datasets/dados_experimentos`. | subpasta: segmentados/json |
| `TCC_DEPOSITO` | gravação em `<fase>/<experimento>/`. Exemplo no Neuron: `/volume/sdb1/tcc` ou `/resumo_experimentos`. | `m5_resumo/destilacao` |

Sem `TCC_ACERVO` ou `TCC_DEPOSITO`, o script de dado encerra nomeando a variável que falta.

O código deste workspace roda isolado. Para chegar aos números originais, estes insumos precisam existir na máquina alvo. Caminhos com `$TCC_REPO` são relativos à raiz deste workspace. Para usar outro lugar, passe o argumento indicado.

| Insumo | Quem produz | Argumento |
|---|---|---|
| `resumo_experimentos/resumo/resumo_maior` (resumos de referência) | Depósito de resumos LLM (não incluído) | `--resumos` |
| `dados_experimentos/segmentados/json` | Acervo do Neuron (`/datasets/dados_experimentos/...`, somente leitura). Não vai junto com o código. | `--segmentados` |
| `dataset_cnj20` (train/validation/test) | Gerado aqui pelo 01 | `--dataset` (padrão `/workspace/dataset_cnj20`) |
| `maritaca-ai/S5-nano` | Hugging Face | `--modelo` |
| Modelo STJ-IRIS DAPT | `m3_dapt/dapt_bert` | `--modelo` (04) |

## Resultado original para conferir

- [`estatisticas/m5_resumo/destilacao/`](../../../../estatisticas/m5_resumo/destilacao/)
- Semente padrão dos scripts: `42`. A telemetria grava hardware, versões e hash do commit em cada corrida.

## Ordem entre experimentos

`m2_vocabulario/tokenizer` → `m2_dataset/dataset_creator` → `m3_dapt/dapt_bert` → `m4_tapt/tapt_classificacao` → `m5_*` (datasets, depois finetune) → `m6_orquestracao/pipeline`. Cada workspace roda sozinho se os insumos acima já existirem.
