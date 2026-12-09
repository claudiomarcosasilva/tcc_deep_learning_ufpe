# Insumos — `m5_segmentacao/dataset_cnj20`

O código deste workspace roda isolado. Para chegar aos números originais, estes insumos precisam existir na máquina alvo. Caminhos com `$TCC_REPO` são relativos à raiz deste workspace. Para usar outro lugar, passe o argumento indicado.

| Insumo | Quem produz | Argumento |
|---|---|---|
| Massa `dapt_mlm_200000` | `m2_dataset/dataset_creator` | `--massa-dir` |
| `dados_experimentos/segmentados/posicoes` | Acervo do Neuron (`/datasets/dados_experimentos/...`, somente leitura). Não vai junto com o código. | `--posicoes-dir` |
| Vocabulários / modelos DAPT | `m3_dapt/dapt_bert` | `--modelo`, `--tokenizador` |

## Resultado original para conferir

- [`transf_estatisticas/m5_segmentacao/dataset_cnj20/`](../../../../transf_estatisticas/m5_segmentacao/dataset_cnj20/)
- Semente padrão dos scripts: `42`. A telemetria grava hardware, versões e hash do commit em cada corrida.

## Ordem entre experimentos

`m2_vocabulario/tokenizer` → `m2_dataset/dataset_creator` → `m3_dapt/dapt_bert` → `m4_tapt/tapt_classificacao` → `m5_*` (datasets, depois finetune) → `m6_orquestracao/pipeline`. Cada workspace roda sozinho se os insumos acima já existirem.
