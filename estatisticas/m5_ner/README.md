# Estatísticas — Marco 5 — NER (`BIOES`, 40 classes)

| experimento | arquivos | MB | workspace do código |
|---|---:|---:|---|
| `amostra_colab/` | 1 | 0.00 | `transf_experimentos/m5_ner/amostra_colab/workspace` |
| `dataset_bioes_cnj20/` | 6 | 0.06 | `transf_experimentos/m5_ner/dataset_bioes_cnj20/workspace` |
| `finetune/` | 65 | 7.99 | `transf_experimentos/m5_ner/finetune/workspace` |
| `zeroshot/` | 8 | 0.01 | `transf_experimentos/m5_ner/zeroshot/workspace` |

## amostra_colab

- `amostra_colab/amostra_demo_ner_colab_750.relatorio.json`

## dataset_bioes_cnj20

- `dataset_bioes_cnj20/bioes_cnj20/manifesto_bioes_cnj20.json`
- `dataset_bioes_cnj20/bioes_buckets/*/receita_manifesto.json`

## finetune

- `finetune/modelos_treinados/ner_{stjiris,bert,stjiris_desotimizado}/relatorio_avaliacao_test.json`
- `finetune/modelos_treinados/*/telemetria_completa_treino.json`
- `finetune/modelos_treinados/{comparativo_curvas_ner_full,curvas_roc_pr_calibracao_ner}.png`

## zeroshot

- `zeroshot/ner10_zeroshot_legal_resultado/sonda.json`
- `zeroshot/ner11_zeroshot_lener_base/sonda.json`

## Experimentos sem estatística depositada

- avaliacao e residuo (sem depósito próprio; a avaliação de spans está nos relatórios de `finetune`)
