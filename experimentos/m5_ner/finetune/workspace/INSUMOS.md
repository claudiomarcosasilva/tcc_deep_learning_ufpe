# Insumos — `m5_ner/finetune`

O código deste workspace roda isolado. Para chegar aos números originais, estes insumos precisam existir na máquina alvo. Caminhos com `$TCC_REPO` são relativos à raiz deste workspace. Para usar outro lugar, passe o argumento indicado.

| Insumo | Quem produz | Argumento |
|---|---|---|
| `resumo_experimentos/ner/bioes_cnj20` | `m5_ner/dataset_bioes_cnj20` | `--dados` |
| Buckets `resumo_experimentos/ner/bioes_buckets/<modelo>` | `m2_dataset/dataset_creator` (`dataset_creator_bert_ner.py`) | `--buckets` |
| `resumo_experimentos/base_comum/dapt_bert/{modelo_stj,modelo_bert,modelo_stj_desotimizado}` | `m3_dapt/dapt_bert` | `--modelo` |
| `dados_experimentos/textos_limpos_total` | Acervo do Neuron (`/datasets/dados_experimentos/...`, somente leitura). Não vai junto com o código. | `--textos-dir` (amostra Colab) |

## Resultado original para conferir

- [`transf_estatisticas/m5_ner/finetune/`](../../../../transf_estatisticas/m5_ner/finetune/)
- Semente padrão dos scripts: `42`. A telemetria grava hardware, versões e hash do commit em cada corrida.

## Ordem entre experimentos

`m2_vocabulario/tokenizer` → `m2_dataset/dataset_creator` → `m3_dapt/dapt_bert` → `m4_tapt/tapt_classificacao` → `m5_*` (datasets, depois finetune) → `m6_orquestracao/pipeline`. Cada workspace roda sozinho se os insumos acima já existirem.
