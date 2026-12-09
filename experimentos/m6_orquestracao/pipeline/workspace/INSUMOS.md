# Insumos — `m6_orquestracao/pipeline`

O código deste workspace roda isolado. Para chegar aos números originais, estes insumos precisam existir na máquina alvo. Caminhos com `$TCC_REPO` são relativos à raiz deste workspace. Para usar outro lugar, passe o argumento indicado.

| Insumo | Quem produz | Argumento |
|---|---|---|
| `dados_experimentos/textos_limpos_total` | Acervo do Neuron (`/datasets/dados_experimentos/...`, somente leitura). Não vai junto com o código. | `--textos-dir` |
| `ner/finetune/modelos_treinados/ner_stjiris/melhor_checkpoint` | `m5_ner/finetune` | `--modelo-ner` |
| `segmentacao/finetune/modelos_treinados/seg_stjiris/melhor_checkpoint` | `m5_segmentacao/finetune` | `--modelo-seg` |
| `classificacao/tipo_fino/treino_completo_5060/stjiris_tapt/melhor_checkpoint` | `m5_classificacao/tipo_fino` | `--modelo-cls` |
| Servidor do resumo (`s5-nano-pje` em Ollama ou vLLM) | `m5_resumo/destilacao` | `--base-url-resumo`, `--modelo-resumo` |

## Resultado original para conferir

- [`transf_estatisticas/m6_orquestracao/pipeline/`](../../../../transf_estatisticas/m6_orquestracao/pipeline/)
- Semente padrão dos scripts: `42`. A telemetria grava hardware, versões e hash do commit em cada corrida.

## Ordem entre experimentos

`m2_vocabulario/tokenizer` → `m2_dataset/dataset_creator` → `m3_dapt/dapt_bert` → `m4_tapt/tapt_classificacao` → `m5_*` (datasets, depois finetune) → `m6_orquestracao/pipeline`. Cada workspace roda sozinho se os insumos acima já existirem.
