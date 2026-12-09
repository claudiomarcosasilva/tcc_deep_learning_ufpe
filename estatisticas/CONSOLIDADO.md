# Consolidado das Estatísticas e Resultados (`transf_estatisticas`)

- **Arquivos estatísticos:** `369` (além de `CONSOLIDADO.md`, `LEIA.md` e 9 `README.md` de fase)
- **Volume total:** `16.32 MB`
- **Organização:** `<fase>/<experimento>/`, com o mesmo nome de pasta usado em `transf_experimentos/<fase>/<experimento>/workspace`.
- **Fica:** telemetria, relatórios de avaliação, curvas, comparativos, `trainer_state.json`, protocolos (`protocolo.json`, `experimento_NN.jsonl`) e manifestos de execução (parâmetros, contagens, tempo, portões de vazamento). Máximo `12 MB` por arquivo.
- **Sai:** perfil descritivo do corpus e insumos de dados — `bert_profiling`, `qwen_causal*_profiling`, `perfil_classes`, `comparacao_agregados*`, `sumario_jsonl`, distribuição de tipos, `perfil_etiquetas_finetuning`, `label_map`/`label2id`, listas da taxonomia e listas de tokens adicionados. Também saem *corpora*, predições por documento, pesos e *buckets*.

---

## 1. Inventário por Fase

| Fase | Arquivos | Volume (MB) | O que contém |
|---|---:|---:|---|
| [`m2_vocabulario/`](m2_vocabulario/README.md) | 44 | 0.43 | Fertilidade dos tokenizadores, candidatos OOV, fertilidade pós-retreino e diferença de vocabulário |
| [`m2_dataset/`](m2_dataset/README.md) | 19 | 0.25 | Manifestos das massas (`455k` a `25k`), deduplicação TF-IDF/exata e receitas dos *buckets* |
| [`m3_dapt/`](m3_dapt/README.md) | 30 | 1.32 | Relatórios, curvas e `trainer_state` do DAPT MLM (`modelo_stj`, `modelo_bert`, `modelo_stj_desotimizado`) e protocolos BC |
| [`m4_tapt/`](m4_tapt/README.md) | 12 | 0.13 | Curvas, relatório e sonda do TAPT MLM de classificação (`stjiris`, RTX 5060 Ti) |
| [`m5_classificacao/`](m5_classificacao/README.md) | 87 | 2.38 | `tipo_fino` (`60` classes) com `por_classe.csv` e confusões, splits e auditoria da `taxonomia_v1` |
| [`m5_ner/`](m5_ner/README.md) | 80 | 8.07 | Avaliação cega (`28.012` docs) de três encoders, telemetria, *zero-shot* e manifestos BIOES |
| [`m5_segmentacao/`](m5_segmentacao/README.md) | 72 | 3.70 | Avaliação cega (`25.002` docs) de três encoders, tolerâncias de fronteira e manifestos CNJ-20 |
| [`m5_resumo/`](m5_resumo/README.md) | 22 | 0.05 | Comparativo `RES-01..05` (extrativo, `S5-nano` zero-shot e LoRA BF16) e curadoria `dataset_cnj20` |
| [`m6_orquestracao/`](m6_orquestracao/README.md) | 3 | 0.00 | Orquestração piloto (`teste_20`), massa de demonstração (`2.500` docs) e seleção `run_150k` |

---

## 2. Síntese dos Resultados por Marco (extraída dos JSONs oficiais)

### M2 — Vocabulário e Fertilidade (`n = 20.000` docs held-out)

| Tokenizador | Tokens / palavra | Redução vs. base BERT (`2,2186`) | Fonte |
|---|---:|---:|---|
| `stjiris` base / `bertimbau` base (`29,8k`) | `2.2186` | — | `m2_vocabulario/tokenizer/fertilidade.json` |
| `vocab_stjiris` estendido (`67.212`) | **`1.9410`** | **`12.51%`** | `m2_vocabulario/tokenizer/fertilidade_stj_estendido/fertilidade.json` |
| `vocab_bertimbau_large` estendido (`67.030`) | `2.0347` | `8.29%` | `m2_vocabulario/tokenizer/fertilidade_bertimbau_estendido/fertilidade.json` |
| `Qwen/Qwen2.5-1.5B-Instruct` | `2.5178` | — | `m2_vocabulario/tokenizer/fertilidade.json` |
| `rdenadai/BR_BERTo` | `2.8849` | — | `m2_vocabulario/tokenizer/fertilidade.json` |

### M2 — Deduplicação e Subamostras CNJ-20 (`m2_dataset/dataset_creator`)

| Massa / Split | Documentos gravados | Fonte |
|---|---:|---|
| `dapt_mlm_455953` | `455.953` | `m2_dataset/dataset_creator/dapt_mlm_455953/manifesto.json` |
| `dapt_mlm_250000` | `250.000` | `m2_dataset/dataset_creator/dapt_mlm_250000/manifesto.json` |
| `dapt_mlm_200000` | `200.000` | `m2_dataset/dataset_creator/dapt_mlm_200000/manifesto.json` |
| `dapt_mlm_150000` | `150.000` | `m2_dataset/dataset_creator/dapt_mlm_150000/manifesto.json` |
| `dapt_mlm_50000` | `50.000` | `m2_dataset/dataset_creator/dapt_mlm_50000/manifesto.json` |
| `dapt_mlm_25000` | `25.000` | `m2_dataset/dataset_creator/dapt_mlm_25000/manifesto.json` |

### M3 — DAPT MLM (`m3_dapt/dapt_bert`)

| Modelo | Épocas | Steps | Último `train_loss` | Último `eval_loss` | Perplexidade val |
|---|---:|---:|---:|---:|---:|
| STJ-IRIS (vocab `67.212`) | `2.0` | `43,990` | `1.1391` | `0.5579` | `1.6708` |
| BERTimbau-large (vocab `67.030`) | `2.0` | `45,462` | `1.1102` | `0.5361` | `1.6389` |
| STJ-IRIS desotimizado (vocab `29.794`) | `1.0` | `121,165` | `4.3585` | `0.2531` | `—` |

### M4 — TAPT MLM Classificação (`m4_tapt/tapt_classificacao/workspace_tapt/saida/modelo_tapt_stj`)

- **Perplexidade inicial $\to$ validação:** `2.1831` $\to$ **`1.9735`** (`eval_loss=0.6798`, `1,486` passos em `NVIDIA GeForce RTX 5060 Ti`, `9.27 GiB`).

### M5 — Classificação Funcional (`taxonomia_v1`, `60` classes, `test = 24.851` docs)

| Modelo | Vocab | `F1-Macro` | `Accuracy` | `Top-3 Acc` | `PR-AUC` | `MD5 inédito` | `F1 Cauda` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `stjiris_tapt` | `67,212` | **`0.8115`** | `0.8409` | `0.9575` | `0.8617` | `0.7213` | `0.6905` |
| `stjiris_desotimizado` | `29,794` | **`0.8051`** | `0.8350` | `0.9556` | `0.8574` | `0.7171` | `0.6753` |

### M5 — NER (`BIOES`, `40` classes, `test = 28.012` docs)

| Modelo | `Strict Micro-F1` | `Strict Macro-F1` | `F1 Cauda` | `ECE` | `ROC-AUC OvR` | Violações Viterbi |
|---|---:|---:|---:|---:|---:|---:|
| `ner_stjiris` (vocab `67.212`) | **`0.9499`** | `0.9526` | `0.9486` | `0.0028` | `0.999921` | `0` |
| `ner_bert` (vocab `67.030`) | **`0.9497`** | `0.9531` | `0.9480` | `0.0027` | `0.999908` | `0` |
| `ner_stjiris_desotimizado` (vocab `29.794`) | **`0.9514`** | `0.9528` | `0.9506` | `0.0020` | `0.999919` | `0` |

### M5 — Segmentação Estrutural (`3-Estados Denso`, `test = 25.002` docs)

| Modelo | Fronteira Corpo (`±80ch`) | Fronteira Assinatura (`±80ch`) | `IoU Macro` | `Span Exato F1` | `ECE` | Violações Monotônicas |
|---|---:|---:|---:|---:|---:|---:|
| `seg_stjiris` (vocab `67.212`) | **`0.9966`** | `1.0000` | `0.998824` | `0.993627` | `0.000435` | `0` |
| `seg_bert` (vocab `67.030`) | **`0.9961`** | `1.0000` | `0.998801` | `0.992961` | `0.000437` | `0` |
| `seg_stjiris_desotimizado` (vocab `29.794`) | **`0.9969`** | `1.0000` | `0.998929` | `0.993387` | `0.000454` | `0` |

### M5 — Sumarização / Destilação (`n_docs_comuns = 2,500` no `test.jsonl`)

| Sistema | `ROUGE-1` | `ROUGE-2` | `ROUGE-L` | `Dispositivo Acc` | `Ancoragem Prec.` | `Ancoragem Rec.` | Corte Abrupto |
|---|---:|---:|---:|---:|---:|---:|---:|
| `RES-01` Extrativo Head+Tail | `0.3801` | `0.1753` | **`0.2674`** | **`0.2300`** | `1.0000` | `0.3783` | `0.3956` |
| `RES-02` `S5-nano` Zero-shot | `0.5880` | `0.3763` | **`0.4410`** | **`0.4231`** | `0.9786` | `0.8042` | `0.2928` |
| `RES-03` `S5-nano` LoRA BF16 (`30k`) | `0.7607` | `0.6127` | **`0.6866`** | **`0.8954`** | `0.9897` | `0.8537` | `0.0592` |

### M6 — Orquestração Ponta a Ponta

- **`teste_20`:** `20` documentos processados (`0` erros, `0` rejeições, `201.2 s`).
- **`massa_colab_2500`:** `2,500` documentos únicos de `2,500` processos em `35` tipos.

---

## Experimentos de `transf_experimentos` sem estatística depositada

Estes workspaces existem em `transf_experimentos`, mas `resumo_experimentos/` não tem corrida própria deles. Não há o que copiar.

| Workspace | Situação |
|---|---|
| `transversal/comutacao` | Grade de comutação planejada, sem depósito |
| `m3_dapt/dapt_s5_clm` | Sem depósito; a viabilidade está em `docs/viabilidade_dapt_slm.md` do workspace |
| `m5_classificacao/familia`, `m5_classificacao/avaliacao` | Pontos do protocolo sem corrida; o F1-Macro final está em `m5_classificacao/tipo_fino` |
| `m5_ner/avaliacao`, `m5_ner/residuo` | Sem depósito próprio; a avaliação de spans está nos relatórios de `m5_ner/finetune` |
| `m5_segmentacao/fronteira` | Sem depósito próprio; as tolerâncias de fronteira estão em `m5_segmentacao/finetune` |
| `m5_resumo/prata` | Trilha legada, sem depósito |

## Arquivos de resultado acima de 12 MB, não copiados (caminhos relativos a `resumo_experimentos/`)

- `base_comum/adaptacao/total/amostra_estratificada.jsonl` — 3523.6 MB
- `base_comum/dataset_creator/dapt_mlm_455953/corpus.jsonl` — 2531.5 MB
- `ner/bioes_cnj20/train_completo.jsonl` — 2134.5 MB
- `base_comum/adaptacao/corpus_dapt/corpus_total/profiling_corpus.jsonl` — 1626.1 MB
- `ner/bioes_cnj20/train_balanceado.jsonl` — 1414.5 MB
- `base_comum/dataset_creator/dapt_mlm_250000/corpus.jsonl` — 1392.5 MB
- `segmentacao/dataset_cnj20/train.jsonl` — 1118.2 MB
- `base_comum/dataset_creator/dapt_mlm_200000/corpus.jsonl` — 1107.2 MB
- `resumo/dataset_cnj20/train.jsonl` — 955.4 MB
- `base_comum/adaptacao/200000/amostra_estratificada.jsonl` — 907.7 MB
- `base_comum/dataset_creator/dapt_mlm_150000/corpus.jsonl` — 828.1 MB
- `base_comum/adaptacao/corpus_dapt/corpus_total/antigo/profiling_corpus.jsonl` — 753.1 MB
- `base_comum/adaptacao/corpus_dapt/corpus_1042000/profiling_corpus.jsonl` — 753.0 MB
- `base_comum/adaptacao/corpus_dapt/corpos_125000/corpus_deduplicado_old/profiling_corpus.jsonl` — 709.4 MB
- `base_comum/dataset_creator/dapt_mlm_455953/profiling_corpus.jsonl` — 708.9 MB
- `base_comum/adaptacao/corpus_dapt/corpus_deduplicado/profiling_corpus.jsonl` — 708.9 MB
- `base_comum/tokenizer/corpus_secoes/profiling_palavras.jsonl` — 494.7 MB
- `ner/ner11_zeroshot_lener_base/realinhado.jsonl` — 460.6 MB
- `ner/ner10_zeroshot_legal_resultado/realinhado.jsonl` — 458.6 MB
- `base_comum/adaptacao/corpus_dapt/corpos_125000/corpos.jsonl` — 394.9 MB
- `base_comum/dataset_creator/dapt_mlm_250000/profiling_corpus.jsonl` — 388.7 MB
- `base_comum/dataset_creator/dapt_mlm_200000/profiling_corpus.jsonl` — 311.0 MB
- `base_comum/dataset_creator/dapt_mlm_50000/corpus.jsonl` — 273.0 MB
- `ner/bioes_cnj20/validation.jsonl` — 270.8 MB
- `ner/bioes_cnj20/test.jsonl` — 265.1 MB
- `base_comum/adaptacao/corpus_dapt/corpus_150000/profiling_corpus.jsonl` — 233.3 MB
- `base_comum/dataset_creator/dapt_mlm_150000/profiling_corpus.jsonl` — 233.2 MB
- `ner/ner11_zeroshot_lener_base/predicoes.jsonl` — 145.7 MB
- `segmentacao/dataset_cnj20/validation.jsonl` — 139.7 MB
- `segmentacao/dataset_cnj20/test.jsonl` — 138.2 MB
- `base_comum/dataset_creator/dapt_mlm_25000/corpus.jsonl` — 134.1 MB
- `pipeline_completo/run_150k/resposta.jsonl` — 126.3 MB
- `ner/ner10_zeroshot_legal_resultado/predicoes.jsonl` — 121.2 MB
- `resumo/dataset_cnj20/validation.jsonl` — 121.1 MB
- `resumo/dataset_cnj20/test.jsonl` — 120.6 MB
- `ner/bioes_buckets/stjiris_desotimizado/buckets_validacao/docs_meta.jsonl` — 114.1 MB
- `ner/bioes_buckets/stjiris/buckets_validacao/docs_meta.jsonl` — 114.1 MB
- `ner/bioes_buckets/bertimbau_large/buckets_validacao/docs_meta.jsonl` — 114.1 MB
- `ner/bioes_buckets/stjiris_desotimizado/buckets_teste/docs_meta.jsonl` — 111.9 MB
- `ner/bioes_buckets/stjiris/buckets_teste/docs_meta.jsonl` — 111.9 MB
- `ner/bioes_buckets/bertimbau_large/buckets_teste/docs_meta.jsonl` — 111.9 MB
- `classificacao/tipo_fino/perfil_etiquetas/docs_treino_com_complexidade.jsonl` — 99.8 MB
- `segmentacao/buckets_cnj20/stjiris_desotimizado/buckets_treino/docs_meta.jsonl` — 95.3 MB
- `segmentacao/buckets_cnj20/bertimbau_large/buckets_treino/docs_meta.jsonl` — 95.3 MB
- `segmentacao/buckets_cnj20/stjiris/buckets_treino/docs_meta.jsonl` — 95.3 MB
- `classificacao/tapt_stj_mlm/profiling_tapt/profiling_tapt.jsonl` — 85.8 MB
- `classificacao/template_250000/agressivo/taxonomia_v1/reclassificacao_cauda/documentos_rotulados.jsonl` — 81.5 MB
- `classificacao/template_250000/base/catalogo_templates.jsonl` — 80.7 MB
- `base_comum/adaptacao/corpus_dapt/corpus_50000/profiling_corpus.jsonl` — 77.8 MB
- `base_comum/dataset_creator/dapt_mlm_50000/profiling_corpus.jsonl` — 77.7 MB
- `classificacao/template_250000/agressivo/taxonomia_v1/reclassificacao_cauda/cauda_metrics.jsonl` — 73.6 MB
- `classificacao/template_250000/base/mapa_documento_para_md5.jsonl` — 69.8 MB
- `classificacao/template_250000/agressivo/mapa_documento_para_md5.jsonl` — 69.8 MB
- `classificacao/template_250000/agressivo/rotulos/label_metrics.jsonl` — 66.8 MB
- `classificacao/template_200000/base/catalogo_templates.jsonl` — 65.7 MB
- `classificacao/template_250000/agressivo/taxonomia_v1/splits/treino_60.jsonl` — 58.8 MB
- `classificacao/template_200000/base/mapa_documento_para_md5.jsonl` — 55.8 MB
- `classificacao/template_200000/agressivo/mapa_documento_para_md5.jsonl` — 55.8 MB
- `classificacao/template_250000/agressivo/taxonomia_v1/splits/treino_57.jsonl` — 55.3 MB
- `classificacao/template_250000/agressivo/catalogo_templates.jsonl` — 53.8 MB
- `base_comum/adaptacao/corpus_dapt/corpos_125000/corpus_deduplicado_old.zip` — 53.4 MB
- `pipeline_completo/run_150k/selecao_processos.jsonl` — 50.5 MB
- `ner/bioes_cnj20/ids_cnj20_livres.jsonl` — 50.5 MB
- `base_comum/dataset_creator/buckets_stj_mlm_adaptativo/indices/buckets_treino/bucket_000.jsonl` — 49.5 MB
- `base_comum/dataset_creator/buckets_bert_mlm_adaptativo/indices/buckets_treino/bucket_000.jsonl` — 49.5 MB
- `base_comum/dataset_creator/buckets_stj_mlm_adaptativo/indices/buckets_treino/bucket_001.jsonl` — 49.4 MB
- `base_comum/dataset_creator/buckets_bert_mlm_adaptativo/indices/buckets_treino/bucket_001.jsonl` — 49.4 MB
- `classificacao/template_200000/agressivo/catalogo_templates.jsonl` — 44.7 MB
- `base_comum/adaptacao/corpus_dapt/corpus_25000/profiling_corpus.jsonl` — 38.9 MB
- `base_comum/dataset_creator/dapt_mlm_25000/profiling_corpus.jsonl` — 38.9 MB
- `base_comum/dataset_creator/buckets_s5_clm_4k/indices/buckets_treino/bucket_004.jsonl` — 34.2 MB
- `base_comum/dataset_creator/buckets_s5_clm_4k/indices/buckets_treino/bucket_006.jsonl` — 34.2 MB
- `base_comum/dataset_creator/buckets_s5_clm_4k/indices/buckets_treino/bucket_005.jsonl` — 34.2 MB
- `base_comum/dataset_creator/buckets_s5_clm_4k/indices/buckets_treino/bucket_003.jsonl` — 34.2 MB
- `base_comum/dataset_creator/buckets_s5_clm_4k/indices/buckets_treino/bucket_002.jsonl` — 34.2 MB
- `base_comum/dataset_creator/buckets_s5_clm_4k/indices/buckets_treino/bucket_007.jsonl` — 34.2 MB
- `base_comum/dataset_creator/buckets_s5_clm_4k/indices/buckets_treino/bucket_000.jsonl` — 34.2 MB
- `base_comum/dataset_creator/buckets_s5_clm_4k/indices/buckets_treino/bucket_001.jsonl` — 34.2 MB
- `ner/amostra_demo_ner_colab_750.jsonl` — 32.3 MB
- `base_comum/dataset_creator/buckets_stj_mlm_adaptativo/indices/buckets_treino/bucket_006.jsonl` — 29.1 MB
- `base_comum/dataset_creator/buckets_bert_mlm_adaptativo/indices/buckets_treino/bucket_006.jsonl` — 29.1 MB
- `base_comum/dataset_creator/buckets_stj_mlm_adaptativo/indices/buckets_treino/bucket_002.jsonl` — 29.1 MB
- `base_comum/dataset_creator/buckets_bert_mlm_adaptativo/indices/buckets_treino/bucket_002.jsonl` — 29.1 MB
- `base_comum/dataset_creator/buckets_stj_mlm_adaptativo/indices/buckets_treino/bucket_005.jsonl` — 29.1 MB
- `base_comum/dataset_creator/buckets_bert_mlm_adaptativo/indices/buckets_treino/bucket_005.jsonl` — 29.1 MB
- `base_comum/dataset_creator/buckets_stj_mlm_adaptativo/indices/buckets_treino/bucket_007.jsonl` — 29.1 MB
- `base_comum/dataset_creator/buckets_bert_mlm_adaptativo/indices/buckets_treino/bucket_007.jsonl` — 29.1 MB
- `base_comum/dataset_creator/buckets_stj_mlm_adaptativo/indices/buckets_treino/bucket_003.jsonl` — 29.1 MB
- `base_comum/dataset_creator/buckets_bert_mlm_adaptativo/indices/buckets_treino/bucket_003.jsonl` — 29.1 MB
- `base_comum/dataset_creator/buckets_stj_mlm_adaptativo/indices/buckets_treino/bucket_004.jsonl` — 29.1 MB
- `base_comum/dataset_creator/buckets_bert_mlm_adaptativo/indices/buckets_treino/bucket_004.jsonl` — 29.1 MB
- `resumo/amostra_demo_colab_750.jsonl` — 29.0 MB
- `classificacao/tapt_stj_mlm/indices/buckets_treino/bucket_000.jsonl` — 21.2 MB
- `classificacao/tapt_stj_mlm/indices/buckets_treino/bucket_001.jsonl` — 21.2 MB
- `classificacao/tapt_stj_mlm/indices/buckets_treino/bucket_003.jsonl` — 21.2 MB
- `classificacao/tapt_stj_mlm/indices/buckets_treino/bucket_002.jsonl` — 21.2 MB
- `classificacao/tipo_fino/perfil_etiquetas/ppl_por_md5.jsonl` — 19.5 MB
- `segmentacao/finetune/modelos_treinados/seg_stjiris/predicoes_test.jsonl` — 15.6 MB
- `segmentacao/finetune/modelos_treinados/seg_bert/predicoes_test.jsonl` — 15.6 MB
- `segmentacao/finetune/modelos_treinados/seg_stjiris_desotimizado/predicoes_test.jsonl` — 15.6 MB
- `segmentacao/finetune/modelos_treinados/seg_smoke_stjiris_desotimizado/predicoes_test.jsonl` — 15.6 MB
- `segmentacao/finetune/modelos_treinados/seg_smoke_stjiris/predicoes_test.jsonl` — 15.6 MB
- `segmentacao/finetune/modelos_treinados/seg_bert/predicoes_validation.jsonl` — 15.6 MB
- `segmentacao/finetune/modelos_treinados/seg_stjiris/predicoes_validation.jsonl` — 15.6 MB
- `segmentacao/finetune/modelos_treinados/seg_smoke_bert/predicoes_test.jsonl` — 15.6 MB
- `segmentacao/finetune/modelos_treinados/seg_stjiris_desotimizado/predicoes_validation.jsonl` — 15.6 MB
- `pipeline_completo/massa_colab_2500.jsonl` — 13.8 MB

### Outras exclusões intencionais (`<= 12 MB`, não estatísticas ou legadas)

- `resumo/resumo_maior/*.txt` e `resumo/resumos_menor/*.txt` (resumos individuais de processos específicos)
- `classificacao/tipo_fino/treino_completo_5060/back/` (backup de corrida anterior)
- `base_comum/adaptacao/corpus_dapt/corpus_total/antigo/` (perfil de versão anterior)
- `classificacao/template_250000/.../templates_labels_final_consolidado.{json,csv}` (catálogo de templates bruto)
