# Resumo

Considerações depois da corrida. O bloco entre os marcadores foi regenerado em `documentacao` cruzando o jsonl com os JSON de resultado (detalhe em `resultados.md`).

## Confronto com as expectativas

<!-- confronto:inicio -->
| id_metrica | variante | expectativa | retorno | juízo | fonte |
|---|---|---|---|---|---|
| f1_polo_ativo | — | informativa | 0.812671 | registrada | m5_ner/finetune/experimento_05.jsonl (NER-14, 2026-11-30) |
| f1_polo_ativo | ner_bert (oficial, teste 28.012) (fatia geral) | informativa | 0.918477 | registrada | m5_ner/finetune/modelos_treinados/ner_bert/relatorio_avaliacao_test.json → `fatias.geral.por_classe.POLO_ATIVO.f1` |
| f1_polo_ativo | ner_stjiris (oficial, teste 28.012) (fatia geral) | informativa | 0.918901 | registrada | m5_ner/finetune/modelos_treinados/ner_stjiris/relatorio_avaliacao_test.json → `fatias.geral.por_classe.POLO_ATIVO.f1` |
| f1_polo_ativo | ner_stjiris_desotimizado (oficial, teste 28.012) (fatia geral) | informativa | 0.923944 | registrada | m5_ner/finetune/modelos_treinados/ner_stjiris_desotimizado/relatorio_avaliacao_test.json → `fatias.geral.por_classe.POLO_ATIVO.f1` |
| f1_advogado | — | informativa | 0.828396 | registrada | m5_ner/finetune/experimento_05.jsonl (NER-14, 2026-11-30) |
| f1_advogado | ner_bert (oficial, teste 28.012) (fatia geral) | informativa | 0.925554 | registrada | m5_ner/finetune/modelos_treinados/ner_bert/relatorio_avaliacao_test.json → `fatias.geral.por_classe.ADVOGADO.f1` |
| f1_advogado | ner_stjiris (oficial, teste 28.012) (fatia geral) | informativa | 0.927017 | registrada | m5_ner/finetune/modelos_treinados/ner_stjiris/relatorio_avaliacao_test.json → `fatias.geral.por_classe.ADVOGADO.f1` |
| f1_advogado | ner_stjiris_desotimizado (oficial, teste 28.012) (fatia geral) | informativa | 0.927723 | registrada | m5_ner/finetune/modelos_treinados/ner_stjiris_desotimizado/relatorio_avaliacao_test.json → `fatias.geral.por_classe.ADVOGADO.f1` |
| f1_magistrado | — | informativa | 1 | registrada | m5_ner/finetune/experimento_05.jsonl (NER-14, 2026-11-30) |
| f1_magistrado | ner_bert (oficial, teste 28.012) (fatia geral) | informativa | 1 | registrada | m5_ner/finetune/modelos_treinados/ner_bert/relatorio_avaliacao_test.json → `fatias.geral.por_classe.MAGISTRADO.f1` |
| f1_magistrado | ner_stjiris (oficial, teste 28.012) (fatia geral) | informativa | 1 | registrada | m5_ner/finetune/modelos_treinados/ner_stjiris/relatorio_avaliacao_test.json → `fatias.geral.por_classe.MAGISTRADO.f1` |
| f1_magistrado | ner_stjiris_desotimizado (oficial, teste 28.012) (fatia geral) | informativa | 1 | registrada | m5_ner/finetune/modelos_treinados/ner_stjiris_desotimizado/relatorio_avaliacao_test.json → `fatias.geral.por_classe.MAGISTRADO.f1` |
<!-- confronto:fim -->

## Considerações

O primeiro ponto medido da trilha supervisionada (**NER-14**, smoke test de `15.000` docs × `1` época com `bertimbau_large` pós-DAPT e pesos mestres `fp32` + `bf16` autocast) alcançou no teste cego de `3.000` processos CNJ-20 inéditos **`f1_cauda = 0,8804`** (`POLO_ATIVO = 0,8127`, `ADVOGADO = 0,8284`, `MAGISTRADO = 1,0000`), `strict_micro_f1 = 0,8700`, `strict_macro_f1 = 0,8511` e `0` transições BIOES ilegais após o decodificador Viterbi (`3.083 → 0`), contra o piso `0` de papel processual no zero-shot.

Como **prévia comparativa de smoke** (não oficial: `15.000` treino / `3.000` val / `1` época na L40 48 GB com `bioes_buckets`, avaliada integralmente nos **`28.012` documentos do teste cego completo** — detalhes em [experimento_05.md](experimento_05.md#pr%C3%A9via-comparativa-dos-3-modelos-l40-48-gb--teste-cego-completo-de-28012-docs)), os três modelos apresentaram a seguinte tendência preliminar:

| Modelo (prévia smoke `15k × 1 ep`, teste `28.012` docs) | `f1_cauda` | `strict_micro_f1` | `strict_macro_f1` | `f1_macro_raros` | `pr_auc_macro` | `ece` | Tempo treino+val |
|---|---:|---:|---:|---:|---:|---:|---:|
| `modelo_stj` (`stjiris`, 67k) | 0,8951 | 0,8908 | **0,8763** | **0,8326** | **0,9284** | 0,0065 | **886,24 s** |
| `modelo_stj_desotimizado` (`BC-05`, 29,8k) | **0,8979** | **0,8909** | 0,8684 | 0,8081 | 0,9282 | **0,0055** | 985,22 s |
| `modelo_bert` (`bertimbau_large`, 67k) | 0,8931 | 0,8866 | 0,8648 | 0,8040 | 0,9178 | 0,0066 | 913,71 s |

Na prévia de 1 época, `modelo_stj` e `stj_desotimizado` ficaram em empate técnico na cauda (`Δ = +0,0028 < 0,005`) e no `strict_micro_f1` (`Δ = +0,0001`), enquanto `modelo_stj` liderou com folga em `f1_macro_raros` (`+2,45 pp` / `+2,86 pp`), `strict_macro_f1` (`+0,79 pp` / `+1,15 pp`) e velocidade (`-10,0%` no tempo total).

As três corridas oficiais completas (`109.007` docs de treino × `3` épocas em NVIDIA L40 48 GB, avaliadas sobre todos os **`28.012` documentos do teste cego**) foram **concluídas**, alcançando empate técnico em qualidade de extração ($\Delta < 0,005$) com vantagem clara de eficiência computacional para **`ner_stjiris`**. O relatório final consolidado, incluindo curvas ROC/PR/calibração e prova de extrapolação *Smoke → Full*, encontra-se diretamente em **[`relatorio_final_ner_finetune.md`](relatorio_final_ner_finetune.md)** e **[`comparacao_modelos_sondagem_ner.md`](comparacao_modelos_sondagem_ner.md)** *(além da suíte modular em [`../relatorios/00_indice_relatorio_ner.md`](../relatorios/00_indice_relatorio_ner.md))*:

| Experimento / Modelo | Vocab | `f1_cauda` | `strict_micro` | `strict_macro` | `f1_macro_raros` | `ECE` | Tempo Total (L40) | Inferência (`docs/s`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `NER-16` (`ner_stjiris`) | `67.212` | `0,9486` | `0,9499` | `0,9526` | `0,9575` | `0,00279` | **`312,31 min`** (`-9,6%`) | **`52,13`** |
| `NER-15` (`ner_bert`) | `67.030` | `0,9480` | `0,9497` | **`0,9531`** | **`0,9587`** | `0,00268` | `321,59 min` (`-6,9%`) | `51,76` |
| `NER-17` (`ner_stjiris_desotimizado`) | `29.794` | **`0,9506`** | **`0,9514`** | `0,9528` | `0,9549` | **`0,00196`** | `345,59 min` | `48,49` |

- **Veredito oficial:** `Δ f1_cauda = 0,25 pp`, `Δ strict_micro = 0,17 pp` e `Δ strict_macro = 0,05 pp` ficam abaixo de `0,5 pp` (empate técnico em F1), com **`0` transições BIOES ilegais pós-Viterbi** nos 3 modelos. O modelo `ner_stjiris` (`67,2k`) reduziu em **`9,6%`** o tempo total de treinamento e em **`9,1%`** as janelas de teste (`64.865` vs. `71.345`), liderando também a fatia `deduplicado` (`f1_cauda = 0,9788`) e a menor taxa de violações cruas pré-Viterbi (`5.099`).
