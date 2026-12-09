# Resultados

Confronto das expectativas (`expectativas.md`) com os retornos reais: jsonl do protocolo e JSON de resultado de cada variante treinada/avaliada, ambos em `transf_estatisticas`. Onde há várias variantes, cada uma tem a sua linha.

Contagem: 12 registrada.

## Confronto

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

## Arquivos de resultado

- [`modelos_treinados/comparativo_curvas_ner_full.png`](../../../transf_estatisticas/m5_ner/finetune/modelos_treinados/comparativo_curvas_ner_full.png)
- [`modelos_treinados/comparativo_entidades_fatias_ner.png`](../../../transf_estatisticas/m5_ner/finetune/modelos_treinados/comparativo_entidades_fatias_ner.png)
- [`modelos_treinados/curvas_roc_pr_calibracao_ner.png`](../../../transf_estatisticas/m5_ner/finetune/modelos_treinados/curvas_roc_pr_calibracao_ner.png)
- [`modelos_treinados/extrapolacao_smoke_vs_full_ner.png`](../../../transf_estatisticas/m5_ner/finetune/modelos_treinados/extrapolacao_smoke_vs_full_ner.png)
- [`modelos_treinados/ner_bert/curvas_roc_pr_test.json`](../../../transf_estatisticas/m5_ner/finetune/modelos_treinados/ner_bert/curvas_roc_pr_test.json)
- [`modelos_treinados/ner_bert/curvas_roc_pr_validation.json`](../../../transf_estatisticas/m5_ner/finetune/modelos_treinados/ner_bert/curvas_roc_pr_validation.json)
- [`modelos_treinados/ner_bert/relatorio_avaliacao_test.json`](../../../transf_estatisticas/m5_ner/finetune/modelos_treinados/ner_bert/relatorio_avaliacao_test.json)
- [`modelos_treinados/ner_bert/relatorio_avaliacao_test.md`](../../../transf_estatisticas/m5_ner/finetune/modelos_treinados/ner_bert/relatorio_avaliacao_test.md)
- [`modelos_treinados/ner_bert/relatorio_avaliacao_validation.json`](../../../transf_estatisticas/m5_ner/finetune/modelos_treinados/ner_bert/relatorio_avaliacao_validation.json)
- [`modelos_treinados/ner_bert/relatorio_avaliacao_validation.md`](../../../transf_estatisticas/m5_ner/finetune/modelos_treinados/ner_bert/relatorio_avaliacao_validation.md)
- [`modelos_treinados/ner_bert/resumo_treino_ner.json`](../../../transf_estatisticas/m5_ner/finetune/modelos_treinados/ner_bert/resumo_treino_ner.json)
- [`modelos_treinados/ner_bert/telemetria_completa_treino.json`](../../../transf_estatisticas/m5_ner/finetune/modelos_treinados/ner_bert/telemetria_completa_treino.json)
- [`modelos_treinados/ner_stjiris/curvas_roc_pr_test.json`](../../../transf_estatisticas/m5_ner/finetune/modelos_treinados/ner_stjiris/curvas_roc_pr_test.json)
- [`modelos_treinados/ner_stjiris/curvas_roc_pr_validation.json`](../../../transf_estatisticas/m5_ner/finetune/modelos_treinados/ner_stjiris/curvas_roc_pr_validation.json)
- [`modelos_treinados/ner_stjiris/relatorio_avaliacao_test.json`](../../../transf_estatisticas/m5_ner/finetune/modelos_treinados/ner_stjiris/relatorio_avaliacao_test.json)
- [`modelos_treinados/ner_stjiris/relatorio_avaliacao_test.md`](../../../transf_estatisticas/m5_ner/finetune/modelos_treinados/ner_stjiris/relatorio_avaliacao_test.md)
- [`modelos_treinados/ner_stjiris/relatorio_avaliacao_validation.json`](../../../transf_estatisticas/m5_ner/finetune/modelos_treinados/ner_stjiris/relatorio_avaliacao_validation.json)
- [`modelos_treinados/ner_stjiris/relatorio_avaliacao_validation.md`](../../../transf_estatisticas/m5_ner/finetune/modelos_treinados/ner_stjiris/relatorio_avaliacao_validation.md)
- [`modelos_treinados/ner_stjiris/resumo_treino_ner.json`](../../../transf_estatisticas/m5_ner/finetune/modelos_treinados/ner_stjiris/resumo_treino_ner.json)
- [`modelos_treinados/ner_stjiris/telemetria_completa_treino.json`](../../../transf_estatisticas/m5_ner/finetune/modelos_treinados/ner_stjiris/telemetria_completa_treino.json)
- [`modelos_treinados/ner_stjiris_desotimizado/curvas_roc_pr_test.json`](../../../transf_estatisticas/m5_ner/finetune/modelos_treinados/ner_stjiris_desotimizado/curvas_roc_pr_test.json)
- [`modelos_treinados/ner_stjiris_desotimizado/curvas_roc_pr_validation.json`](../../../transf_estatisticas/m5_ner/finetune/modelos_treinados/ner_stjiris_desotimizado/curvas_roc_pr_validation.json)
- [`modelos_treinados/ner_stjiris_desotimizado/relatorio_avaliacao_test.json`](../../../transf_estatisticas/m5_ner/finetune/modelos_treinados/ner_stjiris_desotimizado/relatorio_avaliacao_test.json)
- [`modelos_treinados/ner_stjiris_desotimizado/relatorio_avaliacao_test.md`](../../../transf_estatisticas/m5_ner/finetune/modelos_treinados/ner_stjiris_desotimizado/relatorio_avaliacao_test.md)
- [`modelos_treinados/ner_stjiris_desotimizado/relatorio_avaliacao_validation.json`](../../../transf_estatisticas/m5_ner/finetune/modelos_treinados/ner_stjiris_desotimizado/relatorio_avaliacao_validation.json)
- [`modelos_treinados/ner_stjiris_desotimizado/relatorio_avaliacao_validation.md`](../../../transf_estatisticas/m5_ner/finetune/modelos_treinados/ner_stjiris_desotimizado/relatorio_avaliacao_validation.md)
- [`modelos_treinados/ner_stjiris_desotimizado/resumo_treino_ner.json`](../../../transf_estatisticas/m5_ner/finetune/modelos_treinados/ner_stjiris_desotimizado/resumo_treino_ner.json)
- [`modelos_treinados/ner_stjiris_desotimizado/telemetria_completa_treino.json`](../../../transf_estatisticas/m5_ner/finetune/modelos_treinados/ner_stjiris_desotimizado/telemetria_completa_treino.json)
- [`modelos_treinados/smoke_bertimbau/curvas_roc_pr_test.json`](../../../transf_estatisticas/m5_ner/finetune/modelos_treinados/smoke_bertimbau/curvas_roc_pr_test.json)
- [`modelos_treinados/smoke_bertimbau/curvas_roc_pr_validation.json`](../../../transf_estatisticas/m5_ner/finetune/modelos_treinados/smoke_bertimbau/curvas_roc_pr_validation.json)
- [`modelos_treinados/smoke_bertimbau/relatorio_avaliacao_test.json`](../../../transf_estatisticas/m5_ner/finetune/modelos_treinados/smoke_bertimbau/relatorio_avaliacao_test.json)
- [`modelos_treinados/smoke_bertimbau/relatorio_avaliacao_test.md`](../../../transf_estatisticas/m5_ner/finetune/modelos_treinados/smoke_bertimbau/relatorio_avaliacao_test.md)
- [`modelos_treinados/smoke_bertimbau/relatorio_avaliacao_validation.json`](../../../transf_estatisticas/m5_ner/finetune/modelos_treinados/smoke_bertimbau/relatorio_avaliacao_validation.json)
- [`modelos_treinados/smoke_bertimbau/relatorio_avaliacao_validation.md`](../../../transf_estatisticas/m5_ner/finetune/modelos_treinados/smoke_bertimbau/relatorio_avaliacao_validation.md)
- [`modelos_treinados/smoke_bertimbau/resumo_treino_ner.json`](../../../transf_estatisticas/m5_ner/finetune/modelos_treinados/smoke_bertimbau/resumo_treino_ner.json)
- [`modelos_treinados/smoke_bertimbau/telemetria_completa_treino.json`](../../../transf_estatisticas/m5_ner/finetune/modelos_treinados/smoke_bertimbau/telemetria_completa_treino.json)
- [`modelos_treinados/smoke_stjiris/curvas_roc_pr_test.json`](../../../transf_estatisticas/m5_ner/finetune/modelos_treinados/smoke_stjiris/curvas_roc_pr_test.json)
- [`modelos_treinados/smoke_stjiris/curvas_roc_pr_validation.json`](../../../transf_estatisticas/m5_ner/finetune/modelos_treinados/smoke_stjiris/curvas_roc_pr_validation.json)
- [`modelos_treinados/smoke_stjiris/relatorio_avaliacao_test.json`](../../../transf_estatisticas/m5_ner/finetune/modelos_treinados/smoke_stjiris/relatorio_avaliacao_test.json)
- [`modelos_treinados/smoke_stjiris/relatorio_avaliacao_test.md`](../../../transf_estatisticas/m5_ner/finetune/modelos_treinados/smoke_stjiris/relatorio_avaliacao_test.md)
- [`modelos_treinados/smoke_stjiris/relatorio_avaliacao_validation.json`](../../../transf_estatisticas/m5_ner/finetune/modelos_treinados/smoke_stjiris/relatorio_avaliacao_validation.json)
- [`modelos_treinados/smoke_stjiris/relatorio_avaliacao_validation.md`](../../../transf_estatisticas/m5_ner/finetune/modelos_treinados/smoke_stjiris/relatorio_avaliacao_validation.md)
- [`modelos_treinados/smoke_stjiris/resumo_treino_ner.json`](../../../transf_estatisticas/m5_ner/finetune/modelos_treinados/smoke_stjiris/resumo_treino_ner.json)
- [`modelos_treinados/smoke_stjiris/telemetria_completa_treino.json`](../../../transf_estatisticas/m5_ner/finetune/modelos_treinados/smoke_stjiris/telemetria_completa_treino.json)
- [`modelos_treinados/smoke_stjiris_desotimizado/curvas_roc_pr_test.json`](../../../transf_estatisticas/m5_ner/finetune/modelos_treinados/smoke_stjiris_desotimizado/curvas_roc_pr_test.json)
- [`modelos_treinados/smoke_stjiris_desotimizado/curvas_roc_pr_validation.json`](../../../transf_estatisticas/m5_ner/finetune/modelos_treinados/smoke_stjiris_desotimizado/curvas_roc_pr_validation.json)
- [`modelos_treinados/smoke_stjiris_desotimizado/relatorio_avaliacao_test.json`](../../../transf_estatisticas/m5_ner/finetune/modelos_treinados/smoke_stjiris_desotimizado/relatorio_avaliacao_test.json)
- [`modelos_treinados/smoke_stjiris_desotimizado/relatorio_avaliacao_test.md`](../../../transf_estatisticas/m5_ner/finetune/modelos_treinados/smoke_stjiris_desotimizado/relatorio_avaliacao_test.md)
- [`modelos_treinados/smoke_stjiris_desotimizado/relatorio_avaliacao_validation.json`](../../../transf_estatisticas/m5_ner/finetune/modelos_treinados/smoke_stjiris_desotimizado/relatorio_avaliacao_validation.json)
- [`modelos_treinados/smoke_stjiris_desotimizado/relatorio_avaliacao_validation.md`](../../../transf_estatisticas/m5_ner/finetune/modelos_treinados/smoke_stjiris_desotimizado/relatorio_avaliacao_validation.md)
- [`modelos_treinados/smoke_stjiris_desotimizado/resumo_treino_ner.json`](../../../transf_estatisticas/m5_ner/finetune/modelos_treinados/smoke_stjiris_desotimizado/resumo_treino_ner.json)
- [`modelos_treinados/smoke_stjiris_desotimizado/telemetria_completa_treino.json`](../../../transf_estatisticas/m5_ner/finetune/modelos_treinados/smoke_stjiris_desotimizado/telemetria_completa_treino.json)

## Reprodução

Código autônomo: [`transf_experimentos/m5_ner/finetune/workspace/COMO_RODAR.md`](../../../transf_experimentos/m5_ner/finetune/workspace/COMO_RODAR.md).
