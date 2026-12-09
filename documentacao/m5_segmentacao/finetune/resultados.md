# Resultados

Confronto das expectativas (`expectativas.md`) com os retornos reais: jsonl do protocolo e JSON de resultado de cada variante treinada/avaliada, ambos em `transf_estatisticas`. Onde há várias variantes, cada uma tem a sua linha.

Contagem: 18 alcançada, 9 registrada.

## Confronto

| id_metrica | variante | expectativa | retorno | juízo | fonte |
|---|---|---|---|---|---|
| taxa_fronteira_corpo | seg_bert | ≥ 0.90 | 0.99608 | alcançada | m5_segmentacao/finetune/modelos_treinados/seg_bert/resumo_treino_segmentacao.json → `taxa_fronteira_corpo` |
| taxa_fronteira_corpo | seg_stjiris | ≥ 0.90 | 0.99656 | alcançada | m5_segmentacao/finetune/modelos_treinados/seg_stjiris/resumo_treino_segmentacao.json → `taxa_fronteira_corpo` |
| taxa_fronteira_corpo | seg_stjiris_desotimizado | ≥ 0.90 | 0.99688 | alcançada | m5_segmentacao/finetune/modelos_treinados/seg_stjiris_desotimizado/resumo_treino_segmentacao.json → `taxa_fronteira_corpo` |
| taxa_fronteira_assinatura | seg_bert | ≥ 0.95 | 1 | alcançada | m5_segmentacao/finetune/modelos_treinados/seg_bert/resumo_treino_segmentacao.json → `taxa_fronteira_assinatura` |
| taxa_fronteira_assinatura | seg_stjiris | ≥ 0.95 | 1 | alcançada | m5_segmentacao/finetune/modelos_treinados/seg_stjiris/resumo_treino_segmentacao.json → `taxa_fronteira_assinatura` |
| taxa_fronteira_assinatura | seg_stjiris_desotimizado | ≥ 0.95 | 1 | alcançada | m5_segmentacao/finetune/modelos_treinados/seg_stjiris_desotimizado/resumo_treino_segmentacao.json → `taxa_fronteira_assinatura` |
| taxa_ambas_fronteiras_80 | seg_bert | ≥ 0.88 | 0.99608 | alcançada | m5_segmentacao/finetune/modelos_treinados/seg_bert/resumo_treino_segmentacao.json → `taxa_ambas_fronteiras_80` |
| taxa_ambas_fronteiras_80 | seg_stjiris | ≥ 0.88 | 0.99656 | alcançada | m5_segmentacao/finetune/modelos_treinados/seg_stjiris/resumo_treino_segmentacao.json → `taxa_ambas_fronteiras_80` |
| taxa_ambas_fronteiras_80 | seg_stjiris_desotimizado | ≥ 0.88 | 0.99688 | alcançada | m5_segmentacao/finetune/modelos_treinados/seg_stjiris_desotimizado/resumo_treino_segmentacao.json → `taxa_ambas_fronteiras_80` |
| violacoes_monotonicas | seg_bert | ≤ 0 | 0 | alcançada | m5_segmentacao/finetune/modelos_treinados/seg_bert/resumo_treino_segmentacao.json → `violacoes_monotonicas` |
| violacoes_monotonicas | seg_stjiris | ≤ 0 | 0 | alcançada | m5_segmentacao/finetune/modelos_treinados/seg_stjiris/resumo_treino_segmentacao.json → `violacoes_monotonicas` |
| violacoes_monotonicas | seg_stjiris_desotimizado | ≤ 0 | 0 | alcançada | m5_segmentacao/finetune/modelos_treinados/seg_stjiris_desotimizado/resumo_treino_segmentacao.json → `violacoes_monotonicas` |
| iou_macro | seg_bert | ≥ 0.92 | 0.998801 | alcançada | m5_segmentacao/finetune/modelos_treinados/seg_bert/resumo_treino_segmentacao.json → `iou_macro` |
| iou_macro | seg_stjiris | ≥ 0.92 | 0.998824 | alcançada | m5_segmentacao/finetune/modelos_treinados/seg_stjiris/resumo_treino_segmentacao.json → `iou_macro` |
| iou_macro | seg_stjiris_desotimizado | ≥ 0.92 | 0.998929 | alcançada | m5_segmentacao/finetune/modelos_treinados/seg_stjiris_desotimizado/resumo_treino_segmentacao.json → `iou_macro` |
| ece_token | seg_bert | ≤ 0.03 | 0.000437 | alcançada | m5_segmentacao/finetune/modelos_treinados/seg_bert/resumo_treino_segmentacao.json → `ece_token` |
| ece_token | seg_stjiris | ≤ 0.03 | 0.000435 | alcançada | m5_segmentacao/finetune/modelos_treinados/seg_stjiris/resumo_treino_segmentacao.json → `ece_token` |
| ece_token | seg_stjiris_desotimizado | ≤ 0.03 | 0.000454 | alcançada | m5_segmentacao/finetune/modelos_treinados/seg_stjiris_desotimizado/resumo_treino_segmentacao.json → `ece_token` |
| macro_f1_token | seg_bert | informativa | 0.998993 | registrada | m5_segmentacao/finetune/modelos_treinados/seg_bert/relatorio_avaliacao_test.json → `metricas_token.macro_f1_token` |
| macro_f1_token | seg_stjiris | informativa | 0.999025 | registrada | m5_segmentacao/finetune/modelos_treinados/seg_stjiris/relatorio_avaliacao_test.json → `metricas_token.macro_f1_token` |
| macro_f1_token | seg_stjiris_desotimizado | informativa | 0.999078 | registrada | m5_segmentacao/finetune/modelos_treinados/seg_stjiris_desotimizado/relatorio_avaliacao_test.json → `metricas_token.macro_f1_token` |
| roc_auc_macro_ovr | seg_bert | informativa | 0.999933 | registrada | m5_segmentacao/finetune/modelos_treinados/seg_bert/resumo_treino_segmentacao.json → `roc_auc_macro_ovr` |
| roc_auc_macro_ovr | seg_stjiris | informativa | 0.999951 | registrada | m5_segmentacao/finetune/modelos_treinados/seg_stjiris/resumo_treino_segmentacao.json → `roc_auc_macro_ovr` |
| roc_auc_macro_ovr | seg_stjiris_desotimizado | informativa | 0.999919 | registrada | m5_segmentacao/finetune/modelos_treinados/seg_stjiris_desotimizado/resumo_treino_segmentacao.json → `roc_auc_macro_ovr` |
| duracao_treino_segundos | seg_bert | informativa | 21094.4 | registrada | m5_segmentacao/finetune/modelos_treinados/seg_bert/resumo_treino_segmentacao.json → `duracao_treino_segundos` |
| duracao_treino_segundos | seg_stjiris | informativa | 20396.4 | registrada | m5_segmentacao/finetune/modelos_treinados/seg_stjiris/resumo_treino_segmentacao.json → `duracao_treino_segundos` |
| duracao_treino_segundos | seg_stjiris_desotimizado | informativa | 22356.8 | registrada | m5_segmentacao/finetune/modelos_treinados/seg_stjiris_desotimizado/resumo_treino_segmentacao.json → `duracao_treino_segundos` |

## Arquivos de resultado

- [`modelos_treinados/comparativo_curvas_seg_full.png`](../../../transf_estatisticas/m5_segmentacao/finetune/modelos_treinados/comparativo_curvas_seg_full.png)
- [`modelos_treinados/comparativo_fronteiras_tolerancias_seg.png`](../../../transf_estatisticas/m5_segmentacao/finetune/modelos_treinados/comparativo_fronteiras_tolerancias_seg.png)
- [`modelos_treinados/curvas_roc_pr_calibracao_seg.png`](../../../transf_estatisticas/m5_segmentacao/finetune/modelos_treinados/curvas_roc_pr_calibracao_seg.png)
- [`modelos_treinados/extrapolacao_smoke_vs_full_seg.png`](../../../transf_estatisticas/m5_segmentacao/finetune/modelos_treinados/extrapolacao_smoke_vs_full_seg.png)
- [`modelos_treinados/seg_bert/curvas_roc_pr_test.json`](../../../transf_estatisticas/m5_segmentacao/finetune/modelos_treinados/seg_bert/curvas_roc_pr_test.json)
- [`modelos_treinados/seg_bert/curvas_roc_pr_validation.json`](../../../transf_estatisticas/m5_segmentacao/finetune/modelos_treinados/seg_bert/curvas_roc_pr_validation.json)
- [`modelos_treinados/seg_bert/relatorio_avaliacao_test.json`](../../../transf_estatisticas/m5_segmentacao/finetune/modelos_treinados/seg_bert/relatorio_avaliacao_test.json)
- [`modelos_treinados/seg_bert/relatorio_avaliacao_test.md`](../../../transf_estatisticas/m5_segmentacao/finetune/modelos_treinados/seg_bert/relatorio_avaliacao_test.md)
- [`modelos_treinados/seg_bert/relatorio_avaliacao_validation.json`](../../../transf_estatisticas/m5_segmentacao/finetune/modelos_treinados/seg_bert/relatorio_avaliacao_validation.json)
- [`modelos_treinados/seg_bert/relatorio_avaliacao_validation.md`](../../../transf_estatisticas/m5_segmentacao/finetune/modelos_treinados/seg_bert/relatorio_avaliacao_validation.md)
- [`modelos_treinados/seg_bert/resumo_treino_segmentacao.json`](../../../transf_estatisticas/m5_segmentacao/finetune/modelos_treinados/seg_bert/resumo_treino_segmentacao.json)
- [`modelos_treinados/seg_bert/telemetria_completa_treino.json`](../../../transf_estatisticas/m5_segmentacao/finetune/modelos_treinados/seg_bert/telemetria_completa_treino.json)
- [`modelos_treinados/seg_smoke_bert/curvas_roc_pr_test.json`](../../../transf_estatisticas/m5_segmentacao/finetune/modelos_treinados/seg_smoke_bert/curvas_roc_pr_test.json)
- [`modelos_treinados/seg_smoke_bert/curvas_roc_pr_validation.json`](../../../transf_estatisticas/m5_segmentacao/finetune/modelos_treinados/seg_smoke_bert/curvas_roc_pr_validation.json)
- [`modelos_treinados/seg_smoke_bert/relatorio_avaliacao_test.json`](../../../transf_estatisticas/m5_segmentacao/finetune/modelos_treinados/seg_smoke_bert/relatorio_avaliacao_test.json)
- [`modelos_treinados/seg_smoke_bert/relatorio_avaliacao_test.md`](../../../transf_estatisticas/m5_segmentacao/finetune/modelos_treinados/seg_smoke_bert/relatorio_avaliacao_test.md)
- [`modelos_treinados/seg_smoke_bert/relatorio_avaliacao_validation.json`](../../../transf_estatisticas/m5_segmentacao/finetune/modelos_treinados/seg_smoke_bert/relatorio_avaliacao_validation.json)
- [`modelos_treinados/seg_smoke_bert/relatorio_avaliacao_validation.md`](../../../transf_estatisticas/m5_segmentacao/finetune/modelos_treinados/seg_smoke_bert/relatorio_avaliacao_validation.md)
- [`modelos_treinados/seg_smoke_bert/resumo_treino_segmentacao.json`](../../../transf_estatisticas/m5_segmentacao/finetune/modelos_treinados/seg_smoke_bert/resumo_treino_segmentacao.json)
- [`modelos_treinados/seg_smoke_bert/telemetria_completa_treino.json`](../../../transf_estatisticas/m5_segmentacao/finetune/modelos_treinados/seg_smoke_bert/telemetria_completa_treino.json)
- [`modelos_treinados/seg_smoke_stjiris/curvas_roc_pr_test.json`](../../../transf_estatisticas/m5_segmentacao/finetune/modelos_treinados/seg_smoke_stjiris/curvas_roc_pr_test.json)
- [`modelos_treinados/seg_smoke_stjiris/curvas_roc_pr_validation.json`](../../../transf_estatisticas/m5_segmentacao/finetune/modelos_treinados/seg_smoke_stjiris/curvas_roc_pr_validation.json)
- [`modelos_treinados/seg_smoke_stjiris/relatorio_avaliacao_test.json`](../../../transf_estatisticas/m5_segmentacao/finetune/modelos_treinados/seg_smoke_stjiris/relatorio_avaliacao_test.json)
- [`modelos_treinados/seg_smoke_stjiris/relatorio_avaliacao_test.md`](../../../transf_estatisticas/m5_segmentacao/finetune/modelos_treinados/seg_smoke_stjiris/relatorio_avaliacao_test.md)
- [`modelos_treinados/seg_smoke_stjiris/relatorio_avaliacao_validation.json`](../../../transf_estatisticas/m5_segmentacao/finetune/modelos_treinados/seg_smoke_stjiris/relatorio_avaliacao_validation.json)
- [`modelos_treinados/seg_smoke_stjiris/relatorio_avaliacao_validation.md`](../../../transf_estatisticas/m5_segmentacao/finetune/modelos_treinados/seg_smoke_stjiris/relatorio_avaliacao_validation.md)
- [`modelos_treinados/seg_smoke_stjiris/resumo_treino_segmentacao.json`](../../../transf_estatisticas/m5_segmentacao/finetune/modelos_treinados/seg_smoke_stjiris/resumo_treino_segmentacao.json)
- [`modelos_treinados/seg_smoke_stjiris/telemetria_completa_treino.json`](../../../transf_estatisticas/m5_segmentacao/finetune/modelos_treinados/seg_smoke_stjiris/telemetria_completa_treino.json)
- [`modelos_treinados/seg_smoke_stjiris_desotimizado/curvas_roc_pr_test.json`](../../../transf_estatisticas/m5_segmentacao/finetune/modelos_treinados/seg_smoke_stjiris_desotimizado/curvas_roc_pr_test.json)
- [`modelos_treinados/seg_smoke_stjiris_desotimizado/curvas_roc_pr_validation.json`](../../../transf_estatisticas/m5_segmentacao/finetune/modelos_treinados/seg_smoke_stjiris_desotimizado/curvas_roc_pr_validation.json)
- [`modelos_treinados/seg_smoke_stjiris_desotimizado/relatorio_avaliacao_test.json`](../../../transf_estatisticas/m5_segmentacao/finetune/modelos_treinados/seg_smoke_stjiris_desotimizado/relatorio_avaliacao_test.json)
- [`modelos_treinados/seg_smoke_stjiris_desotimizado/relatorio_avaliacao_test.md`](../../../transf_estatisticas/m5_segmentacao/finetune/modelos_treinados/seg_smoke_stjiris_desotimizado/relatorio_avaliacao_test.md)
- [`modelos_treinados/seg_smoke_stjiris_desotimizado/relatorio_avaliacao_validation.json`](../../../transf_estatisticas/m5_segmentacao/finetune/modelos_treinados/seg_smoke_stjiris_desotimizado/relatorio_avaliacao_validation.json)
- [`modelos_treinados/seg_smoke_stjiris_desotimizado/relatorio_avaliacao_validation.md`](../../../transf_estatisticas/m5_segmentacao/finetune/modelos_treinados/seg_smoke_stjiris_desotimizado/relatorio_avaliacao_validation.md)
- [`modelos_treinados/seg_smoke_stjiris_desotimizado/resumo_treino_segmentacao.json`](../../../transf_estatisticas/m5_segmentacao/finetune/modelos_treinados/seg_smoke_stjiris_desotimizado/resumo_treino_segmentacao.json)
- [`modelos_treinados/seg_smoke_stjiris_desotimizado/telemetria_completa_treino.json`](../../../transf_estatisticas/m5_segmentacao/finetune/modelos_treinados/seg_smoke_stjiris_desotimizado/telemetria_completa_treino.json)
- [`modelos_treinados/seg_stjiris/curvas_roc_pr_test.json`](../../../transf_estatisticas/m5_segmentacao/finetune/modelos_treinados/seg_stjiris/curvas_roc_pr_test.json)
- [`modelos_treinados/seg_stjiris/curvas_roc_pr_validation.json`](../../../transf_estatisticas/m5_segmentacao/finetune/modelos_treinados/seg_stjiris/curvas_roc_pr_validation.json)
- [`modelos_treinados/seg_stjiris/relatorio_avaliacao_test.json`](../../../transf_estatisticas/m5_segmentacao/finetune/modelos_treinados/seg_stjiris/relatorio_avaliacao_test.json)
- [`modelos_treinados/seg_stjiris/relatorio_avaliacao_test.md`](../../../transf_estatisticas/m5_segmentacao/finetune/modelos_treinados/seg_stjiris/relatorio_avaliacao_test.md)
- [`modelos_treinados/seg_stjiris/relatorio_avaliacao_validation.json`](../../../transf_estatisticas/m5_segmentacao/finetune/modelos_treinados/seg_stjiris/relatorio_avaliacao_validation.json)
- [`modelos_treinados/seg_stjiris/relatorio_avaliacao_validation.md`](../../../transf_estatisticas/m5_segmentacao/finetune/modelos_treinados/seg_stjiris/relatorio_avaliacao_validation.md)
- [`modelos_treinados/seg_stjiris/resumo_treino_segmentacao.json`](../../../transf_estatisticas/m5_segmentacao/finetune/modelos_treinados/seg_stjiris/resumo_treino_segmentacao.json)
- [`modelos_treinados/seg_stjiris/telemetria_completa_treino.json`](../../../transf_estatisticas/m5_segmentacao/finetune/modelos_treinados/seg_stjiris/telemetria_completa_treino.json)
- [`modelos_treinados/seg_stjiris_desotimizado/curvas_roc_pr_test.json`](../../../transf_estatisticas/m5_segmentacao/finetune/modelos_treinados/seg_stjiris_desotimizado/curvas_roc_pr_test.json)
- [`modelos_treinados/seg_stjiris_desotimizado/curvas_roc_pr_validation.json`](../../../transf_estatisticas/m5_segmentacao/finetune/modelos_treinados/seg_stjiris_desotimizado/curvas_roc_pr_validation.json)
- [`modelos_treinados/seg_stjiris_desotimizado/relatorio_avaliacao_test.json`](../../../transf_estatisticas/m5_segmentacao/finetune/modelos_treinados/seg_stjiris_desotimizado/relatorio_avaliacao_test.json)
- [`modelos_treinados/seg_stjiris_desotimizado/relatorio_avaliacao_test.md`](../../../transf_estatisticas/m5_segmentacao/finetune/modelos_treinados/seg_stjiris_desotimizado/relatorio_avaliacao_test.md)
- [`modelos_treinados/seg_stjiris_desotimizado/relatorio_avaliacao_validation.json`](../../../transf_estatisticas/m5_segmentacao/finetune/modelos_treinados/seg_stjiris_desotimizado/relatorio_avaliacao_validation.json)
- [`modelos_treinados/seg_stjiris_desotimizado/relatorio_avaliacao_validation.md`](../../../transf_estatisticas/m5_segmentacao/finetune/modelos_treinados/seg_stjiris_desotimizado/relatorio_avaliacao_validation.md)
- [`modelos_treinados/seg_stjiris_desotimizado/resumo_treino_segmentacao.json`](../../../transf_estatisticas/m5_segmentacao/finetune/modelos_treinados/seg_stjiris_desotimizado/resumo_treino_segmentacao.json)
- [`modelos_treinados/seg_stjiris_desotimizado/telemetria_completa_treino.json`](../../../transf_estatisticas/m5_segmentacao/finetune/modelos_treinados/seg_stjiris_desotimizado/telemetria_completa_treino.json)

## Reprodução

Código autônomo: [`transf_experimentos/m5_segmentacao/finetune/workspace/COMO_RODAR.md`](../../../transf_experimentos/m5_segmentacao/finetune/workspace/COMO_RODAR.md).
