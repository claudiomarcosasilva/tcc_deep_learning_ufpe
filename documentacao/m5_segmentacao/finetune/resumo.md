# Resumo

Considerações depois da corrida. O bloco entre os marcadores foi regenerado em `documentacao` cruzando o jsonl com os JSON de resultado (detalhe em `resultados.md`).

## Confronto com as expectativas

<!-- confronto:inicio -->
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
<!-- confronto:fim -->

## Considerações

Ciclo completo executado em **NVIDIA L40 (48 GB)** (`pje-inference`, `fp32 master + bf16 autocast`, `SDPA`, `3` épocas, `batch=32`, `accum=1`, `lr=2e-5`) após a regeneração integral dos *buckets* `v2` (`--min-cobertura-assinatura 0.98`, superando o bug de truncamento de cauda diagnosticado em `modelos_treinados/old/`).

- **Expectativas superadas nos `3` modelos completos (`n = 25.002` teste cego):** `CORPO ±80 = 0,99608–0,99688` (meta `0,90`), `ASSINATURA ±80 = 1,00000` com `0` chars de erro em `25.002/25.002` peças (meta `0,95`), `IoU Macro = 0,99880–0,99893` (meta `0,92`), `ECE = 0,000435–0,000454` (meta `<= 0,03`) e **`0` violações monotônicas** via Viterbi (`287–327` violações no `argmax` cru eliminadas).
- **Veredito ablativo (`seg_stjiris` vencedor operacional):** `seg_stjiris` (`67,2k`) empata estatisticamente com `seg_stjiris_desotimizado` (`29,8k`) em `CORPO ±80` (McNemar `p = 0,2912`, `Δ = 0,032 pp`), vence em `Span Exato F1` (`0,993627`), borda exata `0 chars` (`99,044%`), `ECE` (`0,000435`) e `ROC-AUC` (`0,999951`), e entrega **`-8,77%` de tempo de treino (`339,94 min` vs. `372,61 min`)** e **`+9,58%` maior vazão de inferência (`39,24` vs. `35,81 docs/s`)**.
- **`SEG-08` (*Label Shift*, Malik et al., 2022):** mantido implementado em `05_treinar_avaliar_segmentacao.py --usar-label-shift`, porém dispensado neste ciclo porque `ASSINATURA` já saturara em `100,00%` e `56` dos `78–98` erros de `CORPO` são consensuais entre os `3` backbones.
- **Relatório Final Unificado e Prova de Extrapolação (*Smoke → Full*):** ver **[`relatorio_final_segmentacao_finetune.md`](relatorio_final_segmentacao_finetune.md)** e **[`comparacao_modelos_sondagem_seg.md`](comparacao_modelos_sondagem_seg.md)** *(além da suíte modular em [`../relatorios/00_indice_relatorio_segmentacao.md`](../relatorios/00_indice_relatorio_segmentacao.md))*.

