# Resumo

Considerações depois da corrida. O bloco entre os marcadores é reescrito por `python3 novos_experimentos/base_comum/atualizar_acompanhamento.py`.

## Confronto com as expectativas

<!-- confronto:inicio -->
| id_metrica | expectativa | retorno | juízo |
|---|---|---|---|
| taxa_fronteira_corpo | 0.90 | — | pendente |
| taxa_fronteira_assinatura | 0.95 | — | pendente |
| taxa_ambas_fronteiras_80 | 0.88 | — | pendente |
| violacoes_monotonicas | 0 | — | pendente |
| iou_macro | 0.92 | — | pendente |
| ece_token | 0.03 | — | pendente |
| macro_f1_token | informativa | — | pendente |
| roc_auc_macro_ovr | informativa | — | pendente |
| duracao_treino_segundos | informativa | — | pendente |
<!-- confronto:fim -->

## Considerações

Ciclo completo executado em **NVIDIA L40 (48 GB)** (`pje-inference`, `fp32 master + bf16 autocast`, `SDPA`, `3` épocas, `batch=32`, `accum=1`, `lr=2e-5`) após a regeneração integral dos *buckets* `v2` (`--min-cobertura-assinatura 0.98`, superando o bug de truncamento de cauda diagnosticado em `modelos_treinados/old/`).

- **Expectativas superadas nos `3` modelos completos (`n = 25.002` teste cego):** `CORPO ±80 = 0,99608–0,99688` (meta `0,90`), `ASSINATURA ±80 = 1,00000` com `0` chars de erro em `25.002/25.002` peças (meta `0,95`), `IoU Macro = 0,99880–0,99893` (meta `0,92`), `ECE = 0,000435–0,000454` (meta `<= 0,03`) e **`0` violações monotônicas** via Viterbi (`287–327` violações no `argmax` cru eliminadas).
- **Veredito ablativo (`seg_stjiris` vencedor operacional):** `seg_stjiris` (`67,2k`) empata estatisticamente com `seg_stjiris_desotimizado` (`29,8k`) em `CORPO ±80` (McNemar `p = 0,2912`, `Δ = 0,032 pp`), vence em `Span Exato F1` (`0,993627`), borda exata `0 chars` (`99,044%`), `ECE` (`0,000435`) e `ROC-AUC` (`0,999951`), e entrega **`-8,77%` de tempo de treino (`339,94 min` vs. `372,61 min`)** e **`+9,58%` maior vazão de inferência (`39,24` vs. `35,81 docs/s`)**.
- **`SEG-08` (*Label Shift*, Malik et al., 2022):** mantido implementado em `05_treinar_avaliar_segmentacao.py --usar-label-shift`, porém dispensado neste ciclo porque `ASSINATURA` já saturara em `100,00%` e `56` dos `78–98` erros de `CORPO` são consensuais entre os `3` backbones.
- **Relatório Final Unificado e Prova de Extrapolação (*Smoke → Full*):** ver **[`relatorio_final_segmentacao_finetune.md`](relatorio_final_segmentacao_finetune.md)** e **[`comparacao_modelos_sondagem_seg.md`](comparacao_modelos_sondagem_seg.md)** *(além da suíte modular em [`../relatorios/00_indice_relatorio_segmentacao.md`](../../../../../../../../documentacao/m5_segmentacao/relatorios/00_indice_relatorio_segmentacao.md))*.

