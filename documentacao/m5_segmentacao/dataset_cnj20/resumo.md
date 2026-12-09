# Resumo

Considerações depois da corrida. O bloco entre os marcadores foi regenerado em `documentacao` cruzando o jsonl com os JSON de resultado (detalhe em `resultados.md`).

## Confronto com as expectativas

<!-- confronto:inicio -->
| id_metrica | variante | expectativa | retorno | juízo | fonte |
|---|---|---|---|---|---|
| colisoes_cnj20_total | — | ≤ 0 | 0 | alcançada | m5_segmentacao/dataset_cnj20/experimento_01.jsonl (SEG-D01, 2026-12-01) |
| desalinhamentos_posicoes | — | ≤ 0 | 0 | alcançada | m5_segmentacao/dataset_cnj20/experimento_01.jsonl (SEG-D01, 2026-12-01) |
| tv_tipo_train_vs_test | — | ≤ 0.02 | 0.001065 | alcançada | m5_segmentacao/dataset_cnj20/experimento_01.jsonl (SEG-D01, 2026-12-01) |
| tv_curriculum_train_vs_test | — | ≤ 0.02 | 1e-05 | alcançada | m5_segmentacao/dataset_cnj20/experimento_01.jsonl (SEG-D01, 2026-12-01) |
| docs_validos_segmentacao | — | informativa | 250000 | registrada | m5_segmentacao/dataset_cnj20/experimento_01.jsonl (SEG-D01, 2026-12-01) |
| cnj20_unicos_segmentacao | — | informativa | 90401 | registrada | m5_segmentacao/dataset_cnj20/experimento_01.jsonl (SEG-D01, 2026-12-01) |
| docs_train_seg | — | informativa | 199996 | registrada | m5_segmentacao/dataset_cnj20/experimento_01.jsonl (SEG-D01, 2026-12-01) |
| docs_validation_seg | — | informativa | 25002 | registrada | m5_segmentacao/dataset_cnj20/experimento_01.jsonl (SEG-D01, 2026-12-01) |
| docs_test_seg | — | informativa | 25002 | registrada | m5_segmentacao/dataset_cnj20/experimento_01.jsonl (SEG-D01, 2026-12-01) |
| buckets_integridade_ok | — | ≥ 1 | 1 | alcançada | m5_segmentacao/dataset_cnj20/experimento_02.jsonl (SEG-D02, 2026-12-01) |
| reducao_pct_tokens_stjiris_vs_original | — | ≥ 10 | 7.33 | frustrada | m5_segmentacao/dataset_cnj20/experimento_02.jsonl (SEG-D02, 2026-12-01) |
| janelas_treino_stjiris | — | informativa | 400645 | registrada | m5_segmentacao/dataset_cnj20/experimento_02.jsonl (SEG-D02, 2026-12-01) |
| janelas_treino_bertimbau_large | — | informativa | 409689 | registrada | m5_segmentacao/dataset_cnj20/experimento_02.jsonl (SEG-D02, 2026-12-01) |
| janelas_treino_stjiris_desotimizado | — | informativa | 431111 | registrada | m5_segmentacao/dataset_cnj20/experimento_02.jsonl (SEG-D02, 2026-12-01) |
<!-- confronto:fim -->

## Considerações

Execução integral concluída sobre `dapt_mlm_250000/` (`250.000` documentos alinhados, `90.401` processos `CNJ-20` únicos, **`0` colisões** entre splits, `0` desalinhamentos geométricos e `TV <= 0,0011` em `tipo_documento`).

- **Incidente diagnosticado e corrigido no `SEG-D02`:** a primeira corrida de *buckets* registrada em `11:54 UTC` sofreu truncamento nas janelas de cauda (`assinatura ±80 = 57%–61%` nos *smokes* `old/`). A adição da trava `--min-cobertura-assinatura 0.98` e a regeneração completa (`14:45–14:57 UTC`) produziram os *buckets* `v2` integrais (`400.645` / `409.689` / `431.111` janelas de treino), elevando a redução efetiva de `stjiris` vs. `desotimizado` para **`9,83%` em tokens totais** (`238,92M` vs. `264,96M`, e `10,33%` no teste cego) e levando `ASSINATURA` a **`100,00%`** em todos os modelos.
- Ver auditoria forense completa em [`../relatorios/01_fronteira_e_arquitetura_treino.md`](../relatorios/01_fronteira_e_arquitetura_treino.md).

