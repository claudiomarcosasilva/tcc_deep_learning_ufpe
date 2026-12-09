# M5 — Segmentação

| experimento | situação | documentação | estatísticas | código |
|---|---|---|---|---|
| `dataset_cnj20` | executado; 5 alcançada, 1 frustrada, 8 registrada | [dataset_cnj20/](dataset_cnj20/resultados.md) | [stats](../../transf_estatisticas/m5_segmentacao/dataset_cnj20) | [workspace](../../transf_experimentos/m5_segmentacao/dataset_cnj20/workspace) |
| `finetune` | executado; 18 alcançada, 9 registrada | [finetune/](finetune/resultados.md) | [stats](../../transf_estatisticas/m5_segmentacao/finetune) | [workspace](../../transf_experimentos/m5_segmentacao/finetune/workspace) |
| `fronteira` | **descartado**: baseline de âncoras: sem depósito; superado por `segmentacao/finetune` | — | — | [workspace](../../transf_experimentos/m5_segmentacao/fronteira/workspace) |

- **`dataset_cnj20`**: Split disjunto por CNJ-20 (250.000 docs) e buckets de segmentação.
- **`finetune`**: Segmentação 3 estados + Viterbi monotônico, 3 encoders, teste 25.002 docs.

## Relatórios consolidados da fase

- [`relatorios/00_indice_relatorio_segmentacao.md`](relatorios/00_indice_relatorio_segmentacao.md)
- [`relatorios/01_fronteira_e_arquitetura_treino.md`](relatorios/01_fronteira_e_arquitetura_treino.md)
- [`relatorios/02_comparativo_modelos_e_convergencia.md`](relatorios/02_comparativo_modelos_e_convergencia.md)
- [`relatorios/03_analise_fronteiras_tolerancias_e_sintese_tcc.md`](relatorios/03_analise_fronteiras_tolerancias_e_sintese_tcc.md)
