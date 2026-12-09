# M5 — NER

| experimento | situação | documentação | estatísticas | código |
|---|---|---|---|---|
| `zeroshot` | executado; 2 alcançada, 1 não executada, 14 registrada | [zeroshot/](zeroshot/resultados.md) | [stats](../../estatisticas/m5_ner/zeroshot) | [workspace](../../experimentos/m5_ner/zeroshot/workspace) |
| `dataset_bioes_cnj20` | executado; 7 alcançada, 7 registrada | [dataset_bioes_cnj20/](dataset_bioes_cnj20/resultados.md) | [stats](../../estatisticas/m5_ner/dataset_bioes_cnj20) | [workspace](../../experimentos/m5_ner/dataset_bioes_cnj20/workspace) |
| `finetune` | executado; 12 registrada | [finetune/](finetune/resultados.md) | [stats](../../estatisticas/m5_ner/finetune) | [workspace](../../experimentos/m5_ner/finetune/workspace) |
| `amostra_colab` | executado; sem jsonl de protocolo | [comando](amostra_colab/README.md) | [stats](../../estatisticas/m5_ner/amostra_colab) | [workspace](../../experimentos/m5_ner/amostra_colab/workspace) |
| `avaliacao` | **descartado**: não executado como experimento próprio; a avaliação por fatia está em `ner/finetune` | — | — | [workspace](../../experimentos/m5_ner/avaliacao/workspace) |
| `residuo` | **descartado**: resíduo generativo: não executado; sem depósito | — | — | [workspace](../../experimentos/m5_ner/residuo/workspace) |

- **`zeroshot`**: Sondas zero-shot NER-10 (legal-BERT) e NER-11 (LeNER-base) em 27.932 documentos.
- **`dataset_bioes_cnj20`**: Reunificação BIOES por CNJ-20, split disjunto, treino balanceado (109.007) e buckets por tokenizador.
- **`finetune`**: Full FT BIOES pós-DAPT (smoke NER-14 + 3 treinos oficiais L40, teste 28.012 docs).
- **`amostra_colab`**: Amostra de inferência NER para os cadernos Colab.

## Relatórios consolidados da fase

- [`relatorios/00_indice_relatorio_ner.md`](relatorios/00_indice_relatorio_ner.md)
- [`relatorios/01_zeroshot_e_arquitetura_treino.md`](relatorios/01_zeroshot_e_arquitetura_treino.md)
- [`relatorios/02_comparativo_modelos_e_convergencia.md`](relatorios/02_comparativo_modelos_e_convergencia.md)
- [`relatorios/03_analise_entidades_fronteiras_e_fatias.md`](relatorios/03_analise_entidades_fronteiras_e_fatias.md)
