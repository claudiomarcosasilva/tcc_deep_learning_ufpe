# Resultados

Confronto das expectativas (`expectativas.md`) com os retornos reais: jsonl do protocolo e JSON de resultado de cada variante treinada/avaliada, ambos em `transf_estatisticas`. Onde há várias variantes, cada uma tem a sua linha.

Contagem: 7 alcançada, 7 registrada.

## Confronto

| id_metrica | variante | expectativa | retorno | juízo | fonte |
|---|---|---|---|---|---|
| colisoes_cnj20_total | — | ≤ 0 | 0 | alcançada | m5_ner/dataset_bioes_cnj20/experimento_01.jsonl (NER-12, 2026-11-30) |
| transicoes_bioes_ilegais | — | ≤ 0 | 0 | alcançada | m5_ner/dataset_bioes_cnj20/experimento_01.jsonl (NER-12, 2026-11-30) |
| tags_oov_eval | — | ≤ 0 | 0 | alcançada | m5_ner/dataset_bioes_cnj20/experimento_01.jsonl (NER-12, 2026-11-30) |
| pct_deduplicados_train_balanceado | — | ≥ 60 | 66.09 | alcançada | m5_ner/dataset_bioes_cnj20/experimento_01.jsonl (NER-12, 2026-11-30) |
| entropia_tipos_train_balanceado | — | ≥ 0.55 | 0.5578 | alcançada | m5_ner/dataset_bioes_cnj20/experimento_01.jsonl (NER-12, 2026-11-30) |
| docs_indexados | — | informativa | 279323 | registrada | m5_ner/dataset_bioes_cnj20/experimento_01.jsonl (NER-12, 2026-11-30) |
| cnj20_unicos_ner | — | informativa | 75310 | registrada | m5_ner/dataset_bioes_cnj20/experimento_01.jsonl (NER-12, 2026-11-30) |
| docs_train_balanceado | — | informativa | 109007 | registrada | m5_ner/dataset_bioes_cnj20/experimento_01.jsonl (NER-12, 2026-11-30) |
| docs_livres_fora_ner | — | informativa | 128243 | registrada | m5_ner/dataset_bioes_cnj20/experimento_01.jsonl (NER-12, 2026-11-30) |
| buckets_integridade_ok | — | ≥ 1 | 1 | alcançada | m5_ner/dataset_bioes_cnj20/experimento_02.jsonl (NER-13, 2026-11-30) |
| reducao_pct_tokens_stjiris_vs_original | — | ≥ 10 | 10.82 | alcançada | m5_ner/dataset_bioes_cnj20/experimento_02.jsonl (NER-13, 2026-11-30) |
| janelas_treino_stjiris | — | informativa | 332550 | registrada | m5_ner/dataset_bioes_cnj20/experimento_02.jsonl (NER-13, 2026-11-30) |
| janelas_treino_bertimbau_large | — | informativa | 341589 | registrada | m5_ner/dataset_bioes_cnj20/experimento_02.jsonl (NER-13, 2026-11-30) |
| janelas_treino_stjiris_desotimizado | — | informativa | 365700 | registrada | m5_ner/dataset_bioes_cnj20/experimento_02.jsonl (NER-13, 2026-11-30) |

## Arquivos de resultado

- [`bioes_buckets/bertimbau_large/receita_manifesto.json`](../../../transf_estatisticas/m5_ner/dataset_bioes_cnj20/bioes_buckets/bertimbau_large/receita_manifesto.json)
- [`bioes_buckets/stjiris/receita_manifesto.json`](../../../transf_estatisticas/m5_ner/dataset_bioes_cnj20/bioes_buckets/stjiris/receita_manifesto.json)
- [`bioes_buckets/stjiris_desotimizado/receita_manifesto.json`](../../../transf_estatisticas/m5_ner/dataset_bioes_cnj20/bioes_buckets/stjiris_desotimizado/receita_manifesto.json)
- [`bioes_cnj20/manifesto_bioes_cnj20.json`](../../../transf_estatisticas/m5_ner/dataset_bioes_cnj20/bioes_cnj20/manifesto_bioes_cnj20.json)

## Reprodução

Código autônomo: [`transf_experimentos/m5_ner/dataset_bioes_cnj20/workspace/COMO_RODAR.md`](../../../transf_experimentos/m5_ner/dataset_bioes_cnj20/workspace/COMO_RODAR.md).
