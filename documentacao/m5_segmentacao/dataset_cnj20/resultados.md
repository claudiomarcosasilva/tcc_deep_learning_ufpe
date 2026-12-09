# Resultados

Confronto das expectativas (`expectativas.md`) com os retornos reais: jsonl do protocolo e JSON de resultado de cada variante treinada/avaliada, ambos em `transf_estatisticas`. Onde há várias variantes, cada uma tem a sua linha.

Contagem: 5 alcançada, 1 frustrada, 8 registrada.

## Confronto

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

## Arquivos de resultado

- [`buckets_cnj20/bertimbau_large/receita_manifesto.json`](../../../transf_estatisticas/m5_segmentacao/dataset_cnj20/buckets_cnj20/bertimbau_large/receita_manifesto.json)
- [`buckets_cnj20/protocolo.json`](../../../transf_estatisticas/m5_segmentacao/dataset_cnj20/buckets_cnj20/protocolo.json)
- [`buckets_cnj20/stjiris/receita_manifesto.json`](../../../transf_estatisticas/m5_segmentacao/dataset_cnj20/buckets_cnj20/stjiris/receita_manifesto.json)
- [`buckets_cnj20/stjiris_desotimizado/receita_manifesto.json`](../../../transf_estatisticas/m5_segmentacao/dataset_cnj20/buckets_cnj20/stjiris_desotimizado/receita_manifesto.json)
- [`manifesto_segmentacao_cnj20.json`](../../../transf_estatisticas/m5_segmentacao/dataset_cnj20/manifesto_segmentacao_cnj20.json)
- [`protocolo.json`](../../../transf_estatisticas/m5_segmentacao/dataset_cnj20/protocolo.json)

## Reprodução

Código autônomo: [`transf_experimentos/m5_segmentacao/dataset_cnj20/workspace/COMO_RODAR.md`](../../../transf_experimentos/m5_segmentacao/dataset_cnj20/workspace/COMO_RODAR.md).
