# Resultados

Confronto das expectativas (`expectativas.md`) com os retornos reais: jsonl do protocolo e JSON de resultado de cada variante treinada/avaliada, ambos em `transf_estatisticas`. Onde há várias variantes, cada uma tem a sua linha.

Contagem: 20 registrada.

## Confronto

| id_metrica | variante | expectativa | retorno | juízo | fonte |
|---|---|---|---|---|---|
| arquivos_perfilados | — | informativa | 1041566 | registrada | m2_dataset/dataset_creator/experimento_01.jsonl (BC-16, 2026-11-25) |
| tipos_perfilados | — | informativa | 147 | registrada | m2_dataset/dataset_creator/experimento_01.jsonl (BC-16, 2026-11-25) |
| n_documentos_bert | — | informativa | 1041566 | registrada | m2_dataset/dataset_creator/experimento_02.jsonl (BC-17, 2026-11-16) |
| janelas_bert | — | informativa | 2150347 | registrada | m2_dataset/dataset_creator/experimento_02.jsonl (BC-17, 2026-11-16) |
| ieot_bert | — | informativa | 0.6619 | registrada | m2_dataset/dataset_creator/experimento_02.jsonl (BC-17, 2026-11-16) |
| desperdicio_padding_bert | — | informativa | 0.3381 | registrada | m2_dataset/dataset_creator/experimento_02.jsonl (BC-17, 2026-11-16) |
| janelas_qwen_8k | — | informativa | 1052846 | registrada | m2_dataset/dataset_creator/experimento_02.jsonl (BC-17, 2026-11-16) |
| janelas_qwen_16k | — | informativa | 1042464 | registrada | m2_dataset/dataset_creator/experimento_02.jsonl (BC-17, 2026-11-16) |
| documentos_dataset | — | informativa | 25000 | registrada | m2_dataset/dataset_creator/experimento_04.jsonl (BC-18, 2026-11-28) |
| tipos_no_dataset | — | informativa | 115 | registrada | m2_dataset/dataset_creator/experimento_04.jsonl (BC-18, 2026-11-28) |
| documentos_dedup | — | informativa | 1041566 | registrada | m2_dataset/dataset_creator/experimento_05.jsonl (06, 2026-11-24) |
| arquivos_varridos_dedup | — | informativa | 1040778 | registrada | m2_dataset/dataset_creator/experimento_05.jsonl (06, 2026-11-24) |
| permutacoes_unicas | — | informativa | 455953 | registrada | m2_dataset/dataset_creator/experimento_05.jsonl (06, 2026-11-24) |
| taxa_retencao_pos_interpolacao | — | informativa | 43.81% | registrada | m2_dataset/dataset_creator/experimento_05.jsonl (06, 2026-11-24) |
| janelas_treino | buckets_bert_mlm_adaptativo | informativa | 1454774 | registrada | m2_dataset/dataset_creator/buckets_bert_mlm_adaptativo/receita_manifesto.json → `validacao_portoes.total_janelas_treino` |
| janelas_treino | buckets_stj_mlm_adaptativo | informativa | 1407677 | registrada | m2_dataset/dataset_creator/buckets_stj_mlm_adaptativo/receita_manifesto.json → `validacao_portoes.total_janelas_treino` |
| janelas_validacao | buckets_bert_mlm_adaptativo | informativa | 77999 | registrada | m2_dataset/dataset_creator/buckets_bert_mlm_adaptativo/receita_manifesto.json → `validacao_portoes.total_janelas_validacao` |
| janelas_validacao | buckets_stj_mlm_adaptativo | informativa | 75184 | registrada | m2_dataset/dataset_creator/buckets_stj_mlm_adaptativo/receita_manifesto.json → `validacao_portoes.total_janelas_validacao` |
| total_janelas_treino | — | informativa | 502520 | registrada | m2_dataset/dataset_creator/experimento_07.jsonl (qwen_clm, 2026-11-27) |
| total_janelas_validacao | — | informativa | 26332 | registrada | m2_dataset/dataset_creator/experimento_07.jsonl (qwen_clm, 2026-11-27) |

## Arquivos de resultado

- [`buckets_bert_mlm_adaptativo/receita_manifesto.json`](../../../transf_estatisticas/m2_dataset/dataset_creator/buckets_bert_mlm_adaptativo/receita_manifesto.json)
- [`buckets_s5_clm_4k/receita_manifesto.json`](../../../transf_estatisticas/m2_dataset/dataset_creator/buckets_s5_clm_4k/receita_manifesto.json)
- [`buckets_stj_mlm_adaptativo/receita_manifesto.json`](../../../transf_estatisticas/m2_dataset/dataset_creator/buckets_stj_mlm_adaptativo/receita_manifesto.json)
- [`dapt_mlm_150000/manifesto.json`](../../../transf_estatisticas/m2_dataset/dataset_creator/dapt_mlm_150000/manifesto.json)
- [`dapt_mlm_200000/manifesto.json`](../../../transf_estatisticas/m2_dataset/dataset_creator/dapt_mlm_200000/manifesto.json)
- [`dapt_mlm_25000/manifesto.json`](../../../transf_estatisticas/m2_dataset/dataset_creator/dapt_mlm_25000/manifesto.json)
- [`dapt_mlm_250000/manifesto.json`](../../../transf_estatisticas/m2_dataset/dataset_creator/dapt_mlm_250000/manifesto.json)
- [`dapt_mlm_455953/manifesto.json`](../../../transf_estatisticas/m2_dataset/dataset_creator/dapt_mlm_455953/manifesto.json)
- [`dapt_mlm_50000/manifesto.json`](../../../transf_estatisticas/m2_dataset/dataset_creator/dapt_mlm_50000/manifesto.json)
- [`deduplicacao/auditoria_morfologica/_SUMARIO_GERAL_DUPLICACOES.json`](../../../transf_estatisticas/m2_dataset/dataset_creator/deduplicacao/auditoria_morfologica/_SUMARIO_GERAL_DUPLICACOES.json)
- [`deduplicacao/manifesto_deduplicacao.json`](../../../transf_estatisticas/m2_dataset/dataset_creator/deduplicacao/manifesto_deduplicacao.json)
- [`deduplicacao/tfidf_cabecalho/relatorio_global_consolidado.json`](../../../transf_estatisticas/m2_dataset/dataset_creator/deduplicacao/tfidf_cabecalho/relatorio_global_consolidado.json)
- [`deduplicacao/tfidf_corpo/relatorio_global_consolidado.json`](../../../transf_estatisticas/m2_dataset/dataset_creator/deduplicacao/tfidf_corpo/relatorio_global_consolidado.json)
- [`protocolo.json`](../../../transf_estatisticas/m2_dataset/dataset_creator/protocolo.json)

## Reprodução

Código autônomo: [`transf_experimentos/m2_dataset/dataset_creator/workspace/COMO_RODAR.md`](../../../transf_experimentos/m2_dataset/dataset_creator/workspace/COMO_RODAR.md).
