# Resumo

Considerações depois da corrida. O bloco entre os marcadores foi regenerado em `documentacao` cruzando o jsonl com os JSON de resultado (detalhe em `resultados.md`).

## Confronto com as expectativas

<!-- confronto:inicio -->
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
<!-- confronto:fim -->

## Considerações

A documentação desta pasta vai do profiling aos três criadores de buckets. Quem grava `.bin` e manifesto é `_motor_buckets_dataset.py`. O treino do encoder está em `dapt_bert/`.

O confronto de BC-16 fica com a última linha: 1.041.566 arquivos e 147 tipos. O perfil que o montador leu é `corpus_deduplicado/perfil_classes.json`, de `2026-11-25T04:54:59Z`, com 455.953 documentos e 139 tipos. O `profiling_corpus.jsonl` citado dentro desse perfil não está nesta árvore.

O confronto de BC-17 fica com a linha de `2026-11-16T06:52:00Z`. Os três JSON de janela dessa varredura não estão nesta árvore.

O confronto de BC-18 fica com a última linha, o corte de 25.000 documentos e 115 grupos. Os outros três corpora estão nos manifestos: 50.000, 150.000 e 455.953, este último com pedido de 1.060.000. Os quatro são DAPT em MLM, semente 42, vista canônica, piso 1 e 0 faltantes. TAPT e CLM não foram gravados. A amostra do piloto, `04_amostra_estratificada.py`, não tem jsonl neste depósito.

A deduplicação, experimento 05, leu 1.041.566 documentos e reteve 455.953 permutações. A linha cita `deduplicacao/manifesto_deduplicacao.json`. Os buckets do BERT, experimento 06, ainda não estão no depósito. Os buckets do S5, experimento 07, estão em `buckets_s5_clm_4k/`: 502.520 janelas de treino e 26.332 de validação, gravadas por `dataset_creator_qwen_clm.py`. O `dataset_creator_causal.py` não tem pasta neste depósito. `treinar_dapt_bert.py` espera os buckets do experimento 06.
