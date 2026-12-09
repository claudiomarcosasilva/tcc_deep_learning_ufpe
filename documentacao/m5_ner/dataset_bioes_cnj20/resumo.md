# Resumo

Considerações depois da corrida. O bloco entre os marcadores foi regenerado em `transf_doc` cruzando o jsonl com os JSON de resultado (detalhe em `resultados.md`).

## Confronto com as expectativas

<!-- confronto:inicio -->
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
<!-- confronto:fim -->

## Considerações

O passe integral no servidor Neuron (`192.168.15.15`) concluiu em **109,74 s** sobre os 216 arquivos de `bioes/segregados/`, indexando **279.323** documentos em **75.310** processos CNJ-20 únicos com **0** colisões entre splits, **0** transições BIOES ilegais e **0** tags OOV em avaliação (todas as **40** tags observadas no universo permanecem representadas).

O `train_balanceado.jsonl` consolidou **109.007** documentos (**53.078** CNJ-20 únicos), elevando a proporção deduplicada de **49,51% → 66,09%**, a presença de peças longas (`> 400` tokens) de **31,19% → 43,41%** e a entropia normalizada de tipos de **0,5440 → 0,5578**. O `validation.jsonl` (**27.824** docs / **7.531** CNJ-20) e o `test.jsonl` (**28.012** docs / **7.531** CNJ-20) preservam a distribuição natural para avaliação sem vazamento. Além disso, `ids_cnj20_livres.jsonl` registra **128.243** documentos deduplicados em **34.235** CNJ-20 totalmente disjuntos do NER.

Os treinamentos supervisionados de `ner/finetune` passam a consumir os buckets em `/srv/refator/trabalho_tcc_deep/resumo_experimentos/ner/bioes_buckets/`.

No ponto **NER-13**, o gerador `dataset_creator_bert_ner.py` materializou os 3 conjuntos de shards `np.memmap` com `integridade_bytes_ok = true` em **600,38 s** totais (`7,7 GB`), confirmando diretamente na tarefa de NER o ganho do vocabulário estendido: `stjiris` (`67.212` tokens) caiu de `365.700` para **`332.550`** janelas no treino (**−9,08%**) e reduziu o total de tokens úteis nos três splits em **−10,82%**, enquanto `bertimbau_large` (`67.030` tokens) reduziu em **−6,62%** as janelas e **−7,64%** os tokens.
