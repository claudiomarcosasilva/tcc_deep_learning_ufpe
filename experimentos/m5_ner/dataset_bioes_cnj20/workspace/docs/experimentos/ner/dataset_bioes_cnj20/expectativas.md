# Expectativas

Os números abaixo definem os critérios de validação da reorganização BIOES por CNJ-20 e do balanceamento do conjunto de treino. A medição entra em `metricas.md` a partir do jsonl deste experimento (`resumo_experimentos/ner/dataset_bioes_cnj20/experimento_01.jsonl`).
A tabela é a que o acompanhamento compara. Texto fora da tabela não entra no juízo.

| id_metrica | operador | limiar | referencia |
|---|---|---|---|
| colisoes_cnj20_total | menor_ou_igual | 0 | Zero colisão nos 20 primeiros dígitos do CNJ entre train, validation, test e livres. |
| transicoes_bioes_ilegais | menor_ou_igual | 0 | Integridade total da máquina de estados BIOES nos 279.323 documentos. |
| tags_oov_eval | menor_ou_igual | 0 | Nenhuma tag BIOES observada em validation/test ausente em train_balanceado. |
| pct_deduplicados_train_balanceado | maior_ou_igual | 60 | Eleva a fração deduplicada acima do piso bruto (49,51%). |
| entropia_tipos_train_balanceado | maior_ou_igual | 0.55 | Eleva a entropia normalizada de tipos acima do treino completo (0,5440). |
| docs_indexados | informativa |  | Universo reunificado de `bioes/segregados` (216 arquivos). |
| cnj20_unicos_ner | informativa |  | Processos CNJ-20 distintos nos três splits do NER. |
| docs_train_balanceado | informativa |  | Volume final do JSONL balanceado de treino pós-cap, deduplicação e temperatura. |
| docs_livres_fora_ner | informativa |  | Documentos deduplicados cujo CNJ-20 não aparece em nenhum split do NER. |
| buckets_integridade_ok | maior_ou_igual | 1 | Todos os shards .bin/.len/.labels/.word_ids/.doc_idx/.win_idx validados por tamanho exato. |
| reducao_pct_tokens_stjiris_vs_original | maior_ou_igual | 10 | Economia de tokens do vocabulário estendido stjiris (67.212) vs original (29.794) nos splits NER. |
| janelas_treino_stjiris | informativa |  | Quantidade total de janelas (max_length=512, stride=64) em buckets_treino para stjiris. |
| janelas_treino_bertimbau_large | informativa |  | Quantidade total de janelas em buckets_treino para bertimbau_large. |
| janelas_treino_stjiris_desotimizado | informativa |  | Quantidade total de janelas em buckets_treino para stjiris_desotimizado. |

`informativa` só registra o número. `maior_ou_igual` e `menor_ou_igual` comparam com o limiar. Enquanto o jsonl não trouxer a métrica, o juízo fica pendente. Pendente não é frustração.

