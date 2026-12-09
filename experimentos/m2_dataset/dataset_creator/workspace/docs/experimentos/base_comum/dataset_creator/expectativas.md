# Expectativas

Os números abaixo são previsão. A medição entra em `metricas.md` a partir do jsonl deste experimento.
A tabela é a que o acompanhamento compara. Texto fora da tabela não entra no juízo.
O atualizador fica com a última linha de cada métrica.

| id_metrica | operador | limiar | referencia |
|---|---|---|---|
| arquivos_perfilados | informativa |  | Última linha de `experimento_01.jsonl`. O perfil que o montador leu tem outra contagem, em `corpus_deduplicado/perfil_classes.json`. |
| tipos_perfilados | informativa |  | Classes da mesma linha. |
| n_documentos_bert | informativa |  | Linha de `experimento_02.jsonl`, lida dos três profiling de janela da varredura de 1.041.566. |
| janelas_bert | informativa |  | Janelas de 512 nessa mesma linha. |
| ieot_bert | informativa |  | Eficiência tensorial da janela 512 nessa mesma linha. |
| desperdicio_padding_bert | informativa |  | Complemento do IEOT na janela 512. |
| janelas_qwen_8k | informativa |  | Janela 8192 nessa mesma linha. |
| janelas_qwen_16k | informativa |  | Janela 16384 nessa mesma linha. |
| documentos_dataset | informativa |  | Última linha de `experimento_04.jsonl`. Os quatro `manifesto.json` guardam os outros tamanhos. |
| tipos_no_dataset | informativa |  | Grupos de cota da mesma linha. |
| documentos_dedup | informativa |  | `deduplicacao/manifesto_deduplicacao.json`, `etapas.auditoria_morfologica.total_documentos_corpus`. |
| arquivos_varridos_dedup | informativa |  | Mesmo manifesto, `etapas.interpolacao.total_arquivos_varridos`. |
| permutacoes_unicas | informativa |  | Mesmo manifesto, `total_permutacoes_unicas_geradas`. |
| taxa_retencao_pos_interpolacao | informativa |  | Mesmo manifesto, string `taxa_retencao_pos_interpolacao`. |
| janelas_treino | informativa |  | `receita_manifesto.json` do `dataset_creator_bert_mlm.py`, campo `total_janelas_treino`. A pasta ainda não está no depósito. |
| janelas_validacao | informativa |  | O mesmo manifesto do BERT, campo `total_janelas_validacao`. |
| total_janelas_treino | informativa |  | `buckets_s5_clm_4k/receita_manifesto.json`, campo `total_janelas_treino`. |
| total_janelas_validacao | informativa |  | O mesmo manifesto do S5, campo `total_janelas_validacao`. |

`informativa` só registra o número. Enquanto o jsonl não trouxer a métrica, o juízo fica pendente. Pendente não é frustração.
