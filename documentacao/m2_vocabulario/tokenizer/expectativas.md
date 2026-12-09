# Expectativas

Os números abaixo são previsão. A conversa e os relatórios de treino dizem o que se espera; a medição entra em `metricas.md` a partir do jsonl.
A tabela é a que o acompanhamento compara. Texto fora da tabela não entra no juízo.

| id_metrica | operador | limiar | referencia |
|---|---|---|---|
| tokens_por_palavra | informativa |  | Conversa: 1,35 no WordPiece geral e 1,06 a 1,10 no PJe. Hipótese. |
| queda_relativa | maior_ou_igual | 0.10 | Decisão de janela. A conversa projeta cerca de 0,215 se 1,35 e 1,06 se confirmarem. |
| palavras_a_mais_na_janela | informativa |  | Projeção de cerca de 0,27 se a queda de 0,215 se confirmar. |
| tokens_por_palavra_bpe_qwen | informativa |  | BPE original de Qwen/Qwen2.5-1.5B-Instruct. A amostra 2,5178 não é este retorno. |
| tokens_por_palavra_bpe_roberta | informativa |  | BPE original de rdenadai/BR_BERTo. A amostra 2,8849 não é este retorno. |
| tokens_por_palavra_bpe_qwen_estendido | informativa |  | Mesmo recorte, depois do acréscimo ao BPE do Qwen. |
| tokens_por_palavra_bpe_roberta_estendido | informativa |  | Mesmo recorte, depois do acréscimo ao BPE da RoBERTa. |
| queda_relativa_bpe_qwen | maior_ou_igual | 0.10 | BPE estendido contra o BPE original do Qwen, no held-out, fora de ids_treino.json. |
| queda_relativa_bpe_roberta | maior_ou_igual | 0.10 | BPE estendido contra o BPE original da RoBERTa, no held-out, fora de ids_treino.json. |

`informativa` só registra o número. `maior_ou_igual` e `menor_ou_igual` comparam com o limiar. `maior_que:experimento_01` exige um retorno de outro ponto acima do piso daquele ponto.
Enquanto o jsonl não trouxer a métrica, o juízo fica pendente. Pendente não é frustração.

`queda_relativa` continua sendo o portão do WordPiece contra o BERTimbau. `queda_relativa_bpe_qwen` e `queda_relativa_bpe_roberta` comparam o BPE estendido com o BPE original do mesmo modelo. A amostra de 20.000 documentos (Qwen 2,5178, RoBERTa 2,8849, BERTimbau e STJ IRIS 2,2186) não preenche essas linhas.

As fertilidades da extensão cased também ficam fora da tabela. São chamadas diretas de `02_benchmark_fertilidade.py`, sem `gravar()` e sem linha no jsonl, então não marcam `queda_relativa` como alcançada nem como frustrada. No recorte de 1.042.000 documentos e 540.879.878 palavras, o STJ original ficou em 2,0566, `vocab_stjiris` em 1,8305 (queda 0,1099) e `vocab_bertimbau_large` em 1,9008 (queda 0,0758). No recorte de 20.000 documentos e 7.526.781 palavras, o STJ original ficou em 2,2186, `vocab_stjiris` em 1,9410 (queda 0,1251) e `vocab_bertimbau_large` em 2,0347 (queda 0,0829). O 0,3168 do confronto continua o WordPiece em minúsculas.
