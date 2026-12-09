# Expectativas

Os números abaixo são previsão. A conversa e os relatórios de treino dizem o que se espera; a medição entra em `metricas.md` a partir do jsonl.
A tabela é a que o acompanhamento compara. Texto fora da tabela não entra no juízo.

| id_metrica | operador | limiar | referencia |
|---|---|---|---|
| recall_mencao | informativa |  | NER-01. IEEE 0,8398 é F1 de outro recorte, não o limiar deste corpus. |
| f1_papel | menor_ou_igual | 0.05 | NER-01. Acima de 0,05 a cabeça LeNER-large já separa papel. Esta linha não julga o NER-10. |
| recall_mencao_overlap | informativa |  | NER-10, camada menção, overlap, no `base_test.jsonl` do BIOES. |
| f1_mencao_exact | informativa |  | NER-10, camada menção, fronteira idêntica. |
| f1_lener | informativa |  | NER-10, ouro mapeado para o tagset da cabeça. Sem limiar de paper. |
| f1_pje | informativa |  | NER-10, rótulo cru. Desencontro de papel, sem limiar inventado. |
| f1_polo_ativo | informativa |  | NER-10, exact de `POLO_ATIVO`. Comparável ao fine-tuning quando os dois tiverem linha neste JSONL. |
| f1_advogado | informativa |  | NER-10, exact de `ADVOGADO`. |
| f1_magistrado | informativa |  | NER-10, exact de `MAGISTRADO`. |

`informativa` só registra o número. `maior_ou_igual` e `menor_ou_igual` comparam com o limiar. `maior_que:experimento_01` exige um retorno de outro ponto acima do piso daquele ponto.
Enquanto o jsonl não trouxer a métrica, o juízo fica pendente. Pendente não é frustração.
