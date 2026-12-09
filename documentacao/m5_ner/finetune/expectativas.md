# Expectativas

Os números abaixo são previsão. A conversa e os relatórios de treino dizem o que se espera; a medição entra em `metricas.md` a partir do jsonl.
A tabela é a que o acompanhamento compara. Texto fora da tabela não entra no juízo.

| id_metrica | operador | limiar | referencia |
|---|---|---|---|
| f1_polo_ativo | informativa |  | Efeito prático se a diferença contra o controle passar de 0,005 na vista cauda. |
| f1_advogado | informativa |  | Mesma regra da cauda. |
| f1_magistrado | informativa |  | Mesma regra da cauda. |

`informativa` só registra o número. `maior_ou_igual` e `menor_ou_igual` comparam com o limiar. `maior_que:experimento_01` exige um retorno de outro ponto acima do piso daquele ponto.
Enquanto o jsonl não trouxer a métrica, o juízo fica pendente. Pendente não é frustração.
