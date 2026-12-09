# Expectativas

Os números abaixo são previsão. A conversa e os relatórios de treino dizem o que se espera; a medição entra em `metricas.md` a partir do jsonl.
A tabela é a que o acompanhamento compara. Texto fora da tabela não entra no juízo.

| id_metrica | operador | limiar | referencia |
|---|---|---|---|
| taxa_fronteira_corpo | maior_que:experimento_01 |  | O melhor ponto que não é a âncora supera a taxa de CORPO da âncora. |
| taxa_fronteira_assinatura | maior_que:experimento_01 |  | A mesma regra para ASSINATURA. |

`informativa` só registra o número. `maior_ou_igual` e `menor_ou_igual` comparam com o limiar. `maior_que:experimento_01` exige um retorno de outro ponto acima do piso daquele ponto.
Enquanto o jsonl não trouxer a métrica, o juízo fica pendente. Pendente não é frustração.
