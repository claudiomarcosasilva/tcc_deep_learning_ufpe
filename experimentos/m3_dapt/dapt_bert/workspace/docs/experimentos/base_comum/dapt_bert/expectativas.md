# Expectativas

Os números abaixo são previsão. A medição entra em `metricas.md` a partir do jsonl deste experimento.
A tabela é a que o acompanhamento compara. Texto fora da tabela não entra no juízo.

| id_metrica | operador | limiar | referencia |
|---|---|---|---|
| eval_loss_validacao | informativa |  | `relatorio_treino.json` do `--saida`, campo `eval_loss_validacao`. O treino ainda não gravou esse arquivo. |
| pico_vram_gib | informativa |  | O mesmo relatório, campo `pico_vram_gib`. |

`informativa` só registra o número. Enquanto o jsonl não trouxer a métrica, o juízo fica pendente. Pendente não é frustração.
