# Resumo

Considerações depois da corrida. O bloco entre os marcadores foi regenerado em `documentacao` cruzando o jsonl com os JSON de resultado (detalhe em `resultados.md`).

## Confronto com as expectativas

<!-- confronto:inicio -->
| id_metrica | variante | expectativa | retorno | juízo | fonte |
|---|---|---|---|---|---|
| eval_loss_validacao | modelo_bert | informativa | 0.494031 | registrada | m3_dapt/dapt_bert/modelo_bert/relatorio_treino.json → `eval_loss_validacao` |
| eval_loss_validacao | modelo_stj | informativa | 0.513324 | registrada | m3_dapt/dapt_bert/modelo_stj/relatorio_treino.json → `eval_loss_validacao` |
| eval_loss_validacao | modelo_stj_desotimizado | informativa | 0.253118 | registrada | m3_dapt/dapt_bert/modelo_stj_desotimizado/trainer_state.json → último `log_history[].eval_loss` (passo 121165); sem `relatorio_treino.json` |
| pico_vram_gib | modelo_bert | informativa | 19.7303 | registrada | m3_dapt/dapt_bert/modelo_bert/relatorio_treino.json → `pico_vram_gib` |
| pico_vram_gib | modelo_stj | informativa | 19.7741 | registrada | m3_dapt/dapt_bert/modelo_stj/relatorio_treino.json → `pico_vram_gib` |
<!-- confronto:fim -->

## Considerações

O treinador está escrito e o fluxo de ativação aponta os buckets do `dataset_creator_bert_mlm.py`. Essa pasta de buckets não está no depósito, então `--conferir` ainda não tem manifesto e não há `relatorio_treino.json`. A perda de validação e o pico de VRAM seguem pendentes.
