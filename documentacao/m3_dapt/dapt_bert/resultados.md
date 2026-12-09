# Resultados

Confronto das expectativas (`expectativas.md`) com os retornos reais: jsonl do protocolo e JSON de resultado de cada variante treinada/avaliada, ambos em `transf_estatisticas`. Onde há várias variantes, cada uma tem a sua linha.

Contagem: 5 registrada.

## Confronto

| id_metrica | variante | expectativa | retorno | juízo | fonte |
|---|---|---|---|---|---|
| eval_loss_validacao | modelo_bert | informativa | 0.494031 | registrada | m3_dapt/dapt_bert/modelo_bert/relatorio_treino.json → `eval_loss_validacao` |
| eval_loss_validacao | modelo_stj | informativa | 0.513324 | registrada | m3_dapt/dapt_bert/modelo_stj/relatorio_treino.json → `eval_loss_validacao` |
| eval_loss_validacao | modelo_stj_desotimizado | informativa | 0.253118 | registrada | m3_dapt/dapt_bert/modelo_stj_desotimizado/trainer_state.json → último `log_history[].eval_loss` (passo 121165); sem `relatorio_treino.json` |
| pico_vram_gib | modelo_bert | informativa | 19.7303 | registrada | m3_dapt/dapt_bert/modelo_bert/relatorio_treino.json → `pico_vram_gib` |
| pico_vram_gib | modelo_stj | informativa | 19.7741 | registrada | m3_dapt/dapt_bert/modelo_stj/relatorio_treino.json → `pico_vram_gib` |

## Arquivos de resultado

- [`modelo_bert/curvas_treino.csv`](../../../transf_estatisticas/m3_dapt/dapt_bert/modelo_bert/curvas_treino.csv)
- [`modelo_bert/curvas_treino.png`](../../../transf_estatisticas/m3_dapt/dapt_bert/modelo_bert/curvas_treino.png)
- [`modelo_bert/experiment_report.json`](../../../transf_estatisticas/m3_dapt/dapt_bert/modelo_bert/experiment_report.json)
- [`modelo_bert/receita_treino.json`](../../../transf_estatisticas/m3_dapt/dapt_bert/modelo_bert/receita_treino.json)
- [`modelo_bert/relatorio_treino.json`](../../../transf_estatisticas/m3_dapt/dapt_bert/modelo_bert/relatorio_treino.json)
- [`modelo_bert/relatorio_treino.md`](../../../transf_estatisticas/m3_dapt/dapt_bert/modelo_bert/relatorio_treino.md)
- [`modelo_bert/trainer_state.json`](../../../transf_estatisticas/m3_dapt/dapt_bert/modelo_bert/trainer_state.json)
- [`modelo_stj/curvas_treino.csv`](../../../transf_estatisticas/m3_dapt/dapt_bert/modelo_stj/curvas_treino.csv)
- [`modelo_stj/curvas_treino.png`](../../../transf_estatisticas/m3_dapt/dapt_bert/modelo_stj/curvas_treino.png)
- [`modelo_stj/experiment_report.json`](../../../transf_estatisticas/m3_dapt/dapt_bert/modelo_stj/experiment_report.json)
- [`modelo_stj/receita_treino.json`](../../../transf_estatisticas/m3_dapt/dapt_bert/modelo_stj/receita_treino.json)
- [`modelo_stj/relatorio_treino.json`](../../../transf_estatisticas/m3_dapt/dapt_bert/modelo_stj/relatorio_treino.json)
- [`modelo_stj/relatorio_treino.md`](../../../transf_estatisticas/m3_dapt/dapt_bert/modelo_stj/relatorio_treino.md)
- [`modelo_stj/trainer_state.json`](../../../transf_estatisticas/m3_dapt/dapt_bert/modelo_stj/trainer_state.json)
- [`modelo_stj_desotimizado/experiment_report.json`](../../../transf_estatisticas/m3_dapt/dapt_bert/modelo_stj_desotimizado/experiment_report.json)
- [`modelo_stj_desotimizado/protocolo.json`](../../../transf_estatisticas/m3_dapt/dapt_bert/modelo_stj_desotimizado/protocolo.json)
- [`modelo_stj_desotimizado/trainer_state.json`](../../../transf_estatisticas/m3_dapt/dapt_bert/modelo_stj_desotimizado/trainer_state.json)

## Reprodução

Código autônomo: [`transf_experimentos/m3_dapt/dapt_bert/workspace/COMO_RODAR.md`](../../../transf_experimentos/m3_dapt/dapt_bert/workspace/COMO_RODAR.md).
