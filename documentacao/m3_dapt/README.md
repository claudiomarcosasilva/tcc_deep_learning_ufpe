# M3 — DAPT

| experimento | situação | documentação | estatísticas | código |
|---|---|---|---|---|
| `adaptacao` | executado; 1 pendente, 2 registrada | [adaptacao/](adaptacao/resultados.md) | [stats](../../transf_estatisticas/m3_dapt/adaptacao) | [workspace](../../transf_experimentos/m3_dapt/adaptacao/workspace) |
| `dapt_bert` | executado; 5 registrada | [dapt_bert/](dapt_bert/resultados.md) | [stats](../../transf_estatisticas/m3_dapt/dapt_bert) | [workspace](../../transf_experimentos/m3_dapt/dapt_bert/workspace) |

- **`adaptacao`**: Amostra estratificada (BC-04: 198.677 no piloto 200k, 888.303 no total), DAPT STJ IRIS (BC-05) e corpus DAPT (BC-15).
- **`dapt_bert`**: DAPT MLM de BERTimbau large, STJ IRIS e STJ IRIS desotimizado sobre os buckets do `dataset_creator`.
