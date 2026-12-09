# M5 — Classificação

| experimento | situação | documentação | estatísticas | código |
|---|---|---|---|---|
| `tipo_fino` | executado; 8 registrada | [tipo_fino/](tipo_fino/resultados.md) | [stats](../../transf_estatisticas/m5_classificacao/tipo_fino) | [workspace](../../transf_experimentos/m5_classificacao/tipo_fino/workspace) |
| `preparacao` | executado; sem documentação de protocolo em `docs/experimentos` | — | [stats](../../transf_estatisticas/m5_classificacao/preparacao) | [workspace](../../transf_experimentos/m5_classificacao/preparacao/workspace) |
| `prospecta_api` | executado; sem documentação de protocolo em `docs/experimentos` | — | [stats](../../transf_estatisticas/m5_classificacao/prospecta_api) | [workspace](../../transf_experimentos/m5_classificacao/prospecta_api/workspace) |
| `familia` | **descartado**: não executado; sem depósito | — | — | [workspace](../../transf_experimentos/m5_classificacao/familia/workspace) |
| `avaliacao` | **descartado**: não executado como experimento próprio; a avaliação está dentro de `tipo_fino` | — | — | [workspace](../../transf_experimentos/m5_classificacao/avaliacao/workspace) |

- **`tipo_fino`**: Classificação de tipo fino (60 classes, `taxonomia_v1`), STJ TAPT vs desotimizado, teste 24.851 docs.
- **`preparacao`**: Preparação do dataset de classificação (templates, taxonomia).
- **`prospecta_api`**: Prospecção de rótulos via API e cruzamento de templates.
