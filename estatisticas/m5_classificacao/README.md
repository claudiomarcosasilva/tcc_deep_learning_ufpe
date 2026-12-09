# Estatísticas — Marco 5 — Classificação funcional (`taxonomia_v1`, 60 classes)

| experimento | arquivos | MB | workspace do código |
|---|---:|---:|---|
| `preparacao/` | 5 | 0.03 | `transf_experimentos/m5_classificacao/preparacao/workspace` |
| `prospecta_api/` | 5 | 0.04 | `transf_experimentos/m5_classificacao/prospecta_api/workspace` |
| `tipo_fino/` | 77 | 2.31 | `transf_experimentos/m5_classificacao/tipo_fino/workspace` |

## preparacao

- `preparacao/template_250000/agressivo/taxonomia_v1/splits/resumo_splits.json`
- `preparacao/template_*/{base,agressivo}/manifesto.json`

## prospecta_api

- `prospecta_api/template_250000/agressivo/taxonomia_v1/reclassificacao_cauda/auditoria_rotulos.json`
- `prospecta_api/template_250000/agressivo/taxonomia_v1/reclassificacao_cauda/resumo_reclassificacao.json`
- `prospecta_api/template_250000/agressivo/rotulos/resumo_execucao.json`
- `prospecta_api/cruzamento/resumo_cruzamento.json`

## tipo_fino

- `tipo_fino/treino_completo_5060/comparativo_modelos.md`
- `tipo_fino/treino_completo_5060/{stjiris_tapt,stjiris_desotimizado}/{por_classe.csv,confusoes_top30.csv,relatorio_experimento.json}`
- `tipo_fino/smoke_5060*/ e smoke_xl_duelo_5060/ (sondas com por_classe e confusões)`
- `tipo_fino/cls_buckets/*/schedules/relatorio_schedules.json`

## Experimentos sem estatística depositada

- familia e avaliacao (pontos do protocolo sem corrida depositada; a avaliação F1-Macro está em `tipo_fino`)
