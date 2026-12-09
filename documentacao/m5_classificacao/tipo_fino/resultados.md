# Resultados

Confronto das expectativas (`expectativas.md`) com os retornos reais: jsonl do protocolo e JSON de resultado de cada variante treinada/avaliada, ambos em `transf_estatisticas`. Onde há várias variantes, cada uma tem a sua linha.

Contagem: 8 registrada.

## Confronto

| id_metrica | variante | expectativa | retorno | juízo | fonte |
|---|---|---|---|---|---|
| f1_macro | stjiris_tapt | informativa | 0.811451 | registrada | m5_classificacao/tipo_fino/treino_completo_5060/stjiris_tapt/relatorio_experimento.json → `avaliacao_teste.globais.f1_macro` |
| f1_macro | stjiris_desotimizado | informativa | 0.805095 | registrada | m5_classificacao/tipo_fino/treino_completo_5060/stjiris_desotimizado/relatorio_experimento.json → `avaliacao_teste.globais.f1_macro` |
| f1_macro_md5_inedito | stjiris_tapt | informativa | 0.721295 | registrada | m5_classificacao/tipo_fino/treino_completo_5060/stjiris_tapt/relatorio_experimento.json → `avaliacao_teste.por_md5.md5_inedito.f1_macro` |
| f1_macro_md5_inedito | stjiris_desotimizado | informativa | 0.717143 | registrada | m5_classificacao/tipo_fino/treino_completo_5060/stjiris_desotimizado/relatorio_experimento.json → `avaliacao_teste.por_md5.md5_inedito.f1_macro` |
| f1_weighted | stjiris_tapt | informativa | 0.83956 | registrada | m5_classificacao/tipo_fino/treino_completo_5060/stjiris_tapt/relatorio_experimento.json → `avaliacao_teste.globais.f1_weighted` |
| f1_weighted | stjiris_desotimizado | informativa | 0.833662 | registrada | m5_classificacao/tipo_fino/treino_completo_5060/stjiris_desotimizado/relatorio_experimento.json → `avaliacao_teste.globais.f1_weighted` |
| accuracy | stjiris_tapt | informativa | 0.840932 | registrada | m5_classificacao/tipo_fino/treino_completo_5060/stjiris_tapt/relatorio_experimento.json → `avaliacao_teste.globais.accuracy` |
| accuracy | stjiris_desotimizado | informativa | 0.835017 | registrada | m5_classificacao/tipo_fino/treino_completo_5060/stjiris_desotimizado/relatorio_experimento.json → `avaliacao_teste.globais.accuracy` |

## Arquivos de resultado

- [`cls_buckets/bertimbau_large/receita_manifesto.json`](../../../transf_estatisticas/m5_classificacao/tipo_fino/cls_buckets/bertimbau_large/receita_manifesto.json)
- [`cls_buckets/stjiris/receita_manifesto.json`](../../../transf_estatisticas/m5_classificacao/tipo_fino/cls_buckets/stjiris/receita_manifesto.json)
- [`cls_buckets/stjiris_desotimizado/receita_manifesto.json`](../../../transf_estatisticas/m5_classificacao/tipo_fino/cls_buckets/stjiris_desotimizado/receita_manifesto.json)
- [`protocolo.json`](../../../transf_estatisticas/m5_classificacao/tipo_fino/protocolo.json)
- [`smoke_5060/bertimbau_dapt/confusoes_top30.csv`](../../../transf_estatisticas/m5_classificacao/tipo_fino/smoke_5060/bertimbau_dapt/confusoes_top30.csv)
- [`smoke_5060/bertimbau_dapt/curvas_treino.csv`](../../../transf_estatisticas/m5_classificacao/tipo_fino/smoke_5060/bertimbau_dapt/curvas_treino.csv)
- [`smoke_5060/bertimbau_dapt/por_classe.csv`](../../../transf_estatisticas/m5_classificacao/tipo_fino/smoke_5060/bertimbau_dapt/por_classe.csv)
- [`smoke_5060/bertimbau_dapt/relatorio_experimento.json`](../../../transf_estatisticas/m5_classificacao/tipo_fino/smoke_5060/bertimbau_dapt/relatorio_experimento.json)
- [`smoke_5060/bertimbau_dapt/relatorio_experimento.md`](../../../transf_estatisticas/m5_classificacao/tipo_fino/smoke_5060/bertimbau_dapt/relatorio_experimento.md)
- [`smoke_5060/comparativo_modelos.csv`](../../../transf_estatisticas/m5_classificacao/tipo_fino/smoke_5060/comparativo_modelos.csv)
- [`smoke_5060/comparativo_modelos.json`](../../../transf_estatisticas/m5_classificacao/tipo_fino/smoke_5060/comparativo_modelos.json)
- [`smoke_5060/comparativo_modelos.md`](../../../transf_estatisticas/m5_classificacao/tipo_fino/smoke_5060/comparativo_modelos.md)
- [`smoke_5060/stjiris_dapt/confusoes_top30.csv`](../../../transf_estatisticas/m5_classificacao/tipo_fino/smoke_5060/stjiris_dapt/confusoes_top30.csv)
- [`smoke_5060/stjiris_dapt/curvas_treino.csv`](../../../transf_estatisticas/m5_classificacao/tipo_fino/smoke_5060/stjiris_dapt/curvas_treino.csv)
- [`smoke_5060/stjiris_dapt/por_classe.csv`](../../../transf_estatisticas/m5_classificacao/tipo_fino/smoke_5060/stjiris_dapt/por_classe.csv)
- [`smoke_5060/stjiris_dapt/relatorio_experimento.json`](../../../transf_estatisticas/m5_classificacao/tipo_fino/smoke_5060/stjiris_dapt/relatorio_experimento.json)
- [`smoke_5060/stjiris_dapt/relatorio_experimento.md`](../../../transf_estatisticas/m5_classificacao/tipo_fino/smoke_5060/stjiris_dapt/relatorio_experimento.md)
- [`smoke_5060/stjiris_desotimizado/confusoes_top30.csv`](../../../transf_estatisticas/m5_classificacao/tipo_fino/smoke_5060/stjiris_desotimizado/confusoes_top30.csv)
- [`smoke_5060/stjiris_desotimizado/curvas_treino.csv`](../../../transf_estatisticas/m5_classificacao/tipo_fino/smoke_5060/stjiris_desotimizado/curvas_treino.csv)
- [`smoke_5060/stjiris_desotimizado/por_classe.csv`](../../../transf_estatisticas/m5_classificacao/tipo_fino/smoke_5060/stjiris_desotimizado/por_classe.csv)
- [`smoke_5060/stjiris_desotimizado/relatorio_experimento.json`](../../../transf_estatisticas/m5_classificacao/tipo_fino/smoke_5060/stjiris_desotimizado/relatorio_experimento.json)
- [`smoke_5060/stjiris_desotimizado/relatorio_experimento.md`](../../../transf_estatisticas/m5_classificacao/tipo_fino/smoke_5060/stjiris_desotimizado/relatorio_experimento.md)
- [`smoke_5060/stjiris_tapt/confusoes_top30.csv`](../../../transf_estatisticas/m5_classificacao/tipo_fino/smoke_5060/stjiris_tapt/confusoes_top30.csv)
- [`smoke_5060/stjiris_tapt/curvas_treino.csv`](../../../transf_estatisticas/m5_classificacao/tipo_fino/smoke_5060/stjiris_tapt/curvas_treino.csv)
- [`smoke_5060/stjiris_tapt/por_classe.csv`](../../../transf_estatisticas/m5_classificacao/tipo_fino/smoke_5060/stjiris_tapt/por_classe.csv)
- [`smoke_5060/stjiris_tapt/relatorio_experimento.json`](../../../transf_estatisticas/m5_classificacao/tipo_fino/smoke_5060/stjiris_tapt/relatorio_experimento.json)
- [`smoke_5060/stjiris_tapt/relatorio_experimento.md`](../../../transf_estatisticas/m5_classificacao/tipo_fino/smoke_5060/stjiris_tapt/relatorio_experimento.md)
- [`smoke_5060_turbo/comparativo_modelos.csv`](../../../transf_estatisticas/m5_classificacao/tipo_fino/smoke_5060_turbo/comparativo_modelos.csv)
- [`smoke_5060_turbo/comparativo_modelos.json`](../../../transf_estatisticas/m5_classificacao/tipo_fino/smoke_5060_turbo/comparativo_modelos.json)
- [`smoke_5060_turbo/comparativo_modelos.md`](../../../transf_estatisticas/m5_classificacao/tipo_fino/smoke_5060_turbo/comparativo_modelos.md)
- [`smoke_5060_turbo/stjiris_tapt/confusoes_top30.csv`](../../../transf_estatisticas/m5_classificacao/tipo_fino/smoke_5060_turbo/stjiris_tapt/confusoes_top30.csv)
- [`smoke_5060_turbo/stjiris_tapt/curvas_treino.csv`](../../../transf_estatisticas/m5_classificacao/tipo_fino/smoke_5060_turbo/stjiris_tapt/curvas_treino.csv)
- [`smoke_5060_turbo/stjiris_tapt/por_classe.csv`](../../../transf_estatisticas/m5_classificacao/tipo_fino/smoke_5060_turbo/stjiris_tapt/por_classe.csv)
- [`smoke_5060_turbo/stjiris_tapt/relatorio_experimento.json`](../../../transf_estatisticas/m5_classificacao/tipo_fino/smoke_5060_turbo/stjiris_tapt/relatorio_experimento.json)
- [`smoke_5060_turbo/stjiris_tapt/relatorio_experimento.md`](../../../transf_estatisticas/m5_classificacao/tipo_fino/smoke_5060_turbo/stjiris_tapt/relatorio_experimento.md)
- [`smoke_xl_duelo_5060/bertimbau_dapt/confusoes_top30.csv`](../../../transf_estatisticas/m5_classificacao/tipo_fino/smoke_xl_duelo_5060/bertimbau_dapt/confusoes_top30.csv)
- [`smoke_xl_duelo_5060/bertimbau_dapt/curvas_treino.csv`](../../../transf_estatisticas/m5_classificacao/tipo_fino/smoke_xl_duelo_5060/bertimbau_dapt/curvas_treino.csv)
- [`smoke_xl_duelo_5060/bertimbau_dapt/por_classe.csv`](../../../transf_estatisticas/m5_classificacao/tipo_fino/smoke_xl_duelo_5060/bertimbau_dapt/por_classe.csv)
- [`smoke_xl_duelo_5060/bertimbau_dapt/relatorio_experimento.json`](../../../transf_estatisticas/m5_classificacao/tipo_fino/smoke_xl_duelo_5060/bertimbau_dapt/relatorio_experimento.json)
- [`smoke_xl_duelo_5060/bertimbau_dapt/relatorio_experimento.md`](../../../transf_estatisticas/m5_classificacao/tipo_fino/smoke_xl_duelo_5060/bertimbau_dapt/relatorio_experimento.md)
- [`smoke_xl_duelo_5060/comparativo_modelos.csv`](../../../transf_estatisticas/m5_classificacao/tipo_fino/smoke_xl_duelo_5060/comparativo_modelos.csv)
- [`smoke_xl_duelo_5060/comparativo_modelos.json`](../../../transf_estatisticas/m5_classificacao/tipo_fino/smoke_xl_duelo_5060/comparativo_modelos.json)
- [`smoke_xl_duelo_5060/comparativo_modelos.md`](../../../transf_estatisticas/m5_classificacao/tipo_fino/smoke_xl_duelo_5060/comparativo_modelos.md)
- [`smoke_xl_duelo_5060/stjiris_dapt/confusoes_top30.csv`](../../../transf_estatisticas/m5_classificacao/tipo_fino/smoke_xl_duelo_5060/stjiris_dapt/confusoes_top30.csv)
- [`smoke_xl_duelo_5060/stjiris_dapt/curvas_treino.csv`](../../../transf_estatisticas/m5_classificacao/tipo_fino/smoke_xl_duelo_5060/stjiris_dapt/curvas_treino.csv)
- [`smoke_xl_duelo_5060/stjiris_dapt/por_classe.csv`](../../../transf_estatisticas/m5_classificacao/tipo_fino/smoke_xl_duelo_5060/stjiris_dapt/por_classe.csv)
- [`smoke_xl_duelo_5060/stjiris_dapt/relatorio_experimento.json`](../../../transf_estatisticas/m5_classificacao/tipo_fino/smoke_xl_duelo_5060/stjiris_dapt/relatorio_experimento.json)
- [`smoke_xl_duelo_5060/stjiris_dapt/relatorio_experimento.md`](../../../transf_estatisticas/m5_classificacao/tipo_fino/smoke_xl_duelo_5060/stjiris_dapt/relatorio_experimento.md)
- [`smoke_xl_duelo_5060/stjiris_desotimizado/confusoes_top30.csv`](../../../transf_estatisticas/m5_classificacao/tipo_fino/smoke_xl_duelo_5060/stjiris_desotimizado/confusoes_top30.csv)
- [`smoke_xl_duelo_5060/stjiris_desotimizado/curvas_treino.csv`](../../../transf_estatisticas/m5_classificacao/tipo_fino/smoke_xl_duelo_5060/stjiris_desotimizado/curvas_treino.csv)
- [`smoke_xl_duelo_5060/stjiris_desotimizado/por_classe.csv`](../../../transf_estatisticas/m5_classificacao/tipo_fino/smoke_xl_duelo_5060/stjiris_desotimizado/por_classe.csv)
- [`smoke_xl_duelo_5060/stjiris_desotimizado/relatorio_experimento.json`](../../../transf_estatisticas/m5_classificacao/tipo_fino/smoke_xl_duelo_5060/stjiris_desotimizado/relatorio_experimento.json)
- [`smoke_xl_duelo_5060/stjiris_desotimizado/relatorio_experimento.md`](../../../transf_estatisticas/m5_classificacao/tipo_fino/smoke_xl_duelo_5060/stjiris_desotimizado/relatorio_experimento.md)
- [`smoke_xl_duelo_5060/stjiris_tapt/confusoes_top30.csv`](../../../transf_estatisticas/m5_classificacao/tipo_fino/smoke_xl_duelo_5060/stjiris_tapt/confusoes_top30.csv)
- [`smoke_xl_duelo_5060/stjiris_tapt/curvas_treino.csv`](../../../transf_estatisticas/m5_classificacao/tipo_fino/smoke_xl_duelo_5060/stjiris_tapt/curvas_treino.csv)
- [`smoke_xl_duelo_5060/stjiris_tapt/por_classe.csv`](../../../transf_estatisticas/m5_classificacao/tipo_fino/smoke_xl_duelo_5060/stjiris_tapt/por_classe.csv)
- [`smoke_xl_duelo_5060/stjiris_tapt/relatorio_experimento.json`](../../../transf_estatisticas/m5_classificacao/tipo_fino/smoke_xl_duelo_5060/stjiris_tapt/relatorio_experimento.json)
- [`smoke_xl_duelo_5060/stjiris_tapt/relatorio_experimento.md`](../../../transf_estatisticas/m5_classificacao/tipo_fino/smoke_xl_duelo_5060/stjiris_tapt/relatorio_experimento.md)
- [`treino_completo_5060/comparativo_curvas_treino_completo.png`](../../../transf_estatisticas/m5_classificacao/tipo_fino/treino_completo_5060/comparativo_curvas_treino_completo.png)
- [`treino_completo_5060/comparativo_modelos.csv`](../../../transf_estatisticas/m5_classificacao/tipo_fino/treino_completo_5060/comparativo_modelos.csv)
- [`treino_completo_5060/comparativo_modelos.json`](../../../transf_estatisticas/m5_classificacao/tipo_fino/treino_completo_5060/comparativo_modelos.json)
- [`treino_completo_5060/comparativo_modelos.md`](../../../transf_estatisticas/m5_classificacao/tipo_fino/treino_completo_5060/comparativo_modelos.md)
- [`treino_completo_5060/stjiris_desotimizado/confusoes_top30.csv`](../../../transf_estatisticas/m5_classificacao/tipo_fino/treino_completo_5060/stjiris_desotimizado/confusoes_top30.csv)
- [`treino_completo_5060/stjiris_desotimizado/curvas_treino.csv`](../../../transf_estatisticas/m5_classificacao/tipo_fino/treino_completo_5060/stjiris_desotimizado/curvas_treino.csv)
- [`treino_completo_5060/stjiris_desotimizado/curvas_treino.png`](../../../transf_estatisticas/m5_classificacao/tipo_fino/treino_completo_5060/stjiris_desotimizado/curvas_treino.png)
- [`treino_completo_5060/stjiris_desotimizado/por_classe.csv`](../../../transf_estatisticas/m5_classificacao/tipo_fino/treino_completo_5060/stjiris_desotimizado/por_classe.csv)
- [`treino_completo_5060/stjiris_desotimizado/relatorio_experimento.json`](../../../transf_estatisticas/m5_classificacao/tipo_fino/treino_completo_5060/stjiris_desotimizado/relatorio_experimento.json)
- [`treino_completo_5060/stjiris_desotimizado/relatorio_experimento.md`](../../../transf_estatisticas/m5_classificacao/tipo_fino/treino_completo_5060/stjiris_desotimizado/relatorio_experimento.md)
- [`treino_completo_5060/stjiris_tapt/confusoes_top30.csv`](../../../transf_estatisticas/m5_classificacao/tipo_fino/treino_completo_5060/stjiris_tapt/confusoes_top30.csv)
- [`treino_completo_5060/stjiris_tapt/curvas_treino.csv`](../../../transf_estatisticas/m5_classificacao/tipo_fino/treino_completo_5060/stjiris_tapt/curvas_treino.csv)
- [`treino_completo_5060/stjiris_tapt/curvas_treino.png`](../../../transf_estatisticas/m5_classificacao/tipo_fino/treino_completo_5060/stjiris_tapt/curvas_treino.png)
- [`treino_completo_5060/stjiris_tapt/por_classe.csv`](../../../transf_estatisticas/m5_classificacao/tipo_fino/treino_completo_5060/stjiris_tapt/por_classe.csv)
- [`treino_completo_5060/stjiris_tapt/relatorio_experimento.json`](../../../transf_estatisticas/m5_classificacao/tipo_fino/treino_completo_5060/stjiris_tapt/relatorio_experimento.json)
- [`treino_completo_5060/stjiris_tapt/relatorio_experimento.md`](../../../transf_estatisticas/m5_classificacao/tipo_fino/treino_completo_5060/stjiris_tapt/relatorio_experimento.md)

## Reprodução

Código autônomo: [`transf_experimentos/m5_classificacao/tipo_fino/workspace/COMO_RODAR.md`](../../../transf_experimentos/m5_classificacao/tipo_fino/workspace/COMO_RODAR.md).
