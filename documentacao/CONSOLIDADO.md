# Consolidado da documentação (`documentacao`)

Compilação de `docs/experimentos` na mesma árvore `<fase>/<experimento>/` de `estatisticas` e `experimentos`. Ficaram só os documentos de experimentos executados. `metricas.md`, `resultados.md` e o bloco de confronto de `resumo.md` foram regenerados cruzando as expectativas com o jsonl e com os JSON de resultado depositados.

## Situação por experimento

| fase | experimento | origem em `docs/experimentos` | jsonl | alcançada | frustrada | registrada | não executada | pendente |
|---|---|---|---:|---:|---:|---:|---:|---:|
| m2_vocabulario | [`tokenizer`](m2_vocabulario/tokenizer/resultados.md) | `base_comum/tokenizer` | 62 | 1 | 1 | 4 | 2 | 1 |
| m2_dataset | [`dataset_creator`](m2_dataset/dataset_creator/resultados.md) | `base_comum/dataset_creator` | 13 | 0 | 0 | 20 | 0 | 0 |
| m3_dapt | [`adaptacao`](m3_dapt/adaptacao/resultados.md) | `base_comum/adaptacao` | 8 | 0 | 0 | 2 | 0 | 1 |
| m3_dapt | [`dapt_bert`](m3_dapt/dapt_bert/resultados.md) | `base_comum/dapt_bert` | 0 | 0 | 0 | 5 | 0 | 0 |
| m5_ner | [`zeroshot`](m5_ner/zeroshot/resultados.md) | `ner/zeroshot` | 5 | 2 | 0 | 14 | 1 | 0 |
| m5_ner | [`dataset_bioes_cnj20`](m5_ner/dataset_bioes_cnj20/resultados.md) | `ner/dataset_bioes_cnj20` | 2 | 7 | 0 | 7 | 0 | 0 |
| m5_ner | [`finetune`](m5_ner/finetune/resultados.md) | `ner/finetune` | 1 | 0 | 0 | 12 | 0 | 0 |
| m5_segmentacao | [`dataset_cnj20`](m5_segmentacao/dataset_cnj20/resultados.md) | `segmentacao/dataset_segmentacao_cnj20` | 5 | 5 | 1 | 8 | 0 | 0 |
| m5_segmentacao | [`finetune`](m5_segmentacao/finetune/resultados.md) | `segmentacao/finetune` | 0 | 18 | 0 | 9 | 0 | 0 |
| m5_classificacao | [`tipo_fino`](m5_classificacao/tipo_fino/resultados.md) | `classificacao/tipo_fino` | 0 | 0 | 0 | 8 | 0 | 0 |

Experimentos executados sem jsonl de protocolo. Cada um tem uma página curta com o comando e o link para a estatística:

- [`m4_tapt/tapt_classificacao`](m4_tapt/tapt_classificacao/README.md)
- [`m5_classificacao/preparacao`](m5_classificacao/preparacao/README.md)
- [`m5_classificacao/prospecta_api`](m5_classificacao/prospecta_api/README.md)
- [`m5_ner/amostra_colab`](m5_ner/amostra_colab/README.md)
- [`m5_resumo/destilacao`](m5_resumo/destilacao/README.md)
- [`m6_orquestracao/pipeline`](m6_orquestracao/pipeline/README.md)

## Experimentos descartados inteiros

| origem | equivalente | motivo |
|---|---|---|
| `base_comum/comutacao/` | `transversal/comutacao` | grade de comutação de fatores: só protocolo; sem jsonl nem resultado depositado |
| `classificacao/familia/` | `m5_classificacao/familia` | não executado; sem depósito |
| `classificacao/avaliacao/` | `m5_classificacao/avaliacao` | não executado como experimento próprio; a avaliação está dentro de `tipo_fino` |
| `ner/avaliacao/` | `m5_ner/avaliacao` | não executado como experimento próprio; a avaliação por fatia está em `ner/finetune` |
| `ner/residuo/` | `m5_ner/residuo` | resíduo generativo: não executado; sem depósito |
| `resumo/prata/` | `m5_resumo/prata` | resumo prata Qwen: não executado; a trilha usada foi `m5_resumo/destilacao` |
| `segmentacao/fronteira/` | `m5_segmentacao/fronteira` | baseline de âncoras: sem depósito; superado por `segmentacao/finetune` |

## Arquivos descartados dentro de experimentos mantidos

| arquivo em `docs/experimentos` | motivo |
|---|---|
| `00_indice.md` | substituído por `CONSOLIDADO.md` |
| `base_comum/00_framework.md` | índice de categoria; substituído por `CONSOLIDADO.md` (status cruzado com os dados) |
| `base_comum/indice.md` | índice de categoria; substituído por `CONSOLIDADO.md` (status cruzado com os dados) |
| `base_comum/visao_geral.md` | índice de categoria; substituído por `CONSOLIDADO.md` (status cruzado com os dados) |
| `ner/00_framework.md` | índice de categoria; substituído por `m5_ner/README.md` (status cruzado com os dados) |
| `ner/indice.md` | índice de categoria; substituído por `m5_ner/README.md` (status cruzado com os dados) |
| `ner/visao_geral.md` | índice de categoria; substituído por `m5_ner/README.md` (status cruzado com os dados) |
| `segmentacao/00_framework.md` | índice de categoria; substituído por `m5_segmentacao/README.md` (status cruzado com os dados) |
| `segmentacao/indice.md` | índice de categoria; substituído por `m5_segmentacao/README.md` (status cruzado com os dados) |
| `segmentacao/visao_geral.md` | índice de categoria; substituído por `m5_segmentacao/README.md` (status cruzado com os dados) |
| `classificacao/00_framework.md` | índice de categoria; substituído por `m5_classificacao/README.md` (status cruzado com os dados) |
| `classificacao/indice.md` | índice de categoria; substituído por `m5_classificacao/README.md` (status cruzado com os dados) |
| `classificacao/visao_geral.md` | índice de categoria; substituído por `m5_classificacao/README.md` (status cruzado com os dados) |
| `resumo/00_framework.md` | índice de categoria; substituído por `m5_resumo/README.md` (status cruzado com os dados) |
| `resumo/indice.md` | índice de categoria; substituído por `m5_resumo/README.md` (status cruzado com os dados) |
| `resumo/visao_geral.md` | índice de categoria; substituído por `m5_resumo/README.md` (status cruzado com os dados) |
| `base_comum/framework_tokenizer.md` | só ponteiros; incorporado em `m2_vocabulario/README.md` |
| `base_comum/tokenizer/metricas.md` | substituído pela versão regenerada a partir do jsonl e dos JSON de resultado |
| `base_comum/tokenizer/resultados.md` | substituído pela versão regenerada a partir do jsonl e dos JSON de resultado |
| `base_comum/dataset_creator/experimento_08.md` | buckets causais genéricos: sem depósito em `estatisticas` (o S5 usou `buckets_s5_clm_4k`, do experimento 07) |
| `base_comum/dataset_creator/metricas.md` | substituído pela versão regenerada a partir do jsonl e dos JSON de resultado |
| `base_comum/dataset_creator/resultados.md` | substituído pela versão regenerada a partir do jsonl e dos JSON de resultado |
| `base_comum/adaptacao/experimento_03.md` | BC-06 (TAPT MLM no piloto): não executado; o TAPT oficial é `m4_tapt/tapt_classificacao` |
| `base_comum/adaptacao/experimento_04.md` | BC-07 (pré-treino causal do Qwen): condicional, não executado; sem depósito |
| `base_comum/adaptacao/experimento_05.md` | plano de amostra de corpos/TAPT segmentado: não executado; sem depósito |
| `base_comum/adaptacao/experimento_07.md` | ponteiro: BC-16 foi transferido para `m2_dataset/dataset_creator` |
| `base_comum/adaptacao/metricas.md` | substituído pela versão regenerada a partir do jsonl e dos JSON de resultado |
| `base_comum/adaptacao/resultados.md` | substituído pela versão regenerada a partir do jsonl e dos JSON de resultado |
| `base_comum/dapt_bert/metricas.md` | substituído pela versão regenerada a partir do jsonl e dos JSON de resultado |
| `base_comum/dapt_bert/resultados.md` | substituído pela versão regenerada a partir do jsonl e dos JSON de resultado |
| `ner/zeroshot/experimento_01.md` | NER-01 (LeNER-large): não executado; sem jsonl nem sonda |
| `ner/zeroshot/metricas.md` | substituído pela versão regenerada a partir do jsonl e dos JSON de resultado |
| `ner/zeroshot/relatorio_ner.md` | relatório pré-execução (perfil do `base_test.jsonl`, juízo 'pendente'); superado por `sonda.json` e `../relatorios/01_zeroshot_e_arquitetura_treino.md` |
| `ner/zeroshot/resultados.md` | substituído pela versão regenerada a partir do jsonl e dos JSON de resultado |
| `ner/zeroshot/resultados_ner.md` | tabela de resultados 'pendente' anterior às sondas; superada pelo `resultados.md` regenerado |
| `ner/dataset_bioes_cnj20/metricas.md` | substituído pela versão regenerada a partir do jsonl e dos JSON de resultado |
| `ner/dataset_bioes_cnj20/resultados.md` | substituído pela versão regenerada a partir do jsonl e dos JSON de resultado |
| `ner/finetune/experimento_01.md` | trilha LoRA inicial (11-06): não executada, substituída pelo Full FT pós-DAPT (experimentos 05–08) |
| `ner/finetune/experimento_02.md` | trilha LoRA inicial (11-06): não executada, substituída pelo Full FT pós-DAPT (experimentos 05–08) |
| `ner/finetune/experimento_03.md` | trilha LoRA inicial (11-06): não executada, substituída pelo Full FT pós-DAPT (experimentos 05–08) |
| `ner/finetune/experimento_04.md` | trilha LoRA inicial (11-06): não executada, substituída pelo Full FT pós-DAPT (experimentos 05–08) |
| `ner/finetune/figuras/comparativo_curvas_ner_full.png` | figura idêntica (md5) à depositada em `estatisticas`; o link aponta para lá |
| `ner/finetune/figuras/comparativo_entidades_fatias_ner.png` | figura idêntica (md5) à depositada em `estatisticas`; o link aponta para lá |
| `ner/finetune/figuras/curvas_roc_pr_calibracao_ner.png` | figura idêntica (md5) à depositada em `estatisticas`; o link aponta para lá |
| `ner/finetune/figuras/extrapolacao_smoke_vs_full_ner.png` | figura idêntica (md5) à depositada em `estatisticas`; o link aponta para lá |
| `ner/finetune/metricas.md` | substituído pela versão regenerada a partir do jsonl e dos JSON de resultado |
| `ner/finetune/resultados.md` | substituído pela versão regenerada a partir do jsonl e dos JSON de resultado |
| `segmentacao/dataset_segmentacao_cnj20/metricas.md` | substituído pela versão regenerada a partir do jsonl e dos JSON de resultado |
| `segmentacao/dataset_segmentacao_cnj20/resultados.md` | substituído pela versão regenerada a partir do jsonl e dos JSON de resultado |
| `segmentacao/finetune/experimento_04.md` | SEG-08 (ablação Label Shift): 'não executada neste ciclo'; a justificativa está em `../relatorios/01_fronteira_e_arquitetura_treino.md` §4.4 |
| `segmentacao/finetune/figuras/comparativo_curvas_seg_full.png` | figura idêntica (md5) à depositada em `estatisticas`; o link aponta para lá |
| `segmentacao/finetune/figuras/comparativo_fronteiras_tolerancias_seg.png` | figura idêntica (md5) à depositada em `estatisticas`; o link aponta para lá |
| `segmentacao/finetune/figuras/curvas_roc_pr_calibracao_seg.png` | figura idêntica (md5) à depositada em `estatisticas`; o link aponta para lá |
| `segmentacao/finetune/figuras/extrapolacao_smoke_vs_full_seg.png` | figura idêntica (md5) à depositada em `estatisticas`; o link aponta para lá |
| `segmentacao/finetune/metricas.md` | substituído pela versão regenerada a partir do jsonl e dos JSON de resultado |
| `segmentacao/finetune/resultados.md` | substituído pela versão regenerada a partir do jsonl e dos JSON de resultado |
| `classificacao/tipo_fino/figuras/comparativo_curvas_treino_completo.png` | figura idêntica (md5) à depositada em `estatisticas`; o link aponta para lá |
| `classificacao/tipo_fino/metricas.md` | substituído pela versão regenerada a partir do jsonl e dos JSON de resultado |
| `classificacao/tipo_fino/resultados.md` | substituído pela versão regenerada a partir do jsonl e dos JSON de resultado |
| `ner/relatorios/figuras/comparativo_curvas_ner_full.png` | figura idêntica (md5) à depositada em `estatisticas`; o link aponta para lá |
| `ner/relatorios/figuras/comparativo_entidades_fatias_ner.png` | figura idêntica (md5) à depositada em `estatisticas`; o link aponta para lá |
| `segmentacao/relatorios/figuras/comparativo_curvas_seg_full.png` | figura idêntica (md5) à depositada em `estatisticas`; o link aponta para lá |
| `segmentacao/relatorios/figuras/comparativo_fronteiras_tolerancias_seg.png` | figura idêntica (md5) à depositada em `estatisticas`; o link aponta para lá |

## Correspondência de caminhos

Os textos copiados ainda citam caminhos do repositório original em prosa. A correspondência é:

| no texto | aqui |
|---|---|
| `resumo_experimentos/<categoria>/<exp>/` | `estatisticas/<fase>/<exp>/` |
| `novos_experimentos/<categoria>/<exp>/` | `experimentos/<fase>/<exp>/workspace/novos_experimentos/` |
| `docs/experimentos/<categoria>/<exp>/` | `documentacao/<fase>/<exp>/` |
| `base_comum/tokenizer` | `m2_vocabulario/tokenizer` |
| `base_comum/dataset_creator` | `m2_dataset/dataset_creator` |
| `base_comum/adaptacao`, `base_comum/dapt_bert` | `m3_dapt/…` |
| `segmentacao/dataset_segmentacao_cnj20` | `m5_segmentacao/dataset_cnj20` |

## Links sem destino depositado

Convertidos em texto. O alvo não existe em `estatisticas` nem em `experimentos` (arquivo acima de 12 MB, insumo de dados ou código legado).

| documento | alvo original |
|---|---|
| `m5_ner/relatorios/01_zeroshot_e_arquitetura_treino.md` | `../../../../resumo_experimentos/ner/bioes_buckets/stjiris/label_map.json` |
| `m5_segmentacao/relatorios/01_fronteira_e_arquitetura_treino.md` | `../../../../resumo_experimentos/segmentacao/dataset_cnj20/test.jsonl` |
| `m5_segmentacao/relatorios/01_fronteira_e_arquitetura_treino.md` | `../../../../resumo_experimentos/segmentacao/finetune/modelos_treinados/old/` |
| `m5_segmentacao/relatorios/02_comparativo_modelos_e_convergencia.md` | `../../../../resumo_experimentos/segmentacao/finetune/modelos_treinados/seg_stjiris/predicoes_test.jsonl` |
| `m5_segmentacao/relatorios/03_analise_fronteiras_tolerancias_e_sintese_tcc.md` | `../../../../resumo_experimentos/segmentacao/finetune/modelos_treinados/seg_stjiris/predicoes_test.jsonl` |
