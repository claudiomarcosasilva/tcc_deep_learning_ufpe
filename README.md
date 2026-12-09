# TCC Deep Learning UFPE

Este checkout é a referência da entrega do TCC, não o laboratório. Acervo, buckets e checkpoints não estão aqui.

O índice da entrega, snapshot 2026-12-09, está em [documentacao/relatorios_entrega/00_indice.md](documentacao/relatorios_entrega/00_indice.md). O quadro medido de cada marco está em [documentacao/relatorios_entrega/00_estado.md](documentacao/relatorios_entrega/00_estado.md). A situação de cada experimento, a ordem e o que foi descartado estão em [documentacao/LEIA.md](documentacao/LEIA.md) e em [documentacao/CONSOLIDADO.md](documentacao/CONSOLIDADO.md).

| Marco | Estado | Relatório, protocolo e código |
|---|---|---|
| M1 Captação e ingestão | Fechado | [relatório](documentacao/relatorios_entrega/m1_captacao_ingestao/relatorio.md) · [trilha inicial](experimentos_previos/) |
| M2 Retokenização e dataset | Fechado em 2026-12-07 | [relatório](documentacao/relatorios_entrega/m2_retokenizacao_dataset/relatorio.md) · [documentacao/m2_vocabulario](documentacao/m2_vocabulario/) · [documentacao/m2_dataset](documentacao/m2_dataset/) · [experimentos/m2_vocabulario](experimentos/m2_vocabulario/) · [experimentos/m2_dataset](experimentos/m2_dataset/) |
| M3 DAPT e artefato fundação | Fechado em 2026-12-07 | [relatório](documentacao/relatorios_entrega/m3_dapt_fundacao/relatorio.md) · [documentacao/m3_dapt](documentacao/m3_dapt/) · [experimentos/m3_dapt](experimentos/m3_dapt/) |
| M4 TAPTs isolados | Concluído na classificação, com dispensas, em 2026-12-07 | [relatório](documentacao/relatorios_entrega/m4_taps/relatorio.md) · [documentacao/m4_tapt](documentacao/m4_tapt/) · [experimentos/m4_tapt](experimentos/m4_tapt/) |
| M5 Fine-tuning e bateria | Fechado em 2026-12-07 | [relatório](documentacao/relatorios_entrega/m5_finetune_testes/relatorio.md) · [documentacao/m5_ner](documentacao/m5_ner/) · [documentacao/m5_classificacao](documentacao/m5_classificacao/) · [documentacao/m5_segmentacao](documentacao/m5_segmentacao/) · [documentacao/m5_resumo](documentacao/m5_resumo/) · [experimentos/m5_ner](experimentos/m5_ner/) · [experimentos/m5_classificacao](experimentos/m5_classificacao/) · [experimentos/m5_segmentacao](experimentos/m5_segmentacao/) · [experimentos/m5_resumo](experimentos/m5_resumo/) |
| M6 Orquestração e artefato final | Fechado no escopo do TCC em 2026-12-07 | [relatório](documentacao/relatorios_entrega/m6_orquestracao_artefato/relatorio.md) · [documentacao/m6_orquestracao](documentacao/m6_orquestracao/) · [experimentos/m6_orquestracao](experimentos/m6_orquestracao/) |

## Documentação de entrega

O resumo analítico e o fechamento do projeto estão nestes três PDF. O índice que os situa entre os demais arquivos da pasta é [documentacao/relatorios_entrega/00_indice.md](documentacao/relatorios_entrega/00_indice.md).

| Documento | O que é |
|---|---|
| [Nota técnica sintética](documentacao/relatorios_entrega/nota_tecnica_sintetica_tcc_imp.pdf) | Referência curta de M1 a M6: cascata CPT, contrato canônico e leitura dos tempos de treino |
| [Relatório consolidado](documentacao/relatorios_entrega/relatorio_consolidado.pdf) | Documento único da entrega, com os seis marcos, as tabelas e as figuras |
| [Relatório final IEEE](documentacao/relatorios_entrega/entrega_final_ieee/relatorio_final_tcc_ieee.pdf) | Artigo de fechamento no formato IEEEtran |

## Três pastas

- [experimentos/](experimentos/README.md): código. Cada unidade é `experimentos/<fase>/<experimento>/workspace`. São 24 workspaces. O índice está em [experimentos/README.md](experimentos/README.md).
- [estatisticas/](estatisticas/): resultados congelados da mesma árvore de fases, até 12 MB.
- [documentacao/](documentacao/LEIA.md): protocolo por experimento e o relatório da entrega em [documentacao/relatorios_entrega/](documentacao/relatorios_entrega/00_indice.md).

A trilha `01_coleta`, `02_ner_pseudo_label`, `03_segmentacao_estrutura`, `04_extracao_texto_limpo` e `05_treino_micromodelos` descrita no README antigo mora em [experimentos_previos/](experimentos_previos/README.md). Esses comandos não estão mais na raiz.

## Como preparar um workspace

```bash
cd experimentos/<fase>/<experimento>/workspace
export TCC_REPO="$PWD"
export TCC_ACERVO=/caminho/para/dados_experimentos
export TCC_DEPOSITO=/caminho/para/deposito_tcc
git init -q && git add -A && git -c user.name=tcc -c user.email=tcc@local commit -qm "workspace"  # a telemetria registra o hash do commit
python3 -m pip install -r requirements.txt
```

Os 24 workspaces já usam o contrato unificado `TCC_REPO`, `TCC_ACERVO` e `TCC_DEPOSITO` (sem seleção de disco por hostname) e trazem `INSUMOS.md` e `COMO_RODAR.md` com os argumentos de entrada e a pasta correspondente em `estatisticas/`. Veja os detalhes em [experimentos/README.md](experimentos/README.md) e [documentacao/MAPA_REPOSITORIO.md](documentacao/MAPA_REPOSITORIO.md).

## Trilha de leitura

A ordem é uma só.

1. Marco da entrega, em `documentacao/relatorios_entrega/<marco>/relatorio.md`.
2. Protocolo do experimento, em `documentacao/<fase>/<experimento>/`: `objetivo.md`, depois `fluxo_ativacao.md`.
3. Código, em `experimentos/<fase>/<experimento>/workspace/COMO_RODAR.md`.
4. Número congelado, em `estatisticas/<fase>/<experimento>/`.

O texto de cada `fluxo_ativacao.md` fica no protocolo. Esta página só indica a ordem e os links. A situação de cada linha é a do README da fase.

### M2

Relatório: [m2_retokenizacao_dataset/relatorio.md](documentacao/relatorios_entrega/m2_retokenizacao_dataset/relatorio.md).

| Experimento | Situação no README da fase | Protocolo | Código | Número |
|---|---|---|---|---|
| `m2_vocabulario/tokenizer` | executado; 1 alcançada, 1 frustrada, 2 não executada, 1 pendente, 4 registrada. Fertilidade WordPiece/BPE, vocabulários estendidos `vocab_stjiris` (67.212) e `vocab_bertimbau_large` (67.030) | [objetivo](documentacao/m2_vocabulario/tokenizer/objetivo.md) · [fluxo](documentacao/m2_vocabulario/tokenizer/fluxo_ativacao.md) | [COMO_RODAR](experimentos/m2_vocabulario/tokenizer/workspace/COMO_RODAR.md) | [estatisticas](estatisticas/m2_vocabulario/tokenizer/) |
| `m2_dataset/dataset_creator` | executado; 20 registrada. Deduplicação (455.953 permutações), subamostras `dapt_mlm_*`, buckets MLM BERT/STJ e CLM S5 | [objetivo](documentacao/m2_dataset/dataset_creator/objetivo.md) · [fluxo](documentacao/m2_dataset/dataset_creator/fluxo_ativacao.md) | [COMO_RODAR](experimentos/m2_dataset/dataset_creator/workspace/COMO_RODAR.md) | [estatisticas](estatisticas/m2_dataset/dataset_creator/) |

### M3

Relatório: [m3_dapt_fundacao/relatorio.md](documentacao/relatorios_entrega/m3_dapt_fundacao/relatorio.md).

| Experimento | Situação no README da fase | Protocolo | Código | Número |
|---|---|---|---|---|
| `m3_dapt/adaptacao` | executado; 1 pendente, 2 registrada. Amostra estratificada (BC-04: 198.677 no piloto 200k, 888.303 no total), DAPT STJ IRIS (BC-05) e corpus DAPT (BC-15) | [objetivo](documentacao/m3_dapt/adaptacao/objetivo.md) · [fluxo](documentacao/m3_dapt/adaptacao/fluxo_ativacao.md) | [COMO_RODAR](experimentos/m3_dapt/adaptacao/workspace/COMO_RODAR.md) | [estatisticas](estatisticas/m3_dapt/adaptacao/) |
| `m3_dapt/dapt_bert` | executado; 5 registrada. DAPT MLM de BERTimbau large, STJ IRIS e STJ IRIS desotimizado sobre os buckets do `dataset_creator` | [objetivo](documentacao/m3_dapt/dapt_bert/objetivo.md) · [fluxo](documentacao/m3_dapt/dapt_bert/fluxo_ativacao.md) | [COMO_RODAR](experimentos/m3_dapt/dapt_bert/workspace/COMO_RODAR.md) | [estatisticas](estatisticas/m3_dapt/dapt_bert/) |

O README da fase lista esses dois. O vigésimo quarto workspace é [experimentos/m3_dapt/dapt_s5_clm/workspace](experimentos/m3_dapt/dapt_s5_clm/workspace/COMO_RODAR.md). O README desse experimento registra que não há pasta em `estatisticas/`.

### M4

Relatório: [m4_taps/relatorio.md](documentacao/relatorios_entrega/m4_taps/relatorio.md).

| Experimento | Situação no README da fase | Protocolo | Código | Número |
|---|---|---|---|---|
| `m4_tapt/tapt_classificacao` | executado; sem jsonl de protocolo. TAPT MLM do STJ IRIS para a classificação | [README](documentacao/m4_tapt/tapt_classificacao/README.md) | [COMO_RODAR](experimentos/m4_tapt/tapt_classificacao/workspace/COMO_RODAR.md) | [estatisticas](estatisticas/m4_tapt/tapt_classificacao/) |

### M5

Relatório: [m5_finetune_testes/relatorio.md](documentacao/relatorios_entrega/m5_finetune_testes/relatorio.md).

| Experimento | Situação no README da fase | Protocolo | Código | Número |
|---|---|---|---|---|
| `m5_ner/zeroshot` | executado; 2 alcançada, 1 não executada, 14 registrada. Sondas zero-shot NER-10 (legal-BERT) e NER-11 (LeNER-base) em 27.932 documentos | [objetivo](documentacao/m5_ner/zeroshot/objetivo.md) · [fluxo](documentacao/m5_ner/zeroshot/fluxo_ativacao.md) | [COMO_RODAR](experimentos/m5_ner/zeroshot/workspace/COMO_RODAR.md) | [estatisticas](estatisticas/m5_ner/zeroshot/) |
| `m5_ner/dataset_bioes_cnj20` | executado; 7 alcançada, 7 registrada. Reunificação BIOES por CNJ-20, split disjunto, treino balanceado (109.007) e buckets por tokenizador | [objetivo](documentacao/m5_ner/dataset_bioes_cnj20/objetivo.md) · [fluxo](documentacao/m5_ner/dataset_bioes_cnj20/fluxo_ativacao.md) | [COMO_RODAR](experimentos/m5_ner/dataset_bioes_cnj20/workspace/COMO_RODAR.md) | [estatisticas](estatisticas/m5_ner/dataset_bioes_cnj20/) |
| `m5_ner/finetune` | executado; 12 registrada. Full FT BIOES pós-DAPT (smoke NER-14 + 3 treinos oficiais L40, teste 28.012 docs) | [objetivo](documentacao/m5_ner/finetune/objetivo.md) · [fluxo](documentacao/m5_ner/finetune/fluxo_ativacao.md) | [COMO_RODAR](experimentos/m5_ner/finetune/workspace/COMO_RODAR.md) | [estatisticas](estatisticas/m5_ner/finetune/) |
| `m5_ner/amostra_colab` | executado; sem jsonl de protocolo. Amostra de inferência NER para os cadernos Colab | [README](documentacao/m5_ner/amostra_colab/README.md) | [COMO_RODAR](experimentos/m5_ner/amostra_colab/workspace/COMO_RODAR.md) | [estatisticas](estatisticas/m5_ner/amostra_colab/) |
| `m5_ner/avaliacao` | descartado: não executado como experimento próprio; a avaliação por fatia está em `ner/finetune` | [README](documentacao/m5_ner/avaliacao/README.md) | [COMO_RODAR](experimentos/m5_ner/avaliacao/workspace/COMO_RODAR.md) | sem depósito |
| `m5_ner/residuo` | descartado: resíduo generativo; não executado; sem depósito | [README](documentacao/m5_ner/residuo/README.md) | [COMO_RODAR](experimentos/m5_ner/residuo/workspace/COMO_RODAR.md) | sem depósito |
| `m5_classificacao/tipo_fino` | executado; 8 registrada. Classificação de tipo fino (60 classes, `taxonomia_v1`), STJ TAPT vs desotimizado, teste 24.851 docs | [objetivo](documentacao/m5_classificacao/tipo_fino/objetivo.md) · [fluxo](documentacao/m5_classificacao/tipo_fino/fluxo_ativacao.md) | [COMO_RODAR](experimentos/m5_classificacao/tipo_fino/workspace/COMO_RODAR.md) | [estatisticas](estatisticas/m5_classificacao/tipo_fino/) |
| `m5_classificacao/preparacao` | executado; sem jsonl de protocolo. Preparação do dataset de classificação (templates, taxonomia) | [README](documentacao/m5_classificacao/preparacao/README.md) | [COMO_RODAR](experimentos/m5_classificacao/preparacao/workspace/COMO_RODAR.md) | [estatisticas](estatisticas/m5_classificacao/preparacao/) |
| `m5_classificacao/prospecta_api` | executado; sem jsonl de protocolo. Prospecção de rótulos via API e cruzamento de templates | [README](documentacao/m5_classificacao/prospecta_api/README.md) | [COMO_RODAR](experimentos/m5_classificacao/prospecta_api/workspace/COMO_RODAR.md) | [estatisticas](estatisticas/m5_classificacao/prospecta_api/) |
| `m5_classificacao/familia` | descartado: não executado; sem depósito | [README](documentacao/m5_classificacao/familia/README.md) | [COMO_RODAR](experimentos/m5_classificacao/familia/workspace/COMO_RODAR.md) | sem depósito |
| `m5_classificacao/avaliacao` | descartado: não executado como experimento próprio; a avaliação está dentro de `tipo_fino` | [README](documentacao/m5_classificacao/avaliacao/README.md) | [COMO_RODAR](experimentos/m5_classificacao/avaliacao/workspace/COMO_RODAR.md) | sem depósito |
| `m5_segmentacao/dataset_cnj20` | executado; 5 alcançada, 1 frustrada, 8 registrada. Split disjunto por CNJ-20 (250.000 docs) e buckets de segmentação | [objetivo](documentacao/m5_segmentacao/dataset_cnj20/objetivo.md) · [fluxo](documentacao/m5_segmentacao/dataset_cnj20/fluxo_ativacao.md) | [COMO_RODAR](experimentos/m5_segmentacao/dataset_cnj20/workspace/COMO_RODAR.md) | [estatisticas](estatisticas/m5_segmentacao/dataset_cnj20/) |
| `m5_segmentacao/finetune` | executado; 18 alcançada, 9 registrada. Segmentação 3 estados + Viterbi monotônico, 3 encoders, teste 25.002 docs | [objetivo](documentacao/m5_segmentacao/finetune/objetivo.md) · [fluxo](documentacao/m5_segmentacao/finetune/fluxo_ativacao.md) | [COMO_RODAR](experimentos/m5_segmentacao/finetune/workspace/COMO_RODAR.md) | [estatisticas](estatisticas/m5_segmentacao/finetune/) |
| `m5_segmentacao/fronteira` | descartado: baseline de âncoras; sem depósito; superado por `segmentacao/finetune` | [README](documentacao/m5_segmentacao/fronteira/README.md) | [COMO_RODAR](experimentos/m5_segmentacao/fronteira/workspace/COMO_RODAR.md) | sem depósito |
| `m5_resumo/destilacao` | executado; sem jsonl de protocolo. Destilação de resumos (dataset CNJ-20, fine-tuning, ROUGE/BERTScore) | [README](documentacao/m5_resumo/destilacao/README.md) | [COMO_RODAR](experimentos/m5_resumo/destilacao/workspace/COMO_RODAR.md) | [estatisticas](estatisticas/m5_resumo/destilacao/) |
| `m5_resumo/prata` | descartado: resumo prata Qwen; não executado; a trilha usada foi `m5_resumo/destilacao` | [README](documentacao/m5_resumo/prata/README.md) | [COMO_RODAR](experimentos/m5_resumo/prata/workspace/COMO_RODAR.md) | sem depósito |

### M6

Relatório: [m6_orquestracao_artefato/relatorio.md](documentacao/relatorios_entrega/m6_orquestracao_artefato/relatorio.md).

| Experimento | Situação no README da fase | Protocolo | Código | Número |
|---|---|---|---|---|
| `m6_orquestracao/pipeline` | executado; sem jsonl de protocolo. Pipeline ponta a ponta (run 150k) | [README](documentacao/m6_orquestracao/pipeline/README.md) | [COMO_RODAR](experimentos/m6_orquestracao/pipeline/workspace/COMO_RODAR.md) | [estatisticas](estatisticas/m6_orquestracao/pipeline/) |

[documentacao/transversal/](documentacao/transversal/README.md) registra `comutacao` como descartado: grade de comutação de fatores, só protocolo, sem jsonl nem resultado depositado. O código está em [experimentos/transversal/comutacao/workspace/COMO_RODAR.md](experimentos/transversal/comutacao/workspace/COMO_RODAR.md).

## Materiais para abrir

Os 19 arquivos do Drive estão no caderno [indice_materiais_colab.ipynb](documentacao/relatorios_entrega/notebooks/indice_materiais_colab.ipynb) e em [links_download_cadernos.md](documentacao/relatorios_entrega/links_download_cadernos.md). A telemetria está em [telemetria_geral.ipynb](documentacao/relatorios_entrega/notebooks/telemetria_geral.ipynb).

| Se você quer… | Abra |
|---|---|
| Ver quem aparece numa peça (partes, advogados, juiz) | [Testar o reconhecedor de entidades](https://colab.research.google.com/drive/1eKuG6EucD-aysZrxsvsBt4U05dde6SqK) |
| Ver cabeçalho, corpo e assinatura | [Testar o separador de seções](https://colab.research.google.com/drive/1y9FwBCCnQlwk--SAS9dYe4nERMPJ7g_A) |
| Saber que tipo de peça é (60 classes) | [Testar o classificador](https://colab.research.google.com/drive/1D1K_k1FKlU_gQ5XKRXXyxlmizL23LKQK) |
| Ler um resumo da peça | [Testar o resumo](https://colab.research.google.com/drive/17Mgocpv2s8Er7JJHwhSoWcXNOmWM68Kc) |
| Rodar as quatro tarefas na mesma peça | [Pipeline dos quatro modelos](https://colab.research.google.com/drive/1CkrDMFSKu6BdYCWyLOTjVDSYTMZBv9LG) |
| Olhar resultados sem rodar modelo | [40 mil peças já processadas](https://drive.google.com/file/d/11trfCt3MpNHdo6tBMMkmHdwa0N5Mogkg/view?usp=drive_link) |
