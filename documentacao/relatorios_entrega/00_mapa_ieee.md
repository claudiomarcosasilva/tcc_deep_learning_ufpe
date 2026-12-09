# Mapa dos incrementais IEEE

O ciclo incremental tem dois relatórios. A numeração dos arquivos não segue a ordem das entregas.

| Arquivo | Papel | Data |
|---|---|---|
| `docs/relatorio_incremental_ieee.tex` | 1º incremental. Captação, pseudo-rótulo Base64, batimento da auditoria de 135.774 documentos, limpeza JSF e protocolo de baselines | Agosto de 2026 |
| `docs/relatorio_incremental_1_ieee_draft3_historico.tex` | 2º incremental, Draft 3. Zero-shot de NER, segmentação em texto plano, JSON canônico | Por volta de 5 de novembro de 2026 |
| `docs/relatorio_incremental_1_ieee.tex` | 2º incremental, Draft 4. Igual ao `_2_`, com o typo “obve” | 17 de novembro de 2026 |
| `docs/relatorio_incremental_2_ieee.tex` | Mesma Quarta Entrega, Draft 4, com o typo corrigido. Fonte preferida para citação | 17 de novembro de 2026 |
| `docs/relatorio_incremental_3_ieee.tex` | Não existe | — |

A “Terceira Entrega” nomeada no cronograma do segundo relatório foi absorvida em vermelho no Draft 4. Ela não gerou um PDF próprio. O fechamento do ciclo incremental é o Draft 4. A monografia e esta pasta absorvem o que o Draft 4 deixou em curso.

Classe LaTeX comum: `\documentclass[conference]{IEEEtran}`. Autor: Claudio Marcos de Almeida Silva, Especialização em Deep Learning, UFPE.

## O que cada entrega já podia escrever

**Agosto de 2026.** Coleta da consulta pública do PJe TRF3: 1.045.341 documentos e 114.175 processos. Ground truth fraco em `data-polo` / `data-mostrar`. Auditoria de 135.774 documentos: 108.556 match total, 26.510 match parcial, 708 sem match. Limpeza HTML associada a redução média de 78% no tamanho de arquivo. Baselines nomeados: BERTimbau para NER e Pegasus para resumo. O orquestrador ainda aparecia como gêmeo digital.

**Draft 3.** Zero-shot E1 em 198.048 documentos e 1.725.971 entidades silver. LeNER-large eleito pelo recall de menção por overlap (0,8398) e pelo recall com tipo (0,7057). F1 de papel PJe igual a 0 nas três cabeças. Sentence-BERT em 80 documentos: acurácia k-NN 0,8912 e F1-macro 0,6616. O abstract do Draft 3 citava 0,8912 como F1-macro; o Draft 4 corrige. BERTopic: pureza média 0,8459. Segmentação passa a ser micro-modelo de primeira classe e lê texto plano. O produto deixa de ser o gêmeo em runtime e passa a ser um JSON canônico.

**Draft 4, 17 de novembro de 2026.** NER rotulado em 279.323 documentos e cinco esquemas. Segmentação heurística: 1.041.566 retidos de 1.042.904 (99,87%). Vocabulário cased 67.212 (STJ-Iris) e 67.030 (BERTimbau-large). Fertilidade 2,0566 → 1,8305 (−10,99%) e WordPiece PJe 1,3971 (−31,68%). Profiling com Guiraud, Heaps (β_H = 0,52), temperaturas P_i e I_d, IEOT = 0,6619 na janela 512. Amostra estratificada BC-04 com 888.303 documentos. Naive MLM do STJ-Iris em conclusão. Destilação Grok 4.7 e Gemini Argon → `maritaca-ai/S5-nano`, 18.000 de um teto de 150.000. Classificação por objetivo condicionada ao piso DataJud de 150.000.

## O que 25 de novembro desloca

O memorial posterior ao Draft 4 mantém o objetivo dos IEEE (NER, classificação, resumo e segmentação em texto plano, com saída estruturada) e muda a ordem:

| No Draft 4 | Depois de 25/11 |
|---|---|
| Amostra de DAPT com 888.303 documentos e acervo de cerca de 1,04 milhão | Massa de treino abaixo de 500 mil documentos únicos e relevantes, depois de hash exato e MinHash LSH |
| TAPT como série temporal e atos de alto I_d dentro do mesmo passe | Três ramos isolados a partir de um checkpoint DAPT congelado: sequencial, contrastivo e funcional |
| MLflow não aparece como registro do artefato | Artefato fundação versionado. Sem MLflow no servidor, o contrato é diretório de checkpoint com manifesto |
| Resumo por destilação no S5-nano | Qwen polido por QLoRA no ramo de síntese. A destilação de 18 mil permanece evidência já existente |
| JSON canônico | Artefato diferencial: o que mudou em relação à fase anterior, via micro-RAG curto |
| Gêmeo digital adiado ao mestrado | Confirmado fora deste ciclo. O escopo encerra no elemento estruturado |

Receita já medida no Draft 4 permanece resultado daquela partição. O perfil manda na massa nova: deduplicar primeiro.
