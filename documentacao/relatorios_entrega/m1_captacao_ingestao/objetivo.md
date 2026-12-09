# M1 — Objetivo

Captação unificada e rastreável dos fluxos documentais, metadados de movimentação, peças processuais e registros provenientes da consulta pública do **PJe da 3ª Região (TRF3)** e da **API Pública do DataJud / TPU (CNJ)** (`preparacao_datasets/extracao_pje/`), seguida pelo primeiro ciclo de tratamento (`preparacao_datasets/tratamento_de_dados/` e `processamento_dados/`): unificação em `CorpusItem`, limpeza HTML/JSF, profiling estrutural, diagnósticos de viabilidade de segmentação (SBERT e BERTopic), segmentação heurística em texto plano (V1+V2), extração de pseudo-rótulos Base64, auditoria de batimento e benchmarking zero-shot de NER (`E0–E6`).

O marco entrega um acervo rastreável até o documento e o processo. Ele **não** entrega modelo supervisionado nem pré-treino adaptativo (DAPT/TAPT).

## Entregáveis do Marco

- **Sistemas de coleta e cache documentados:** workers multi-processo com pool SOCKS5h e validação JSF (`runner.py`, `worker.py`), parsers de pesquisa/detalhe (`parser_pje.py`, `parser_documentos.py`), orquestrador assíncrono DataJud (`processo_base_consulta.py`, `consulta_processo.py`) e dicionários/API TPU CNJ (`apis_abertas.py`, `classes.json`, `assuntos.json`).
- **Acervo bruto e metadados:** HTMLs e metadados JSON da consulta pública PJe TRF3 (`1.045.341` documentos de `114.175` processos), organizados sob `configurador/paths.py`.
- **Texto limpo e unificação:** `CorpusItem` para *join* determinístico e textos planos sem casca Ajax4jsf/JSF e imagens Base64 (`1.042.907` textos limpos, `541.301.369` palavras).
- **Profiling estrutural e diagnóstico de segmentação:** microamostra estratificada (`amostra_dataset`), seletor universal `div.folha` (`100%`), diagnósticos zero-shot SBERT/BERTopic em texto plano e segmentação heurística offline V1+V2 (`1.041.566` retidos de `1.042.904`, `99,87%`, e `1.338` isolados em `falha_segmento/`), com a retenção da regra publicada à parte da acurácia de modelos treinados.
- **Pseudo-rótulos Base64, batimento e massa NER multi-formato:** decodificação de `data-polo` e `data-mostrar`, auditoria e revalidação em três fases dos `26.510` parciais (`21.150` promovidos, `5.360` residuais), recuperação dos `81.278` ignorados com entidades acessórias, benchmarking zero-shot `E0–E6` (`198.048` documentos, `1.725.971` entidades) e massa final consolidada de `279.323` documentos nos formatos `bio`, `bioes`, `chatml`, `inline` e `span`.

## Fora deste marco

- Recoleta ou regeneração de `descoberta/`, `pseudo_label/`, `batimento_label/` ou batimentos já publicados.
- Deduplicação massiva (`Drain + TF-IDF` / `MinHash LSH` `< 500k`), expansão de vocabulário *cased* (`67,2k`/`67,0k`) e profiling Guiraud/Heaps/IEOT (**M2**).
- Qualquer treino DAPT/TAPT (**M3–M4**), fine-tuning supervisionado ou destilação (**M5**) e orquestração diferencial (**M6**).

## Documentação Relacionada

- Relatório principal: [relatorio.md](relatorio.md)
- Desdobramento 1: [01_arquitetura_e_sistemas_coleta.md](01_arquitetura_e_sistemas_coleta.md)
- Desdobramento 2: [02_tratamento_limpeza_profiling_segmentacao.md](02_tratamento_limpeza_profiling_segmentacao.md)
- Desdobramento 3: [03_ner_pseudo_labels_batimento_zeroshot.md](03_ner_pseudo_labels_batimento_zeroshot.md)
