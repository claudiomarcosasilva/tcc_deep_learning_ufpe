# M6 — Destaques

- Orquestrador único [`01_pipeline_4_modelos_pje.py`](../../../experimentos/m6_orquestracao/pipeline/workspace/novos_experimentos/pipeline_completo/01_pipeline_4_modelos_pje.py) integrando os 4 motores campeões com seleção determinística por `CNJ-20` (`seed = 42`, `114.168` processos únicos catalogados de `1.042.907` arquivos).
- Corrida em escala (`run_150k/resposta.jsonl`) concluiu **`44.298` documentos CNJ-20 distintos válidos** com **`0` registros em `erros.jsonl`**, `~2,35 docs/s` em paralelo (`58,31 ms/doc` somados nos 3 encoders BERT + HTTP assíncrono para `s5-nano Q4_K_M`).
- Integridade operacional aferida em produção: `0` fallbacks de segmentação, `403.656` entidades NER extraídas, `450` (`1,02%`) abstenções `NAO_CLASSIFICADO` por limiar/margem e `0` resumos vazios (com `383` [`0,86%`] sem pontuação terminal `.!?`).
- Pegada consolidada em disco de **`6,72 GiB`** (`3` encoders carregados em `< 3 GB` FP16 + decoder `Q4_K_M` em servidor HTTP); micro-RAG diferencial ($t$ vs. $t-1$) e gêmeo digital delimitados para o ciclo futuro.
