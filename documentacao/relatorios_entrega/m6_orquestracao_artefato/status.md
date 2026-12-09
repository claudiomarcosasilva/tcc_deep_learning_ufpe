# M6 — Status

**Fechado no escopo do TCC** em **2026-12-07**.

- **Orquestrador único:** [`01_pipeline_4_modelos_pje.py`](../../../experimentos/m6_orquestracao/pipeline/workspace/novos_experimentos/pipeline_completo/01_pipeline_4_modelos_pje.py) integrando `ner_stjiris` (`11` classes `BIOES` + Viterbi), `seg_stjiris` (`3` estados monotônicos), `stjiris_tapt` (`60` classes + threshold de rejeição) e `s5-nano-pje` (`Qwen3.5-4B` `GGUF Q4_K_M`).
- **Execução validada (`run_150k`):** **`44.298` documentos/processos CNJ-20 distintos** processados ponta a ponta em `~5,23 h` (`~2,35 docs/s`), **`0` erros**, **`403.656` entidades**, **`0` fallbacks** de segmentação e **`0` resumos vazios** — ver [`relatorio.md`](relatorio.md).
- **Trabalho futuro delimitado:** o **micro-RAG diferencial** ($t$ vs. $t-1$), o campo de **delta entre os 4 domínios** e o **gêmeo digital de processo** (`SUPE` / `TOC`) permanecem reservados para a etapa/projeto seguinte, consumindo diretamente a base gerada em `resposta.jsonl`.
