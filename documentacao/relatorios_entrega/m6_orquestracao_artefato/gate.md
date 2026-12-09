# M6 — Gate

Estado: **fechado no escopo do TCC** em **2026-12-07**.

O gate de entrega do TCC considera-se satisfeito pela entrega integral de:

1. **Orquestrador único de produção:** [`01_pipeline_4_modelos_pje.py`](../../../novos_experimentos/pipeline_completo/01_pipeline_4_modelos_pje.py) executando simultaneamente os 4 motores vencedores de M5 (`ner_stjiris`, `seg_stjiris`, `stjiris_tapt` e `s5-nano-pje` GGUF `Q4_K_M`) sobre um objeto transiente com persistência incremental e retomada por `id`.
2. **Elementos estruturados gravados em escala:** **`44.298` registros CNJ-20 válidos** em [`run_150k/resposta.jsonl`](../../../resumo_experimentos/pipeline_completo/run_150k/resposta.jsonl) (`0` erros em `erros.jsonl`, `0` falhas de segmentação, `0` resumos vazios), com linhagem completa documentada em [relatorio.md](relatorio.md).

**Reserva explícita para projeto futuro (fora deste gate):** a camada de **micro-RAG diferencial** entre peças consecutivas do mesmo processo, a emissão do campo `delta` entre os 4 domínios e o **gêmeo digital de processo** (`SUPE` e `TOC`) ficam formalmente separados como trabalho futuro consumidor de `resposta.jsonl`.
