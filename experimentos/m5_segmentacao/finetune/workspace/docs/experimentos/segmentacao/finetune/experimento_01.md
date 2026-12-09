# SEG-05 — Segmentação 3-estados (`modelo_stj`, DAPT 67k)

Fine-tuning supervisionado em 3 estados (`CABECALHO`, `CORPO`, `ASSINATURA`) sobre o encoder `modelo_stj` (`vocab = 67.212`) usando os *buckets* `buckets_cnj20/stjiris` e decodificação por **Viterbi Monotônico (`0 → 1 → 2`)**.

| Campo | Valor |
|---|---|
| ID de retorno | `SEG-05` (`experimento_01.jsonl`) |
| Script | [`05_treinar_avaliar_segmentacao.py`](../../../../novos_experimentos/segmentacao/finetune/05_treinar_avaliar_segmentacao.py) |
| Modelo base | `modelo_stj` (`vocab = 67.212`, `371,67M` parâmetros) |
| Buckets | [`buckets_cnj20/stjiris`](../../../../../../../../estatisticas/m5_segmentacao/dataset_cnj20/buckets_cnj20/stjiris/) (`400.645` janelas treino) |
| Hiperparâmetros reais (L40) | Full FT, `3` épocas (`37.575` passos), `batch=32`, `accum=1`, `lr=2e-5`, cosine `warmup=6%`, `fp32+bf16`, `SDPA` |
| Artefatos | [`modelos_treinados/seg_stjiris/`](../../../../../../../../estatisticas/m5_segmentacao/finetune/modelos_treinados/seg_stjiris/) · Smoke: [`seg_smoke_stjiris/`](../../../../../../../../estatisticas/m5_segmentacao/finetune/modelos_treinados/seg_smoke_stjiris/) |

**Executado com sucesso em `NVIDIA L40` (48 GB)** (`20.396,36 s` = `339,94 min`, `21,76 GB` VRAM alocada). No teste cego (`25.002` docs): **`CORPO ±80 = 0,99656`**, **`ASSINATURA ±80 = 1,00000`**, **`0 chars CORPO = 99,044%`**, **`Span Exato F1 = 0,993627`** (líder), **`IoU Macro = 0,998824`**, **`ECE = 0,000435`**, **`ROC-AUC = 0,999951`**, `0` violações Viterbi (`287` no argmax cru), `39,24 docs/s` na inferência. Ver análise detalhada em [`../relatorios/02_comparativo_modelos_e_convergencia.md`](../../../../../../../../documentacao/m5_segmentacao/relatorios/02_comparativo_modelos_e_convergencia.md).

