# SEG-06 — Segmentação 3-estados (`modelo_bert`, DAPT 67k)

Fine-tuning supervisionado em 3 estados (`CABECALHO`, `CORPO`, `ASSINATURA`) sobre o encoder `modelo_bert` (`vocab = 67.030`) usando `buckets_cnj20/bertimbau_large` e **Viterbi Monotônico (`0 → 1 → 2`)**.

| Campo | Valor |
|---|---|
| ID de retorno | `SEG-06` (`experimento_02.jsonl`) |
| Script | [`05_treinar_avaliar_segmentacao.py`](../../../../novos_experimentos/segmentacao/finetune/05_treinar_avaliar_segmentacao.py) |
| Modelo base | `modelo_bert` (`vocab = 67.030`, `371,48M` parâmetros) |
| Buckets | [`buckets_cnj20/bertimbau_large`](../../../../../../../../estatisticas/m5_segmentacao/dataset_cnj20/buckets_cnj20/bertimbau_large/) (`409.689` janelas treino) |
| Hiperparâmetros reais (L40) | Full FT, `3` épocas (`38.424` passos), `batch=32`, `accum=1`, `lr=2e-5`, cosine `warmup=6%`, `fp32+bf16`, `SDPA` |
| Artefatos | [`modelos_treinados/seg_bert/`](../../../../../../../../estatisticas/m5_segmentacao/finetune/modelos_treinados/seg_bert/) · Smoke: [`seg_smoke_bert/`](../../../../../../../../estatisticas/m5_segmentacao/finetune/modelos_treinados/seg_smoke_bert/) |

**Executado com sucesso em `NVIDIA L40` (48 GB)** (`21.094,37 s` = `351,57 min`, `21,76 GB` VRAM alocada). No teste cego (`25.002` docs): **`CORPO ±80 = 0,99608`**, **`ASSINATURA ±80 = 1,00000`**, **`0 chars CORPO = 98,944%`**, **`Span Exato F1 = 0,992961`**, **`IoU Macro = 0,998801`**, **`NLL = 0,003288`** (menor entropia em token), **`ECE = 0,000437`**, `0` violações Viterbi (`327` no argmax cru), `38,55 docs/s`. Ver [`../relatorios/02_comparativo_modelos_e_convergencia.md`](../../../../../../../../documentacao/m5_segmentacao/relatorios/02_comparativo_modelos_e_convergencia.md).

