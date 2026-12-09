# SEG-07 — Segmentação 3-estados (`modelo_stj_desotimizado`, 29k)

Baseline de vocabulário original (`vocab = 29.794`) em `buckets_cnj20/stjiris_desotimizado`, medindo o impacto da tokenização estendida (BC-01/05) na precisão das fronteiras e na vazão da GPU.

| Campo | Valor |
|---|---|
| ID de retorno | `SEG-07` (`experimento_03.jsonl`) |
| Script | [`05_treinar_avaliar_segmentacao.py`](../../../../novos_experimentos/segmentacao/finetune/05_treinar_avaliar_segmentacao.py) |
| Modelo base | `modelo_stj_desotimizado` (`vocab = 29.794`, `333,35M` parâmetros) |
| Buckets | [`buckets_cnj20/stjiris_desotimizado`](../../../../../../../../estatisticas/m5_segmentacao/dataset_cnj20/buckets_cnj20/stjiris_desotimizado/) (`431.111` janelas treino) |
| Hiperparâmetros reais (L40) | Full FT, `3` épocas (`40.437` passos), `batch=32`, `accum=1`, `lr=2e-5`, cosine `warmup=6%`, `fp32+bf16`, `SDPA` |
| Artefatos | [`modelos_treinados/seg_stjiris_desotimizado/`](../../../../../../../../estatisticas/m5_segmentacao/finetune/modelos_treinados/seg_stjiris_desotimizado/) · Smoke: [`seg_smoke_stjiris_desotimizado/`](../../../../../../../../estatisticas/m5_segmentacao/finetune/modelos_treinados/seg_smoke_stjiris_desotimizado/) |

**Executado com sucesso em `NVIDIA L40` (48 GB)** (`22.356,76 s` = `372,61 min`, `21,33 GB` VRAM alocada). No teste cego (`25.002` docs): **`CORPO ±80 = 0,99688`** (empate estatístico com `seg_stjiris`, McNemar `p = 0,2912`), **`ASSINATURA ±80 = 1,00000`**, **`0 chars CORPO = 99,008%`**, **`Span Exato F1 = 0,993387`**, **`IoU Macro = 0,998929`**, **`Macro F1 Token = 0,999078`**, **`NLL = 0,004243`**, **`ECE = 0,000454`**, `0` violações Viterbi (`308` no argmax cru), `35,81 docs/s` (`+9,6%` mais lento no treino vs. `seg_stjiris`). Ver [`../relatorios/02_comparativo_modelos_e_convergencia.md`](../../../../../../../../documentacao/m5_segmentacao/relatorios/02_comparativo_modelos_e_convergencia.md).

