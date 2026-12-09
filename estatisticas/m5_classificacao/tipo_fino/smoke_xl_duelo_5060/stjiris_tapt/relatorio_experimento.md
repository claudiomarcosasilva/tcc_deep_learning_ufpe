# Relatório Classificação Tipo Fino — `stjiris_tapt` (smoke)

- **GPU:** NVIDIA GeForce RTX 5060 Ti · **VRAM Pico:** 14.441 / 15.478 GiB (margem `1.04 GiB`)
- **Schedule:** `curriculo_ppl_suave` · **Visão:** `60` classes · **Economia padding:** `97.54%`
- **Vocab / OOV `[UNK]`:** `67212` tokens · taxa `[UNK]` = `0.293%`

## Desempenho

| Eixo | F1-Macro | Accuracy | Top-3 Acc | NLL |
| --- | ---: | ---: | ---: | ---: |
| **Global** (`n=6000`) | **0.713654** | 0.762833 | 0.925833 | 0.81437 |
| `md5` vistos | 0.721937 | 0.78525 | — | 0.76328 |
| `md5` inéditos | 0.654736 | 0.730597 | — | 0.88784 |
| PPL Q1 (fácil) | 0.71938 | 0.776423 | — | — |
| PPL Q4 (complexo) | 0.685522 | 0.731225 | — | — |

- **Calibração:** `ECE = 0.025138` · `Brier = 0.333352` · `ROC-AUC macro = 0.982297` · `PR-AUC macro = 0.763527`
- **Logit Adjustment:** `tau* = 0.25` (Val F1-macro `0.733449 -> 0.737051`, ganho `+0.0036`)

## Viabilidade & Estimativa de Treino Completo (`198.755` docs)

- **Status:** **`VIAVEL_AJUSTADO`**
- **Throughput medido:** `52.4 docs/s` (`13917.1 tok/s`)
- **ETA GPU local:** 1 época = **`65.6 min`** · 3 épocas = **`196.9 min`** (`3.28 h`)
- **ETA ref. L40 (48 GB):** 3 épocas ≈ **`82.0 min`**

### Possíveis melhorias diagnosticadas

- Margem de VRAM justa (1.04 GiB livres): mantenha gradient_checkpointing ligado e reduza `--batch 8 --accum 8`.
- Ordenador Mega-Batch economizou 97.5% dos tokens de padding neste smoke.
