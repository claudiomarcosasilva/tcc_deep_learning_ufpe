# Relatório Classificação Tipo Fino — `stjiris_dapt` (smoke)

- **GPU:** NVIDIA GeForce RTX 5060 Ti · **VRAM Pico:** 14.441 / 15.478 GiB (margem `1.04 GiB`)
- **Schedule:** `curriculo_ppl_suave` · **Visão:** `60` classes · **Economia padding:** `97.54%`
- **Vocab / OOV `[UNK]`:** `67212` tokens · taxa `[UNK]` = `0.293%`

## Desempenho

| Eixo | F1-Macro | Accuracy | Top-3 Acc | NLL |
| --- | ---: | ---: | ---: | ---: |
| **Global** (`n=6000`) | **0.716321** | 0.766333 | 0.925667 | 0.816018 |
| `md5` vistos | 0.722483 | 0.78638 | — | 0.762902 |
| `md5` inéditos | 0.659907 | 0.737505 | — | 0.8924 |
| PPL Q1 (fácil) | 0.721042 | 0.779133 | — | — |
| PPL Q4 (complexo) | 0.687171 | 0.735178 | — | — |

- **Calibração:** `ECE = 0.027606` · `Brier = 0.333322` · `ROC-AUC macro = 0.98184` · `PR-AUC macro = 0.763018`
- **Logit Adjustment:** `tau* = 0.25` (Val F1-macro `0.731601 -> 0.731792`, ganho `+0.0002`)

## Viabilidade & Estimativa de Treino Completo (`198.755` docs)

- **Status:** **`VIAVEL_AJUSTADO`**
- **Throughput medido:** `52.41 docs/s` (`13920.8 tok/s`)
- **ETA GPU local:** 1 época = **`65.6 min`** · 3 épocas = **`196.9 min`** (`3.28 h`)
- **ETA ref. L40 (48 GB):** 3 épocas ≈ **`82.0 min`**

### Possíveis melhorias diagnosticadas

- Margem de VRAM justa (1.04 GiB livres): mantenha gradient_checkpointing ligado e reduza `--batch 8 --accum 8`.
- Ordenador Mega-Batch economizou 97.5% dos tokens de padding neste smoke.
