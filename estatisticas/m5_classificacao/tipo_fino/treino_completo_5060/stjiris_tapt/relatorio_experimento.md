# Relatório Classificação Tipo Fino — `stjiris_tapt` (treinar)

- **GPU:** NVIDIA GeForce RTX 5060 Ti · **VRAM Pico:** 14.441 / 15.478 GiB (margem `1.04 GiB`)
- **Schedule:** `curriculo_ppl_suave` · **Visão:** `60` classes · **Economia padding:** `97.59%`
- **Vocab / OOV `[UNK]`:** `67212` tokens · taxa `[UNK]` = `0.298%`

## Desempenho

| Eixo | F1-Macro | Accuracy | Top-3 Acc | NLL |
| --- | ---: | ---: | ---: | ---: |
| **Global** (`n=24851`) | **0.811451** | 0.840932 | 0.957547 | 0.575696 |
| `md5` vistos | 0.861833 | 0.896476 | — | 0.402883 |
| `md5` inéditos | 0.721295 | 0.761626 | — | 0.822438 |
| PPL Q1 (fácil) | 0.84069 | 0.871688 | — | — |
| PPL Q4 (complexo) | 0.774763 | 0.803085 | — | — |

- **Calibração:** `ECE = 0.032684` · `Brier = 0.235239` · `ROC-AUC macro = 0.985056` · `PR-AUC macro = 0.861746`
- **Logit Adjustment:** `tau* = 0.25` (Val F1-macro `0.822706 -> 0.823172`, ganho `+0.0005`)

## Viabilidade & Estimativa de Treino Completo (`198.755` docs)

- **Status:** **`VIAVEL_AJUSTADO`**
- **Throughput medido:** `53.24 docs/s` (`14139.2 tok/s`)
- **ETA GPU local:** 1 época = **`64.6 min`** · 3 épocas = **`193.7 min`** (`3.23 h`)
- **ETA ref. L40 (48 GB):** 3 épocas ≈ **`80.7 min`**

### Possíveis melhorias diagnosticadas

- Margem de VRAM justa (1.04 GiB livres): mantenha gradient_checkpointing ligado e reduza `--batch 8 --accum 8`.
- Gap relevante entre templates vistos e inéditos (delta F1-macro = +0.141): recomenda-se treinar com `--schedule curriculo_ppl_com_cap_md5` para evitar memorização de boilerplate.
- Ordenador Mega-Batch economizou 97.6% dos tokens de padding neste smoke.
