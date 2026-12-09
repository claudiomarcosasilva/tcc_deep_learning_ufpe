# Relatório Classificação Tipo Fino — `stjiris_desotimizado` (smoke)

- **GPU:** NVIDIA GeForce RTX 5060 Ti · **VRAM Pico:** 13.87 / 15.478 GiB (margem `1.61 GiB`)
- **Schedule:** `curriculo_ppl_suave` · **Visão:** `60` classes · **Economia padding:** `97.46%`
- **Vocab / OOV `[UNK]`:** `29794` tokens · taxa `[UNK]` = `0.125%`

## Desempenho

| Eixo | F1-Macro | Accuracy | Top-3 Acc | NLL |
| --- | ---: | ---: | ---: | ---: |
| **Global** (`n=6000`) | **0.720594** | 0.7705 | 0.924667 | 0.812052 |
| `md5` vistos | 0.729162 | 0.790901 | — | 0.765847 |
| `md5` inéditos | 0.674436 | 0.741162 | — | 0.878496 |
| PPL Q1 (fácil) | 0.733513 | 0.787263 | — | — |
| PPL Q4 (complexo) | 0.697522 | 0.745059 | — | — |

- **Calibração:** `ECE = 0.030548` · `Brier = 0.330844` · `ROC-AUC macro = 0.981565` · `PR-AUC macro = 0.766198`
- **Logit Adjustment:** `tau* = 0.5` (Val F1-macro `0.72417 -> 0.730939`, ganho `+0.0068`)

## Viabilidade & Estimativa de Treino Completo (`198.755` docs)

- **Status:** **`VIAVEL_COM_FOLGA`**
- **Throughput medido:** `50.79 docs/s` (`14069.1 tok/s`)
- **ETA GPU local:** 1 época = **`67.7 min`** · 3 épocas = **`203.2 min`** (`3.39 h`)
- **ETA ref. L40 (48 GB):** 3 épocas ≈ **`84.7 min`**

### Possíveis melhorias diagnosticadas

- Ordenador Mega-Batch economizou 97.5% dos tokens de padding neste smoke.
