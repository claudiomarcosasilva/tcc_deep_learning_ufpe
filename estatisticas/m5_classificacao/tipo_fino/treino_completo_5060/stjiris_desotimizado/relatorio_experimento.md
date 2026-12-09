# Relatório Classificação Tipo Fino — `stjiris_desotimizado` (treinar)

- **GPU:** NVIDIA GeForce RTX 5060 Ti · **VRAM Pico:** 13.87 / 15.478 GiB (margem `1.61 GiB`)
- **Schedule:** `curriculo_ppl_suave` · **Visão:** `60` classes · **Economia padding:** `97.5%`
- **Vocab / OOV `[UNK]`:** `29794` tokens · taxa `[UNK]` = `0.130%`

## Desempenho

| Eixo | F1-Macro | Accuracy | Top-3 Acc | NLL |
| --- | ---: | ---: | ---: | ---: |
| **Global** (`n=24851`) | **0.805095** | 0.835017 | 0.955575 | 0.581057 |
| `md5` vistos | 0.84818 | 0.885939 | — | 0.431438 |
| `md5` inéditos | 0.717143 | 0.762309 | — | 0.794684 |
| PPL Q1 (fácil) | 0.833573 | 0.86339 | — | — |
| PPL Q4 (complexo) | 0.769505 | 0.796357 | — | — |

- **Calibração:** `ECE = 0.02944` · `Brier = 0.24014` · `ROC-AUC macro = 0.985677` · `PR-AUC macro = 0.85737`
- **Logit Adjustment:** `tau* = 0.25` (Val F1-macro `0.81339 -> 0.813725`, ganho `+0.0003`)

## Viabilidade & Estimativa de Treino Completo (`198.755` docs)

- **Status:** **`VIAVEL_COM_FOLGA`**
- **Throughput medido:** `51.65 docs/s` (`14308.4 tok/s`)
- **ETA GPU local:** 1 época = **`66.6 min`** · 3 épocas = **`199.8 min`** (`3.33 h`)
- **ETA ref. L40 (48 GB):** 3 épocas ≈ **`83.3 min`**

### Possíveis melhorias diagnosticadas

- Gap relevante entre templates vistos e inéditos (delta F1-macro = +0.131): recomenda-se treinar com `--schedule curriculo_ppl_com_cap_md5` para evitar memorização de boilerplate.
- Ordenador Mega-Batch economizou 97.5% dos tokens de padding neste smoke.
