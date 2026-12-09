# Relatório Classificação Tipo Fino — `bertimbau_dapt` (smoke)

- **GPU:** NVIDIA GeForce RTX 5060 Ti · **VRAM Pico:** 14.439 / 15.478 GiB (margem `1.04 GiB`)
- **Schedule:** `curriculo_ppl_suave` · **Visão:** `60` classes · **Economia padding:** `97.51%`
- **Vocab / OOV `[UNK]`:** `67030` tokens · taxa `[UNK]` = `0.420%`

## Desempenho

| Eixo | F1-Macro | Accuracy | Top-3 Acc | NLL |
| --- | ---: | ---: | ---: | ---: |
| **Global** (`n=6000`) | **0.71139** | 0.763167 | 0.924833 | 0.837817 |
| `md5` vistos | 0.717221 | 0.783272 | — | 0.787045 |
| `md5` inéditos | 0.667948 | 0.734254 | — | 0.910828 |
| PPL Q1 (fácil) | 0.711462 | 0.779133 | — | — |
| PPL Q4 (complexo) | 0.690456 | 0.739789 | — | — |

- **Calibração:** `ECE = 0.024142` · `Brier = 0.337221` · `ROC-AUC macro = 0.980335` · `PR-AUC macro = 0.757668`
- **Logit Adjustment:** `tau* = 0.5` (Val F1-macro `0.727342 -> 0.73554`, ganho `+0.0082`)

## Viabilidade & Estimativa de Treino Completo (`198.755` docs)

- **Status:** **`VIAVEL_AJUSTADO`**
- **Throughput medido:** `51.76 docs/s` (`13940.2 tok/s`)
- **ETA GPU local:** 1 época = **`66.4 min`** · 3 épocas = **`199.3 min`** (`3.32 h`)
- **ETA ref. L40 (48 GB):** 3 épocas ≈ **`83.0 min`**

### Possíveis melhorias diagnosticadas

- Margem de VRAM justa (1.04 GiB livres): mantenha gradient_checkpointing ligado e reduza `--batch 8 --accum 8`.
- Logit Adjustment pós-treino ganhou +0.0082 em F1-macro (tau=0.5): ative `--logit-adjustment` e/ou `--crt` nas classes raras.
- Ordenador Mega-Batch economizou 97.5% dos tokens de padding neste smoke.
