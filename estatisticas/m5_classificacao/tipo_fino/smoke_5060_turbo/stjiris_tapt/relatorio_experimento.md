# Relatório Classificação Tipo Fino — `stjiris_tapt` (smoke)

- **GPU:** NVIDIA GeForce RTX 5060 Ti · **VRAM Pico:** 13.42 / 15.478 GiB (margem `2.06 GiB`)
- **Schedule:** `curriculo_ppl_suave` · **Visão:** `60` classes · **Economia padding:** `97.54%`
- **Vocab / OOV `[UNK]`:** `67212` tokens · taxa `[UNK]` = `0.304%`

## Desempenho

| Eixo | F1-Macro | Accuracy | Top-3 Acc | NLL |
| --- | ---: | ---: | ---: | ---: |
| **Global** (`n=3000`) | **0.37108** | 0.591333 | 0.792667 | 1.540519 |
| `md5` vistos | 0.375881 | 0.614416 | — | 1.469825 |
| `md5` inéditos | 0.329843 | 0.559105 | — | 1.639221 |
| PPL Q1 (fácil) | 0.350849 | 0.558077 | — | — |
| PPL Q4 (complexo) | 0.394846 | 0.6 | — | — |

- **Calibração:** `ECE = 0.103892` · `Brier = 0.546569` · `ROC-AUC macro = 0.964806` · `PR-AUC macro = 0.58399`
- **Logit Adjustment:** `tau* = 1.0` (Val F1-macro `0.359866 -> 0.504845`, ganho `+0.1450`)

## Viabilidade & Estimativa de Treino Completo (`198.755` docs)

- **Status:** **`VIAVEL_AJUSTADO`**
- **Throughput medido:** `32.25 docs/s` (`8609.1 tok/s`)
- **ETA GPU local:** 1 época = **`105.2 min`** · 3 épocas = **`315.5 min`** (`5.26 h`)
- **ETA ref. L40 (48 GB):** 3 épocas ≈ **`131.5 min`**

### Possíveis melhorias diagnosticadas

- Logit Adjustment pós-treino ganhou +0.1450 em F1-macro (tau=1.0): ative `--logit-adjustment` e/ou `--crt` nas classes raras.
- ECE acima de 0,06 (0.1039): recomenda-se temperatura / calibração antes de usar limiar de confiança para rejeição.
- Ordenador Mega-Batch economizou 97.5% dos tokens de padding neste smoke.
