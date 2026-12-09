# Relatório Classificação Tipo Fino — `stjiris_dapt` (smoke)

- **GPU:** NVIDIA GeForce RTX 5060 Ti · **VRAM Pico:** 6.663 / 15.478 GiB (margem `8.82 GiB`)
- **Schedule:** `curriculo_ppl_suave` · **Visão:** `60` classes · **Economia padding:** `97.61%`
- **Vocab / OOV `[UNK]`:** `67212` tokens · taxa `[UNK]` = `0.304%`

## Desempenho

| Eixo | F1-Macro | Accuracy | Top-3 Acc | NLL |
| --- | ---: | ---: | ---: | ---: |
| **Global** (`n=3000`) | **0.39195** | 0.594333 | 0.790667 | 1.539621 |
| `md5` vistos | 0.391075 | 0.611556 | — | 1.485925 |
| `md5` inéditos | 0.342686 | 0.570288 | — | 1.61459 |
| PPL Q1 (fácil) | 0.368862 | 0.562083 | — | — |
| PPL Q4 (complexo) | 0.402123 | 0.596104 | — | — |

- **Calibração:** `ECE = 0.112952` · `Brier = 0.547962` · `ROC-AUC macro = 0.964582` · `PR-AUC macro = 0.586765`
- **Logit Adjustment:** `tau* = 1.25` (Val F1-macro `0.384021 -> 0.515993`, ganho `+0.1320`)

## Viabilidade & Estimativa de Treino Completo (`198.755` docs)

- **Status:** **`VIAVEL_AJUSTADO`**
- **Throughput medido:** `37.66 docs/s` (`10053.0 tok/s`)
- **ETA GPU local:** 1 época = **`90.5 min`** · 3 épocas = **`271.4 min`** (`4.52 h`)
- **ETA ref. L40 (48 GB):** 3 épocas ≈ **`113.1 min`**

### Possíveis melhorias diagnosticadas

- Sobraram 8.82 GiB de VRAM com gradient_checkpointing ligado: no treino completo na RTX 5060 Ti, teste `--sem-gradient-checkpointing` (ou `--batch 16 --accum 4`) para acelerar ~20–30% sem estourar 15,5 GiB.
- Logit Adjustment pós-treino ganhou +0.1320 em F1-macro (tau=1.25): ative `--logit-adjustment` e/ou `--crt` nas classes raras.
- ECE acima de 0,06 (0.1130): recomenda-se temperatura / calibração antes de usar limiar de confiança para rejeição.
- Ordenador Mega-Batch economizou 97.6% dos tokens de padding neste smoke.
