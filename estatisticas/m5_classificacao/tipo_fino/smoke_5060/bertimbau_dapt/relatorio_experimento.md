# Relatório Classificação Tipo Fino — `bertimbau_dapt` (smoke)

- **GPU:** NVIDIA GeForce RTX 5060 Ti · **VRAM Pico:** 6.66 / 15.478 GiB (margem `8.82 GiB`)
- **Schedule:** `curriculo_ppl_suave` · **Visão:** `60` classes · **Economia padding:** `97.6%`
- **Vocab / OOV `[UNK]`:** `67030` tokens · taxa `[UNK]` = `0.426%`

## Desempenho

| Eixo | F1-Macro | Accuracy | Top-3 Acc | NLL |
| --- | ---: | ---: | ---: | ---: |
| **Global** (`n=3000`) | **0.377753** | 0.586333 | 0.793333 | 1.52923 |
| `md5` vistos | 0.385789 | 0.605835 | — | 1.466247 |
| `md5` inéditos | 0.322379 | 0.559105 | — | 1.617164 |
| PPL Q1 (fácil) | 0.334628 | 0.542056 | — | — |
| PPL Q4 (complexo) | 0.389706 | 0.592208 | — | — |

- **Calibração:** `ECE = 0.099024` · `Brier = 0.546006` · `ROC-AUC macro = 0.966106` · `PR-AUC macro = 0.586304`
- **Logit Adjustment:** `tau* = 1.0` (Val F1-macro `0.366515 -> 0.528793`, ganho `+0.1623`)

## Viabilidade & Estimativa de Treino Completo (`198.755` docs)

- **Status:** **`VIAVEL_AJUSTADO`**
- **Throughput medido:** `36.74 docs/s` (`9943.9 tok/s`)
- **ETA GPU local:** 1 época = **`93.6 min`** · 3 épocas = **`280.9 min`** (`4.68 h`)
- **ETA ref. L40 (48 GB):** 3 épocas ≈ **`117.0 min`**

### Possíveis melhorias diagnosticadas

- Sobraram 8.82 GiB de VRAM com gradient_checkpointing ligado: no treino completo na RTX 5060 Ti, teste `--sem-gradient-checkpointing` (ou `--batch 16 --accum 4`) para acelerar ~20–30% sem estourar 15,5 GiB.
- Logit Adjustment pós-treino ganhou +0.1623 em F1-macro (tau=1.0): ative `--logit-adjustment` e/ou `--crt` nas classes raras.
- ECE acima de 0,06 (0.0990): recomenda-se temperatura / calibração antes de usar limiar de confiança para rejeição.
- Ordenador Mega-Batch economizou 97.6% dos tokens de padding neste smoke.
