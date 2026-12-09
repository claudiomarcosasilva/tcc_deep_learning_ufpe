# Relatório Classificação Tipo Fino — `stjiris_desotimizado` (smoke)

- **GPU:** NVIDIA GeForce RTX 5060 Ti · **VRAM Pico:** 6.092 / 15.478 GiB (margem `9.39 GiB`)
- **Schedule:** `curriculo_ppl_suave` · **Visão:** `60` classes · **Economia padding:** `97.52%`
- **Vocab / OOV `[UNK]`:** `29794` tokens · taxa `[UNK]` = `0.132%`

## Desempenho

| Eixo | F1-Macro | Accuracy | Top-3 Acc | NLL |
| --- | ---: | ---: | ---: | ---: |
| **Global** (`n=3000`) | **0.347888** | 0.578333 | 0.775667 | 1.628756 |
| `md5` vistos | 0.359001 | 0.604691 | — | 1.552431 |
| `md5` inéditos | 0.291243 | 0.541534 | — | 1.735319 |
| PPL Q1 (fácil) | 0.32798 | 0.551402 | — | — |
| PPL Q4 (complexo) | 0.34735 | 0.568831 | — | — |

- **Calibração:** `ECE = 0.135935` · `Brier = 0.572408` · `ROC-AUC macro = 0.964369` · `PR-AUC macro = 0.567527`
- **Logit Adjustment:** `tau* = 1.0` (Val F1-macro `0.338837 -> 0.495923`, ganho `+0.1571`)

## Viabilidade & Estimativa de Treino Completo (`198.755` docs)

- **Status:** **`VIAVEL_AJUSTADO`**
- **Throughput medido:** `36.92 docs/s` (`10280.9 tok/s`)
- **ETA GPU local:** 1 época = **`92.3 min`** · 3 épocas = **`277.0 min`** (`4.62 h`)
- **ETA ref. L40 (48 GB):** 3 épocas ≈ **`115.4 min`**

### Possíveis melhorias diagnosticadas

- Sobraram 9.39 GiB de VRAM com gradient_checkpointing ligado: no treino completo na RTX 5060 Ti, teste `--sem-gradient-checkpointing` (ou `--batch 16 --accum 4`) para acelerar ~20–30% sem estourar 15,5 GiB.
- Logit Adjustment pós-treino ganhou +0.1571 em F1-macro (tau=1.0): ative `--logit-adjustment` e/ou `--crt` nas classes raras.
- ECE acima de 0,06 (0.1359): recomenda-se temperatura / calibração antes de usar limiar de confiança para rejeição.
- Ordenador Mega-Batch economizou 97.5% dos tokens de padding neste smoke.
