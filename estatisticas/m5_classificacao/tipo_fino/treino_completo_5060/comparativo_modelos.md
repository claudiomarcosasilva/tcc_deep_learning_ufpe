# Comparativo de Modelos — Classificação Tipo Fino (Smoke RTX 5060 Ti)

| Modelo | Vocab | OOV % | F1-Macro | F1 (+LA) | F1 MD5 inédito | F1 Q4 PPL | ECE | VRAM (GiB) | ETA 3ép 5060 | ETA 3ép L40 | p50 (ms) | Viabilidade |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `stjiris_tapt` | 67,212 | 0.298% | **0.8115** | 0.8104 | 0.7213 | 0.7748 | 0.0327 | 14.44 | 193.7m | 80.7m | 13.1 | `VIAVEL_AJUSTADO` |
| `stjiris_tapt` | 67,212 | 0.298% | **0.8115** | 0.8104 | 0.7213 | 0.7748 | 0.0327 | 14.44 | 193.7m | 80.7m | 13.1 | `VIAVEL_AJUSTADO` |
| `stjiris_desotimizado` | 29,794 | 0.130% | **0.8051** | 0.8056 | 0.7171 | 0.7695 | 0.0294 | 13.87 | 199.8m | 83.3m | 13.1 | `VIAVEL_COM_FOLGA` |

## Líder atual: `stjiris_tapt` (`F1-Macro = 0.8115`, `F1 MD5 inédito = 0.7213`)
