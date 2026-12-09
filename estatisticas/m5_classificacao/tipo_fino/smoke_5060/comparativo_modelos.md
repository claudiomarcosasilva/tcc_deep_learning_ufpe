# Comparativo de Modelos — Classificação Tipo Fino (Smoke RTX 5060 Ti)

| Modelo | Vocab | OOV % | F1-Macro | F1 (+LA) | F1 MD5 inédito | F1 Q4 PPL | ECE | VRAM (GiB) | ETA 3ép 5060 | ETA 3ép L40 | p50 (ms) | Viabilidade |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `stjiris_tapt` | 67,212 | 0.304% | **0.3983** | 0.5139 | 0.3453 | 0.4025 | 0.1164 | 6.66 | 271.2m | 113.0m | 13.1 | `VIAVEL_AJUSTADO` |
| `stjiris_dapt` | 67,212 | 0.304% | **0.3920** | 0.5066 | 0.3427 | 0.4021 | 0.1130 | 6.66 | 271.4m | 113.1m | 13.1 | `VIAVEL_AJUSTADO` |
| `bertimbau_dapt` | 67,030 | 0.426% | **0.3778** | 0.5022 | 0.3224 | 0.3897 | 0.0990 | 6.66 | 280.9m | 117.0m | 13.1 | `VIAVEL_AJUSTADO` |
| `stjiris_desotimizado` | 29,794 | 0.132% | **0.3479** | 0.4782 | 0.2912 | 0.3473 | 0.1359 | 6.09 | 277.0m | 115.4m | 13.1 | `VIAVEL_AJUSTADO` |

## Líder atual: `stjiris_tapt` (`F1-Macro = 0.3983`, `F1 MD5 inédito = 0.3453`)
