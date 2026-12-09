# Comparativo de Modelos — Classificação Tipo Fino (Smoke RTX 5060 Ti)

| Modelo | Vocab | OOV % | F1-Macro | F1 (+LA) | F1 MD5 inédito | F1 Q4 PPL | ECE | VRAM (GiB) | ETA 3ép 5060 | ETA 3ép L40 | p50 (ms) | Viabilidade |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `stjiris_desotimizado` | 29,794 | 0.125% | **0.7206** | 0.7189 | 0.6744 | 0.6975 | 0.0305 | 13.87 | 203.2m | 84.7m | 13.1 | `VIAVEL_COM_FOLGA` |
| `stjiris_dapt` | 67,212 | 0.293% | **0.7163** | 0.7198 | 0.6599 | 0.6872 | 0.0276 | 14.44 | 196.9m | 82.0m | 13.2 | `VIAVEL_AJUSTADO` |
| `stjiris_tapt` | 67,212 | 0.293% | **0.7137** | 0.7154 | 0.6547 | 0.6855 | 0.0251 | 14.44 | 196.9m | 82.0m | 13.2 | `VIAVEL_AJUSTADO` |
| `bertimbau_dapt` | 67,030 | 0.420% | **0.7114** | 0.7055 | 0.6679 | 0.6905 | 0.0241 | 14.44 | 199.3m | 83.0m | 13.1 | `VIAVEL_AJUSTADO` |

## Líder atual: `stjiris_desotimizado` (`F1-Macro = 0.7206`, `F1 MD5 inédito = 0.6744`)
