# Ataque list — resultado

## Comando
```bash
cd /srv/cursor/trabalho_tcc_deep
python3 testa_revalida_batimento_ataque_list.py
# opcional: --somente-fft-ftt | --todos-list | --limite N
```

## Paths
- Script: `testa_revalida_batimento_ataque_list.py`
- Saída: `batimento_label_revalidado_ataque_list/` (**8388** JSON)
- Resumo: `batimento_label_revalidado_ataque_list/_resumo_ataque_list.json`
- Placar: `corpus_processado/relatorios/ataque_list_placar.json`

## Filtro
**FFT + FTT + TFT** → 8388 processados.

**Fora do filtro (4240):** TTF 4133 (adv ausente no texto) + FTF 86 + TFF 21 — baixa expectativa de TOTAL 3/3.

## Métricas
| Métrica | Valor |
|---|---:|
| Processados | 8388 |
| MATCH_TOTAL | 7301 |
| MATCH_PARCIAL | 1087 |
| SEM_MATCH | 0 |
| Melhoraram / iguais / pioraram | 7594 / 773 / 21 |
| Erros parse / sem HTML | 0 / 0 |

### Promo por strata
| Antes (A,P,Adv) | n | TOTAL | Taxa | Residual |
|---|---:|---:|---:|---:|
| `(False, False, True)` | 5041 | 4730 | 93.8% | 311 |
| `(False, True, True)` | 2541 | 2490 | 98.0% | 51 |
| `(True, False, True)` | 806 | 81 | 10.0% | 725 |

## Placar global 26510
| Fase | MATCH_TOTAL | Ainda parcial |
|---|---:|---:|
| Batimento original | — | 26510 |
| + revalidado dict | 12031 | — |
| + ataque dict | 13849 | 12661 |
| **+ ataque list** | **21150** | **5360** |

Ainda parcial (5360):
- 33 estruturais dict
- 1087 residual list (processado; ~1025 TFT)
- 4240 list não processado (TTF/FTF/TFF)
