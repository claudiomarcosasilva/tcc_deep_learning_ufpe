# Relatório de Avaliação NER BIOES — validation

- **Modelo:** `/root/workspace/modelos/modelo_bert`
- **Arquivo avaliado:** `/root/workspace/bioes_buckets/bertimbau_large/buckets_validacao`
- **Documentos:** `3000`
- **Latência:** `30.18` docs/s (`33.13` ms/doc)
- **Pico VRAM (MB):** `21766.0`
- **Transições inválidas (argmax cru → Viterbi):** `3936` → `0`
- **Taxa `[UNK]` (OOV subtokens):** `0.002943`

## Métricas globais e foco de cauda

| Métrica | Valor |
|---|---:|
| `f1_cauda` (média `POLO_ATIVO`, `ADVOGADO`, `MAGISTRADO`) | 0.8797 |
| `f1_polo_ativo` | 0.8132 |
| `f1_advogado` | 0.8258 |
| `f1_magistrado` | 1.0000 |
| `strict_micro_f1` | 0.8664 |
| `strict_macro_f1` | 0.8411 |
| `strict_weighted_f1` | 0.8716 |
| `partial_match_f1` | 0.8723 |
| `type_match_f1` | 0.8734 |

## Calibração, ranking (ROC / PR) e diagnósticos

| Métrica | Valor |
|---|---:|
| `eval_loss_nll` | 0.0232 |
| `token_accuracy` | 0.9926 |
| `roc_auc_macro_ovr` | 0.9992 |
| `roc_auc_macro_entidades` | 0.9992 |
| `roc_auc_micro_ovr` | 1.0000 |
| `roc_auc_micro_entidades` | 0.9998 |
| `pr_auc_macro` | 0.9038 |
| `expected_calibration_error_ece` | 0.0036 |
| `brier_score` | 0.0123 |

## Por classe (IOBES estrito)

| Entidade | Suporte | Precisão | Recall | F1 | Boundary Error | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|
| `ADVOGADO` | 3256 | 0.7117 | 0.9834 | 0.8258 | 0.0034 | 0.9996 | 0.8412 |
| `DATA_HORA` | 2151 | 0.8887 | 0.8387 | 0.8630 | 0.0000 | 0.9997 | 0.9549 |
| `MAGISTRADO` | 2864 | 1.0000 | 1.0000 | 1.0000 | 0.0000 | 1.0000 | 1.0000 |
| `NUMERO_PROCESSO` | 3000 | 0.9987 | 1.0000 | 0.9993 | 0.0000 | 1.0000 | 0.9999 |
| `OAB` | 3156 | 0.6960 | 0.9930 | 0.8184 | 0.0000 | 0.9999 | 0.8669 |
| `ORGAO_JULGADOR` | 847 | 0.7772 | 0.8772 | 0.8242 | 0.1122 | 0.9987 | 0.9375 |
| `POLO_ATIVO` | 3196 | 0.7027 | 0.9650 | 0.8132 | 0.0009 | 0.9995 | 0.8523 |
| `POLO_PASSIVO` | 2461 | 0.7335 | 0.9529 | 0.8289 | 0.0020 | 0.9995 | 0.8763 |
| `PRAZO` | 931 | 0.8354 | 0.9925 | 0.9072 | 0.0000 | 1.0000 | 0.9737 |
| `TERCEIRO` | 259 | 0.5541 | 0.8301 | 0.6646 | 0.0347 | 0.9997 | 0.7313 |
| `VALOR_CAUSA` | 386 | 0.6897 | 0.7254 | 0.7071 | 0.1347 | 0.9950 | 0.9082 |

## Micro-F1 por faixa de comprimento (palavras)

| Faixa | Micro-F1 |
|---|---:|
| `0_128_tokens_f1` | n/d |
| `129_256_tokens_f1` | 0.8276 |
| `257_512_tokens_f1` | 0.8524 |
| `gt_512_tokens_f1` | 0.8969 |

## Fatias de generalização e comprimento

| Fatia | Docs | `f1_cauda` | `strict_micro_f1` | `strict_macro_f1` | `POLO_ATIVO` | `ADVOGADO` | `MAGISTRADO` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `geral` | 3000 | 0.8797 | 0.8664 | 0.8411 | 0.8132 | 0.8258 | 1.0000 |
| `deduplicado` | 1424 | 0.9433 | 0.9073 | 0.8570 | 0.8978 | 0.9322 | 1.0000 |
| `longos_gt_510` | 1196 | 0.9452 | 0.8971 | 0.8530 | 0.8987 | 0.9369 | 1.0000 |
| `curriculum_dificil` | 1439 | 0.9303 | 0.8909 | 0.8572 | 0.8750 | 0.9159 | 1.0000 |
| `nao_deduplicado` | 1576 | 0.7776 | 0.8150 | 0.8058 | 0.6529 | 0.6799 | 1.0000 |
| `curriculum_intermediario` | 910 | 0.8484 | 0.8594 | 0.8589 | 0.7694 | 0.7757 | 1.0000 |
| `curtos_ate_510` | 1804 | 0.8116 | 0.8388 | 0.8483 | 0.7061 | 0.7287 | 1.0000 |
| `curriculum_facil` | 651 | 0.7739 | 0.8036 | 0.8235 | 0.6589 | 0.6629 | 1.0000 |
