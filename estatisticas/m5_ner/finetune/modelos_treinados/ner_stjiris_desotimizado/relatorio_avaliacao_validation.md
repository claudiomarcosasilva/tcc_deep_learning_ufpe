# Relatório de Avaliação NER BIOES — validation

- **Modelo:** `/root/workspace/modelos/modelo_stj_desotimizado`
- **Arquivo avaliado:** `/root/workspace/bioes_buckets/stjiris_desotimizado/buckets_validacao`
- **Documentos:** `27824`
- **Latência:** `47.37` docs/s (`21.11` ms/doc)
- **Pico VRAM (MB):** `21329.1`
- **Transições inválidas (argmax cru → Viterbi):** `5951` → `0`
- **Taxa `[UNK]` (OOV subtokens):** `0.000142`

## Métricas globais e foco de cauda

| Métrica | Valor |
|---|---:|
| `f1_cauda` (média `POLO_ATIVO`, `ADVOGADO`, `MAGISTRADO`) | 0.9501 |
| `f1_polo_ativo` | 0.9227 |
| `f1_advogado` | 0.9276 |
| `f1_magistrado` | 1.0000 |
| `strict_micro_f1` | 0.9495 |
| `strict_macro_f1` | 0.9503 |
| `strict_weighted_f1` | 0.9502 |
| `partial_match_f1` | 0.9499 |
| `type_match_f1` | 0.9500 |

## Calibração, ranking (ROC / PR) e diagnósticos

| Métrica | Valor |
|---|---:|
| `eval_loss_nll` | 0.0139 |
| `token_accuracy` | 0.9953 |
| `roc_auc_macro_ovr` | 0.9999 |
| `roc_auc_macro_entidades` | 0.9999 |
| `roc_auc_micro_ovr` | 1.0000 |
| `roc_auc_micro_entidades` | 1.0000 |
| `pr_auc_macro` | 0.9880 |
| `expected_calibration_error_ece` | 0.0020 |
| `brier_score` | 0.0074 |

## Por classe (IOBES estrito)

| Entidade | Suporte | Precisão | Recall | F1 | Boundary Error | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|
| `ADVOGADO` | 30079 | 0.8772 | 0.9840 | 0.9276 | 0.0001 | 0.9999 | 0.9835 |
| `DATA_HORA` | 18674 | 0.9590 | 0.9417 | 0.9503 | 0.0001 | 1.0000 | 0.9942 |
| `MAGISTRADO` | 27323 | 1.0000 | 1.0000 | 1.0000 | 0.0000 | 1.0000 | 1.0000 |
| `NUMERO_PROCESSO` | 27824 | 1.0000 | 1.0000 | 1.0000 | 0.0000 | 1.0000 | 1.0000 |
| `OAB` | 29070 | 0.8750 | 0.9861 | 0.9272 | 0.0000 | 1.0000 | 0.9851 |
| `ORGAO_JULGADOR` | 5109 | 0.9622 | 0.9814 | 0.9717 | 0.0061 | 0.9999 | 0.9942 |
| `POLO_ATIVO` | 32668 | 0.8820 | 0.9673 | 0.9227 | 0.0006 | 0.9998 | 0.9748 |
| `POLO_PASSIVO` | 25832 | 0.8902 | 0.9618 | 0.9246 | 0.0006 | 0.9998 | 0.9806 |
| `PRAZO` | 8290 | 0.9685 | 0.9972 | 0.9826 | 0.0000 | 1.0000 | 0.9971 |
| `TERCEIRO` | 5289 | 0.8740 | 0.9773 | 0.9228 | 0.0032 | 1.0000 | 0.9762 |
| `VALOR_CAUSA` | 2551 | 0.8903 | 0.9604 | 0.9240 | 0.0063 | 1.0000 | 0.9827 |

## Micro-F1 por faixa de comprimento (palavras)

| Faixa | Micro-F1 |
|---|---:|
| `0_128_tokens_f1` | 0.8889 |
| `129_256_tokens_f1` | 0.9477 |
| `257_512_tokens_f1` | 0.9485 |
| `gt_512_tokens_f1` | 0.9528 |

## Fatias de generalização e comprimento

| Fatia | Docs | `f1_cauda` | `strict_micro_f1` | `strict_macro_f1` | `POLO_ATIVO` | `ADVOGADO` | `MAGISTRADO` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `geral` | 27824 | 0.9501 | 0.9495 | 0.9503 | 0.9227 | 0.9276 | 1.0000 |
| `deduplicado` | 13831 | 0.9747 | 0.9662 | 0.9568 | 0.9504 | 0.9736 | 1.0000 |
| `longos_gt_510` | 6850 | 0.9705 | 0.9529 | 0.9472 | 0.9387 | 0.9727 | 1.0000 |
| `curriculum_dificil` | 8157 | 0.9645 | 0.9518 | 0.9486 | 0.9311 | 0.9625 | 1.0000 |
| `nao_deduplicado` | 13993 | 0.9021 | 0.9254 | 0.9321 | 0.8584 | 0.8479 | 1.0000 |
| `curriculum_intermediario` | 10731 | 0.9382 | 0.9421 | 0.9553 | 0.9113 | 0.9034 | 1.0000 |
| `curtos_ate_510` | 20974 | 0.9405 | 0.9480 | 0.9576 | 0.9118 | 0.9098 | 1.0000 |
| `curriculum_facil` | 8936 | 0.9525 | 0.9582 | 0.9622 | 0.9296 | 0.9279 | 1.0000 |
