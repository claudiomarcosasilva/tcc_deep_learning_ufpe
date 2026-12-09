# Relatório de Avaliação NER BIOES — validation

- **Modelo:** `/root/workspace/modelos/modelo_bert`
- **Arquivo avaliado:** `/root/workspace/bioes_buckets/bertimbau_large/buckets_validacao`
- **Documentos:** `27824`
- **Latência:** `50.19` docs/s (`19.93` ms/doc)
- **Pico VRAM (MB):** `21766.3`
- **Transições inválidas (argmax cru → Viterbi):** `5826` → `0`
- **Taxa `[UNK]` (OOV subtokens):** `0.002606`

## Métricas globais e foco de cauda

| Métrica | Valor |
|---|---:|
| `f1_cauda` (média `POLO_ATIVO`, `ADVOGADO`, `MAGISTRADO`) | 0.9469 |
| `f1_polo_ativo` | 0.9178 |
| `f1_advogado` | 0.9230 |
| `f1_magistrado` | 1.0000 |
| `strict_micro_f1` | 0.9475 |
| `strict_macro_f1` | 0.9512 |
| `strict_weighted_f1` | 0.9484 |
| `partial_match_f1` | 0.9477 |
| `type_match_f1` | 0.9478 |

## Calibração, ranking (ROC / PR) e diagnósticos

| Métrica | Valor |
|---|---:|
| `eval_loss_nll` | 0.0177 |
| `token_accuracy` | 0.9951 |
| `roc_auc_macro_ovr` | 0.9999 |
| `roc_auc_macro_entidades` | 0.9999 |
| `roc_auc_micro_ovr` | 1.0000 |
| `roc_auc_micro_entidades` | 1.0000 |
| `pr_auc_macro` | 0.9864 |
| `expected_calibration_error_ece` | 0.0027 |
| `brier_score` | 0.0079 |

## Por classe (IOBES estrito)

| Entidade | Suporte | Precisão | Recall | F1 | Boundary Error | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|
| `ADVOGADO` | 30079 | 0.8679 | 0.9856 | 0.9230 | 0.0002 | 0.9999 | 0.9809 |
| `DATA_HORA` | 18674 | 0.9662 | 0.9455 | 0.9557 | 0.0000 | 1.0000 | 0.9954 |
| `MAGISTRADO` | 27323 | 1.0000 | 1.0000 | 1.0000 | 0.0000 | 1.0000 | 1.0000 |
| `NUMERO_PROCESSO` | 27824 | 1.0000 | 1.0000 | 1.0000 | 0.0000 | 1.0000 | 1.0000 |
| `OAB` | 29070 | 0.8625 | 0.9888 | 0.9213 | 0.0000 | 1.0000 | 0.9772 |
| `ORGAO_JULGADOR` | 5109 | 0.9715 | 0.9808 | 0.9761 | 0.0053 | 0.9998 | 0.9948 |
| `POLO_ATIVO` | 32668 | 0.8697 | 0.9715 | 0.9178 | 0.0006 | 0.9998 | 0.9685 |
| `POLO_PASSIVO` | 25832 | 0.8727 | 0.9714 | 0.9194 | 0.0004 | 0.9998 | 0.9776 |
| `PRAZO` | 8290 | 0.9773 | 0.9960 | 0.9866 | 0.0000 | 0.9998 | 0.9976 |
| `TERCEIRO` | 5289 | 0.8855 | 0.9824 | 0.9314 | 0.0004 | 1.0000 | 0.9729 |
| `VALOR_CAUSA` | 2551 | 0.9111 | 0.9526 | 0.9314 | 0.0027 | 1.0000 | 0.9860 |

## Micro-F1 por faixa de comprimento (palavras)

| Faixa | Micro-F1 |
|---|---:|
| `0_128_tokens_f1` | 1.0000 |
| `129_256_tokens_f1` | 0.9409 |
| `257_512_tokens_f1` | 0.9464 |
| `gt_512_tokens_f1` | 0.9574 |

## Fatias de generalização e comprimento

| Fatia | Docs | `f1_cauda` | `strict_micro_f1` | `strict_macro_f1` | `POLO_ATIVO` | `ADVOGADO` | `MAGISTRADO` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `geral` | 27824 | 0.9469 | 0.9475 | 0.9512 | 0.9178 | 0.9230 | 1.0000 |
| `deduplicado` | 13831 | 0.9754 | 0.9685 | 0.9609 | 0.9532 | 0.9730 | 1.0000 |
| `longos_gt_510` | 6850 | 0.9721 | 0.9574 | 0.9535 | 0.9422 | 0.9742 | 1.0000 |
| `curriculum_dificil` | 8157 | 0.9662 | 0.9558 | 0.9542 | 0.9343 | 0.9644 | 1.0000 |
| `nao_deduplicado` | 13993 | 0.8921 | 0.9174 | 0.9276 | 0.8387 | 0.8375 | 1.0000 |
| `curriculum_intermediario` | 10731 | 0.9336 | 0.9382 | 0.9539 | 0.9033 | 0.8974 | 1.0000 |
| `curtos_ate_510` | 20974 | 0.9349 | 0.9431 | 0.9551 | 0.9016 | 0.9030 | 1.0000 |
| `curriculum_facil` | 8936 | 0.9451 | 0.9514 | 0.9581 | 0.9167 | 0.9186 | 1.0000 |
