# Relatório de Avaliação NER BIOES — validation

- **Modelo:** `/root/workspace/modelos/modelo_stj_desotimizado`
- **Arquivo avaliado:** `/root/workspace/bioes_buckets/stjiris_desotimizado/buckets_validacao`
- **Documentos:** `3000`
- **Latência:** `29.04` docs/s (`34.44` ms/doc)
- **Pico VRAM (MB):** `21329.3`
- **Transições inválidas (argmax cru → Viterbi):** `3285` → `0`
- **Taxa `[UNK]` (OOV subtokens):** `0.000170`

## Métricas globais e foco de cauda

| Métrica | Valor |
|---|---:|
| `f1_cauda` (média `POLO_ATIVO`, `ADVOGADO`, `MAGISTRADO`) | 0.8912 |
| `f1_polo_ativo` | 0.8306 |
| `f1_advogado` | 0.8432 |
| `f1_magistrado` | 1.0000 |
| `strict_micro_f1` | 0.8766 |
| `strict_macro_f1` | 0.8486 |
| `strict_weighted_f1` | 0.8804 |
| `partial_match_f1` | 0.8823 |
| `type_match_f1` | 0.8834 |

## Calibração, ranking (ROC / PR) e diagnósticos

| Métrica | Valor |
|---|---:|
| `eval_loss_nll` | 0.0200 |
| `token_accuracy` | 0.9932 |
| `roc_auc_macro_ovr` | 0.9993 |
| `roc_auc_macro_entidades` | 0.9993 |
| `roc_auc_micro_ovr` | 1.0000 |
| `roc_auc_micro_entidades` | 0.9998 |
| `pr_auc_macro` | 0.9134 |
| `expected_calibration_error_ece` | 0.0029 |
| `brier_score` | 0.0110 |

## Por classe (IOBES estrito)

| Entidade | Suporte | Precisão | Recall | F1 | Boundary Error | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|
| `ADVOGADO` | 3256 | 0.7452 | 0.9708 | 0.8432 | 0.0034 | 0.9996 | 0.8692 |
| `DATA_HORA` | 2151 | 0.8835 | 0.8391 | 0.8608 | 0.0000 | 0.9997 | 0.9505 |
| `MAGISTRADO` | 2864 | 1.0000 | 1.0000 | 1.0000 | 0.0000 | 1.0000 | 1.0000 |
| `NUMERO_PROCESSO` | 3000 | 0.9980 | 1.0000 | 0.9990 | 0.0000 | 1.0000 | 1.0000 |
| `OAB` | 3156 | 0.7366 | 0.9861 | 0.8432 | 0.0000 | 0.9999 | 0.8765 |
| `ORGAO_JULGADOR` | 847 | 0.7998 | 0.8914 | 0.8431 | 0.0968 | 0.9984 | 0.9439 |
| `POLO_ATIVO` | 3196 | 0.7336 | 0.9571 | 0.8306 | 0.0006 | 0.9996 | 0.8781 |
| `POLO_PASSIVO` | 2461 | 0.7391 | 0.9407 | 0.8278 | 0.0028 | 0.9996 | 0.8945 |
| `PRAZO` | 931 | 0.8363 | 0.9936 | 0.9082 | 0.0000 | 1.0000 | 0.9775 |
| `TERCEIRO` | 259 | 0.5816 | 0.8533 | 0.6917 | 0.0386 | 0.9994 | 0.7567 |
| `VALOR_CAUSA` | 386 | 0.6603 | 0.7150 | 0.6866 | 0.1425 | 0.9966 | 0.9004 |

## Micro-F1 por faixa de comprimento (palavras)

| Faixa | Micro-F1 |
|---|---:|
| `0_128_tokens_f1` | n/d |
| `129_256_tokens_f1` | 0.8494 |
| `257_512_tokens_f1` | 0.8622 |
| `gt_512_tokens_f1` | 0.8999 |

## Fatias de generalização e comprimento

| Fatia | Docs | `f1_cauda` | `strict_micro_f1` | `strict_macro_f1` | `POLO_ATIVO` | `ADVOGADO` | `MAGISTRADO` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `geral` | 3000 | 0.8912 | 0.8766 | 0.8486 | 0.8306 | 0.8432 | 1.0000 |
| `deduplicado` | 1424 | 0.9464 | 0.9098 | 0.8608 | 0.9051 | 0.9341 | 1.0000 |
| `longos_gt_510` | 1196 | 0.9487 | 0.9001 | 0.8559 | 0.9032 | 0.9429 | 1.0000 |
| `curriculum_dificil` | 1439 | 0.9348 | 0.8958 | 0.8625 | 0.8804 | 0.9240 | 1.0000 |
| `nao_deduplicado` | 1576 | 0.7985 | 0.8341 | 0.8178 | 0.6834 | 0.7121 | 1.0000 |
| `curriculum_intermediario` | 910 | 0.8538 | 0.8633 | 0.8639 | 0.7849 | 0.7765 | 1.0000 |
| `curtos_ate_510` | 1804 | 0.8297 | 0.8551 | 0.8616 | 0.7368 | 0.7524 | 1.0000 |
| `curriculum_facil` | 651 | 0.8142 | 0.8398 | 0.8493 | 0.7163 | 0.7263 | 1.0000 |
