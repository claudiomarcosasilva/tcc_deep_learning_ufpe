# Relatório de Avaliação NER BIOES — validation

- **Modelo:** `/root/workspace/modelos/modelo_stj`
- **Arquivo avaliado:** `/root/workspace/bioes_buckets/stjiris/buckets_validacao`
- **Documentos:** `3000`
- **Latência:** `30.41` docs/s (`32.88` ms/doc)
- **Pico VRAM (MB):** `21766.6`
- **Transições inválidas (argmax cru → Viterbi):** `2908` → `0`
- **Taxa `[UNK]` (OOV subtokens):** `0.001888`

## Métricas globais e foco de cauda

| Métrica | Valor |
|---|---:|
| `f1_cauda` (média `POLO_ATIVO`, `ADVOGADO`, `MAGISTRADO`) | 0.8854 |
| `f1_polo_ativo` | 0.8296 |
| `f1_advogado` | 0.8265 |
| `f1_magistrado` | 1.0000 |
| `strict_micro_f1` | 0.8733 |
| `strict_macro_f1` | 0.8509 |
| `strict_weighted_f1` | 0.8782 |
| `partial_match_f1` | 0.8778 |
| `type_match_f1` | 0.8788 |

## Calibração, ranking (ROC / PR) e diagnósticos

| Métrica | Valor |
|---|---:|
| `eval_loss_nll` | 0.0219 |
| `token_accuracy` | 0.9931 |
| `roc_auc_macro_ovr` | 0.9994 |
| `roc_auc_macro_entidades` | 0.9995 |
| `roc_auc_micro_ovr` | 1.0000 |
| `roc_auc_micro_entidades` | 0.9998 |
| `pr_auc_macro` | 0.9151 |
| `expected_calibration_error_ece` | 0.0035 |
| `brier_score` | 0.0115 |

## Por classe (IOBES estrito)

| Entidade | Suporte | Precisão | Recall | F1 | Boundary Error | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|
| `ADVOGADO` | 3256 | 0.7175 | 0.9745 | 0.8265 | 0.0034 | 0.9996 | 0.8685 |
| `DATA_HORA` | 2151 | 0.9239 | 0.8415 | 0.8808 | 0.0005 | 0.9997 | 0.9601 |
| `MAGISTRADO` | 2864 | 1.0000 | 1.0000 | 1.0000 | 0.0000 | 1.0000 | 1.0000 |
| `NUMERO_PROCESSO` | 3000 | 0.9983 | 1.0000 | 0.9992 | 0.0000 | 1.0000 | 1.0000 |
| `OAB` | 3156 | 0.7006 | 0.9867 | 0.8194 | 0.0000 | 0.9999 | 0.8973 |
| `ORGAO_JULGADOR` | 847 | 0.8182 | 0.9138 | 0.8634 | 0.0791 | 0.9994 | 0.9506 |
| `POLO_ATIVO` | 3196 | 0.7306 | 0.9596 | 0.8296 | 0.0009 | 0.9996 | 0.8796 |
| `POLO_PASSIVO` | 2461 | 0.7379 | 0.9460 | 0.8291 | 0.0012 | 0.9996 | 0.8888 |
| `PRAZO` | 931 | 0.8621 | 0.9936 | 0.9232 | 0.0000 | 1.0000 | 0.9833 |
| `TERCEIRO` | 259 | 0.5561 | 0.8417 | 0.6697 | 0.0425 | 0.9994 | 0.7282 |
| `VALOR_CAUSA` | 386 | 0.7057 | 0.7332 | 0.7192 | 0.1062 | 0.9969 | 0.9093 |

## Micro-F1 por faixa de comprimento (palavras)

| Faixa | Micro-F1 |
|---|---:|
| `0_128_tokens_f1` | n/d |
| `129_256_tokens_f1` | 0.8293 |
| `257_512_tokens_f1` | 0.8659 |
| `gt_512_tokens_f1` | 0.9036 |

## Fatias de generalização e comprimento

| Fatia | Docs | `f1_cauda` | `strict_micro_f1` | `strict_macro_f1` | `POLO_ATIVO` | `ADVOGADO` | `MAGISTRADO` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `geral` | 3000 | 0.8854 | 0.8733 | 0.8509 | 0.8296 | 0.8265 | 1.0000 |
| `deduplicado` | 1424 | 0.9447 | 0.9124 | 0.8669 | 0.9018 | 0.9323 | 1.0000 |
| `longos_gt_510` | 1196 | 0.9474 | 0.9038 | 0.8605 | 0.9030 | 0.9391 | 1.0000 |
| `curriculum_dificil` | 1439 | 0.9355 | 0.9000 | 0.8657 | 0.8848 | 0.9218 | 1.0000 |
| `nao_deduplicado` | 1576 | 0.7887 | 0.8238 | 0.8146 | 0.6853 | 0.6807 | 1.0000 |
| `curriculum_intermediario` | 910 | 0.8540 | 0.8661 | 0.8687 | 0.7847 | 0.7772 | 1.0000 |
| `curtos_ate_510` | 1804 | 0.8208 | 0.8458 | 0.8596 | 0.7342 | 0.7280 | 1.0000 |
| `curriculum_facil` | 651 | 0.7835 | 0.8051 | 0.8329 | 0.6965 | 0.6541 | 1.0000 |
