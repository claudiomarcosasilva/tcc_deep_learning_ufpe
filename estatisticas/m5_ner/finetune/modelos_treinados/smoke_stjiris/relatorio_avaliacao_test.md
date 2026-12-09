# Relatório de Avaliação NER BIOES — test

- **Modelo:** `/root/workspace/saidas/smoke_stjiris/melhor_checkpoint`
- **Arquivo avaliado:** `/root/workspace/bioes_buckets/stjiris/buckets_teste`
- **Documentos:** `28012`
- **Latência:** `53.36` docs/s (`18.74` ms/doc)
- **Pico VRAM (MB):** `4103.4`
- **Transições inválidas (argmax cru → Viterbi):** `20649` → `0`
- **Taxa `[UNK]` (OOV subtokens):** `0.001719`

## Métricas globais e foco de cauda

| Métrica | Valor |
|---|---:|
| `f1_cauda` (média `POLO_ATIVO`, `ADVOGADO`, `MAGISTRADO`) | 0.8951 |
| `f1_polo_ativo` | 0.8407 |
| `f1_advogado` | 0.8447 |
| `f1_magistrado` | 0.9999 |
| `strict_micro_f1` | 0.8908 |
| `strict_macro_f1` | 0.8763 |
| `strict_weighted_f1` | 0.8951 |
| `partial_match_f1` | 0.8951 |
| `type_match_f1` | 0.8960 |

## Calibração, ranking (ROC / PR) e diagnósticos

| Métrica | Valor |
|---|---:|
| `eval_loss_nll` | 0.0349 |
| `token_accuracy` | 0.9894 |
| `roc_auc_macro_ovr` | 0.9994 |
| `roc_auc_macro_entidades` | 0.9995 |
| `roc_auc_micro_ovr` | 1.0000 |
| `roc_auc_micro_entidades` | 0.9998 |
| `pr_auc_macro` | 0.9284 |
| `expected_calibration_error_ece` | 0.0065 |
| `brier_score` | 0.0180 |

## Por classe (IOBES estrito)

| Entidade | Suporte | Precisão | Recall | F1 | Boundary Error | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|
| `ADVOGADO` | 30546 | 0.7407 | 0.9826 | 0.8447 | 0.0023 | 0.9994 | 0.8725 |
| `DATA_HORA` | 18768 | 0.9463 | 0.9080 | 0.9267 | 0.0008 | 0.9999 | 0.9883 |
| `MAGISTRADO` | 27555 | 0.9997 | 1.0000 | 0.9999 | 0.0000 | 1.0000 | 1.0000 |
| `NUMERO_PROCESSO` | 28012 | 0.9995 | 1.0000 | 0.9998 | 0.0000 | 1.0000 | 1.0000 |
| `OAB` | 29619 | 0.7376 | 0.9933 | 0.8466 | 0.0002 | 0.9998 | 0.8815 |
| `ORGAO_JULGADOR` | 5111 | 0.8107 | 0.8906 | 0.8488 | 0.0996 | 0.9994 | 0.9535 |
| `POLO_ATIVO` | 28755 | 0.7393 | 0.9743 | 0.8407 | 0.0027 | 0.9994 | 0.8747 |
| `POLO_PASSIVO` | 25555 | 0.7606 | 0.9644 | 0.8504 | 0.0028 | 0.9992 | 0.8990 |
| `PRAZO` | 8247 | 0.8944 | 0.9899 | 0.9397 | 0.0010 | 1.0000 | 0.9897 |
| `TERCEIRO` | 5081 | 0.7031 | 0.9516 | 0.8087 | 0.0199 | 0.9997 | 0.8169 |
| `VALOR_CAUSA` | 2583 | 0.7254 | 0.7414 | 0.7333 | 0.1270 | 0.9973 | 0.9363 |

## Micro-F1 por faixa de comprimento (palavras)

| Faixa | Micro-F1 |
|---|---:|
| `0_128_tokens_f1` | 0.8667 |
| `129_256_tokens_f1` | 0.8718 |
| `257_512_tokens_f1` | 0.9089 |
| `gt_512_tokens_f1` | 0.9024 |

## Fatias de generalização e comprimento

| Fatia | Docs | `f1_cauda` | `strict_micro_f1` | `strict_macro_f1` | `POLO_ATIVO` | `ADVOGADO` | `MAGISTRADO` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `geral` | 28012 | 0.8951 | 0.8908 | 0.8763 | 0.8407 | 0.8447 | 0.9999 |
| `deduplicado` | 13752 | 0.9520 | 0.9365 | 0.9027 | 0.9126 | 0.9437 | 0.9997 |
| `longos_gt_510` | 6652 | 0.9394 | 0.9025 | 0.8699 | 0.8922 | 0.9265 | 0.9996 |
| `curriculum_dificil` | 7973 | 0.9310 | 0.9018 | 0.8756 | 0.8787 | 0.9146 | 0.9997 |
| `nao_deduplicado` | 14260 | 0.8064 | 0.8325 | 0.8307 | 0.7164 | 0.7029 | 1.0000 |
| `curtos_ate_510` | 21360 | 0.8778 | 0.8863 | 0.8969 | 0.8166 | 0.8168 | 1.0000 |
| `curriculum_intermediario` | 10944 | 0.9017 | 0.9043 | 0.9109 | 0.8528 | 0.8524 | 0.9999 |
| `curriculum_facil` | 9095 | 0.8485 | 0.8597 | 0.8634 | 0.7757 | 0.7699 | 0.9999 |
