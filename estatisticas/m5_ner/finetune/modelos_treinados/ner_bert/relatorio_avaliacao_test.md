# Relatório de Avaliação NER BIOES — test

- **Modelo:** `/root/workspace/saidas/ner_bert/melhor_checkpoint`
- **Arquivo avaliado:** `/root/workspace/bioes_buckets/bertimbau_large/buckets_teste`
- **Documentos:** `28012`
- **Latência:** `51.76` docs/s (`19.32` ms/doc)
- **Pico VRAM (MB):** `4103.1`
- **Transições inválidas (argmax cru → Viterbi):** `5517` → `0`
- **Taxa `[UNK]` (OOV subtokens):** `0.002637`

## Métricas globais e foco de cauda

| Métrica | Valor |
|---|---:|
| `f1_cauda` (média `POLO_ATIVO`, `ADVOGADO`, `MAGISTRADO`) | 0.9480 |
| `f1_polo_ativo` | 0.9185 |
| `f1_advogado` | 0.9256 |
| `f1_magistrado` | 1.0000 |
| `strict_micro_f1` | 0.9497 |
| `strict_macro_f1` | 0.9531 |
| `strict_weighted_f1` | 0.9507 |
| `partial_match_f1` | 0.9499 |
| `type_match_f1` | 0.9500 |

## Calibração, ranking (ROC / PR) e diagnósticos

| Métrica | Valor |
|---|---:|
| `eval_loss_nll` | 0.0169 |
| `token_accuracy` | 0.9953 |
| `roc_auc_macro_ovr` | 0.9999 |
| `roc_auc_macro_entidades` | 0.9999 |
| `roc_auc_micro_ovr` | 1.0000 |
| `roc_auc_micro_entidades` | 1.0000 |
| `pr_auc_macro` | 0.9881 |
| `expected_calibration_error_ece` | 0.0027 |
| `brier_score` | 0.0077 |

## Por classe (IOBES estrito)

| Entidade | Suporte | Precisão | Recall | F1 | Boundary Error | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|
| `ADVOGADO` | 30546 | 0.8719 | 0.9862 | 0.9256 | 0.0002 | 0.9999 | 0.9804 |
| `DATA_HORA` | 18768 | 0.9711 | 0.9483 | 0.9595 | 0.0000 | 1.0000 | 0.9960 |
| `MAGISTRADO` | 27555 | 1.0000 | 1.0000 | 1.0000 | 0.0000 | 1.0000 | 1.0000 |
| `NUMERO_PROCESSO` | 28012 | 1.0000 | 1.0000 | 1.0000 | 0.0000 | 1.0000 | 1.0000 |
| `OAB` | 29619 | 0.8685 | 0.9886 | 0.9247 | 0.0000 | 1.0000 | 0.9775 |
| `ORGAO_JULGADOR` | 5111 | 0.9702 | 0.9871 | 0.9786 | 0.0039 | 0.9999 | 0.9971 |
| `POLO_ATIVO` | 28755 | 0.8654 | 0.9785 | 0.9185 | 0.0003 | 0.9999 | 0.9761 |
| `POLO_PASSIVO` | 25555 | 0.8731 | 0.9754 | 0.9214 | 0.0004 | 0.9998 | 0.9792 |
| `PRAZO` | 8247 | 0.9785 | 0.9966 | 0.9874 | 0.0000 | 0.9999 | 0.9977 |
| `TERCEIRO` | 5081 | 0.8869 | 0.9770 | 0.9298 | 0.0020 | 1.0000 | 0.9774 |
| `VALOR_CAUSA` | 2583 | 0.9182 | 0.9605 | 0.9389 | 0.0012 | 1.0000 | 0.9876 |

## Micro-F1 por faixa de comprimento (palavras)

| Faixa | Micro-F1 |
|---|---:|
| `0_128_tokens_f1` | 0.9512 |
| `129_256_tokens_f1` | 0.9442 |
| `257_512_tokens_f1` | 0.9491 |
| `gt_512_tokens_f1` | 0.9586 |

## Fatias de generalização e comprimento

| Fatia | Docs | `f1_cauda` | `strict_micro_f1` | `strict_macro_f1` | `POLO_ATIVO` | `ADVOGADO` | `MAGISTRADO` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `geral` | 28012 | 0.9480 | 0.9497 | 0.9531 | 0.9185 | 0.9256 | 1.0000 |
| `deduplicado` | 13752 | 0.9784 | 0.9720 | 0.9642 | 0.9593 | 0.9760 | 1.0000 |
| `longos_gt_510` | 6652 | 0.9717 | 0.9587 | 0.9548 | 0.9473 | 0.9677 | 1.0000 |
| `curriculum_dificil` | 7973 | 0.9681 | 0.9585 | 0.9558 | 0.9419 | 0.9625 | 1.0000 |
| `nao_deduplicado` | 14260 | 0.8934 | 0.9194 | 0.9286 | 0.8387 | 0.8413 | 1.0000 |
| `curtos_ate_510` | 21360 | 0.9381 | 0.9462 | 0.9574 | 0.9041 | 0.9100 | 1.0000 |
| `curriculum_intermediario` | 10944 | 0.9333 | 0.9400 | 0.9555 | 0.8976 | 0.9024 | 1.0000 |
| `curriculum_facil` | 9095 | 0.9481 | 0.9544 | 0.9615 | 0.9201 | 0.9243 | 1.0000 |
