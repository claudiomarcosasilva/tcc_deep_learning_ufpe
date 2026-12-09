# Relatório de Avaliação NER BIOES — test

- **Modelo:** `/root/workspace/saidas/ner_stjiris_desotimizado/melhor_checkpoint`
- **Arquivo avaliado:** `/root/workspace/bioes_buckets/stjiris_desotimizado/buckets_teste`
- **Documentos:** `28012`
- **Latência:** `48.49` docs/s (`20.62` ms/doc)
- **Pico VRAM (MB):** `3885.6`
- **Transições inválidas (argmax cru → Viterbi):** `5895` → `0`
- **Taxa `[UNK]` (OOV subtokens):** `0.000145`

## Métricas globais e foco de cauda

| Métrica | Valor |
|---|---:|
| `f1_cauda` (média `POLO_ATIVO`, `ADVOGADO`, `MAGISTRADO`) | 0.9506 |
| `f1_polo_ativo` | 0.9239 |
| `f1_advogado` | 0.9277 |
| `f1_magistrado` | 1.0000 |
| `strict_micro_f1` | 0.9514 |
| `strict_macro_f1` | 0.9528 |
| `strict_weighted_f1` | 0.9522 |
| `partial_match_f1` | 0.9518 |
| `type_match_f1` | 0.9518 |

## Calibração, ranking (ROC / PR) e diagnósticos

| Métrica | Valor |
|---|---:|
| `eval_loss_nll` | 0.0132 |
| `token_accuracy` | 0.9955 |
| `roc_auc_macro_ovr` | 0.9999 |
| `roc_auc_macro_entidades` | 0.9999 |
| `roc_auc_micro_ovr` | 1.0000 |
| `roc_auc_micro_entidades` | 1.0000 |
| `pr_auc_macro` | 0.9890 |
| `expected_calibration_error_ece` | 0.0020 |
| `brier_score` | 0.0071 |

## Por classe (IOBES estrito)

| Entidade | Suporte | Precisão | Recall | F1 | Boundary Error | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|
| `ADVOGADO` | 30546 | 0.8774 | 0.9841 | 0.9277 | 0.0002 | 0.9999 | 0.9834 |
| `DATA_HORA` | 18768 | 0.9618 | 0.9459 | 0.9538 | 0.0000 | 1.0000 | 0.9950 |
| `MAGISTRADO` | 27555 | 1.0000 | 1.0000 | 1.0000 | 0.0000 | 1.0000 | 1.0000 |
| `NUMERO_PROCESSO` | 28012 | 0.9999 | 1.0000 | 1.0000 | 0.0000 | 1.0000 | 1.0000 |
| `OAB` | 29619 | 0.8757 | 0.9857 | 0.9274 | 0.0001 | 1.0000 | 0.9849 |
| `ORGAO_JULGADOR` | 5111 | 0.9683 | 0.9861 | 0.9771 | 0.0051 | 0.9999 | 0.9947 |
| `POLO_ATIVO` | 28755 | 0.8802 | 0.9723 | 0.9239 | 0.0005 | 0.9999 | 0.9807 |
| `POLO_PASSIVO` | 25555 | 0.8915 | 0.9679 | 0.9281 | 0.0005 | 0.9998 | 0.9823 |
| `PRAZO` | 8247 | 0.9726 | 0.9970 | 0.9846 | 0.0000 | 1.0000 | 0.9972 |
| `TERCEIRO` | 5081 | 0.8870 | 0.9784 | 0.9305 | 0.0020 | 1.0000 | 0.9767 |
| `VALOR_CAUSA` | 2583 | 0.8943 | 0.9632 | 0.9275 | 0.0050 | 1.0000 | 0.9838 |

## Micro-F1 por faixa de comprimento (palavras)

| Faixa | Micro-F1 |
|---|---:|
| `0_128_tokens_f1` | 0.9512 |
| `129_256_tokens_f1` | 0.9505 |
| `257_512_tokens_f1` | 0.9489 |
| `gt_512_tokens_f1` | 0.9553 |

## Fatias de generalização e comprimento

| Fatia | Docs | `f1_cauda` | `strict_micro_f1` | `strict_macro_f1` | `POLO_ATIVO` | `ADVOGADO` | `MAGISTRADO` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `geral` | 28012 | 0.9506 | 0.9514 | 0.9528 | 0.9239 | 0.9277 | 1.0000 |
| `deduplicado` | 13752 | 0.9776 | 0.9701 | 0.9611 | 0.9573 | 0.9755 | 1.0000 |
| `longos_gt_510` | 6652 | 0.9706 | 0.9554 | 0.9498 | 0.9462 | 0.9655 | 1.0000 |
| `curriculum_dificil` | 7973 | 0.9682 | 0.9564 | 0.9519 | 0.9425 | 0.9620 | 1.0000 |
| `nao_deduplicado` | 14260 | 0.9013 | 0.9256 | 0.9327 | 0.8567 | 0.8471 | 1.0000 |
| `curtos_ate_510` | 21360 | 0.9421 | 0.9498 | 0.9597 | 0.9126 | 0.9137 | 1.0000 |
| `curriculum_intermediario` | 10944 | 0.9355 | 0.9416 | 0.9561 | 0.9030 | 0.9035 | 1.0000 |
| `curriculum_facil` | 9095 | 0.9544 | 0.9607 | 0.9655 | 0.9324 | 0.9309 | 1.0000 |
