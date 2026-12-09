# Relatório de Avaliação NER BIOES — test

- **Modelo:** `/root/workspace/saidas/ner_stjiris/melhor_checkpoint`
- **Arquivo avaliado:** `/root/workspace/bioes_buckets/stjiris/buckets_teste`
- **Documentos:** `28012`
- **Latência:** `52.13` docs/s (`19.18` ms/doc)
- **Pico VRAM (MB):** `4103.4`
- **Transições inválidas (argmax cru → Viterbi):** `5099` → `0`
- **Taxa `[UNK]` (OOV subtokens):** `0.001719`

## Métricas globais e foco de cauda

| Métrica | Valor |
|---|---:|
| `f1_cauda` (média `POLO_ATIVO`, `ADVOGADO`, `MAGISTRADO`) | 0.9486 |
| `f1_polo_ativo` | 0.9189 |
| `f1_advogado` | 0.9270 |
| `f1_magistrado` | 1.0000 |
| `strict_micro_f1` | 0.9499 |
| `strict_macro_f1` | 0.9526 |
| `strict_weighted_f1` | 0.9508 |
| `partial_match_f1` | 0.9501 |
| `type_match_f1` | 0.9501 |

## Calibração, ranking (ROC / PR) e diagnósticos

| Métrica | Valor |
|---|---:|
| `eval_loss_nll` | 0.0158 |
| `token_accuracy` | 0.9953 |
| `roc_auc_macro_ovr` | 0.9999 |
| `roc_auc_macro_entidades` | 0.9999 |
| `roc_auc_micro_ovr` | 1.0000 |
| `roc_auc_micro_entidades` | 1.0000 |
| `pr_auc_macro` | 0.9881 |
| `expected_calibration_error_ece` | 0.0028 |
| `brier_score` | 0.0075 |

## Por classe (IOBES estrito)

| Entidade | Suporte | Precisão | Recall | F1 | Boundary Error | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|
| `ADVOGADO` | 30546 | 0.8766 | 0.9836 | 0.9270 | 0.0001 | 0.9999 | 0.9820 |
| `DATA_HORA` | 18768 | 0.9745 | 0.9360 | 0.9549 | 0.0000 | 1.0000 | 0.9955 |
| `MAGISTRADO` | 27555 | 1.0000 | 1.0000 | 1.0000 | 0.0000 | 1.0000 | 1.0000 |
| `NUMERO_PROCESSO` | 28012 | 1.0000 | 1.0000 | 1.0000 | 0.0000 | 1.0000 | 1.0000 |
| `OAB` | 29619 | 0.8690 | 0.9865 | 0.9240 | 0.0000 | 1.0000 | 0.9798 |
| `ORGAO_JULGADOR` | 5111 | 0.9691 | 0.9867 | 0.9778 | 0.0043 | 0.9999 | 0.9954 |
| `POLO_ATIVO` | 28755 | 0.8658 | 0.9790 | 0.9189 | 0.0004 | 0.9999 | 0.9791 |
| `POLO_PASSIVO` | 25555 | 0.8793 | 0.9741 | 0.9243 | 0.0005 | 0.9998 | 0.9793 |
| `PRAZO` | 8247 | 0.9791 | 0.9949 | 0.9869 | 0.0001 | 1.0000 | 0.9964 |
| `TERCEIRO` | 5081 | 0.8996 | 0.9754 | 0.9360 | 0.0006 | 1.0000 | 0.9737 |
| `VALOR_CAUSA` | 2583 | 0.8924 | 0.9694 | 0.9293 | 0.0015 | 1.0000 | 0.9877 |

## Micro-F1 por faixa de comprimento (palavras)

| Faixa | Micro-F1 |
|---|---:|
| `0_128_tokens_f1` | 0.9512 |
| `129_256_tokens_f1` | 0.9469 |
| `257_512_tokens_f1` | 0.9486 |
| `gt_512_tokens_f1` | 0.9556 |

## Fatias de generalização e comprimento

| Fatia | Docs | `f1_cauda` | `strict_micro_f1` | `strict_macro_f1` | `POLO_ATIVO` | `ADVOGADO` | `MAGISTRADO` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `geral` | 28012 | 0.9486 | 0.9499 | 0.9526 | 0.9189 | 0.9270 | 1.0000 |
| `deduplicado` | 13752 | 0.9788 | 0.9719 | 0.9631 | 0.9597 | 0.9768 | 1.0000 |
| `longos_gt_510` | 6652 | 0.9701 | 0.9557 | 0.9511 | 0.9446 | 0.9657 | 1.0000 |
| `curriculum_dificil` | 7973 | 0.9666 | 0.9556 | 0.9525 | 0.9389 | 0.9610 | 1.0000 |
| `nao_deduplicado` | 14260 | 0.8941 | 0.9198 | 0.9294 | 0.8388 | 0.8436 | 1.0000 |
| `curtos_ate_510` | 21360 | 0.9396 | 0.9476 | 0.9584 | 0.9060 | 0.9127 | 1.0000 |
| `curriculum_intermediario` | 10944 | 0.9327 | 0.9389 | 0.9543 | 0.8962 | 0.9019 | 1.0000 |
| `curriculum_facil` | 9095 | 0.9536 | 0.9601 | 0.9644 | 0.9286 | 0.9322 | 1.0000 |
