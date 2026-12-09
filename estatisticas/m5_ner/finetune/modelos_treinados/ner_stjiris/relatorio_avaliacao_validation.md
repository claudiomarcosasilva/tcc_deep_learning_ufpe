# Relatório de Avaliação NER BIOES — validation

- **Modelo:** `/root/workspace/modelos/modelo_stj`
- **Arquivo avaliado:** `/root/workspace/bioes_buckets/stjiris/buckets_validacao`
- **Documentos:** `27824`
- **Latência:** `51.27` docs/s (`19.50` ms/doc)
- **Pico VRAM (MB):** `21767.9`
- **Transições inválidas (argmax cru → Viterbi):** `5307` → `0`
- **Taxa `[UNK]` (OOV subtokens):** `0.001703`

## Métricas globais e foco de cauda

| Métrica | Valor |
|---|---:|
| `f1_cauda` (média `POLO_ATIVO`, `ADVOGADO`, `MAGISTRADO`) | 0.9486 |
| `f1_polo_ativo` | 0.9194 |
| `f1_advogado` | 0.9264 |
| `f1_magistrado` | 1.0000 |
| `strict_micro_f1` | 0.9485 |
| `strict_macro_f1` | 0.9510 |
| `strict_weighted_f1` | 0.9494 |
| `partial_match_f1` | 0.9487 |
| `type_match_f1` | 0.9488 |

## Calibração, ranking (ROC / PR) e diagnósticos

| Métrica | Valor |
|---|---:|
| `eval_loss_nll` | 0.0164 |
| `token_accuracy` | 0.9953 |
| `roc_auc_macro_ovr` | 0.9999 |
| `roc_auc_macro_entidades` | 0.9999 |
| `roc_auc_micro_ovr` | 1.0000 |
| `roc_auc_micro_entidades` | 1.0000 |
| `pr_auc_macro` | 0.9870 |
| `expected_calibration_error_ece` | 0.0027 |
| `brier_score` | 0.0077 |

## Por classe (IOBES estrito)

| Entidade | Suporte | Precisão | Recall | F1 | Boundary Error | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|
| `ADVOGADO` | 30079 | 0.8746 | 0.9847 | 0.9264 | 0.0000 | 0.9999 | 0.9826 |
| `DATA_HORA` | 18674 | 0.9726 | 0.9341 | 0.9530 | 0.0001 | 1.0000 | 0.9949 |
| `MAGISTRADO` | 27323 | 1.0000 | 1.0000 | 1.0000 | 0.0000 | 1.0000 | 1.0000 |
| `NUMERO_PROCESSO` | 27824 | 1.0000 | 1.0000 | 1.0000 | 0.0000 | 1.0000 | 1.0000 |
| `OAB` | 29070 | 0.8656 | 0.9878 | 0.9227 | 0.0000 | 1.0000 | 0.9800 |
| `ORGAO_JULGADOR` | 5109 | 0.9652 | 0.9818 | 0.9734 | 0.0072 | 0.9998 | 0.9938 |
| `POLO_ATIVO` | 32668 | 0.8692 | 0.9757 | 0.9194 | 0.0005 | 0.9998 | 0.9715 |
| `POLO_PASSIVO` | 25832 | 0.8793 | 0.9705 | 0.9226 | 0.0003 | 0.9998 | 0.9778 |
| `PRAZO` | 8290 | 0.9766 | 0.9935 | 0.9850 | 0.0000 | 1.0000 | 0.9970 |
| `TERCEIRO` | 5289 | 0.8955 | 0.9783 | 0.9350 | 0.0008 | 1.0000 | 0.9742 |
| `VALOR_CAUSA` | 2551 | 0.8898 | 0.9592 | 0.9232 | 0.0035 | 1.0000 | 0.9852 |

## Micro-F1 por faixa de comprimento (palavras)

| Faixa | Micro-F1 |
|---|---:|
| `0_128_tokens_f1` | 1.0000 |
| `129_256_tokens_f1` | 0.9450 |
| `257_512_tokens_f1` | 0.9460 |
| `gt_512_tokens_f1` | 0.9553 |

## Fatias de generalização e comprimento

| Fatia | Docs | `f1_cauda` | `strict_micro_f1` | `strict_macro_f1` | `POLO_ATIVO` | `ADVOGADO` | `MAGISTRADO` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `geral` | 27824 | 0.9486 | 0.9485 | 0.9510 | 0.9194 | 0.9264 | 1.0000 |
| `deduplicado` | 13831 | 0.9761 | 0.9687 | 0.9594 | 0.9538 | 0.9746 | 1.0000 |
| `longos_gt_510` | 6850 | 0.9720 | 0.9553 | 0.9499 | 0.9419 | 0.9741 | 1.0000 |
| `curriculum_dificil` | 8157 | 0.9653 | 0.9532 | 0.9505 | 0.9335 | 0.9625 | 1.0000 |
| `nao_deduplicado` | 13993 | 0.8949 | 0.9193 | 0.9296 | 0.8416 | 0.8431 | 1.0000 |
| `curriculum_intermediario` | 10731 | 0.9335 | 0.9377 | 0.9529 | 0.9019 | 0.8985 | 1.0000 |
| `curtos_ate_510` | 20974 | 0.9373 | 0.9454 | 0.9566 | 0.9042 | 0.9076 | 1.0000 |
| `curriculum_facil` | 8936 | 0.9532 | 0.9594 | 0.9631 | 0.9280 | 0.9317 | 1.0000 |
