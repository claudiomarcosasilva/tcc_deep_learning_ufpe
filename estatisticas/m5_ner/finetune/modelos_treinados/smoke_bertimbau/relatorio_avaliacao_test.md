# Relatório de Avaliação NER BIOES — test

- **Modelo:** `/root/workspace/saidas/smoke_bertimbau/melhor_checkpoint`
- **Arquivo avaliado:** `/root/workspace/bioes_buckets/bertimbau_large/buckets_teste`
- **Documentos:** `28012`
- **Latência:** `51.69` docs/s (`19.34` ms/doc)
- **Pico VRAM (MB):** `4103.1`
- **Transições inválidas (argmax cru → Viterbi):** `25112` → `0`
- **Taxa `[UNK]` (OOV subtokens):** `0.002637`

## Métricas globais e foco de cauda

| Métrica | Valor |
|---|---:|
| `f1_cauda` (média `POLO_ATIVO`, `ADVOGADO`, `MAGISTRADO`) | 0.8931 |
| `f1_polo_ativo` | 0.8343 |
| `f1_advogado` | 0.8450 |
| `f1_magistrado` | 0.9999 |
| `strict_micro_f1` | 0.8866 |
| `strict_macro_f1` | 0.8648 |
| `strict_weighted_f1` | 0.8911 |
| `partial_match_f1` | 0.8924 |
| `type_match_f1` | 0.8936 |

## Calibração, ranking (ROC / PR) e diagnósticos

| Métrica | Valor |
|---|---:|
| `eval_loss_nll` | 0.0360 |
| `token_accuracy` | 0.9891 |
| `roc_auc_macro_ovr` | 0.9991 |
| `roc_auc_macro_entidades` | 0.9992 |
| `roc_auc_micro_ovr` | 1.0000 |
| `roc_auc_micro_entidades` | 0.9998 |
| `pr_auc_macro` | 0.9178 |
| `expected_calibration_error_ece` | 0.0066 |
| `brier_score` | 0.0187 |

## Por classe (IOBES estrito)

| Entidade | Suporte | Precisão | Recall | F1 | Boundary Error | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|
| `ADVOGADO` | 30546 | 0.7377 | 0.9887 | 0.8450 | 0.0027 | 0.9993 | 0.8428 |
| `DATA_HORA` | 18768 | 0.9325 | 0.9119 | 0.9221 | 0.0006 | 0.9999 | 0.9873 |
| `MAGISTRADO` | 27555 | 0.9998 | 1.0000 | 0.9999 | 0.0000 | 1.0000 | 1.0000 |
| `NUMERO_PROCESSO` | 28012 | 0.9990 | 1.0000 | 0.9995 | 0.0000 | 1.0000 | 1.0000 |
| `OAB` | 29619 | 0.7324 | 0.9976 | 0.8447 | 0.0002 | 0.9998 | 0.8568 |
| `ORGAO_JULGADOR` | 5111 | 0.7616 | 0.8446 | 0.8010 | 0.1442 | 0.9986 | 0.9427 |
| `POLO_ATIVO` | 28755 | 0.7275 | 0.9779 | 0.8343 | 0.0027 | 0.9993 | 0.8477 |
| `POLO_PASSIVO` | 25555 | 0.7601 | 0.9680 | 0.8515 | 0.0036 | 0.9991 | 0.8833 |
| `PRAZO` | 8247 | 0.8716 | 0.9868 | 0.9256 | 0.0008 | 1.0000 | 0.9859 |
| `TERCEIRO` | 5081 | 0.6789 | 0.9278 | 0.7840 | 0.0364 | 0.9997 | 0.8153 |
| `VALOR_CAUSA` | 2583 | 0.6889 | 0.7228 | 0.7055 | 0.1572 | 0.9953 | 0.9344 |

## Micro-F1 por faixa de comprimento (palavras)

| Faixa | Micro-F1 |
|---|---:|
| `0_128_tokens_f1` | 0.8667 |
| `129_256_tokens_f1` | 0.8709 |
| `257_512_tokens_f1` | 0.9029 |
| `gt_512_tokens_f1` | 0.8946 |

## Fatias de generalização e comprimento

| Fatia | Docs | `f1_cauda` | `strict_micro_f1` | `strict_macro_f1` | `POLO_ATIVO` | `ADVOGADO` | `MAGISTRADO` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `geral` | 28012 | 0.8931 | 0.8866 | 0.8648 | 0.8343 | 0.8450 | 0.9999 |
| `deduplicado` | 13752 | 0.9512 | 0.9323 | 0.8890 | 0.9101 | 0.9435 | 0.9999 |
| `longos_gt_510` | 6652 | 0.9371 | 0.8948 | 0.8567 | 0.8874 | 0.9239 | 0.9998 |
| `curriculum_dificil` | 7973 | 0.9262 | 0.8930 | 0.8638 | 0.8700 | 0.9086 | 0.9999 |
| `nao_deduplicado` | 14260 | 0.8033 | 0.8284 | 0.8234 | 0.7056 | 0.7044 | 1.0000 |
| `curtos_ate_510` | 21360 | 0.8758 | 0.8834 | 0.8867 | 0.8096 | 0.8179 | 0.9999 |
| `curriculum_intermediario` | 10944 | 0.9007 | 0.9005 | 0.8988 | 0.8504 | 0.8517 | 1.0000 |
| `curriculum_facil` | 9095 | 0.8473 | 0.8597 | 0.8603 | 0.7662 | 0.7759 | 0.9998 |
