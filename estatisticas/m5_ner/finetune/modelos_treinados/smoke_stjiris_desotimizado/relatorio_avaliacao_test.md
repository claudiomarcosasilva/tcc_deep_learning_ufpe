# Relatório de Avaliação NER BIOES — test

- **Modelo:** `/root/workspace/saidas/smoke_stjiris_desotimizado/melhor_checkpoint`
- **Arquivo avaliado:** `/root/workspace/bioes_buckets/stjiris_desotimizado/buckets_teste`
- **Documentos:** `28012`
- **Latência:** `49.36` docs/s (`20.26` ms/doc)
- **Pico VRAM (MB):** `3885.7`
- **Transições inválidas (argmax cru → Viterbi):** `22246` → `0`
- **Taxa `[UNK]` (OOV subtokens):** `0.000145`

## Métricas globais e foco de cauda

| Métrica | Valor |
|---|---:|
| `f1_cauda` (média `POLO_ATIVO`, `ADVOGADO`, `MAGISTRADO`) | 0.8979 |
| `f1_polo_ativo` | 0.8417 |
| `f1_advogado` | 0.8520 |
| `f1_magistrado` | 0.9999 |
| `strict_micro_f1` | 0.8909 |
| `strict_macro_f1` | 0.8684 |
| `strict_weighted_f1` | 0.8949 |
| `partial_match_f1` | 0.8963 |
| `type_match_f1` | 0.8973 |

## Calibração, ranking (ROC / PR) e diagnósticos

| Métrica | Valor |
|---|---:|
| `eval_loss_nll` | 0.0307 |
| `token_accuracy` | 0.9896 |
| `roc_auc_macro_ovr` | 0.9992 |
| `roc_auc_macro_entidades` | 0.9993 |
| `roc_auc_micro_ovr` | 1.0000 |
| `roc_auc_micro_entidades` | 0.9998 |
| `pr_auc_macro` | 0.9282 |
| `expected_calibration_error_ece` | 0.0055 |
| `brier_score` | 0.0170 |

## Por classe (IOBES estrito)

| Entidade | Suporte | Precisão | Recall | F1 | Boundary Error | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|
| `ADVOGADO` | 30546 | 0.7550 | 0.9777 | 0.8520 | 0.0021 | 0.9994 | 0.8804 |
| `DATA_HORA` | 18768 | 0.9203 | 0.9247 | 0.9225 | 0.0008 | 0.9998 | 0.9857 |
| `MAGISTRADO` | 27555 | 0.9999 | 1.0000 | 0.9999 | 0.0000 | 1.0000 | 1.0000 |
| `NUMERO_PROCESSO` | 28012 | 0.9994 | 1.0000 | 0.9997 | 0.0000 | 1.0000 | 1.0000 |
| `OAB` | 29619 | 0.7507 | 0.9901 | 0.8540 | 0.0001 | 0.9998 | 0.8819 |
| `ORGAO_JULGADOR` | 5111 | 0.7873 | 0.8638 | 0.8238 | 0.1258 | 0.9984 | 0.9441 |
| `POLO_ATIVO` | 28755 | 0.7415 | 0.9731 | 0.8417 | 0.0016 | 0.9993 | 0.8784 |
| `POLO_PASSIVO` | 25555 | 0.7634 | 0.9595 | 0.8503 | 0.0042 | 0.9993 | 0.9056 |
| `PRAZO` | 8247 | 0.8770 | 0.9919 | 0.9309 | 0.0010 | 1.0000 | 0.9857 |
| `TERCEIRO` | 5081 | 0.6727 | 0.9232 | 0.7783 | 0.0374 | 0.9997 | 0.8227 |
| `VALOR_CAUSA` | 2583 | 0.6711 | 0.7305 | 0.6995 | 0.1456 | 0.9967 | 0.9261 |

## Micro-F1 por faixa de comprimento (palavras)

| Faixa | Micro-F1 |
|---|---:|
| `0_128_tokens_f1` | 0.8667 |
| `129_256_tokens_f1` | 0.8756 |
| `257_512_tokens_f1` | 0.9061 |
| `gt_512_tokens_f1` | 0.8996 |

## Fatias de generalização e comprimento

| Fatia | Docs | `f1_cauda` | `strict_micro_f1` | `strict_macro_f1` | `POLO_ATIVO` | `ADVOGADO` | `MAGISTRADO` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `geral` | 28012 | 0.8979 | 0.8909 | 0.8684 | 0.8417 | 0.8520 | 0.9999 |
| `deduplicado` | 13752 | 0.9524 | 0.9332 | 0.8933 | 0.9138 | 0.9435 | 0.9999 |
| `longos_gt_510` | 6652 | 0.9411 | 0.8998 | 0.8640 | 0.8949 | 0.9284 | 0.9999 |
| `curriculum_dificil` | 7973 | 0.9329 | 0.9003 | 0.8709 | 0.8775 | 0.9211 | 0.9999 |
| `nao_deduplicado` | 14260 | 0.8115 | 0.8366 | 0.8249 | 0.7172 | 0.7175 | 1.0000 |
| `curtos_ate_510` | 21360 | 0.8808 | 0.8875 | 0.8914 | 0.8169 | 0.8257 | 0.9999 |
| `curriculum_intermediario` | 10944 | 0.9003 | 0.9002 | 0.9021 | 0.8519 | 0.8491 | 0.9999 |
| `curriculum_facil` | 9095 | 0.8579 | 0.8673 | 0.8589 | 0.7816 | 0.7921 | 0.9999 |
