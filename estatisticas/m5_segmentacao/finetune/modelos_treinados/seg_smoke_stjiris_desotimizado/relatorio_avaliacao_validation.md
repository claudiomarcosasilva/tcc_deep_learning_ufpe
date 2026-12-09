# Avaliacao de segmentacao estrutural (validation)

- **Modelo:** `/workspace/modelos/modelo_stj_desotimizado`
- **Buckets:** `/workspace/buckets_cnj20/stjiris_desotimizado`
- **Documentos:** `3,000` | **Duracao:** `88.29 s` (`33.98 docs/s`)
- **Cabeça auxiliar Label Shift:** `nao`

## Metricas principais de fronteira e estrutura

| Metrica | Valor |
|---|---:|
| `taxa_fronteira_corpo` (±80 chars) | **0.9913** |
| `taxa_fronteira_assinatura` (±80 chars) | **1.0000** |
| `taxa_ambas_fronteiras_80` | **0.9913** |
| `iou_macro` (CAB / CORPO / ASS) | **0.9971** (0.9950 / 0.9963 / 1.0000) |
| `span_exato_f1` | 0.9766 |
| Erro mediano / p95 CORPO (chars) | 0.0 / 0.0 |
| Erro mediano / p95 ASSINATURA (chars) | 0.0 / 0.0 |
| Violacoes monotonicas (argmax cru -> Viterbi) | 88 -> **0** |

## Telemetria probabilistica por token

| Metrica | Valor |
|---|---:|
| `token_accuracy` | 0.9985 |
| `macro_f1_token` | 0.9978 |
| `eval_loss_nll` | 0.0075 |
| `roc_auc_macro_ovr` | 0.9999 |
| `pr_auc_macro` | 0.9998 |
| `expected_calibration_error_ece` | 0.0008 |
| `brier_score` | 0.0030 |
| `oov_unk_token_rate` | 0.000339 |
