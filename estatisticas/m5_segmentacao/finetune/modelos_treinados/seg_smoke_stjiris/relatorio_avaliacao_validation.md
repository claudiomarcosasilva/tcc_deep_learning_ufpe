# Avaliacao de segmentacao estrutural (validation)

- **Modelo:** `/workspace/modelos/modelo_stj`
- **Buckets:** `/workspace/buckets_cnj20/stjiris`
- **Documentos:** `3,000` | **Duracao:** `80.27 s` (`37.38 docs/s`)
- **Cabeça auxiliar Label Shift:** `nao`

## Metricas principais de fronteira e estrutura

| Metrica | Valor |
|---|---:|
| `taxa_fronteira_corpo` (±80 chars) | **0.9900** |
| `taxa_fronteira_assinatura` (±80 chars) | **1.0000** |
| `taxa_ambas_fronteiras_80` | **0.9900** |
| `iou_macro` (CAB / CORPO / ASS) | **0.9969** (0.9945 / 0.9962 / 1.0000) |
| `span_exato_f1` | 0.9744 |
| Erro mediano / p95 CORPO (chars) | 0.0 / 0.0 |
| Erro mediano / p95 ASSINATURA (chars) | 0.0 / 0.0 |
| Violacoes monotonicas (argmax cru -> Viterbi) | 188 -> **0** |

## Telemetria probabilistica por token

| Metrica | Valor |
|---|---:|
| `token_accuracy` | 0.9983 |
| `macro_f1_token` | 0.9974 |
| `eval_loss_nll` | 0.0076 |
| `roc_auc_macro_ovr` | 0.9999 |
| `pr_auc_macro` | 0.9998 |
| `expected_calibration_error_ece` | 0.0007 |
| `brier_score` | 0.0030 |
| `oov_unk_token_rate` | 0.001856 |
