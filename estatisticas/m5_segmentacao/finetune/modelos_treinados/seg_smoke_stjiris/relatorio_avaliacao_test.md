# Avaliacao de segmentacao estrutural (test)

- **Modelo:** `/workspace/modelos/modelo_stj`
- **Buckets:** `/workspace/buckets_cnj20/stjiris`
- **Documentos:** `25,002` | **Duracao:** `637.12 s` (`39.24 docs/s`)
- **Cabeça auxiliar Label Shift:** `nao`

## Metricas principais de fronteira e estrutura

| Metrica | Valor |
|---|---:|
| `taxa_fronteira_corpo` (±80 chars) | **0.9908** |
| `taxa_fronteira_assinatura` (±80 chars) | **1.0000** |
| `taxa_ambas_fronteiras_80` | **0.9908** |
| `iou_macro` (CAB / CORPO / ASS) | **0.9970** (0.9942 / 0.9967 / 1.0000) |
| `span_exato_f1` | 0.9760 |
| Erro mediano / p95 CORPO (chars) | 0.0 / 0.0 |
| Erro mediano / p95 ASSINATURA (chars) | 0.0 / 0.0 |
| Violacoes monotonicas (argmax cru -> Viterbi) | 1350 -> **0** |

## Telemetria probabilistica por token

| Metrica | Valor |
|---|---:|
| `token_accuracy` | 0.9985 |
| `macro_f1_token` | 0.9978 |
| `eval_loss_nll` | 0.0073 |
| `roc_auc_macro_ovr` | 0.9999 |
| `pr_auc_macro` | 0.9997 |
| `expected_calibration_error_ece` | 0.0003 |
| `brier_score` | 0.0028 |
| `oov_unk_token_rate` | 0.001857 |
