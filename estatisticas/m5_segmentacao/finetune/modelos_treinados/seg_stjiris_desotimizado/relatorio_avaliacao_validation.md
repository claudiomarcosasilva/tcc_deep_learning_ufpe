# Avaliacao de segmentacao estrutural (validation)

- **Modelo:** `/workspace/modelos/modelo_stj_desotimizado`
- **Buckets:** `/workspace/buckets_cnj20/stjiris_desotimizado`
- **Documentos:** `25,002` | **Duracao:** `703.33 s` (`35.55 docs/s`)
- **Cabeça auxiliar Label Shift:** `nao`

## Metricas principais de fronteira e estrutura

| Metrica | Valor |
|---|---:|
| `taxa_fronteira_corpo` (±80 chars) | **0.9965** |
| `taxa_fronteira_assinatura` (±80 chars) | **1.0000** |
| `taxa_ambas_fronteiras_80` | **0.9965** |
| `iou_macro` (CAB / CORPO / ASS) | **0.9989** (0.9980 / 0.9987 / 1.0000) |
| `span_exato_f1` | 0.9931 |
| Erro mediano / p95 CORPO (chars) | 0.0 / 0.0 |
| Erro mediano / p95 ASSINATURA (chars) | 0.0 / 0.0 |
| Violacoes monotonicas (argmax cru -> Viterbi) | 370 -> **0** |

## Telemetria probabilistica por token

| Metrica | Valor |
|---|---:|
| `token_accuracy` | 0.9995 |
| `macro_f1_token` | 0.9993 |
| `eval_loss_nll` | 0.0028 |
| `roc_auc_macro_ovr` | 1.0000 |
| `pr_auc_macro` | 0.9999 |
| `expected_calibration_error_ece` | 0.0004 |
| `brier_score` | 0.0010 |
| `oov_unk_token_rate` | 0.000345 |
