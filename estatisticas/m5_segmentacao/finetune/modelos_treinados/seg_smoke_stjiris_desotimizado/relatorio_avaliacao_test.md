# Avaliacao de segmentacao estrutural (test)

- **Modelo:** `/workspace/modelos/modelo_stj_desotimizado`
- **Buckets:** `/workspace/buckets_cnj20/stjiris_desotimizado`
- **Documentos:** `25,002` | **Duracao:** `695.23 s` (`35.96 docs/s`)
- **Cabeça auxiliar Label Shift:** `nao`

## Metricas principais de fronteira e estrutura

| Metrica | Valor |
|---|---:|
| `taxa_fronteira_corpo` (±80 chars) | **0.9915** |
| `taxa_fronteira_assinatura` (±80 chars) | **1.0000** |
| `taxa_ambas_fronteiras_80` | **0.9915** |
| `iou_macro` (CAB / CORPO / ASS) | **0.9972** (0.9947 / 0.9969 / 1.0000) |
| `span_exato_f1` | 0.9767 |
| Erro mediano / p95 CORPO (chars) | 0.0 / 0.0 |
| Erro mediano / p95 ASSINATURA (chars) | 0.0 / 0.0 |
| Violacoes monotonicas (argmax cru -> Viterbi) | 1552 -> **0** |

## Telemetria probabilistica por token

| Metrica | Valor |
|---|---:|
| `token_accuracy` | 0.9986 |
| `macro_f1_token` | 0.9980 |
| `eval_loss_nll` | 0.0072 |
| `roc_auc_macro_ovr` | 0.9998 |
| `pr_auc_macro` | 0.9996 |
| `expected_calibration_error_ece` | 0.0005 |
| `brier_score` | 0.0028 |
| `oov_unk_token_rate` | 0.000341 |
