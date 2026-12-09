# Avaliacao de segmentacao estrutural (test)

- **Modelo:** `/workspace/modelos/modelo_bert`
- **Buckets:** `/workspace/buckets_cnj20/bertimbau_large`
- **Documentos:** `25,002` | **Duracao:** `652.54 s` (`38.31 docs/s`)
- **Cabeça auxiliar Label Shift:** `nao`

## Metricas principais de fronteira e estrutura

| Metrica | Valor |
|---|---:|
| `taxa_fronteira_corpo` (±80 chars) | **0.9896** |
| `taxa_fronteira_assinatura` (±80 chars) | **1.0000** |
| `taxa_ambas_fronteiras_80` | **0.9896** |
| `iou_macro` (CAB / CORPO / ASS) | **0.9968** (0.9938 / 0.9966 / 1.0000) |
| `span_exato_f1` | 0.9761 |
| Erro mediano / p95 CORPO (chars) | 0.0 / 0.0 |
| Erro mediano / p95 ASSINATURA (chars) | 0.0 / 0.0 |
| Violacoes monotonicas (argmax cru -> Viterbi) | 1846 -> **0** |

## Telemetria probabilistica por token

| Metrica | Valor |
|---|---:|
| `token_accuracy` | 0.9983 |
| `macro_f1_token` | 0.9976 |
| `eval_loss_nll` | 0.0074 |
| `roc_auc_macro_ovr` | 0.9998 |
| `pr_auc_macro` | 0.9996 |
| `expected_calibration_error_ece` | 0.0004 |
| `brier_score` | 0.0029 |
| `oov_unk_token_rate` | 0.002925 |
