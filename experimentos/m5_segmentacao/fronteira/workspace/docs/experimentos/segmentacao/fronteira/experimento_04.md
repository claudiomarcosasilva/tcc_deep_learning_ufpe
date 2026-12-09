# SEG-04 — F1 de fronteira

Repete a tolerância de 80 caracteres do SEG-01 e publica o F1 do span exato. O JSONL traz `spans` e `spans_pred`.

| Campo | Valor |
|---|---|
| Script | `novos_experimentos/segmentacao/fronteira/04_avaliar_fronteira.py` |
| Saída | `metricas.json` |

```bash
python3 novos_experimentos/segmentacao/fronteira/04_avaliar_fronteira.py \
  --predicoes /tmp/seg01/predicoes.jsonl \
  --saida /tmp/seg04
```

O SEG-02 supera o ponto se as duas taxas, `CORPO` e `ASSINATURA`, ficarem acima das do SEG-01 no mesmo validation.
