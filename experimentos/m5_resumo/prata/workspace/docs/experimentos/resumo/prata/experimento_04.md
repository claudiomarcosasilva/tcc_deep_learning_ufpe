# RES-04 — Alvo prata

Mesma conta do RES-01, agora sobre `resumo` e `resumo_pred`. A decisão é direta: o RES-02 supera o RES-01 ou o BC-07 fica autorizado.

| Campo | Valor |
|---|---|
| Script | `novos_experimentos/resumo/prata/04_avaliar_prata.py` |
| Saída | `metricas.json` |

```bash
python3 novos_experimentos/resumo/prata/04_avaliar_prata.py \
  --predicoes /caminho/predicoes_resumo.jsonl \
  --saida /tmp/res04
```

BERTScore continua o complemento citado no plano de datasets. Este ponto não o calcula: a biblioteca não está no contrato mínimo, e o ROUGE, quando instalado, já compara o alvo prata. Um número de BERTScore entra depois, no mesmo JSON, sem trocar o piso.
