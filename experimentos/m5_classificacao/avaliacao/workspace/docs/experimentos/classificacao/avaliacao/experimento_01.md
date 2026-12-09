# CLS-04 — F1 macro

Lê `label` e `pred`. Publica F1 macro, acurácia e o F1 de cada classe. A decisão entre CLS-01 e CLS-02 usa o macro.

| Campo | Valor |
|---|---|
| Script | `novos_experimentos/classificacao/avaliacao/04_avaliar_f1_macro.py` |
| Saída | `metricas.json` |

```bash
python3 novos_experimentos/classificacao/avaliacao/04_avaliar_f1_macro.py \
  --predicoes /caminho/predicoes_cls.jsonl \
  --saida /volume/sdb1/checkpoints_tcc/cls04
```

Zero-shot de LLM não entra nesta tarefa. O primeiro relatório pede a família para rotear a fase, e o encoder curto é o modelo que cabe nesse contrato.
