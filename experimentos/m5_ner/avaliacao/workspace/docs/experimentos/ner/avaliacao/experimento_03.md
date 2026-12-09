# NER-08 — F1 por rótulo e por vista

Lê `spans` e `spans_pred`. Publica, por vista, o F1 de `POLO_ATIVO`, `ADVOGADO` e `MAGISTRADO`, o micro dos densos e o micro dos raros.

Densos: `POLO_ATIVO`, `POLO_PASSIVO`, `ADVOGADO`, `OAB`, `TERCEIRO`, `MAGISTRADO`, `NUMERO_PROCESSO`. Raros: `ORGAO_JULGADOR`, `VALOR_CAUSA`, `PRAZO`. O micro único não decide a corrida, porque o CNJ puxa o número para cima.

| Campo | Valor |
|---|---|
| Script | `novos_experimentos/ner/avaliacao/08_avaliar_spans.py` |
| Entrada | predições do NER-01 ou de um passe do encoder |
| Saída | `f1_por_vista.json` |

```bash
python3 novos_experimentos/ner/avaliacao/08_avaliar_spans.py \
  --predicoes /volume/sdb1/checkpoints_tcc/ner01_zeroshot/predicoes.jsonl \
  --saida /volume/sdb1/checkpoints_tcc/ner08_zeroshot
```

A comparação NER-03 contra NER-04 usa a vista `cauda` e os três rótulos de foco.
