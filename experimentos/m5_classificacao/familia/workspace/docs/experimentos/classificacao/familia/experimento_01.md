# CLS-01 — Piso da classe majoritária

Chute constante, a classe mais frequente do treino, avaliado no validation. A acurácia desse chute esconde o resto: ato ordinatório é cerca de 26% do corpus. A métrica é o F1 macro. Sem GPU.

| Campo | Valor |
|---|---|
| Script | `novos_experimentos/classificacao/familia/01_baseline_maioria.py` |
| Entrada | `train.jsonl` e `validation.jsonl` da família |
| Saída | `metricas.json` |

```bash
python3 novos_experimentos/classificacao/familia/01_baseline_maioria.py \
  --train /datasets_experimentos/entrada_ner/datasets_modelos/classificacao/train.jsonl \
  --validation /datasets_experimentos/entrada_ner/datasets_modelos/classificacao/validation.jsonl \
  --saida /tmp/cls01
```

O CLS-02 tem de superar o `f1_macro` gravado aqui. Na mini o número serve para ensaiar o script; o piso publicado sai do acervo, no servidor de treino.
