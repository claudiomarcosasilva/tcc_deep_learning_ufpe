# NER-02 — BERTimbau-base com LoRA

Controle barato. Cabeça nova, alinhamento por `offset_mapping`, vistas já cortadas em cabeça e cauda.

| Campo | Valor |
|---|---|
| Script | `novos_experimentos/ner/finetune/02_finetune_bertimbau.py` |
| Modelo | `neuralmind/bert-base-portuguese-cased` |
| LoRA | r = 16, módulos query, key, value, dense |
| Sequência | 512 |
| Batch | 4, acúmulo 8, bf16 |
| Épocas | 3 |
| Semente | 42 |
| Taxa | 2e-4 |

```bash
python3 novos_experimentos/ner/finetune/02_finetune_bertimbau.py \
  --train /datasets_experimentos/entrada_ner/datasets_modelos/ner/train.jsonl \
  --validation /datasets_experimentos/entrada_ner/datasets_modelos/ner/validation.jsonl \
  --saida /volume/sdb1/checkpoints_tcc/ner_bertimbau_s42 \
  --executar
```

O número que importa está na vista `cauda`, nos rótulos `POLO_ATIVO`, `ADVOGADO` e `MAGISTRADO`, lido pelo NER-08. Este encoder só entra no soup se vencer o STJ IRIS nessa fatia.
