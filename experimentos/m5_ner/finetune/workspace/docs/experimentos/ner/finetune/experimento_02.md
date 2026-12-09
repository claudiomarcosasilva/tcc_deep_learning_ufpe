# NER-03 — STJ IRIS large sem DAPT

Baseline da tese. Tem de existir antes do NER-04. Os hiperparâmetros do ajuste fino são os mesmos nos dois; a única diferença do NER-04 é o peso inicial.

| Campo | Valor |
|---|---|
| Script | `novos_experimentos/ner/finetune/03_finetune_stj_iris.py` |
| Modelo | `stjiris/bert-large-portuguese-cased-legal-mlm` |
| LoRA | r = 16 |
| Sequência | 512 |
| Batch | 1, acúmulo 16, bf16 |
| Épocas | 3 |
| Semente de referência | 42 |

```bash
python3 novos_experimentos/ner/finetune/03_finetune_stj_iris.py \
  --train /datasets_experimentos/entrada_ner/datasets_modelos/ner/train.jsonl \
  --validation /datasets_experimentos/entrada_ner/datasets_modelos/ner/validation.jsonl \
  --saida /volume/sdb1/checkpoints_tcc/ner_stj_s42 \
  --seed 42 --executar
```

As sementes 19 e 43 repetem este comando, com `--saida` próprio, só se este for o encoder escolhido para o NER-07. Três corridas com a semente padrão 42 são o mesmo checkpoint.
