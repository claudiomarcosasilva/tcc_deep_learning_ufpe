# NER-05 — Ablação RoBERTa

Mesmo JSONL do BERTimbau, para ver se o objetivo dinâmico muda o F1. O id no Hub ainda é candidato: `rdenadai/BR_BERTo`. O script exige `--confirmar` para não baixar outro modelo no lugar. Se o card do Hub for outro, passe-o em `--modelo`.

| Campo | Valor |
|---|---|
| Script | `novos_experimentos/ner/finetune/05_ablacao_roberta.py` |
| Sequência, batch, LoRA | iguais aos do NER-02 |
| Host | `192.168.15.15` |

```bash
python3 novos_experimentos/ner/finetune/05_ablacao_roberta.py \
  --modelo rdenadai/BR_BERTo \
  --train /datasets_experimentos/entrada_ner/datasets_modelos/ner/train.jsonl \
  --validation /datasets_experimentos/entrada_ner/datasets_modelos/ner/validation.jsonl \
  --saida /volume/sdb1/checkpoints_tcc/ner_roberta_s42 \
  --confirmar --executar
```

Não substitui o NER-03. Entra depois que o par da tese estiver medido.
