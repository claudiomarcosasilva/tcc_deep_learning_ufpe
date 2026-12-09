# SEG-03 — Segmentador depois do DAPT

Condicional. O encoder é o diretório do BC-05, que é BERT-large, então o batch cai para 1 e o acúmulo sobe para 16. Entra se decisão e intimação ainda perderem fronteira depois do SEG-02. Exige `--modelo` e `--confirmar`.

| Campo | Valor |
|---|---|
| Script | `novos_experimentos/segmentacao/fronteira/03_finetune_pos_dapt.py` |
| Demais campos | iguais aos do NER-03 |
| Host | `192.168.15.15` |

```bash
python3 novos_experimentos/segmentacao/fronteira/03_finetune_pos_dapt.py \
  --modelo /volume/sdb1/checkpoints_tcc/dapt_stj_iris \
  --train /datasets_experimentos/entrada_ner/datasets_modelos/segmentacao/train.jsonl \
  --validation /datasets_experimentos/entrada_ner/datasets_modelos/segmentacao/validation.jsonl \
  --saida /volume/sdb1/checkpoints_tcc/seg_pos_dapt_s42 \
  --confirmar --executar
```

A janela de 1024, com cópia dos embeddings de posição, continua fora. Ela só se justificaria se este ponto também perdesse fronteira por truncamento.
