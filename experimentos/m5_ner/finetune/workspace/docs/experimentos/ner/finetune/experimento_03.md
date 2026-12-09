# NER-04 — Fine-tuning depois do DAPT

O mesmo LoRA do NER-03, partindo do diretório do BC-05. A hipótese é a subida do F1 de magistrado, polo ativo e advogado na vista de cauda.

| Campo | Valor |
|---|---|
| Script | `novos_experimentos/ner/finetune/04_finetune_pos_dapt.py` |
| Modelo | diretório do BC-05, passado em `--modelo` |
| Demais campos | iguais aos do NER-03 |
| Condição | `--confirmar` |

```bash
python3 novos_experimentos/ner/finetune/04_finetune_pos_dapt.py \
  --modelo /volume/sdb1/checkpoints_tcc/dapt_stj_iris \
  --train /datasets_experimentos/entrada_ner/datasets_modelos/ner/train.jsonl \
  --validation /datasets_experimentos/entrada_ner/datasets_modelos/ner/validation.jsonl \
  --saida /volume/sdb1/checkpoints_tcc/ner_pos_dapt_s42 \
  --confirmar --executar
```

Se o BC-05 tiver rodado com `--usar-lora`, este ponto compara contra esse adaptador. O protocolo grava o caminho do `--modelo`. Sem o par NER-03 / NER-04, o DAPT não entra na monografia.
