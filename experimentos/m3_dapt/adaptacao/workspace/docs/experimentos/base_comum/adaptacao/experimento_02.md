# BC-05 — DAPT no STJ IRIS

Uma época de modelo de linguagem mascarado no domínio, com a amostra do BC-04. É o ganho que o segundo relatório IEEE promete. O controle é o NER-03, o mesmo ajuste fino sem esta passagem.

| Campo | Valor |
|---|---|
| Script | `novos_experimentos/base_comum/adaptacao/05_dapt_mlm.py` |
| Modelo | `stjiris/bert-large-portuguese-cased-legal-mlm` |
| Épocas | 1 |
| Sequência | 512, peças curtas empacotadas |
| Batch | 1, acúmulo 16, bf16 |
| Taxa | 5e-5 |
| Máscara | 15% |
| Host | `192.168.15.15` |

```bash
python3 novos_experimentos/base_comum/adaptacao/05_dapt_mlm.py \
  --entrada /srv/refator/trabalho_tcc_deep/resumo_experimentos/base_comum/adaptacao/amostra_estratificada.jsonl \
  --saida /volume/sdb1/checkpoints_tcc/dapt_stj_iris \
  --executar
```

O MLM completo é o protocolo. `--usar-lora` só se a 5060 Ti estourar a memória. Se essa bandeira for usada, o NER-04 compara contra o adaptador, e o relatório da corrida tem de dizer isso. A validação interna é 5% dos pacotes, semente 42.
