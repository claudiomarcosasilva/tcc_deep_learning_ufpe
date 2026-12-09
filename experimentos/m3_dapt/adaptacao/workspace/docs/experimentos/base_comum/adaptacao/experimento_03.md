# BC-06 — TAPT nas vistas de NER

A mesma época, o mesmo STJ IRIS, o mesmo empacotamento. O corpus é o campo `texto` do `train.jsonl` de vistas do NER, não o texto limpo do TRF3. No artigo da UFPE este MLM, restrito ao conjunto da tarefa, ficou atrás do MLM de domínio. Aqui ele é a ablação, não o substituto do BC-05.

| Campo | Valor |
|---|---|
| Script | `novos_experimentos/base_comum/adaptacao/06_tapt_mlm.py` |
| Entrada | `datasets_modelos/ner/train.jsonl` |
| Hiperparâmetros | iguais aos do BC-05 |
| Saída | diretório próprio, para não misturar com o DAPT |

```bash
python3 novos_experimentos/base_comum/adaptacao/06_tapt_mlm.py \
  --entrada /datasets_experimentos/entrada_ner/datasets_modelos/ner/train.jsonl \
  --saida /volume/sdb1/checkpoints_tcc/tapt_stj_iris \
  --executar
```

O ajuste fino que lê este diretório usa o comando do NER-04 com `--modelo` apontando para cá. A comparação publicada é três colunas: sem MLM, TAPT, DAPT. A coluna que a tese defende é a do DAPT.
