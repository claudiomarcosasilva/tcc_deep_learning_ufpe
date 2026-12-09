# NER-06 — Fatia de batimento parcial

O primeiro relatório conta 26.510 parciais. O segundo, sobre 279.326 documentos com Base64, conta 6.110. O treino principal continua no JSONL de spans consolidado. O ganho dos parciais é uma condição à parte, com a lista de ids que o split atual realmente tiver.

Este ponto não varre `batimento_label/`. Ele filtra o JSONL de vistas por um arquivo com um id por linha.

| Campo | Valor |
|---|---|
| Script | `novos_experimentos/ner/avaliacao/06_fatia_parciais.py` |
| Entrada | vistas do NER e a lista de ids |
| Saída | `parciais.jsonl` |

```bash
python3 novos_experimentos/ner/avaliacao/06_fatia_parciais.py \
  --dataset /datasets_experimentos/entrada_ner/datasets_modelos/ner/test.jsonl \
  --ids /caminho/ids_parciais.txt \
  --saida /srv/refator/trabalho_tcc_deep/resumo_experimentos/ner/avaliacao
```

O F1 do melhor encoder, medido só nesta fatia pelo NER-08, é o número que responde ao primeiro relatório. A contagem de linhas mantidas fica no `protocolo.json`.
