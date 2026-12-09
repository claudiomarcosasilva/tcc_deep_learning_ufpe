# SEG-02 — Fine-tuning do segmentador

BERTimbau-base, LoRA r = 16, sequência 512, batch 4, acúmulo 8, três épocas, taxa 2e-4, semente 42. Os rótulos da vista são `CABECALHO`, `CORPO` e `ASSINATURA`. O treinador é o de token classification já usado no NER.

| Campo | Valor |
|---|---|
| Script | `novos_experimentos/segmentacao/fronteira/02_finetune_encoder.py` |
| Entrada | vistas montadas por `scripts_experimentos/segmentacao/01_montar_dataset_segmentacao.py` |
| Host | `192.168.15.15` |

```bash
python3 novos_experimentos/segmentacao/fronteira/02_finetune_encoder.py \
  --train /datasets_experimentos/entrada_ner/datasets_modelos/segmentacao/train.jsonl \
  --validation /datasets_experimentos/entrada_ner/datasets_modelos/segmentacao/validation.jsonl \
  --saida /volume/sdb1/checkpoints_tcc/seg_bertimbau_s42 \
  --executar
```

A decisão está no SEG-04: taxa de fronteira a 80 caracteres acima do SEG-01, em `CORPO` e em `ASSINATURA`. As âncoras de linha não são inseridas no texto.
