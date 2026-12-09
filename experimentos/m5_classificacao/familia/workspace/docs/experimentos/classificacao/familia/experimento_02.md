# CLS-02 — Família da peça

Teste do pipeline e roteamento que o primeiro relatório chama de classificação condicionada à fase. BERTimbau-base, bf16, sequência 256, batch 16, três épocas, taxa 2e-5, semente 42. Entrada curta: cabeçalho mais o início do corpo. Passe o manifesto em `--pesos` para a entropia cruzada ponderada.

Famílias: sentença, acórdão, decisão, despacho, ato, certidão, intimação, audiência, cálculo, outros.

| Campo | Valor |
|---|---|
| Script | `novos_experimentos/classificacao/familia/02_finetune_familia.py` |
| Métrica | F1 macro no CLS-04 |
| Host | `192.168.15.15` |

```bash
python3 novos_experimentos/classificacao/familia/02_finetune_familia.py \
  --train /datasets_experimentos/entrada_ner/datasets_modelos/classificacao/train.jsonl \
  --validation /datasets_experimentos/entrada_ner/datasets_modelos/classificacao/validation.jsonl \
  --pesos /datasets_experimentos/entrada_ner/datasets_modelos/classificacao/manifesto.json \
  --saida /volume/sdb1/checkpoints_tcc/cls_familia_s42 \
  --executar
```

O JSONL de família sai de `scripts_experimentos/classificacao/01_montar_dataset_classificacao.py` com o rótulo padrão. O tipo fino é o CLS-03, depois que esta família estabilizar.
