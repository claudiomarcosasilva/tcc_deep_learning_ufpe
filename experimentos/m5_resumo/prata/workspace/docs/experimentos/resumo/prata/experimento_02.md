# RES-02 — QLoRA do Qwen 1.5B

Perda só nos tokens do resumo. O corpo já vem cortado. Pegasus e LongT5 permanecem o nome da proposta; nesta placa de 15,5 GB o contrato treina no Qwen2.5-1.5B-Instruct, nf4, sequência 2048, batch 1, acúmulo 16, duas épocas, taxa 1e-4, semente 42.

| Campo | Valor |
|---|---|
| Script | `novos_experimentos/resumo/prata/02_finetune_qwen_1_5b.py` |
| Host | `192.168.15.15` |
| Métrica | RES-04 contra o RES-01 |

```bash
python3 novos_experimentos/resumo/prata/02_finetune_qwen_1_5b.py \
  --train /datasets_experimentos/entrada_ner/datasets_modelos/resumo/train.jsonl \
  --validation /datasets_experimentos/entrada_ner/datasets_modelos/resumo/validation.jsonl \
  --saida /volume/sdb1/checkpoints_tcc/resumo_qwen_1_5b \
  --executar
```

Se este ponto ficar abaixo do piso, o BC-07 fica autorizado e o RES-03 pode ser a segunda corrida. Qwen 14B não entra.
