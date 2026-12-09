# BC-07 — Pré-treino causal do Qwen 1.5B

Condicional. Só roda se o RES-02 ficar abaixo do RES-01. Uma época causal, QLoRA nf4, na amostra do BC-04. Em seguida o RES-02 é repetido a partir deste adaptador, se o piso continuar na frente.

| Campo | Valor |
|---|---|
| Script | `novos_experimentos/base_comum/adaptacao/07_pretreino_causal_qwen.py` |
| Modelo | `Qwen/Qwen2.5-1.5B-Instruct` |
| Sequência | 2048 |
| Batch | 1, acúmulo 16 |
| Épocas | 1 |
| Host | `192.168.15.15` |

```bash
python3 novos_experimentos/base_comum/adaptacao/07_pretreino_causal_qwen.py \
  --entrada /srv/refator/trabalho_tcc_deep/resumo_experimentos/base_comum/adaptacao/amostra_estratificada.jsonl \
  --saida /volume/sdb1/checkpoints_tcc/qwen_causal \
  --confirmar --executar
```

Sem `--confirmar` o script recusa. Qwen 7B, 14B e BERT do zero não entram por este ponto. A atenção preferida é FlashAttention-2; se a roda não estiver instalada, o protocolo grava qual implementação rodou.
