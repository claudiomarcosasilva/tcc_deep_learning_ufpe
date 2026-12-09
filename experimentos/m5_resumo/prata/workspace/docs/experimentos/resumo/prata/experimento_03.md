# RES-03 — Qwen 3B

Segunda corrida, só se o 1.5B ficar abaixo do piso e a 5060 Ti ainda tiver folga. Exige `--confirmar`. Sequência 2048, batch 1, o mesmo QLoRA.

| Campo | Valor |
|---|---|
| Script | `novos_experimentos/resumo/prata/03_ablacao_qwen_3b.py` |
| Modelo | `Qwen/Qwen2.5-3B-Instruct` |
| Host | `192.168.15.15` |

```bash
python3 novos_experimentos/resumo/prata/03_ablacao_qwen_3b.py \
  --train /datasets_experimentos/entrada_ner/datasets_modelos/resumo/train.jsonl \
  --validation /datasets_experimentos/entrada_ner/datasets_modelos/resumo/validation.jsonl \
  --saida /volume/sdb1/checkpoints_tcc/resumo_qwen_3b \
  --confirmar --executar
```

Qwen 7B, se entrar depois, é uma corrida única no treinador legado com `--modelo Qwen/Qwen2.5-7B-Instruct`. Não há ponto próprio enquanto o 3B não tiver número.
