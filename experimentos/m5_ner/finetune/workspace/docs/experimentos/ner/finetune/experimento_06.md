# NER-15 — Fine-tuning completo pós-DAPT (`bertimbau_large`, `bioes_buckets`)

Treino oficial Full Fine-Tuning (`fp32` master + `bf16` autocast + `SDPA` + Dynamic Padding múltiplo de 8) sobre o checkpoint DAPT balanceado `modelo_bert` (`67.030` tokens), consumindo `resumo_experimentos/ner/bioes_buckets/bertimbau_large/`.

| Campo | Valor |
|---|---|
| ID de retorno | `NER-15` (estado: **concluído na L40 48 GB** — artefatos em `resumo_experimentos/ner/finetune/modelos_treinados/ner_bert/`) |
| Script | `novos_experimentos/ner/finetune/06_treinar_avaliar_ner_bioes.py` |
| Modelo pai | `bertimbau_large` (`resumo_experimentos/base_comum/dapt_bert/modelo_bert`, `val_loss=0,4940`, `ppl=1,6389`) |
| Buckets | `/srv/refator/trabalho_tcc_deep/resumo_experimentos/ner/bioes_buckets/bertimbau_large` (`341.589` janelas treino / `67.840` val / `66.599` teste) |
| Hiperparâmetros (L40) | `epocas = 3` (`32.040` steps, melhor `ep 2.5`), `batch = 32 × accum = 1` (`eff = 32`), `lr = 2e-5`, `lr_cabeca = 1e-4`, `seed = 42`, `--sem-gradient-checkpointing` |
| **Resultado Oficial (teste `28.012` docs)** | **`f1_cauda = 0,9480`**, **`strict_micro_f1 = 0,9497`**, **`strict_macro_f1 = 0,9531`** ★, **`f1_macro_raros = 0,9587`** ★, `ece = 0,00268`, `pr_auc = 0,9881`, `wall = 321,59 min`, `VRAM = 21,26 GiB`, `inf = 51,76 docs/s` ([relatório completo](../../../../../../../../documentacao/m5_ner/relatorios/02_comparativo_modelos_e_convergencia.md)) |
| Saída | `/volume/sdb1/checkpoints_tcc/ner_full_bertimbau_large_s42` |

> [!TIP]
> Em máquina externa/alugada com 48 GB (ex.: L40 / L40S), pode-se passar o caminho direto da pasta em `--modelo /caminho/para/modelo_bert` e usar `--batch 32 --accum 1 --batch-eval 256` (mantendo o mesmo `batch_efetivo = 32`).

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
/srv/virtual_env/tcc/bin/python3 /srv/refator/trabalho_tcc_deep/novos_experimentos/ner/finetune/06_treinar_avaliar_ner_bioes.py \
  --treinar --confirmar --avaliar-teste \
  --modelo bertimbau_large \
  --buckets /srv/refator/trabalho_tcc_deep/resumo_experimentos/ner/bioes_buckets/bertimbau_large \
  --saida /volume/sdb1/checkpoints_tcc/ner_full_bertimbau_large_s42 \
  --epocas 3 --batch 16 --accum 2 --batch-eval 64 --workers 6 \
  --sem-gradient-checkpointing --registrar-ponto NER-15
```

