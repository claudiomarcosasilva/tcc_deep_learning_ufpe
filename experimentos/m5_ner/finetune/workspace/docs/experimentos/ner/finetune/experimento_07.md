# NER-16 — Fine-tuning completo pós-DAPT (`stjiris`, `bioes_buckets`)

Treino oficial Full Fine-Tuning nas mesmas condições do `NER-15`, variando apenas o par modelo–tokenizador para o checkpoint DAPT balanceado `modelo_stj` (`67.212` tokens).

| Campo | Valor |
|---|---|
| ID de retorno | `NER-16` (estado: **concluído na L40 48 GB** — artefatos em `resumo_experimentos/ner/finetune/modelos_treinados/ner_stjiris/`) |
| Script | `novos_experimentos/ner/finetune/06_treinar_avaliar_ner_bioes.py` |
| Modelo pai | `stjiris` (`resumo_experimentos/base_comum/dapt_bert/modelo_stj`, `val_loss=0,5133`, `ppl=1,6708`) |
| Buckets | `/srv/refator/trabalho_tcc_deep/resumo_experimentos/ner/bioes_buckets/stjiris` (`332.550` janelas treino / `66.045` val / `64.865` teste) |
| Hiperparâmetros (L40) | `epocas = 3` (`31.194` steps, melhor `ep 2.5`), `batch = 32 × accum = 1` (`eff = 32`), `lr = 2e-5`, `lr_cabeca = 1e-4`, `seed = 42`, `--sem-gradient-checkpointing` |
| **Resultado Oficial (teste `28.012` docs)** | **`f1_cauda = 0,9486`**, **`strict_micro_f1 = 0,9499`**, **`strict_macro_f1 = 0,9526`**, `f1_macro_raros = 0,9575`, `ece = 0,00279`, `deduplicado = 0,9788` ★, **`wall = 312,31 min`** ★ (`-9,6%`), `VRAM = 21,26 GiB`, **`inf = 52,13 docs/s`** ★ ([relatório completo](../../../../../../../../documentacao/m5_ner/relatorios/02_comparativo_modelos_e_convergencia.md)) |
| Saída | `/volume/sdb1/checkpoints_tcc/ner_full_stjiris_s42` |

> [!TIP]
> Em máquina externa/alugada com 48 GB (ex.: L40 / L40S), pode-se passar o caminho direto da pasta em `--modelo /caminho/para/modelo_stj` e usar `--batch 32 --accum 1 --batch-eval 256` (mantendo o mesmo `batch_efetivo = 32`).

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
/srv/virtual_env/tcc/bin/python3 /srv/refator/trabalho_tcc_deep/novos_experimentos/ner/finetune/06_treinar_avaliar_ner_bioes.py \
  --treinar --confirmar --avaliar-teste \
  --modelo stjiris \
  --buckets /srv/refator/trabalho_tcc_deep/resumo_experimentos/ner/bioes_buckets/stjiris \
  --saida /volume/sdb1/checkpoints_tcc/ner_full_stjiris_s42 \
  --epocas 3 --batch 16 --accum 2 --batch-eval 64 --workers 6 \
  --sem-gradient-checkpointing --registrar-ponto NER-16
```

