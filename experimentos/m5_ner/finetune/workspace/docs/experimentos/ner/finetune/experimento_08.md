# NER-17 — Controle BC-05 em fine-tuning completo (`stjiris_desotimizado`, `bioes_buckets`)

Corrida de controle nas mesmas condições do `NER-15` e `NER-16`, partindo do checkpoint `modelo_stj_desotimizado` (`BC-05`, vocabulário original de `29.794` tokens, DAPT de 1 época sobre `888.301` docs sem deduplicação nem buckets). Mede o efeito conjunto de vocabulário estendido + DAPT deduplicado/balanceado sobre o mesmo `bioes_cnj20`.

| Campo | Valor |
|---|---|
| ID de retorno | `NER-17` (estado: **concluído na L40 48 GB** — artefatos em `resumo_experimentos/ner/finetune/modelos_treinados/ner_stjiris_desotimizado/`) |
| Script | `novos_experimentos/ner/finetune/06_treinar_avaliar_ner_bioes.py` |
| Modelo pai | `stjiris_desotimizado` (`resumo_experimentos/base_comum/dapt_bert/modelo_stj_desotimizado`, `vocab = 29.794`) |
| Buckets | `/srv/refator/trabalho_tcc_deep/resumo_experimentos/ner/bioes_buckets/stjiris_desotimizado` (`365.700` janelas treino / `72.718` val / `71.345` teste) |
| Hiperparâmetros (L40) | `epocas = 3` (`34.296` steps, melhor `ep 2.0`), `batch = 32 × accum = 1` (`eff = 32`), `lr = 2e-5`, `lr_cabeca = 1e-4`, `seed = 42`, `--sem-gradient-checkpointing` |
| **Resultado Oficial (teste `28.012` docs)** | **`f1_cauda = 0,9506`** ★, **`strict_micro_f1 = 0,9514`** ★, `strict_macro_f1 = 0,9528`, `f1_macro_raros = 0,9549`, **`ece = 0,00196`** ★, `pr_auc = 0,9890`, `wall = 345,59 min`, `VRAM = 20,83 GiB`, `inf = 48,49 docs/s` ([relatório completo](../../../../../../../../documentacao/m5_ner/relatorios/02_comparativo_modelos_e_convergencia.md)) |
| Saída | `/volume/sdb1/checkpoints_tcc/ner_full_stjiris_desotimizado_s42` |

> [!TIP]
> Em máquina externa/alugada com 48 GB (ex.: L40 / L40S), pode-se passar o caminho direto da pasta em `--modelo /caminho/para/modelo_stj_desotimizado` e usar `--batch 32 --accum 1 --batch-eval 256` (mantendo o mesmo `batch_efetivo = 32`).

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
/srv/virtual_env/tcc/bin/python3 /srv/refator/trabalho_tcc_deep/novos_experimentos/ner/finetune/06_treinar_avaliar_ner_bioes.py \
  --treinar --confirmar --avaliar-teste \
  --modelo stjiris_desotimizado \
  --buckets /srv/refator/trabalho_tcc_deep/resumo_experimentos/ner/bioes_buckets/stjiris_desotimizado \
  --saida /volume/sdb1/checkpoints_tcc/ner_full_stjiris_desotimizado_s42 \
  --epocas 3 --batch 16 --accum 2 --batch-eval 64 --workers 6 \
  --sem-gradient-checkpointing --registrar-ponto NER-17
```

