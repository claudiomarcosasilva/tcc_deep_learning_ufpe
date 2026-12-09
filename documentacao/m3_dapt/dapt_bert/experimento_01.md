# DAPT BERT

O script é `treinar_dapt_bert.py`, com `nucleo.py` ao lado. Ele lê `buckets_treino/` e `buckets_validacao/` e grava o modelo, o tokenizador e as curvas em `--saida`. Não relê os JSON.

Sem `--lr`, o compilador usa 2,5e-5 para BERT-large no lote efetivo 64 e escala pela raiz quadrada do lote, com teto de 4e-5. O scheduler é cosseno até zero. A primeira época segue a ordem dos buckets. Checkpoint de gradiente ligado. `--vocab-estendido` exige o vocabulário anterior em `--tokenizador-base`. A cabeça MLM do `vocab_stjiris` nasce no treino.

O dataset que este comando espera, `dataset_creator/cache_bert_mlm_dapt_adaptativa/`, não está no depósito. Não há `relatorio_treino.json` nem linha em `experimento_01.jsonl`.

No Demiurgo, `--conferir` só lê manifesto, config e vocabulário. `--executar` é recusado. O passe fica no `192.168.15.15` ou numa GPU de cerca de 40 GB. O lote de partida nessa placa é `--batch 8 --accum 8 --workers 4`. A nota de implantação ao lado do código é `novos_experimentos/base_comum/dapt_bert/FLUXO_TREINO.md`.

## Comando

```bash
python3 novos_experimentos/base_comum/dapt_bert/treinar_dapt_bert.py \
  --tokenizador /srv/refator/trabalho_tcc_deep/resumo_experimentos/base_comum/tokenizer/vocab_stjiris \
  --tokenizador-base /srv/refator/trabalho_tcc_deep/resumo_experimentos/base_comum/tokenizer/tokenizadores/stj_iris/original \
  --modelo /srv/refator/trabalho_tcc_deep/resumo_experimentos/base_comum/tokenizer/vocab_stjiris \
  --dataset /srv/refator/trabalho_tcc_deep/resumo_experimentos/base_comum/dataset_creator/cache_bert_mlm_dapt_adaptativa \
  --cache-checkpoint /volume/sdb1/checkpoints_tcc/dapt_bert \
  --saida /srv/refator/trabalho_tcc_deep/resumo_experimentos/base_comum/dapt_bert/modelo_stj \
  --vocab-estendido --epocas 1 --batch 8 --accum 8 --workers 4 --conferir
```

O treino troca `--conferir` por `--executar`.
