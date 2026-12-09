# Objetivo

Treinar o DAPT em MLM do encoder a partir dos buckets que `dataset_creator_bert_mlm.py` grava. Um processo, uma GPU. O script não relê os JSON do acervo.

O dataset ainda não está no depósito. `cache_bert_mlm_dapt_adaptativa/receita_manifesto.json` não existe. Sem ele, `--conferir` para e `--executar` não tem de onde ler.

## Pontos

| arquivo | script |
|---|---|
| experimento_01.md | `novos_experimentos/base_comum/dapt_bert/treinar_dapt_bert.py` |
