# Objetivo

Preparar o corpus que o pré-treino contínuo vai ler. Esta pasta não treina. O treino do encoder está em `docs/experimentos/base_comum/dapt_bert/`.

A unidade é o documento segmentado. O profiling mede temperatura de classe, temperatura de documento, densidade e pressão de janela. O `05_montar_dataset.py` consome esse perfil e grava `corpus.jsonl`. Os buckets binários saem de outro motor, `_motor_buckets_dataset.py`, chamado pelos experimentos 06, 07 e 08.

O perfil lido pelo montador está em `resumo_experimentos/base_comum/adaptacao/corpus_dapt/corpus_deduplicado/`. Os quatro corpora gravados estão em `resumo_experimentos/base_comum/dataset_creator/`.

## Pontos

| arquivo | script |
|---|---|
| experimento_01.md | `novos_experimentos/base_comum/dataset_creator/03_profiling_corpus.py` |
| experimento_02.md | `novos_experimentos/base_comum/dataset_creator/03.1_profiling_corpus.py` |
| experimento_03.md | `novos_experimentos/base_comum/dataset_creator/04_amostra_estratificada.py` |
| experimento_04.md | `novos_experimentos/base_comum/dataset_creator/05_montar_dataset.py` |
| experimento_05.md | `novos_experimentos/base_comum/dataset_creator/06_deduplicacao_tfidf_template.py` |
| experimento_06.md | `novos_experimentos/base_comum/dataset_creator/dataset_creator_bert_mlm.py` |
| experimento_07.md | `novos_experimentos/base_comum/dataset_creator/dataset_creator_qwen_clm.py` |
| experimento_08.md | `novos_experimentos/base_comum/dataset_creator/dataset_creator_causal.py` |
