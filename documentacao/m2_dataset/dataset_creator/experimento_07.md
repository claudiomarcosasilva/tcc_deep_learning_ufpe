# Buckets causais do S5

O script é `dataset_creator_qwen_clm.py`. Ele chama `_motor_buckets_dataset.py` com linguagem causal. Quem escreve `buckets_treino/`, `buckets_validacao/` e `receita_manifesto.json` é `gravar_bucket_stream`. Este ponto não treina.

A corrida presente está em `resumo_experimentos/base_comum/dataset_creator/buckets_s5_clm_4k/`. O manifesto foi criado em `2026-11-27T13:55:48Z`.

| campo | valor |
|---|---|
| arquitetura | `qwen_clm` |
| tokenizador | `maritaca-ai/S5-nano` |
| origem dos JSON | `/datasets/dados_experimentos/json_deduplicado` |
| perfil | `corpus_deduplicado/profiling_corpus.jsonl` |
| documentos lidos | 455.953 |
| janela | 4096 |
| packing | `doc_sentences` |
| buckets | 8 |
| janelas de treino | 502.520 |
| janelas de validação | 26.332 |

A linha de `experimento_07.jsonl` copia `total_janelas_treino` e `total_janelas_validacao` desse manifesto.

## Comando

```bash
python3 novos_experimentos/base_comum/dataset_creator/dataset_creator_qwen_clm.py \
  --tokenizador maritaca-ai/S5-nano \
  --pasta-profiling /srv/refator/trabalho_tcc_deep/resumo_experimentos/base_comum/adaptacao/corpus_dapt/corpus_deduplicado \
  --origem-jsons /datasets/dados_experimentos/json_deduplicado \
  --saida /srv/refator/trabalho_tcc_deep/resumo_experimentos/base_comum/dataset_creator/buckets_s5_clm_4k \
  --num-documentos 0 --fase dapt --organizacao mista_adaptativa \
  --num-buckets 8 --max-length 4096 --packing doc_sentences --confirmar
```
