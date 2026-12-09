# Buckets causais genéricos

O script é `dataset_creator_causal.py`. Ele também chama `_motor_buckets_dataset.py`. A gravação dos `.bin`, `.len`, `.spans` e do `receita_manifesto.json` continua em `gravar_bucket_stream`. O tokenizador é um argumento. O exemplo do script pede janela 2048 e sobra 0,12.

A pasta `buckets_causal_2k/` não está no depósito. Não há linha em `experimento_08.jsonl`.

## Comando

```bash
python3 novos_experimentos/base_comum/dataset_creator/dataset_creator_causal.py \
  --tokenizador maritaca-ai/S5-nano \
  --pasta-profiling /srv/refator/trabalho_tcc_deep/resumo_experimentos/base_comum/adaptacao/corpus_dapt/corpus_deduplicado \
  --origem-jsons /datasets/dados_experimentos/json_deduplicado \
  --saida /srv/refator/trabalho_tcc_deep/resumo_experimentos/base_comum/dataset_creator/buckets_causal_2k \
  --num-documentos 0 --fase dapt --organizacao mista_adaptativa \
  --num-buckets 8 --max-length 2048 --tolerancia-sobra 0.12 --confirmar
```
