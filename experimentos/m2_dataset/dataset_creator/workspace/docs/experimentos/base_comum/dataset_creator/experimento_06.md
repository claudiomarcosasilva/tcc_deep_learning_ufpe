# Buckets MLM do BERT

Quem grava os buckets é `_motor_buckets_dataset.py`. Este script, `dataset_creator_bert_mlm.py`, só fixa a arquitetura MLM e chama `executar_dataset_creator`. A função `gravar_bucket_stream` escreve `.bin`, `.len`, `.spans`, `.meta.json` e `receita_manifesto.json`.

Ele lê o perfil em `corpus_deduplicado/`, abre os JSON de `/datasets/dados_experimentos/json_deduplicado` e pede janelas de 512 com o WordPiece em `vocab_stjiris`. A organização do comando é `mista_adaptativa`, 8 buckets, sobra 0,15, fase `dapt`, `num_documentos` 0. Cada documento de treino entra uma vez. Este ponto não treina.

A saída prevista é `resumo_experimentos/base_comum/dataset_creator/cache_bert_mlm_dapt_adaptativa/`. Essa pasta não está neste depósito. `janelas_treino` e `janelas_validacao` ficam pendentes até o manifesto existir e uma linha entrar em `experimento_06.jsonl`.

`treinar_dapt_bert.py` só começa quando esse manifesto existe. O passe causal já gravado é o experimento 07, `buckets_s5_clm_4k/`, feito por `dataset_creator_qwen_clm.py` no mesmo motor.

## Comando

```bash
python3 novos_experimentos/base_comum/dataset_creator/dataset_creator_bert_mlm.py \
  --tokenizador /srv/refator/trabalho_tcc_deep/resumo_experimentos/base_comum/tokenizer/vocab_stjiris \
  --pasta-profiling /srv/refator/trabalho_tcc_deep/resumo_experimentos/base_comum/adaptacao/corpus_dapt/corpus_deduplicado \
  --origem-jsons /datasets/dados_experimentos/json_deduplicado \
  --saida /srv/refator/trabalho_tcc_deep/resumo_experimentos/base_comum/dataset_creator/cache_bert_mlm_dapt_adaptativa \
  --num-documentos 0 --fase dapt --organizacao mista_adaptativa \
  --num-buckets 8 --max-length 512 --tolerancia-sobra 0.15 --confirmar
```

No Demiurgo o passe integral com origem em `/datasets` é recusado. A sonda usa `--num-documentos` até 20.000.
