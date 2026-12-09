# Scripts de experimento

Código para montar datasets e treinar no servidor `192.168.15.15` (RTX 5060 Ti, 15,5 GB, bf16). Neste host (Demiurgo-dev) o acervo `dados_experimentos/` é NFS somente leitura. A mini local está em `dados_experimentos_mini/`.

Gravação de dataset preparado:

- no treino: `/datasets_experimentos/entrada_ner/datasets_modelos`
- no Demiurgo: `dados_integracao/ner_entrada/datasets_modelos` (o mesmo volume, com escrita)

Checkpoint: `/volume/sdb1/checkpoints_tcc` no treino, `/mnt2/checkpoints_tcc` no Demiurgo. `/datasets` está com cerca de 7,9 GB livres. Dataset novo e checkpoint não vão para lá.

## Ordem

1. `preparacao_modelo/01_candidatos_vocabulario.py` na mini ou num recorte.
2. `preparacao_modelo/02_benchmark_fertilidade.py` no treino, com os tokenizers já baixados.
3. Montagem: `ner/01_...`, `segmentacao/01_...`, `classificacao/01_...`, `resumo/01_...`.
4. Treino, só no servidor de treino: classificador, segmentador, NER, e por último o QLoRA de resumo.

O plano e a leitura de cada JSONL estão em `docs/relatorios_treino/`.

## Mini, neste host

```bash
MINI=/srv/refator/trabalho_tcc_deep/dados_experimentos_mini
OUT=/tmp/tcc_datasets_mini

python3 scripts_experimentos/ner/01_montar_dataset_ner.py \
  --train $MINI/ner/span/base_train.jsonl \
  --validation $MINI/ner/span/base_validation.jsonl \
  --test $MINI/ner/span/base_test.jsonl \
  --saida $OUT/ner

python3 scripts_experimentos/segmentacao/01_montar_dataset_segmentacao.py \
  --origem $MINI/segmentados/json --saida $OUT/segmentacao

python3 scripts_experimentos/classificacao/01_montar_dataset_classificacao.py \
  --json-segmentado $MINI/segmentados/json --saida $OUT/classificacao

python3 scripts_experimentos/resumo/01_montar_dataset_resumo.py \
  --origem $MINI/segmentados/delimitado --saida $OUT/resumo
```

## Acervo completo, no servidor de treino

```bash
BASE=/datasets/dados_experimentos
DEST=/datasets_experimentos/entrada_ner/datasets_modelos

python3 scripts_experimentos/ner/01_montar_dataset_ner.py \
  --train $BASE/ner/span/base_train.jsonl \
  --validation $BASE/ner/span/base_validation.jsonl \
  --test $BASE/ner/span/base_test.jsonl \
  --saida $DEST/ner
```

Segmentação, classificação e resumo percorrem diretórios de um milhão de arquivos. Esse passo fica no servidor de treino, com `--limite` na primeira execução.
