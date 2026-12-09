# m5_classificacao / preparacao

Este experimento rodou sem jsonl de protocolo. O comando abaixo é o do workspace. A estatística já depositada continua em `estatisticas/`.

```bash
export TCC_REPO=/workspace
export TCC_ACERVO=/datasets/dados_experimentos
export TCC_DEPOSITO=/volume/sdb1/tcc
git init -q && git add -A && git -c user.name=tcc -c user.email=tcc@local commit -qm "workspace"
python3 novos_experimentos/base_comum/dataset_creator/dataset_creator_bert_cls.py \
  --origem "$TCC_ACERVO/json_deduplicado" \
  --deposito "$TCC_DEPOSITO" \
  --saida "$TCC_DEPOSITO/m5_classificacao/preparacao/cls_buckets"
```

- Estatística: [`estatisticas/m5_classificacao/preparacao`](../../../estatisticas/m5_classificacao/preparacao)
- Código: [`experimentos/m5_classificacao/preparacao/workspace`](../../../experimentos/m5_classificacao/preparacao/workspace)
