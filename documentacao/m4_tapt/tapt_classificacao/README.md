# m4_tapt / tapt_classificacao

Este experimento rodou sem jsonl de protocolo. O comando abaixo é o do workspace. A estatística já depositada continua em `estatisticas/`.

```bash
export TCC_REPO=/workspace
export TCC_ACERVO=/datasets/dados_experimentos
export TCC_DEPOSITO=/volume/sdb1/tcc
git init -q && git add -A && git -c user.name=tcc -c user.email=tcc@local commit -qm "workspace"
python3 novos_experimentos/classificacao/tapt/dataset_creator_mlm.py \
  --origem "$TCC_ACERVO/json_deduplicado" \
  --deposito "$TCC_DEPOSITO/m2_dataset/dataset_creator" \
  --saida "$TCC_DEPOSITO/m4_tapt/tapt_classificacao"
```

- Estatística: [`estatisticas/m4_tapt/tapt_classificacao`](../../../estatisticas/m4_tapt/tapt_classificacao)
- Código: [`experimentos/m4_tapt/tapt_classificacao/workspace`](../../../experimentos/m4_tapt/tapt_classificacao/workspace)
