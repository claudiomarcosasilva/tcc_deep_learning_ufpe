# m5_resumo / destilacao

Este experimento rodou sem jsonl de protocolo. O comando abaixo é o do workspace. A estatística já depositada continua em `estatisticas/`.

```bash
export TCC_REPO=/workspace
export TCC_ACERVO=/datasets/dados_experimentos
export TCC_DEPOSITO=/volume/sdb1/tcc
git init -q && git add -A && git -c user.name=tcc -c user.email=tcc@local commit -qm "workspace"
python3 novos_experimentos/resumo/destilacao/01_preparar_dataset_resumo_cnj20.py \
  --origem "$TCC_ACERVO/segmentados/json" \
  --deposito "$TCC_DEPOSITO/m5_resumo/destilacao/resumo_maior" \
  --saida "$TCC_DEPOSITO/m5_resumo/destilacao/dataset_cnj20"
```

- Estatística: [`estatisticas/m5_resumo/destilacao`](../../../estatisticas/m5_resumo/destilacao)
- Código: [`experimentos/m5_resumo/destilacao/workspace`](../../../experimentos/m5_resumo/destilacao/workspace)
