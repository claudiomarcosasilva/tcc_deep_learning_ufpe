# m5_classificacao / prospecta_api

Este experimento rodou sem jsonl de protocolo. O comando abaixo é o do workspace. A estatística já depositada continua em `estatisticas/`.

```bash
export TCC_REPO=/workspace
export TCC_ACERVO=/datasets/dados_experimentos
export TCC_DEPOSITO=/volume/sdb1/tcc
git init -q && git add -A && git -c user.name=tcc -c user.email=tcc@local commit -qm "workspace"
python3 novos_experimentos/classificacao/prospecta_api/criar_label_corpo.py \
  --saida "$TCC_DEPOSITO/m5_classificacao/prospecta_api"
```

- Estatística: [`estatisticas/m5_classificacao/prospecta_api`](../../../estatisticas/m5_classificacao/prospecta_api)
- Código: [`experimentos/m5_classificacao/prospecta_api/workspace`](../../../experimentos/m5_classificacao/prospecta_api/workspace)
