# m6_orquestracao / pipeline

Este experimento rodou sem jsonl de protocolo. O comando abaixo é o do workspace. A estatística já depositada continua em `estatisticas/`.

```bash
export TCC_REPO=/workspace
export TCC_ACERVO=/datasets/dados_experimentos
export TCC_DEPOSITO=/volume/sdb1/tcc
git init -q && git add -A && git -c user.name=tcc -c user.email=tcc@local commit -qm "workspace"
python3 novos_experimentos/pipeline_completo/01_pipeline_4_modelos_pje.py \
  --origem "$TCC_ACERVO/textos_limpos_total" \
  --deposito "$TCC_DEPOSITO" \
  --saida "$TCC_DEPOSITO/m6_orquestracao/pipeline/run_150k"
```

- Estatística: [`estatisticas/m6_orquestracao/pipeline`](../../../estatisticas/m6_orquestracao/pipeline)
- Código: [`experimentos/m6_orquestracao/pipeline/workspace`](../../../experimentos/m6_orquestracao/pipeline/workspace)
