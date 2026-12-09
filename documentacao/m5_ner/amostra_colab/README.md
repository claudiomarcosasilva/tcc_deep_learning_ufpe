# m5_ner / amostra_colab

Este experimento rodou sem jsonl de protocolo. O comando abaixo é o do workspace. A estatística já depositada continua em `estatisticas/`.

```bash
export TCC_REPO=/workspace
export TCC_ACERVO=/datasets/dados_experimentos
export TCC_DEPOSITO=/volume/sdb1/tcc
git init -q && git add -A && git -c user.name=tcc -c user.email=tcc@local commit -qm "workspace"
python3 novos_experimentos/ner/01_amostra_demo_ner_colab.py \
  --origem "$TCC_ACERVO/textos_limpos_total" \
  --saida "$TCC_DEPOSITO/m5_ner/amostra_colab"
```

- Estatística: [`estatisticas/m5_ner/amostra_colab`](../../../estatisticas/m5_ner/amostra_colab)
- Código: [`experimentos/m5_ner/amostra_colab/workspace`](../../../experimentos/m5_ner/amostra_colab/workspace)
