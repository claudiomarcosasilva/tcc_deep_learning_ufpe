# Marco 5 — classificação

Experimento `tipo_fino`. Copie esta pasta `workspace` para a máquina alvo.

```bash
cd /workspace
export TCC_REPO=/workspace
export TCC_ACERVO=/datasets/dados_experimentos
export TCC_DEPOSITO=/volume/sdb1/tcc
git init -q && git add -A && git -c user.name=tcc -c user.email=tcc@local commit -qm "workspace"   # a telemetria grava o hash do commit
python3 -m pip install -r requirements.txt
```

`TCC_ACERVO` é a pasta de leitura (no Neuron, `/datasets/dados_experimentos`; no Demiurgo, o mesmo acervo montado). `TCC_DEPOSITO` é a pasta gravável (no Neuron, `/volume/sdb1/tcc` ou `/resumo_experimentos`). O jsonl de protocolo cai em `$TCC_DEPOSITO/m5_classificacao/tipo_fino/`.

Documentação: [`documentacao/m5_classificacao/tipo_fino/`](../../../../documentacao/m5_classificacao/tipo_fino/).

Antes de rodar, veja [`INSUMOS.md`](INSUMOS.md).

## Comando

```bash
python3 novos_experimentos/classificacao/tipo_fino/02_treinar_avaliar_cls_tipo_fino.py \
  --modelo stjiris_tapt \
  --buckets "$TCC_DEPOSITO/m5_classificacao/tipo_fino/cls_buckets" \
  --saida "$TCC_DEPOSITO/m5_classificacao/tipo_fino/execucao_padrao"
```

## Scripts deste workspace

- `python3 novos_experimentos/classificacao/tipo_fino/02_treinar_avaliar_cls_tipo_fino.py`
- `python3 novos_experimentos/classificacao/tipo_fino/03_finetune_tipo_fino.py`
- `python3 novos_experimentos/classificacao/tipo_fino/perfil_etiquetas_finetuning.py`

Bibliotecas no mesmo workspace: `novos_experimentos/base_comum/protocolo.py`, `scripts_experimentos/_comum/hosts.py` e `scripts_experimentos/`.
