# Marco 4 — TAPT isolado de classificação

Experimento `tapt_classificacao`. Copie esta pasta `workspace` para a máquina alvo.

```bash
cd /workspace
export TCC_REPO=/workspace
export TCC_ACERVO=/datasets/dados_experimentos
export TCC_DEPOSITO=/volume/sdb1/tcc
git init -q && git add -A && git -c user.name=tcc -c user.email=tcc@local commit -qm "workspace"   # a telemetria grava o hash do commit
python3 -m pip install -r requirements.txt
```

`TCC_ACERVO` é a pasta de leitura (no Neuron, `/datasets/dados_experimentos`; no Demiurgo, o mesmo acervo montado). `TCC_DEPOSITO` é a pasta gravável (no Neuron, `/volume/sdb1/tcc` ou `/resumo_experimentos`). O jsonl de protocolo cai em `$TCC_DEPOSITO/m4_tapt/tapt_classificacao/`.

Documentação: [`documentacao/m4_tapt/tapt_classificacao/`](../../../../documentacao/m4_tapt/tapt_classificacao/).

Antes de rodar, veja [`INSUMOS.md`](INSUMOS.md).

## Comando

```bash
python3 novos_experimentos/classificacao/tapt/dataset_creator_mlm.py \
  --origem "$TCC_ACERVO/json_deduplicado" \
  --deposito "$TCC_DEPOSITO/m2_dataset/dataset_creator" \
  --saida "$TCC_DEPOSITO/m4_tapt/tapt_classificacao"
```

## Scripts deste workspace

- `python3 novos_experimentos/classificacao/tapt/dataset_creator_mlm.py`
- `python3 novos_experimentos/classificacao/tapt/misturador_tapt.py`
- `python3 novos_experimentos/classificacao/tapt/montar_workspace_tapt.py`
- `python3 novos_experimentos/classificacao/tapt/smoke_tapt_5060.py`
- `python3 novos_experimentos/classificacao/tapt/treinar_tapt_bert.py`

Bibliotecas no mesmo workspace: `novos_experimentos/base_comum/protocolo.py`, `scripts_experimentos/_comum/hosts.py` e `scripts_experimentos/`.
