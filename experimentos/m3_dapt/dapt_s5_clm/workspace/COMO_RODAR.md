# Marco 3 — DAPT, artefato fundação

Experimento `dapt_s5_clm`. Copie esta pasta `workspace` para a máquina alvo.

```bash
cd /workspace
export TCC_REPO=/workspace
export TCC_ACERVO=/datasets/dados_experimentos
export TCC_DEPOSITO=/volume/sdb1/tcc
git init -q && git add -A && git -c user.name=tcc -c user.email=tcc@local commit -qm "workspace"   # a telemetria grava o hash do commit
python3 -m pip install -r requirements.txt
```

`TCC_ACERVO` é a pasta de leitura (no Neuron, `/datasets/dados_experimentos`; no Demiurgo, o mesmo acervo montado). `TCC_DEPOSITO` é a pasta gravável (no Neuron, `/volume/sdb1/tcc` ou `/resumo_experimentos`). O jsonl de protocolo cai em `$TCC_DEPOSITO/m3_dapt/dapt_s5_clm/`.

Documentação: [`documentacao/m3_dapt/dapt_s5_clm/`](../../../../documentacao/m3_dapt/dapt_s5_clm/).

Antes de rodar, veja [`INSUMOS.md`](INSUMOS.md).

## Comando

```bash
python3 novos_experimentos/base_comum/dapt_s5_clm/treinar_dapt_s5_clm.py \
  --modelo maritaca-ai/S5-nano \
  --dataset "$TCC_DEPOSITO/m2_dataset/dataset_creator/buckets_s5_clm_4k" \
  --saida "$TCC_DEPOSITO/m3_dapt/dapt_s5_clm/modelo"
```

## Scripts deste workspace

- `python3 novos_experimentos/base_comum/dapt_s5_clm/treinar_dapt_s5_clm.py`

Bibliotecas no mesmo workspace: `novos_experimentos/base_comum/protocolo.py`, `scripts_experimentos/_comum/hosts.py` e `scripts_experimentos/`.
