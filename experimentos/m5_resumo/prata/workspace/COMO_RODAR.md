# Marco 5 — resumo

Experimento `prata`. Copie esta pasta `workspace` para a máquina alvo.

```bash
cd /workspace
export TCC_REPO=/workspace
export TCC_ACERVO=/datasets/dados_experimentos
export TCC_DEPOSITO=/volume/sdb1/tcc
git init -q && git add -A && git -c user.name=tcc -c user.email=tcc@local commit -qm "workspace"   # a telemetria grava o hash do commit
python3 -m pip install -r requirements.txt
```

`TCC_ACERVO` é a pasta de leitura (no Neuron, `/datasets/dados_experimentos`; no Demiurgo, o mesmo acervo montado). `TCC_DEPOSITO` é a pasta gravável (no Neuron, `/volume/sdb1/tcc` ou `/resumo_experimentos`). O jsonl de protocolo cai em `$TCC_DEPOSITO/m5_resumo/prata/`.

Documentação: [`documentacao/m5_resumo/prata/`](../../../../documentacao/m5_resumo/prata/).

Antes de rodar, veja [`INSUMOS.md`](INSUMOS.md).

## Comando

```bash
python3 novos_experimentos/resumo/prata/02_finetune_qwen_1_5b.py \
  --saida "$TCC_DEPOSITO/m5_resumo/prata"
```

## Scripts deste workspace

- `python3 novos_experimentos/resumo/prata/01_piso_extrativo.py`
- `python3 novos_experimentos/resumo/prata/02_finetune_qwen_1_5b.py`
- `python3 novos_experimentos/resumo/prata/03_ablacao_qwen_3b.py`
- `python3 novos_experimentos/resumo/prata/04_avaliar_prata.py`

Bibliotecas no mesmo workspace: `novos_experimentos/base_comum/protocolo.py`, `scripts_experimentos/_comum/hosts.py` e `scripts_experimentos/`.
