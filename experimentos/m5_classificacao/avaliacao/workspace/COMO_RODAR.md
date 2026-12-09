# Marco 5 — classificação

Experimento `avaliacao`. Copie esta pasta `workspace` para a máquina alvo.

```bash
cd /workspace
export TCC_REPO=/workspace
export TCC_ACERVO=/datasets/dados_experimentos
export TCC_DEPOSITO=/volume/sdb1/tcc
git init -q && git add -A && git -c user.name=tcc -c user.email=tcc@local commit -qm "workspace"   # a telemetria grava o hash do commit
python3 -m pip install -r requirements.txt
```

`TCC_ACERVO` é a pasta de leitura (no Neuron, `/datasets/dados_experimentos`; no Demiurgo, o mesmo acervo montado). `TCC_DEPOSITO` é a pasta gravável (no Neuron, `/volume/sdb1/tcc` ou `/resumo_experimentos`). O jsonl de protocolo cai em `$TCC_DEPOSITO/m5_classificacao/avaliacao/`.

Documentação: [`documentacao/m5_classificacao/avaliacao/`](../../../../documentacao/m5_classificacao/avaliacao/).

Antes de rodar, veja [`INSUMOS.md`](INSUMOS.md).

## Comando

```bash
python3 novos_experimentos/classificacao/avaliacao/04_avaliar_f1_macro.py \
  --saida "$TCC_DEPOSITO/m5_classificacao/avaliacao"
```

## Scripts deste workspace

- `python3 novos_experimentos/classificacao/avaliacao/04_avaliar_f1_macro.py`

Bibliotecas no mesmo workspace: `novos_experimentos/base_comum/protocolo.py`, `scripts_experimentos/_comum/hosts.py` e `scripts_experimentos/`.
