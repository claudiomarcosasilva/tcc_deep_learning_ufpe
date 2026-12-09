# Marco 5 — resumo

Experimento `destilacao`. Copie esta pasta `workspace` para a máquina alvo.

```bash
cd /workspace
export TCC_REPO=/workspace
export TCC_ACERVO=/datasets/dados_experimentos
export TCC_DEPOSITO=/volume/sdb1/tcc
git init -q && git add -A && git -c user.name=tcc -c user.email=tcc@local commit -qm "workspace"   # a telemetria grava o hash do commit
python3 -m pip install -r requirements.txt
```

`TCC_ACERVO` é a pasta de leitura (no Neuron, `/datasets/dados_experimentos`; no Demiurgo, o mesmo acervo montado). `TCC_DEPOSITO` é a pasta gravável (no Neuron, `/volume/sdb1/tcc` ou `/resumo_experimentos`). O jsonl de protocolo cai em `$TCC_DEPOSITO/m5_resumo/destilacao/`.

Documentação: [`documentacao/m5_resumo/destilacao/`](../../../../documentacao/m5_resumo/destilacao/).

Antes de rodar, veja [`INSUMOS.md`](INSUMOS.md).

## Comando

```bash
python3 novos_experimentos/resumo/destilacao/01_preparar_dataset_resumo_cnj20.py \
  --origem "$TCC_ACERVO/segmentados/json" \
  --deposito "$TCC_DEPOSITO/m5_resumo/destilacao/resumo_maior" \
  --saida "$TCC_DEPOSITO/m5_resumo/destilacao/dataset_cnj20"
```

## Scripts deste workspace

- `python3 novos_experimentos/resumo/destilacao/01_preparar_dataset_resumo_cnj20.py`
- `python3 novos_experimentos/resumo/destilacao/02_pisos_resumo.py`
- `python3 novos_experimentos/resumo/destilacao/03_treinar_avaliar_s5_nano.py`
- `python3 novos_experimentos/resumo/destilacao/04_treinar_avaliar_stjiris_resumo.py`
- `python3 novos_experimentos/resumo/destilacao/05_comparar_resumos.py`
- `python3 novos_experimentos/resumo/destilacao/06_inferencia_resumo_s5.py`
- `python3 novos_experimentos/resumo/destilacao/07_amostra_demo_colab.py`

Bibliotecas no mesmo workspace: `novos_experimentos/base_comum/protocolo.py`, `scripts_experimentos/_comum/hosts.py` e `scripts_experimentos/`.
