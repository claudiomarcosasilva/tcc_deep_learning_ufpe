# Marco 6 — orquestração dos quatro motores

Experimento `pipeline`. Copie esta pasta `workspace` para a máquina alvo.

```bash
cd /workspace
export TCC_REPO=/workspace
export TCC_ACERVO=/datasets/dados_experimentos
export TCC_DEPOSITO=/volume/sdb1/tcc
git init -q && git add -A && git -c user.name=tcc -c user.email=tcc@local commit -qm "workspace"   # a telemetria grava o hash do commit
python3 -m pip install -r requirements.txt
```

`TCC_ACERVO` é a pasta de leitura (no Neuron, `/datasets/dados_experimentos`; no Demiurgo, o mesmo acervo montado). `TCC_DEPOSITO` é a pasta gravável (no Neuron, `/volume/sdb1/tcc` ou `/resumo_experimentos`). O jsonl de protocolo cai em `$TCC_DEPOSITO/m6_orquestracao/pipeline/`.

Documentação: [`documentacao/m6_orquestracao/pipeline/`](../../../../documentacao/m6_orquestracao/pipeline/).

Antes de rodar, veja [`INSUMOS.md`](INSUMOS.md).

## Comando

```bash
python3 novos_experimentos/pipeline_completo/01_pipeline_4_modelos_pje.py \
  --origem "$TCC_ACERVO/textos_limpos_total" \
  --deposito "$TCC_DEPOSITO" \
  --saida "$TCC_DEPOSITO/m6_orquestracao/pipeline/run_150k"
```

## Scripts deste workspace

- `python3 novos_experimentos/pipeline_completo/01_pipeline_4_modelos_pje.py`

Bibliotecas no mesmo workspace: `novos_experimentos/base_comum/protocolo.py`, `scripts_experimentos/_comum/hosts.py` e `scripts_experimentos/`.
