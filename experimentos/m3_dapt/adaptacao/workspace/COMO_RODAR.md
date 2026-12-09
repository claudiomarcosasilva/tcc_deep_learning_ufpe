# Marco 3 — DAPT, artefato fundação

Experimento `adaptacao`. Copie esta pasta `workspace` para a máquina alvo.

```bash
cd /workspace
export TCC_REPO=/workspace
export TCC_ACERVO=/datasets/dados_experimentos
export TCC_DEPOSITO=/volume/sdb1/tcc
git init -q && git add -A && git -c user.name=tcc -c user.email=tcc@local commit -qm "workspace"   # a telemetria grava o hash do commit
python3 -m pip install -r requirements.txt
```

`TCC_ACERVO` é a pasta de leitura (no Neuron, `/datasets/dados_experimentos`; no Demiurgo, o mesmo acervo montado). `TCC_DEPOSITO` é a pasta gravável (no Neuron, `/volume/sdb1/tcc` ou `/resumo_experimentos`). O jsonl de protocolo cai em `$TCC_DEPOSITO/m3_dapt/adaptacao/`.

Documentação: [`documentacao/m3_dapt/adaptacao/`](../../../../documentacao/m3_dapt/adaptacao/).

Antes de rodar, veja [`INSUMOS.md`](INSUMOS.md).

## Comando

```bash
python3 novos_experimentos/base_comum/adaptacao/08_amostra_corpos.py \
  --origem "$TCC_ACERVO/segmentados/json" \
  --saida "$TCC_DEPOSITO/m3_dapt/adaptacao/corpos_125000"
```

## Scripts deste workspace

- `python3 novos_experimentos/base_comum/adaptacao/05_dapt_mlm.py`
- `python3 novos_experimentos/base_comum/adaptacao/06_tapt_mlm.py`
- `python3 novos_experimentos/base_comum/adaptacao/07_pretreino_causal_qwen.py`
- `python3 novos_experimentos/base_comum/adaptacao/08_amostra_corpos.py`
- `python3 novos_experimentos/base_comum/adaptacao/09_montar_corpus_tapt.py`
- `python3 novos_experimentos/base_comum/adaptacao/10_perfil_corpus.py`

Bibliotecas no mesmo workspace: `novos_experimentos/base_comum/protocolo.py`, `scripts_experimentos/_comum/hosts.py` e `scripts_experimentos/`.
