# Marco 3 — DAPT, artefato fundação

Experimento `dapt_bert`. Copie esta pasta `workspace` para a máquina alvo.

```bash
cd /workspace
export TCC_REPO=/workspace
export TCC_ACERVO=/datasets/dados_experimentos
export TCC_DEPOSITO=/volume/sdb1/tcc
git init -q && git add -A && git -c user.name=tcc -c user.email=tcc@local commit -qm "workspace"   # a telemetria grava o hash do commit
python3 -m pip install -r requirements.txt
```

`TCC_ACERVO` é a pasta de leitura (no Neuron, `/datasets/dados_experimentos`; no Demiurgo, o mesmo acervo montado). `TCC_DEPOSITO` é a pasta gravável (no Neuron, `/volume/sdb1/tcc` ou `/resumo_experimentos`). O jsonl de protocolo cai em `$TCC_DEPOSITO/m3_dapt/dapt_bert/`.

Documentação: [`documentacao/m3_dapt/dapt_bert/`](../../../../documentacao/m3_dapt/dapt_bert/).

Antes de rodar, veja [`INSUMOS.md`](INSUMOS.md).

## Comando

```bash
python3 novos_experimentos/base_comum/dapt_bert/treinar_dapt_bert.py \
  --modelo "$TCC_DEPOSITO/m2_vocabulario/tokenizer/vocab_stjiris" \
  --dataset "$TCC_DEPOSITO/m2_dataset/dataset_creator/cache_bert_mlm_dapt_adaptativa" \
  --saida "$TCC_DEPOSITO/m3_dapt/dapt_bert/modelo_stj"
```

## Scripts deste workspace

- `python3 novos_experimentos/base_comum/dapt_bert/treinar_dapt_bert.py`

Bibliotecas no mesmo workspace: `novos_experimentos/base_comum/protocolo.py`, `scripts_experimentos/_comum/hosts.py` e `scripts_experimentos/`.
