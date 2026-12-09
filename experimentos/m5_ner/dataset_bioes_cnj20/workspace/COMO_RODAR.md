# Marco 5 — NER

Experimento `dataset_bioes_cnj20`. Copie esta pasta `workspace` para a máquina alvo.

```bash
cd /workspace
export TCC_REPO=/workspace
export TCC_ACERVO=/datasets/dados_experimentos
export TCC_DEPOSITO=/volume/sdb1/tcc
git init -q && git add -A && git -c user.name=tcc -c user.email=tcc@local commit -qm "workspace"   # a telemetria grava o hash do commit
python3 -m pip install -r requirements.txt
```

`TCC_ACERVO` é a pasta de leitura (no Neuron, `/datasets/dados_experimentos`; no Demiurgo, o mesmo acervo montado). `TCC_DEPOSITO` é a pasta gravável (no Neuron, `/volume/sdb1/tcc` ou `/resumo_experimentos`). O jsonl de protocolo cai em `$TCC_DEPOSITO/m5_ner/dataset_bioes_cnj20/`.

Documentação: [`documentacao/m5_ner/dataset_bioes_cnj20/`](../../../../documentacao/m5_ner/dataset_bioes_cnj20/).

Antes de rodar, veja [`INSUMOS.md`](INSUMOS.md).

## Comando

```bash
python3 novos_experimentos/ner/finetune/01_reorganizar_bioes_cnj20.py \
  --origem "$TCC_ACERVO/ner/bioes" \
  --deposito "$TCC_DEPOSITO/m3_dapt/adaptacao/corpus_dapt" \
  --saida "$TCC_DEPOSITO/m5_ner/dataset_bioes_cnj20"
```

## Scripts deste workspace

- `python3 novos_experimentos/ner/finetune/01_reorganizar_bioes_cnj20.py`

Bibliotecas no mesmo workspace: `novos_experimentos/base_comum/protocolo.py`, `scripts_experimentos/_comum/hosts.py` e `scripts_experimentos/`.
