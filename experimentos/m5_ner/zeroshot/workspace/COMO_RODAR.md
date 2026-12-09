# Marco 5 — NER

Experimento `zeroshot`. Copie esta pasta `workspace` para a máquina alvo.

```bash
cd /workspace
export TCC_REPO=/workspace
export TCC_ACERVO=/datasets/dados_experimentos
export TCC_DEPOSITO=/volume/sdb1/tcc
git init -q && git add -A && git -c user.name=tcc -c user.email=tcc@local commit -qm "workspace"   # a telemetria grava o hash do commit
python3 -m pip install -r requirements.txt
```

`TCC_ACERVO` é a pasta de leitura (no Neuron, `/datasets/dados_experimentos`; no Demiurgo, o mesmo acervo montado). `TCC_DEPOSITO` é a pasta gravável (no Neuron, `/volume/sdb1/tcc` ou `/resumo_experimentos`). O jsonl de protocolo cai em `$TCC_DEPOSITO/m5_ner/zeroshot/`.

Documentação: [`documentacao/m5_ner/zeroshot/`](../../../../documentacao/m5_ner/zeroshot/).

Antes de rodar, veja [`INSUMOS.md`](INSUMOS.md).

## Comando

```bash
python3 novos_experimentos/ner/zeroshot/02_zeroshot_legal_bert.py \
  --entrada "$TCC_ACERVO/ner/bioes/base_test.jsonl" \
  --saida "$TCC_DEPOSITO/m5_ner/zeroshot" \
  --servidor neuron \
  --conferir
```

## Scripts deste workspace

- `python3 novos_experimentos/ner/zeroshot/01_zeroshot_lener.py`
- `python3 novos_experimentos/ner/zeroshot/02.1_zeroshot_legal_bert.py`
- `python3 novos_experimentos/ner/zeroshot/02_zeroshot_legal_bert.py`
- `python3 novos_experimentos/ner/zeroshot/03_realinhar_mencao.py`

Bibliotecas no mesmo workspace: `novos_experimentos/base_comum/protocolo.py`, `scripts_experimentos/_comum/hosts.py` e `scripts_experimentos/`.
