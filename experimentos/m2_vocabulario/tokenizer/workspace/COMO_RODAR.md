# Marco 2 — vocabulário cased e fertilidade

Experimento `tokenizer`. Copie esta pasta `workspace` para a máquina alvo.

```bash
cd /workspace
export TCC_REPO=/workspace
export TCC_ACERVO=/datasets/dados_experimentos
export TCC_DEPOSITO=/volume/sdb1/tcc
git init -q && git add -A && git -c user.name=tcc -c user.email=tcc@local commit -qm "workspace"   # a telemetria grava o hash do commit
python3 -m pip install -r requirements.txt
```

`TCC_ACERVO` é a pasta de leitura (no Neuron, `/datasets/dados_experimentos`; no Demiurgo, o mesmo acervo montado). `TCC_DEPOSITO` é a pasta gravável (no Neuron, `/volume/sdb1/tcc` ou `/resumo_experimentos`). O jsonl de protocolo cai em `$TCC_DEPOSITO/m2_vocabulario/tokenizer/`.

Documentação: [`documentacao/m2_vocabulario/tokenizer/`](../../../../documentacao/m2_vocabulario/tokenizer/).

Antes de rodar, veja [`INSUMOS.md`](INSUMOS.md).

## Comando

```bash
python3 novos_experimentos/base_comum/tokenizer/01.5_preparacao_corpus_profiling.py \
  --origem "$TCC_ACERVO/segmentados/json" \
  --saida "$TCC_DEPOSITO/m2_vocabulario/tokenizer/corpus_secoes"
```

## Scripts deste workspace

- `python3 novos_experimentos/base_comum/tokenizer/01.5_preparacao_corpus_profiling.py`
- `python3 novos_experimentos/base_comum/tokenizer/01.6_filtrar_corpus.py`
- `python3 novos_experimentos/base_comum/tokenizer/01_fertilidade_tokenizers.py`
- `python3 novos_experimentos/base_comum/tokenizer/02_candidatos_vocabulario.py`
- `python3 novos_experimentos/base_comum/tokenizer/03_estender_vocabulario.py`
- `python3 novos_experimentos/base_comum/tokenizer/09_treinar_wordpiece.py`
- `python3 novos_experimentos/base_comum/tokenizer/10_transferir_embeddings.py`
- `python3 novos_experimentos/base_comum/tokenizer/11_fertilidade_bpe_qwen.py`
- `python3 novos_experimentos/base_comum/tokenizer/12_fertilidade_bpe_roberta.py`
- `python3 novos_experimentos/base_comum/tokenizer/13_acrescentar_bpe_qwen.py`
- `python3 novos_experimentos/base_comum/tokenizer/14_acrescentar_bpe_roberta.py`
- `python3 novos_experimentos/base_comum/tokenizer/15_diferenca_vocab.py`

Bibliotecas no mesmo workspace: `novos_experimentos/base_comum/protocolo.py`, `scripts_experimentos/_comum/hosts.py` e `scripts_experimentos/`.
