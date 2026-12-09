# Marco 2 — vocabulário cased e fertilidade

Experimento `tokenizer`. Copie esta pasta `workspace` para a máquina alvo.

```bash
cd /workspace
export TCC_REPO=/workspace
git init -q && git add -A && git -c user.name=tcc -c user.email=tcc@local commit -qm "workspace"   # a telemetria grava o hash do commit
python3 -m pip install -r requirements.txt
```

O `protocolo.py` desta pasta usa `TCC_REPO` como raiz. O retorno jsonl cai em
`$TCC_REPO/resumo_experimentos/<categoria>/<experimento>/`.
Corpus, bucket e checkpoint ficam na máquina de treino. Passe o caminho com o argumento do script.

Antes de rodar, veja [`INSUMOS.md`](INSUMOS.md): modelos, buckets e acervo que este experimento lê.

Comandos deste experimento:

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

Bibliotecas no mesmo workspace: `novos_experimentos/base_comum/protocolo.py`, `mlm.py`, `metricas.py`, `telemetria/` e `scripts_experimentos/`.

Documentação copiada em `docs/experimentos/`.
