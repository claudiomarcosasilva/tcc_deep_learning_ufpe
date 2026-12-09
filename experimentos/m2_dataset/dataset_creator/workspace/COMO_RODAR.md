# Marco 2 — deduplicação, currículo e massa de treino

Experimento `dataset_creator`. Copie esta pasta `workspace` para a máquina alvo.

```bash
cd /workspace
export TCC_REPO=/workspace
export TCC_ACERVO=/datasets/dados_experimentos
export TCC_DEPOSITO=/volume/sdb1/tcc
git init -q && git add -A && git -c user.name=tcc -c user.email=tcc@local commit -qm "workspace"   # a telemetria grava o hash do commit
python3 -m pip install -r requirements.txt
```

`TCC_ACERVO` é a pasta de leitura (no Neuron, `/datasets/dados_experimentos`; no Demiurgo, o mesmo acervo montado). `TCC_DEPOSITO` é a pasta gravável (no Neuron, `/volume/sdb1/tcc` ou `/resumo_experimentos`). O jsonl de protocolo cai em `$TCC_DEPOSITO/m2_dataset/dataset_creator/`.

Documentação: [`documentacao/m2_dataset/dataset_creator/`](../../../../documentacao/m2_dataset/dataset_creator/).

Antes de rodar, veja [`INSUMOS.md`](INSUMOS.md).

## Comando

```bash
python3 novos_experimentos/base_comum/dataset_creator/subamostrar_massa_fiel.py subamostrar \
  --tamanho 20000 \
  --origem "$TCC_ACERVO/segmentados/json" \
  --deposito "$TCC_DEPOSITO/m3_dapt/adaptacao/corpus_dapt/corpus_deduplicado" \
  --saida "$TCC_DEPOSITO/m2_dataset/dataset_creator"
```

## Scripts deste workspace

- `python3 novos_experimentos/base_comum/dataset_creator/03.1_profiling_corpus.py`
- `python3 novos_experimentos/base_comum/dataset_creator/03_profiling_corpus.py`
- `python3 novos_experimentos/base_comum/dataset_creator/04_amostra_estratificada.py`
- `python3 novos_experimentos/base_comum/dataset_creator/05_montar_dataset.py`
- `python3 novos_experimentos/base_comum/dataset_creator/06_deduplicacao_tfidf_template.py`
- `python3 novos_experimentos/base_comum/dataset_creator/amostrar_round_robin.py`
- `python3 novos_experimentos/base_comum/dataset_creator/dataset_creator_bert_cls.py`
- `python3 novos_experimentos/base_comum/dataset_creator/dataset_creator_bert_mlm.py`
- `python3 novos_experimentos/base_comum/dataset_creator/dataset_creator_bert_ner.py`
- `python3 novos_experimentos/base_comum/dataset_creator/dataset_creator_causal.py`
- `python3 novos_experimentos/base_comum/dataset_creator/dataset_creator_qwen_clm.py`
- `python3 novos_experimentos/base_comum/dataset_creator/exportar_corpus_txt.py`
- `python3 novos_experimentos/base_comum/dataset_creator/reduz_profiling.py`
- `python3 novos_experimentos/base_comum/dataset_creator/reduz_profiling_relatorio.py`
- `python3 novos_experimentos/base_comum/dataset_creator/subamostrar_massa_fiel.py`

Bibliotecas no mesmo workspace: `novos_experimentos/base_comum/protocolo.py`, `scripts_experimentos/_comum/hosts.py` e `scripts_experimentos/`.
