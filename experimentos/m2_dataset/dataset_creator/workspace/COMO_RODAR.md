# Marco 2 — deduplicação, currículo e massa de treino

Experimento `dataset_creator`. Copie esta pasta `workspace` para a máquina alvo.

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

Bibliotecas no mesmo workspace: `novos_experimentos/base_comum/protocolo.py`, `mlm.py`, `metricas.py`, `telemetria/` e `scripts_experimentos/`.

Documentação copiada em `docs/experimentos/`.
