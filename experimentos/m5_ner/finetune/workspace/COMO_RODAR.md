# Marco 5 — NER

Experimento `finetune`. Copie esta pasta `workspace` para a máquina alvo.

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

- `python3 novos_experimentos/ner/01_amostra_demo_ner_colab.py`
- `python3 novos_experimentos/ner/finetune/01_reorganizar_bioes_cnj20.py`
- `python3 novos_experimentos/ner/finetune/02_finetune_bertimbau.py`
- `python3 novos_experimentos/ner/finetune/03_finetune_stj_iris.py`
- `python3 novos_experimentos/ner/finetune/04_finetune_pos_dapt.py`
- `python3 novos_experimentos/ner/finetune/05_ablacao_roberta.py`
- `python3 novos_experimentos/ner/finetune/06_treinar_avaliar_ner_bioes.py`

Bibliotecas no mesmo workspace: `novos_experimentos/base_comum/protocolo.py`, `mlm.py`, `metricas.py`, `telemetria/` e `scripts_experimentos/`.

Documentação copiada em `docs/experimentos/`.
