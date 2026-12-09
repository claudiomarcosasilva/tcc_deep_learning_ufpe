# Marco 3 — DAPT, artefato fundação

Experimento `adaptacao`. Copie esta pasta `workspace` para a máquina alvo.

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

- `python3 novos_experimentos/base_comum/adaptacao/05_dapt_mlm.py`
- `python3 novos_experimentos/base_comum/adaptacao/06_tapt_mlm.py`
- `python3 novos_experimentos/base_comum/adaptacao/07_pretreino_causal_qwen.py`
- `python3 novos_experimentos/base_comum/adaptacao/08_amostra_corpos.py`
- `python3 novos_experimentos/base_comum/adaptacao/09_montar_corpus_tapt.py`
- `python3 novos_experimentos/base_comum/adaptacao/10_perfil_corpus.py`

Bibliotecas no mesmo workspace: `novos_experimentos/base_comum/protocolo.py`, `mlm.py`, `metricas.py`, `telemetria/` e `scripts_experimentos/`.

Documentação copiada em `docs/experimentos/`.
