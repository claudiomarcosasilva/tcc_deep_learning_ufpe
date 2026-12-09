# Marco 5 — classificação

Experimento `familia`. Copie esta pasta `workspace` para a máquina alvo.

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

- `python3 novos_experimentos/classificacao/familia/01_baseline_maioria.py`
- `python3 novos_experimentos/classificacao/familia/02_finetune_familia.py`

Bibliotecas no mesmo workspace: `novos_experimentos/base_comum/protocolo.py`, `mlm.py`, `metricas.py`, `telemetria/` e `scripts_experimentos/`.

Documentação copiada em `docs/experimentos/`.
