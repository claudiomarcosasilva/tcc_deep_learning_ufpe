# Marco 5 — resumo

Experimento `destilacao`. Copie esta pasta `workspace` para a máquina alvo.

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

- `python3 novos_experimentos/resumo/destilacao/01_preparar_dataset_resumo_cnj20.py`
- `python3 novos_experimentos/resumo/destilacao/02_pisos_resumo.py`
- `python3 novos_experimentos/resumo/destilacao/03_treinar_avaliar_s5_nano.py`
- `python3 novos_experimentos/resumo/destilacao/04_treinar_avaliar_stjiris_resumo.py`
- `python3 novos_experimentos/resumo/destilacao/05_comparar_resumos.py`
- `python3 novos_experimentos/resumo/destilacao/06_inferencia_resumo_s5.py`
- `python3 novos_experimentos/resumo/destilacao/07_amostra_demo_colab.py`

Bibliotecas no mesmo workspace: `novos_experimentos/base_comum/protocolo.py`, `mlm.py`, `metricas.py`, `telemetria/` e `scripts_experimentos/`.
