# Marco 5 — Sumarização Executiva por Destilação (`destilacao`)

Curadoria CNJ-20 disjunta de `107k` pares (`secoes.corpo` -> resumo), pisos extrativo/zero-shot (`RES-01`/`RES-02`), fine-tuning LoRA BF16 no `maritaca-ai/S5-nano` (`RES-03`), contraponto `STJ-IRIS` (`RES-04`), comparativo pareado (`RES-05`) e inferência.

## Execução em ambiente isolado (`/workspace`)

```bash
cd /workspace
export TCC_REPO=/workspace
python3 -m pip install -r requirements.txt
```

## Comandos principais

```bash
python3 novos_experimentos/resumo/destilacao/01_preparar_dataset_resumo_cnj20.py --help
python3 novos_experimentos/resumo/destilacao/02_pisos_resumo.py --help
python3 novos_experimentos/resumo/destilacao/03_treinar_avaliar_s5_nano.py --help
python3 novos_experimentos/resumo/destilacao/04_treinar_avaliar_stjiris_resumo.py --help
python3 novos_experimentos/resumo/destilacao/05_comparar_resumos.py --help
```

## Documentos copiados nesta pasta

- [`viabilidade_dapt_slm.md`](viabilidade_dapt_slm.md)
