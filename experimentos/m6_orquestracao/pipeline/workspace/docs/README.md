# Marco 6 — Orquestração dos 4 Micro-Modelos PJe (`pipeline`)

Pipeline integrado encadeando Segmentação (3-Estados + Viterbi Monotônico) -> Classificação (60 classes) -> NER (BIOES + Viterbi) -> Sumarização (`S5-nano` LoRA BF16).

## Execução em ambiente isolado (`/workspace`)

```bash
cd /workspace
export TCC_REPO=/workspace
python3 -m pip install -r requirements.txt
```

## Comandos principais

```bash
python3 novos_experimentos/pipeline_completo/01_pipeline_4_modelos_pje.py --help
```
