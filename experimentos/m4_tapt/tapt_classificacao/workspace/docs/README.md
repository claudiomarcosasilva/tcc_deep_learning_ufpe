# Marco 4 — TAPT MLM para Classificação (`tapt_classificacao`)

Preparação de corpus MLM focado na tarefa (`secoes.corpo`, zero leakage de validação/teste), mistura adaptativa e treino TAPT em BERT-large.

## Execução em ambiente isolado (`/workspace`)

```bash
cd /workspace
export TCC_REPO=/workspace
python3 -m pip install -r requirements.txt
```

## Comandos principais

```bash
python3 novos_experimentos/classificacao/tapt/dataset_creator_mlm.py --help
python3 novos_experimentos/classificacao/tapt/treinar_tapt_bert.py --help
```

## Documentos copiados nesta pasta

- [`README.md`](README.md)
- [`FLUXO_TAPT.md`](FLUXO_TAPT.md)
