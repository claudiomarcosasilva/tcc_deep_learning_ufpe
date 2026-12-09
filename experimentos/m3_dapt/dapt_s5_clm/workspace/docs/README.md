# Marco 3 — DAPT / CLM S5-nano (`dapt_s5_clm`)

Adaptação causal (CLM) e estudo de viabilidade do modelo `maritaca-ai/S5-nano` (Qwen3.5-4B híbrido Attention + Gated DeltaNet) em BF16.

## Execução em ambiente isolado (`/workspace`)

```bash
cd /workspace
export TCC_REPO=/workspace
python3 -m pip install -r requirements.txt
```

## Comandos principais

```bash
python3 novos_experimentos/base_comum/dapt_s5_clm/treinar_dapt_s5_clm.py --help
```

## Documentos copiados nesta pasta

- [`viabilidade_dapt_slm.md`](viabilidade_dapt_slm.md)
