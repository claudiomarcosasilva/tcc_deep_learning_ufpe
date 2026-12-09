# Insumos — `m3_dapt/dapt_s5_clm`

## Variáveis

| variável | papel | neste experimento |
|---|---|---|
| `TCC_ACERVO` | leitura. Exemplo no Neuron: `/datasets/dados_experimentos`. | subpasta: nenhuma (lê o depósito de m2_dataset/dataset_creator) |
| `TCC_DEPOSITO` | gravação em `<fase>/<experimento>/`. Exemplo no Neuron: `/volume/sdb1/tcc` ou `/resumo_experimentos`. | `m3_dapt/dapt_s5_clm` |

Sem `TCC_ACERVO` ou `TCC_DEPOSITO`, o script de dado encerra nomeando a variável que falta.

O código deste workspace roda isolado. Para chegar aos números originais, estes insumos precisam existir na máquina alvo. Caminhos com `$TCC_REPO` são relativos à raiz deste workspace. Para usar outro lugar, passe o argumento indicado.

| Insumo | Quem produz | Argumento |
|---|---|---|
| Buckets `buckets_s5_clm_4k` | `m2_dataset/dataset_creator` (`dataset_creator_qwen_clm.py`) | `--dataset` |
| `maritaca-ai/S5-nano` (pesos e tokenizador) | Hugging Face | `--modelo`, `--tokenizador` |

## Resultado original para conferir

- Nenhum: este experimento não tem corrida depositada em `resumo_experimentos/` (ver `estatisticas/CONSOLIDADO.md`).
- Semente padrão dos scripts: `42`. A telemetria grava hardware, versões e hash do commit em cada corrida.

## Ordem entre experimentos

`m2_vocabulario/tokenizer` → `m2_dataset/dataset_creator` → `m3_dapt/dapt_bert` → `m4_tapt/tapt_classificacao` → `m5_*` (datasets, depois finetune) → `m6_orquestracao/pipeline`. Cada workspace roda sozinho se os insumos acima já existirem.
