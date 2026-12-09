# Insumos — `m5_resumo/prata`

## Variáveis

| variável | papel | neste experimento |
|---|---|---|
| `TCC_ACERVO` | leitura. Exemplo no Neuron: `/datasets/dados_experimentos`. | subpasta: segmentados/json |
| `TCC_DEPOSITO` | gravação em `<fase>/<experimento>/`. Exemplo no Neuron: `/volume/sdb1/tcc` ou `/resumo_experimentos`. | `m5_resumo/prata` |

Sem `TCC_ACERVO` ou `TCC_DEPOSITO`, o script de dado encerra nomeando a variável que falta.

O código deste workspace roda isolado. Para chegar aos números originais, estes insumos precisam existir na máquina alvo. Caminhos com `$TCC_REPO` são relativos à raiz deste workspace. Para usar outro lugar, passe o argumento indicado.

| Insumo | Quem produz | Argumento |
|---|---|---|
| JSONL de pares texto/ementa prata | Trilha legada | `--entrada` |
| `Qwen/Qwen2.5-1.5B-Instruct` / `Qwen/Qwen2.5-3B-Instruct` em 4 bits | Hugging Face | `PONTO['modelo']` |

## Resultado original para conferir

- Nenhum: este experimento não tem corrida depositada em `resumo_experimentos/` (ver `estatisticas/CONSOLIDADO.md`).
- Semente padrão dos scripts: `42`. A telemetria grava hardware, versões e hash do commit em cada corrida.

## Ordem entre experimentos

`m2_vocabulario/tokenizer` → `m2_dataset/dataset_creator` → `m3_dapt/dapt_bert` → `m4_tapt/tapt_classificacao` → `m5_*` (datasets, depois finetune) → `m6_orquestracao/pipeline`. Cada workspace roda sozinho se os insumos acima já existirem.
