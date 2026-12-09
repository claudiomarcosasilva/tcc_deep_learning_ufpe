# Insumos — `m5_segmentacao/finetune`

## Variáveis

| variável | papel | neste experimento |
|---|---|---|
| `TCC_ACERVO` | leitura. Exemplo no Neuron: `/datasets/dados_experimentos`. | subpasta: nenhuma (lê buckets em m5_segmentacao/dataset_cnj20) |
| `TCC_DEPOSITO` | gravação em `<fase>/<experimento>/`. Exemplo no Neuron: `/volume/sdb1/tcc` ou `/resumo_experimentos`. | `m5_segmentacao/finetune` |

Sem `TCC_ACERVO` ou `TCC_DEPOSITO`, o script de dado encerra nomeando a variável que falta.

O código deste workspace roda isolado. Para chegar aos números originais, estes insumos precisam existir na máquina alvo. Caminhos com `$TCC_REPO` são relativos à raiz deste workspace. Para usar outro lugar, passe o argumento indicado.

| Insumo | Quem produz | Argumento |
|---|---|---|
| Buckets `resumo_experimentos/segmentacao/buckets_cnj20/<modelo>` | `m5_segmentacao/dataset_cnj20` | `--buckets` |
| Modelos DAPT | `m3_dapt/dapt_bert` | `--modelo` |

## Resultado original para conferir

- [`estatisticas/m5_segmentacao/finetune/`](../../../../estatisticas/m5_segmentacao/finetune/)
- Semente padrão dos scripts: `42`. A telemetria grava hardware, versões e hash do commit em cada corrida.

## Ordem entre experimentos

`m2_vocabulario/tokenizer` → `m2_dataset/dataset_creator` → `m3_dapt/dapt_bert` → `m4_tapt/tapt_classificacao` → `m5_*` (datasets, depois finetune) → `m6_orquestracao/pipeline`. Cada workspace roda sozinho se os insumos acima já existirem.
