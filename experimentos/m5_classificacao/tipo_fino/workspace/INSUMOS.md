# Insumos — `m5_classificacao/tipo_fino`

## Variáveis

| variável | papel | neste experimento |
|---|---|---|
| `TCC_ACERVO` | leitura. Exemplo no Neuron: `/datasets/dados_experimentos`. | subpasta: json_deduplicado |
| `TCC_DEPOSITO` | gravação em `<fase>/<experimento>/`. Exemplo no Neuron: `/volume/sdb1/tcc` ou `/resumo_experimentos`. | `m5_classificacao/tipo_fino` |

Sem `TCC_ACERVO` ou `TCC_DEPOSITO`, o script de dado encerra nomeando a variável que falta.

O código deste workspace roda isolado. Para chegar aos números originais, estes insumos precisam existir na máquina alvo. Caminhos com `$TCC_REPO` são relativos à raiz deste workspace. Para usar outro lugar, passe o argumento indicado.

| Insumo | Quem produz | Argumento |
|---|---|---|
| Buckets `resumo_experimentos/classificacao/tipo_fino/cls_buckets/<modelo>` | `m5_classificacao/preparacao` (`dataset_creator_bert_cls.py`) | `--buckets` |
| Modelo `stjiris_tapt` | `m4_tapt/tapt_classificacao` | `--modelo` |
| Modelos `stjiris_dapt` / `bertimbau_dapt` / desotimizado | `m3_dapt/dapt_bert` | `--modelo` |
| Splits `taxonomia_v1` e `json_deduplicado` | `m5_classificacao/preparacao` e acervo | `--splits-dir`, `--origem-jsons` |

## Resultado original para conferir

- [`estatisticas/m5_classificacao/tipo_fino/`](../../../../estatisticas/m5_classificacao/tipo_fino/)
- Semente padrão dos scripts: `42`. A telemetria grava hardware, versões e hash do commit em cada corrida.

## Ordem entre experimentos

`m2_vocabulario/tokenizer` → `m2_dataset/dataset_creator` → `m3_dapt/dapt_bert` → `m4_tapt/tapt_classificacao` → `m5_*` (datasets, depois finetune) → `m6_orquestracao/pipeline`. Cada workspace roda sozinho se os insumos acima já existirem.
