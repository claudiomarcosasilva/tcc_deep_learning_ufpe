# Insumos — `m5_classificacao/tipo_fino`

O código deste workspace roda isolado. Para chegar aos números originais, estes insumos precisam existir na máquina alvo. Caminhos com `$TCC_REPO` são relativos à raiz deste workspace. Para usar outro lugar, passe o argumento indicado.

| Insumo | Quem produz | Argumento |
|---|---|---|
| Buckets `resumo_experimentos/classificacao/tipo_fino/cls_buckets/<modelo>` | `m5_classificacao/preparacao` (`dataset_creator_bert_cls.py`) | `--buckets` |
| Modelo `stjiris_tapt` | `m4_tapt/tapt_classificacao` | `--modelo` |
| Modelos `stjiris_dapt` / `bertimbau_dapt` / desotimizado | `m3_dapt/dapt_bert` | `--modelo` |
| Splits `taxonomia_v1` e `json_deduplicado` | `m5_classificacao/preparacao` e acervo | `--splits-dir`, `--origem-jsons` |

## Resultado original para conferir

- [`transf_estatisticas/m5_classificacao/tipo_fino/`](../../../../transf_estatisticas/m5_classificacao/tipo_fino/)
- Semente padrão dos scripts: `42`. A telemetria grava hardware, versões e hash do commit em cada corrida.

## Ordem entre experimentos

`m2_vocabulario/tokenizer` → `m2_dataset/dataset_creator` → `m3_dapt/dapt_bert` → `m4_tapt/tapt_classificacao` → `m5_*` (datasets, depois finetune) → `m6_orquestracao/pipeline`. Cada workspace roda sozinho se os insumos acima já existirem.
