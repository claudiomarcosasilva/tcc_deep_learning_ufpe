# Insumos — `m5_classificacao/prospecta_api`

O código deste workspace roda isolado. Para chegar aos números originais, estes insumos precisam existir na máquina alvo. Caminhos com `$TCC_REPO` são relativos à raiz deste workspace. Para usar outro lugar, passe o argumento indicado.

| Insumo | Quem produz | Argumento |
|---|---|---|
| `template_<N>/(base|agressivo)/templates_input.json` | `m5_classificacao/preparacao` | `--massa`, `--taxonomia-dir` |
| Chave da API LLM em `RUNCRATE_API_KEY` | Variável de ambiente; nunca no código | `--base-url` |

## Resultado original para conferir

- [`transf_estatisticas/m5_classificacao/prospecta_api/`](../../../../transf_estatisticas/m5_classificacao/prospecta_api/)
- Semente padrão dos scripts: `42`. A telemetria grava hardware, versões e hash do commit em cada corrida.

## Ordem entre experimentos

`m2_vocabulario/tokenizer` → `m2_dataset/dataset_creator` → `m3_dapt/dapt_bert` → `m4_tapt/tapt_classificacao` → `m5_*` (datasets, depois finetune) → `m6_orquestracao/pipeline`. Cada workspace roda sozinho se os insumos acima já existirem.
