# Cadeia de subamostras fiéis e buckets de treino

A massa deduplicada de **455.953** documentos (`adaptacao/corpus_dapt/corpus_deduplicado` / `dataset_creator/dapt_mlm_455953`, **139** tipos, **104.254** processos únicos) origina tanto as **cinco subamostragens estratificadas** (`250k`, `200k`, `150k`, `50k` e `25k` em `dataset_creator/dapt_mlm_*` — mantendo `139/139` tipos, distintas dos cortes exploratórios antigos de `80`/`55`/`50` tipos em `adaptacao/corpus_dapt/corpus_{150000,50000,25000}`) quanto os **oito buckets** de treinamento em `buckets_stj_mlm_adaptativo`. A massa parcial `corpos_125000` guarda apenas o campo `corpos.jsonl` sem `profiling_corpus.jsonl` completo e não integra este comparativo.

## Consistência da cadeia completa (`Total → Deduplicada → Subamostras`)

| Massa | Fator redução (vs Total) | Fator redução (vs Dedup) | Documentos | Tipos | Processos únicos | `TV_tipo` vs Dedup | `TV_tipo` vs Total | IEOT | Guiraud médio |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `corpus_total` | 1,00× | — | 1.041.566 | 147 | 114.168 | 0,232433 | 0,000000 | 0,6619 | 8,6573 |
| `corpus_deduplicado` | 2,28× | 1,00× | 455.953 | 139 | 104.254 | 0,000000 | 0,232433 | 0,7242 | 9,7388 |
| `corpus_250000` | 4,17× | 1,82× | 250.000 | 139 | 90.401 | **0,000169** | 0,232485 | 0,7244 | 9,7381 |
| `corpus_200000` | 5,21× | 2,28× | 200.000 | 139 | 83.760 | **0,000254** | 0,232505 | 0,7235 | 9,7362 |
| `corpus_150000` | 6,94× | 3,04× | 150.000 | 139 | 74.234 | **0,000403** | 0,232547 | 0,7231 | 9,7356 |
| `corpus_50000` | 20,83× | 9,12× | 50.000 | 139 | 37.812 | **0,001710** | 0,232951 | 0,7215 | 9,7260 |
| `corpus_25000` | 41,66× | 18,24× | 25.000 | 139 | 21.636 | **0,003850** | 0,233631 | 0,7189 | 9,7104 |

A preservação observada atinge tanto a proporção das classes (`TV_tipo <= 0,00385` em todas as escalas) quanto a cobertura de processos únicos: em `250k` e `150k` estão presentes **86,7%** (`90.401 / 104.254`) e **71,2%** (`74.234 / 104.254`) de todos os processos da massa deduplicada, evitando sobre-amostragem de um subconjunto pequeno de processos.

## Particionamento em buckets de treino

Os oito índices em `resumo_experimentos/base_comum/dataset_creator/buckets_stj_mlm_adaptativo/indices/buckets_treino/` (`bucket_000.jsonl` a `bucket_007.jsonl`) somam **433.242** linhas. O motor `_motor_buckets_dataset.py` isola splits por `processo_id` (vazamento zero entre treino e validação) e organiza *curriculum learning* com *packing* sem contaminação cruzada entre documentos (Liu et al., 2019; Krell et al., 2021; Portes et al., NeurIPS 2023).

| Bucket | Linhas | `TV_tipo` vs Dedup | Fácil (%) | Intermediário (%) | Difícil (%) |
|---|---:|---:|---:|---:|---:|
| `bucket_000` | 78.512 | **0,00075** | 44,3% | 30,4% | 25,3% |
| `bucket_001` | 78.494 | **0,00076** | 44,3% | 30,4% | 25,3% |
| `bucket_002` | 46.039 | **0,00085** | 27,1% | 35,0% | 37,9% |
| `bucket_003` | 46.038 | **0,00089** | 27,1% | 35,0% | 37,9% |
| `bucket_004` | 46.037 | **0,00088** | 27,1% | 35,0% | 37,9% |
| `bucket_005` | 46.039 | **0,00087** | 27,1% | 35,0% | 37,9% |
| `bucket_006` | 46.043 | **0,00091** | 27,1% | 35,0% | 37,9% |
| `bucket_007` | 46.040 | **0,00093** | 27,1% | 35,0% | 37,9% |

Tanto as subamostragens fiéis (`250k`, `200k` e `150k` com `TV` de **0,00017 a 0,00040**) quanto cada um dos oito buckets (`TV` de **0,00075 a 0,00093**) operam com fidelidade praticamente exata em `tipo_documento`. Nos buckets, a variação intencional restringe-se à dificuldade curricular: os dois primeiros concentram **44,3%** de exemplos fáceis para aquecimento, enquanto os seis seguintes elevam a parcela difícil para **37,9%**. A visualização interativa dessa comparação está em [comparacao_buckets.ipynb](comparacao_buckets.ipynb).
