# Tratamento de dados da entrega final

Partição do marco **M2**. Acompanha toda a cadeia de redução e preservação da massa jurídica desde o texto limpo integral (`textos_limpos_total`) e a origem completa ([corpus_total](sumarios/jsonl_corpus_total.json), **1.041.566** documentos, **147** tipos) até a massa deduplicada ([corpus_deduplicado](sumarios/jsonl_corpus_deduplicado.json) / `dapt_mlm_455953`, **455.953** documentos, **139** tipos, fator de redução **2,28×**), as **cinco subamostragens estratificadas** em diferentes fatores de redução (**250k, 200k, 150k, 50k e 25k**, redução de **1,82×** a **18,24×** sobre a deduplicada e **4,17×** a **41,66×** sobre a origem) e os **oito buckets** de treinamento.

Snapshot dos agregados: **2026-12-01**, gerado a partir das massas oficiais em `adaptacao/corpus_dapt/{corpus_total,corpus_deduplicado}` e `dataset_creator/dapt_mlm_{250000,200000,150000,50000,25000}` via `subamostrar_massa_fiel.py` (com leitura integral de `textos_limpos_total`, `faltantes = 0`).

## Relatórios e cadernos

| Arquivo | Escopo |
|---|---|
| [relatorio_distribuicao.md](relatorio_distribuicao.md) | Distribuição original (`corpus_total`), efeito da deduplicação (`455.953`), comparação conjunta das **7 massas lado a lado** e graus de riqueza textual (`indice_riqueza`, `Guiraud`, `comprimento`, `IEOT`, `DIUJ`) |
| [relatorio_deduplicacao.md](relatorio_deduplicacao.md) | Passos Drain + TF-IDF (`corpus_total` → `corpus_deduplicado`), protocolo de subamostragem fiel e comparação das subamostras **contra a deduplicada e entre si** (`250k ↔ 200k ↔ 150k ↔ 50k ↔ 25k`) |
| [relatorio_divisao_buckets.md](relatorio_divisao_buckets.md) | Consistência conjunta da cadeia (`Total` → `Deduplicada` → `250k..25k`) frente aos **8 buckets** de treinamento (`433.242` linhas) |
| [comparacao_massas.ipynb](comparacao_massas.ipynb) | Caderno interativo (Plotly): **barras sobrepostas das 7 massas em cores diversas**, projeções com dropdown, dispersão contrastiva log-log, desvios relativos, *Bubble Chart* de riqueza textual, matriz `7×7` de TV e coordenadas paralelas |
| [comparacao_buckets.ipynb](comparacao_buckets.ipynb) | Caderno interativo (Plotly): TV dos 8 buckets vs subamostras fiéis, barras sobrepostas em cores diversas, *Bubble Chart* contrastivo de desvios tipo × bucket, *curriculum* e `score_dificuldade` |

## Sumários e scripts reprodutíveis

| Arquivo | Conteúdo |
|---|---|
| [sumarios/comparacao_agregados.json](sumarios/comparacao_agregados.json) | Fatias por tipo, TV em **22** pares (original, deduplicada e subamostras entre si) e métricas BERT/TF-IDF (`scripts/01_sumarizar_agregados.py`) |
| [sumarios/comparacao_agregados_improved.json](sumarios/comparacao_agregados_improved.json) | Índice de riqueza textual por tipo e **21** projeções proporcionais (`scripts/04_comparacao_agregados_improved.py`) |
| [sumarios/comparacao_multidimensional.json](sumarios/comparacao_multidimensional.json) | Resumo das **7 massas**, matriz `7×7` de TV (`tipo`, `tokens`, `temperatura`, `dificuldade`) e **16** transições entre escalas (`scripts/05_comparar_multidimensional.py`) |
| [sumarios/jsonl_corpus_total.json](sumarios/jsonl_corpus_total.json) | Varredura linha a linha da distribuição completa (`1.041.566` docs, 147 tipos) |
| [sumarios/jsonl_corpus_1042000.json](sumarios/jsonl_corpus_1042000.json) | Varredura do schema legado equivalente (`1.041.566` docs, `TV = 0,0000` vs `corpus_total`) |
| [sumarios/jsonl_corpus_deduplicado.json](sumarios/jsonl_corpus_deduplicado.json) | Varredura linha a linha da massa deduplicada (`455.953` docs, 139 tipos; equivalente a `dapt_mlm_455953`) |
| `sumarios/jsonl_corpus_{250000,200000,150000,50000,25000}.json` | Varreduras das 5 subamostras em diferentes fatores de redução (`139/139` tipos preservados) |
| [sumarios/buckets_treino.json](sumarios/buckets_treino.json) | Auditoria dos 8 buckets em `buckets_stj_mlm_adaptativo` (`433.242` linhas) |

## Reprodução dos sumários

Regenerar todos os sumários leves desta pasta localmente (< 1 s, sem ler JSONL bruto):

```bash
python3 docs/relatorio_entrega_final/tratamento_dados/scripts/01_sumarizar_agregados.py
python3 docs/relatorio_entrega_final/tratamento_dados/scripts/04_comparacao_agregados_improved.py
python3 docs/relatorio_entrega_final/tratamento_dados/scripts/05_comparar_multidimensional.py
```

Gerar nova subamostra fiel no Neuron a partir da massa deduplicada (`profiling_corpus.jsonl`):

```bash
python3 novos_experimentos/base_comum/dataset_creator/subamostrar_massa_fiel.py subamostrar \
  --tamanho 200000 \
  --textos-limpos /datasets/dados_experimentos/textos_limpos_total \
  --saida resumo_experimentos/base_comum/dataset_creator/dapt_mlm_200000
```
