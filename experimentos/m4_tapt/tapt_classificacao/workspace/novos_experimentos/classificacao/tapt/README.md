# TAPT MLM para Classificação (`secoes.corpo`)

Módulo dedicado a gerar subamostras e buckets binários (`np.memmap`) para **Task-Adaptive Pretraining (TAPT)** com MLM + WWM (`15%`, sem NSP) antes do fine-tuning do classificador STJ IRIS.

## Scripts

- `misturador_tapt.py` — reduz qualquer `profiling_corpus.jsonl` de `dapt_mlm_<N>/` para `--limit` (padrão `50.000`), com teto de exemplares por `md5`, exclusão de validação/teste (`zero leakage`) e 5 estratégias:
  - `long_tail_equilibrada` *(padrão)*: temperatura $\alpha = 0.50$, piso de 1 doc por classe, teto `10` docs/`md5`.
  - `long_tail_extrema`: $\alpha = 0.35$, teto `3` docs/`md5`.
  - `documentos_longos_mista`: `50%` docs longos (`> 512` tokens) + `50%` curtos/médios, suavizados por $\alpha$.
  - `proporcional_fiel`: alocação proporcional exata via Método de Hamilton.
  - `hibrida_tapt_classificacao`: `40%` cauda longa + `30%` docs longos + `30%` proporcional.
- `dataset_creator_mlm.py` — consome `secoes.corpo` exclusivamente, empacota em **`doc_sentences`** estrito (1 documento por janela, `spans = [[0, len]]`) e trata peças `> 512` tokens com 3 estratégias (`cabeca_cauda`, `cabeca_cauda_mais_miolo`, `sliding_limitado`). Gera `.bin` + `.len` + `.spans` + `receita_manifesto.json` 100% compatíveis com `CorpusBuckets` (`novos_experimentos/base_comum/dapt_bert/nucleo.py`).

## Comandos Prontos

### 1. Só misturar no Demiurgo (sem `transformers`, sem ler `/datasets/`)

```bash
python3 novos_experimentos/classificacao/tapt/dataset_creator_mlm.py \
  --massa 250000 --limit 50000 \
  --estrategia-tapt long_tail_equilibrada \
  --labels-json resumo_experimentos/classificacao/template_250000/agressivo/rotulos/templates_labels.json \
  --saida resumo_experimentos/classificacao/tapt_stj_mlm \
  --apenas-misturar --confirmar
```

### 2. Gerar os buckets TAPT no Neuron (`vocab_stjiris`)

```bash
python3 novos_experimentos/classificacao/tapt/dataset_creator_mlm.py \
  --massa 250000 --limit 50000 \
  --tokenizador resumo_experimentos/base_comum/tokenizer/vocab_stjiris \
  --origem-jsons /datasets/dados_experimentos/json_deduplicado \
  --estrategia-tapt long_tail_equilibrada \
  --estrategia-doc-longo cabeca_cauda \
  --labels-json resumo_experimentos/classificacao/template_250000/agressivo/rotulos/templates_labels.json \
  --saida resumo_experimentos/classificacao/tapt_stj_mlm \
  --num-buckets 4 --max-length 512 --confirmar
```

*(Para evitar qualquer vazamento ao comparar com o classificador supervisionado, passe `--excluir-processos <split_val_teste.jsonl>` antes de gerar o TAPT.)*

### 3. Treinar TAPT sobre o `modelo_stj` pós-DAPT (Neuron)

```bash
python3 novos_experimentos/base_comum/dapt_bert/treinar_dapt_bert.py \
  --dataset resumo_experimentos/classificacao/tapt_stj_mlm \
  --modelo resumo_experimentos/base_comum/dapt_bert/modelo_stj \
  --saida resumo_experimentos/classificacao/tapt_stj_mlm/modelo_tapt \
  --epocas 1 --lr 1e-5 --prob-mascara 0.15 --executar
```
