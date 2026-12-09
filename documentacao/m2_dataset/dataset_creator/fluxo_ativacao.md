> Registro original da ordem de execução no servidor `192.168.15.15`. Para rodar de forma autônoma, use [`COMO_RODAR.md`](../../../transf_experimentos/m2_dataset/dataset_creator/workspace/COMO_RODAR.md) do workspace.

# Fluxo de ativação — dataset_creator

## Ambiente

Este fluxo não treina e não pede GPU. Antes de gravar, confira o checkout em `/srv/refator/trabalho_tcc_deep`, o espaço livre no depósito e a existência do perfil que o passo vai ler. Não liste `segmentados/json`. Não grave em `dados_experimentos/`, `/datasets` nem `/volume/sdb2`.

A varredura do acervo e a montagem acima de 20.000 documentos ficam no `192.168.15.15`. No Demiurgo cabe a sonda, com `--limite` até 20.000 ou com `profiling_corpus_mini.jsonl`.

O perfil que os quatro corpora leram é:

`/srv/refator/trabalho_tcc_deep/resumo_experimentos/base_comum/adaptacao/corpus_dapt/corpus_deduplicado/profiling_corpus.jsonl`

O depósito escrito pelo montador é:

`/srv/refator/trabalho_tcc_deep/resumo_experimentos/base_comum/dataset_creator/`

No fim de uma corrida que chame `gravar()`:

```bash
python3 novos_experimentos/base_comum/atualizar_acompanhamento.py
```

## Ordem

Um fator por passo. A deduplicação, os buckets MLM e o treino BERT entram depois do CPT em texto. O treino em si está em `docs/experimentos/base_comum/dapt_bert/fluxo_ativacao.md`.

### 1. Profiling lexical — experimento 01

BC-16. Palavras com mais de 3 letras. Corpo pesa 1. Cabeçalho e assinatura pesam 0,5. A temperatura da classe usa a frequência, a riqueza de Guiraud e `ln(1 + mediana)`.

```bash
python3 novos_experimentos/base_comum/dataset_creator/03_profiling_corpus.py \
  --origem /datasets/dados_experimentos/segmentados/json \
  --confirmar
```

A corrida de `2026-11-25T04:54:59Z` leu o JSON já filtrado. O perfil guarda `origem` `/datasets/dados_experimentos/json_deduplicado` e `arquivo` `.../corpus_dapt/profiling_corpus.jsonl`. Os bytes presentes estão em `corpus_deduplicado/`.

```bash
python3 novos_experimentos/base_comum/dataset_creator/03_profiling_corpus.py \
  --origem /datasets/dados_experimentos/json_deduplicado \
  --confirmar
```

| saída | caminho |
|---|---|
| perfil lido pelo montador | `.../adaptacao/corpus_dapt/corpus_deduplicado/profiling_corpus.jsonl` |
| classes desse perfil | `.../adaptacao/corpus_dapt/corpus_deduplicado/perfil_classes.json` |
| retorno | `.../dataset_creator/experimento_01.jsonl` |

`perfil_classes.json` desse perfil foi criado em `2026-11-25T04:54:59Z`. Traz 455.953 documentos, 139 tipos, 114 tipos agrupados, 0 ilegíveis e `limite` 0. O campo `arquivo` dentro dele ainda aponta `.../corpus_dapt/profiling_corpus.jsonl`. Esse caminho não está nesta árvore. A última linha do jsonl, `2026-11-25T05:04:11Z`, registra a varredura de 1.041.566 documentos e 147 tipos.

A sonda usa a mini e `--limite` até 20.000. Ela grava em `sonda_<limite>/` e não chama `gravar()`.

### 2. Profiling de janela — experimento 02

BC-17. Lê o jsonl do passo 1 em streaming. Não reabre `segmentados/json`. Não chama `gravar()`. A linha do retorno foi lançada no protocolo em `2026-11-16T06:52:00Z`.

```bash
python3 novos_experimentos/base_comum/dataset_creator/03.1_profiling_corpus.py \
  --entrada /srv/refator/trabalho_tcc_deep/resumo_experimentos/base_comum/adaptacao/corpus_dapt/profiling_corpus.jsonl
```

| saída | janela |
|---|---|
| `bert_profiling.json` | 512 |
| `qwen_causal1_profiling.json` | 8192 |
| `qwen_causal2_profiling.json` | 16384 |

Os três JSON não estão nesta árvore. Os números que o acompanhamento compara continuam na linha de `experimento_02.jsonl`. Para checar o esquema, use `profiling_corpus_mini.jsonl` no lugar da entrada. Esse recorte não substitui o número do acervo.

### 3. Amostra do piloto — experimento 03

O script `04_amostra_estratificada.py` mora neste experimento. O piloto é BC-04: cota `contagem ** (1/2)`, limite 20.000, semente 42. `amostra_estratificada.jsonl` e `adaptacao/experimento_01.jsonl` não estão neste depósito.

```bash
python3 novos_experimentos/base_comum/dataset_creator/04_amostra_estratificada.py \
  --origem /datasets/dados_experimentos/textos_limpos_total \
  --saida /srv/refator/trabalho_tcc_deep/resumo_experimentos/base_comum/adaptacao \
  --limite 20000 --temperatura 2 --seed 42
```

No Demiurgo a origem é a mini.

### 4. Dataset de CPT — experimento 04

BC-18. Não treina. Lê o profiling de `corpus_deduplicado` e abre cada JSON pelo nome. As quatro corridas usaram `--fase dapt --proposito mlm --seed 42`. A vista gravada é a canônica. TAPT e CLM não foram gravados.

```bash
python3 novos_experimentos/base_comum/dataset_creator/05_montar_dataset.py \
  --perfil /srv/refator/trabalho_tcc_deep/resumo_experimentos/base_comum/adaptacao/corpus_dapt/corpus_deduplicado/profiling_corpus.jsonl \
  --classes /srv/refator/trabalho_tcc_deep/resumo_experimentos/base_comum/adaptacao/corpus_dapt/corpus_deduplicado/perfil_classes.json \
  --origem /datasets/dados_experimentos/segmentados/json \
  --saida /srv/refator/trabalho_tcc_deep/resumo_experimentos/base_comum/dataset_creator \
  --fase dapt --proposito mlm --tamanho 150000 --seed 42 --confirmar
```

O mesmo comando, com `--tamanho` 50000 e 25000, gravou os outros dois cortes. O passe com `--tamanho 1060000` pediu mais documentos do que o perfil tem e gravou 455.953.

| saída | caminho neste depósito |
|---|---|
| corte de 25.000 | `.../dataset_creator/dapt_mlm_25000/corpus.jsonl` |
| corte de 50.000 | `.../dataset_creator/dapt_mlm_50000/corpus.jsonl` |
| corte de 150.000 | `.../dataset_creator/dapt_mlm_150000/corpus.jsonl` |
| acervo do perfil | `.../dataset_creator/dapt_mlm_455953/corpus.jsonl` |
| retorno | `.../dataset_creator/experimento_04.jsonl` |

Cada pasta tem o `manifesto.json`. O manifesto de `dapt_mlm_455953` ainda escreve o arquivo como `dapt_mlm_1060000/corpus.jsonl`. A pasta `dapt_mlm_1060000` não está neste depósito. A sonda grava em `sonda_<fase>_<proposito>_<tamanho>/` e não chama `gravar()`.

### 5. Deduplicação — experimento 05

O script `06_deduplicacao_tfidf_template.py` não chama `gravar()`. O retorno foi lançado a partir de `deduplicacao/manifesto_deduplicacao.json`, criado em `2026-11-24T11:37:57Z`. O comando `pipeline` audita, clusteriza corpo e cabeçalho por TF-IDF e interpola a permutação única. Nesta corrida `--minerar-regras` ficou desligado. Limiar 0,80, bloco 2000, semente 42, limite 0.

```bash
python3 novos_experimentos/base_comum/dataset_creator/06_deduplicacao_tfidf_template.py pipeline \
  --profiling /srv/refator/trabalho_tcc_deep/resumo_experimentos/base_comum/adaptacao/corpus_dapt/corpus_1042000/profiling_corpus.jsonl \
  --origem /datasets/dados_experimentos/segmentados/json \
  --saida-base /srv/refator/trabalho_tcc_deep/resumo_experimentos/base_comum/dataset_creator \
  --limiar 0.8 --tamanho-bloco 2000 --seed 42 --confirmar
```

| saída | caminho |
|---|---|
| manifesto | `.../dataset_creator/deduplicacao/manifesto_deduplicacao.json` |
| únicos | `.../dataset_creator/deduplicacao/interpolacao/arquivos_unicos_permutados.txt` |
| retorno | `.../dataset_creator/experimento_05.jsonl` |

A auditoria leu 1.041.566 documentos. A interpolação varreu 1.040.778 e reteve 455.953 permutações, taxa `43.81%`. Esse perfil de 455.953 é o que o passo 4 leu em `corpus_deduplicado/`.

### 6. Buckets — quem grava

Os arquivos `.bin`, `.len`, `.spans` e `.meta.json` saem de `novos_experimentos/base_comum/dataset_creator/_motor_buckets_dataset.py`. `executar_dataset_creator` monta a receita. `gravar_bucket_stream` escreve `buckets_treino/` e `buckets_validacao/` dentro de `--saida`, mais `receita_manifesto.json`. O `05_montar_dataset.py` não passa por esse motor: ele grava `corpus.jsonl`.

Três scripts só escolhem a arquitetura e chamam o motor. Nenhum deles treina.

### 7. Buckets MLM do BERT — experimento 06

`dataset_creator_bert_mlm.py` tokeniza o perfil deduplicado com o WordPiece do STJ, empacota janelas de 512 e grava `.bin`, `.len` e `receita_manifesto.json`. Não treina. A pasta `cache_bert_mlm_dapt_adaptativa` não está neste depósito. Sem o manifesto, `janelas_treino` e `janelas_validacao` ficam pendentes.

```bash
python3 novos_experimentos/base_comum/dataset_creator/dataset_creator_bert_mlm.py \
  --tokenizador /srv/refator/trabalho_tcc_deep/resumo_experimentos/base_comum/tokenizer/vocab_stjiris \
  --pasta-profiling /srv/refator/trabalho_tcc_deep/resumo_experimentos/base_comum/adaptacao/corpus_dapt/corpus_deduplicado \
  --origem-jsons /datasets/dados_experimentos/json_deduplicado \
  --saida /srv/refator/trabalho_tcc_deep/resumo_experimentos/base_comum/dataset_creator/cache_bert_mlm_dapt_adaptativa \
  --num-documentos 0 --fase dapt --organizacao mista_adaptativa \
  --num-buckets 8 --max-length 512 --tolerancia-sobra 0.15 --confirmar
```

| saída | caminho |
|---|---|
| manifesto | `.../dataset_creator/cache_bert_mlm_dapt_adaptativa/receita_manifesto.json` |
| buckets | `.../cache_bert_mlm_dapt_adaptativa/buckets_treino/` e `buckets_validacao/` |

No Demiurgo o passe integral com origem em `/datasets` é recusado. A sonda usa `--num-documentos` até 20.000.

### 8. Buckets causais do S5 — experimento 07

`dataset_creator_qwen_clm.py` chama o mesmo motor com `eh_mlm` falso. A corrida gravada está em `buckets_s5_clm_4k/`. O `receita_manifesto.json` foi criado em `2026-11-27T13:55:48Z`, arquitetura `qwen_clm`, tokenizador `maritaca-ai/S5-nano`, janela 4096, packing `doc_sentences`, 8 buckets, organização `mista_adaptativa`. Leu 455.953 documentos de `/datasets/dados_experimentos/json_deduplicado`. Gravou 502.520 janelas de treino e 26.332 de validação.

```bash
python3 novos_experimentos/base_comum/dataset_creator/dataset_creator_qwen_clm.py \
  --tokenizador maritaca-ai/S5-nano \
  --pasta-profiling /srv/refator/trabalho_tcc_deep/resumo_experimentos/base_comum/adaptacao/corpus_dapt/corpus_deduplicado \
  --origem-jsons /datasets/dados_experimentos/json_deduplicado \
  --saida /srv/refator/trabalho_tcc_deep/resumo_experimentos/base_comum/dataset_creator/buckets_s5_clm_4k \
  --num-documentos 0 --fase dapt --organizacao mista_adaptativa \
  --num-buckets 8 --max-length 4096 --packing doc_sentences --confirmar
```

| saída | caminho |
|---|---|
| manifesto | `.../dataset_creator/buckets_s5_clm_4k/receita_manifesto.json` |
| buckets | `.../buckets_s5_clm_4k/buckets_treino/` e `buckets_validacao/` |
| retorno | `.../dataset_creator/experimento_07.jsonl` |

### 9. Buckets causais genéricos — experimento 08

`dataset_creator_causal.py` também chama o motor. A saída prevista no exemplo do script é `buckets_causal_2k/`. Essa pasta não está no depósito.

```bash
python3 novos_experimentos/base_comum/dataset_creator/dataset_creator_causal.py \
  --tokenizador maritaca-ai/S5-nano \
  --pasta-profiling /srv/refator/trabalho_tcc_deep/resumo_experimentos/base_comum/adaptacao/corpus_dapt/corpus_deduplicado \
  --origem-jsons /datasets/dados_experimentos/json_deduplicado \
  --saida /srv/refator/trabalho_tcc_deep/resumo_experimentos/base_comum/dataset_creator/buckets_causal_2k \
  --num-documentos 0 --fase dapt --organizacao mista_adaptativa \
  --num-buckets 8 --max-length 2048 --tolerancia-sobra 0.12 --confirmar
```

### 10. Treino DAPT BERT

O script é `novos_experimentos/base_comum/dapt_bert/treinar_dapt_bert.py`. Ele lê os buckets do experimento 06. O comando, o host e o que ainda não foi gravado estão em `docs/experimentos/base_comum/dapt_bert/fluxo_ativacao.md`. Sem `receita_manifesto.json`, `--conferir` para.
