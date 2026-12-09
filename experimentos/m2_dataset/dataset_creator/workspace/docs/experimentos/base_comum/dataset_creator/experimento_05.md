# Deduplicação por template e TF-IDF

O script é `06_deduplicacao_tfidf_template.py`. Ele não treina e não chama `gravar()`. O subcomando `pipeline` faz quatro etapas: auditoria morfológica, TF-IDF do corpo, TF-IDF do cabeçalho e interpolação da permutação única corpo × cabeçalho. A mineração de regras ficou desligada nesta corrida.

O manifesto está em `resumo_experimentos/base_comum/dataset_creator/deduplicacao/manifesto_deduplicacao.json`, criado em `2026-11-24T11:37:57Z`. A linha de `experimento_05.jsonl` copia quatro campos desse arquivo.

| campo do manifesto | valor |
|---|---|
| `total_documentos_corpus` | 1.041.566 |
| `total_excesso_eliminavel_morfologico` | 790.905 |
| `taxa_redundancia_global_morfologica` | 75.93% |
| `tfidf_corpo.total_templates_unicos_corpus` | 348.638 |
| `tfidf_corpo.taxa_compressao_global` | 66.50% |
| `tfidf_cabecalho.total_templates_unicos_corpus` | 75.441 |
| `tfidf_cabecalho.taxa_compressao_global` | 92.67% |
| `total_arquivos_varridos` | 1.040.778 |
| `total_permutacoes_unicas_geradas` | 455.953 |
| `taxa_retencao_pos_interpolacao` | 43.81% |

O profiling citado no manifesto é `adaptacao/corpus_dapt/corpus_1042000/profiling_corpus.jsonl`. A lista que segue para o corpus é `deduplicacao/interpolacao/arquivos_unicos_permutados.txt`. O perfil de 455.953 documentos em `corpus_deduplicado/` é o tamanho que essa interpolação reteve. Tempo registrado: 7.885,36 segundos. Semente 42. Limiar 0,80. Bloco de 2.000.

## Comando

```bash
python3 novos_experimentos/base_comum/dataset_creator/06_deduplicacao_tfidf_template.py pipeline \
  --profiling /srv/refator/trabalho_tcc_deep/resumo_experimentos/base_comum/adaptacao/corpus_dapt/corpus_1042000/profiling_corpus.jsonl \
  --origem /datasets/dados_experimentos/segmentados/json \
  --saida-base /srv/refator/trabalho_tcc_deep/resumo_experimentos/base_comum/dataset_creator \
  --limiar 0.8 --tamanho-bloco 2000 --seed 42 --confirmar
```

No Demiurgo a sonda usa `--limit` até 20.000. O passe acima fica no `192.168.15.15`.
