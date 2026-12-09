# BC-03 — Extensão de vocabulário

A fonte dos termos é `vocab_extensao` quando o diff a traz. Sem essa chave, a fonte é `candidatos_frequentes`. Com `vocab_extensao`, ou com `arquitetura: secoes`, o teto é o tamanho da lista e não há corte em 4.000. O corte de 4.000 fica no caminho `candidatos_frequentes` sem essa arquitetura. O mínimo de 20 ocorrências continua nesse caminho.

Marcas de seção ficam de fora. O legado só as acrescenta com `--marcas-secao`. O ponto passa `--sem-marcas`. NER e segmentação leem texto sem essas marcas.

Cada grafia entra com `add_tokens`. O vetor novo é a média dos subtokens do modelo carregado e fica na linha do id que essa chamada atribui. O índice não é o tamanho antigo da matriz. Termo que cai no desconhecido recebe a média da matriz. A gravação é um `BertModel`, sem cabeça de MLM. `BertTokenizerFast.from_pretrained` lê `tokenizer_config.json` e `tokenizer.json`. O WordPiece original de 29.794 fica em `model.vocab` e as grafias novas ficam em `added_tokens`. Essas pastas não têm `vocab.txt`.

Se `--saida` já tem `tokenizer.json` cobrindo os termos, o script para e não reescreve os pesos. As três pastas abaixo são esse caso. Regravar pede `--refazer`. `tokens_adicionados.joblib` é o mapa grafia → id e não substitui `tokenizer.json`. O experimento 05 não assenta estes vetores: ele troca o vocabulário inteiro pelo WordPiece em minúsculas.

| Campo | Valor |
|---|---|
| Script | `novos_experimentos/base_comum/tokenizer/03_estender_vocabulario.py` |
| Host | `192.168.15.15` |
| Ciclo cased | `vocab_stjiris/` |

```bash
python3 novos_experimentos/base_comum/tokenizer/03_estender_vocabulario.py \
  --modelo neuralmind/bert-base-portuguese-cased \
  --candidatos /srv/refator/trabalho_tcc_deep/resumo_experimentos/base_comum/tokenizer/corpus_secoes/bert-base-portuguese-cased_diff.json \
  --saida /srv/refator/trabalho_tcc_deep/resumo_experimentos/base_comum/tokenizer/vocab_bertimbau \
  --confirmar --executar
```

`vocab_bertimbau_large` repete o diff do base, com `--modelo neuralmind/bert-large-portuguese-cased` e `--saida` em `vocab_bertimbau_large`. Os vetores novos nascem dos subtokens do large. Não é uma cópia do base.

`vocab_stjiris` usa `--modelo stjiris/bert-large-portuguese-cased-legal-mlm`, `--candidatos` em `corpus_secoes/bert-large-portuguese-cased-legal-mlm_diff.json` e `--saida` em `vocab_stjiris`.

| pasta | base | novos | vocab_size | hidden | camadas | embeddings | pesos |
|---|---|---:|---:|---:|---:|---|---|
| `vocab_bertimbau/` | `neuralmind/bert-base-portuguese-cased` | 37.236 | 67.030 | 768 | 12 | `[67030, 768]` | `model.safetensors` 550 MB |
| `vocab_bertimbau_large/` | `neuralmind/bert-large-portuguese-cased` | 37.236, as do diff do base | 67.030 | 1024 | 24 | `[67030, 1024]` | `model.safetensors` 1,49 GB |
| `vocab_stjiris/` | `stjiris/bert-large-portuguese-cased-legal-mlm` | 37.418 | 67.212 | 1024 | 24 | `[67212, 1024]` | `model.safetensors` 1,49 GB |

## Fertilidade, fora do jsonl

Texto plano, os dois lados cased. A queda é `(taxa_stj − taxa) / taxa_stj`. As quatro corridas foram chamadas à mão e não entraram no jsonl.

No recorte de 1.042.000 documentos e 540.879.878 palavras, o STJ original ficou em 2,0566, `vocab_stjiris` em 1,8305 (queda 0,1099) e `vocab_bertimbau_large` em 1,9008 (queda 0,0758). Em 512 tokens: 249 palavras no STJ original, 280 em `vocab_stjiris` e 269 em `vocab_bertimbau_large`.

No recorte de 20.000 documentos e 7.526.781 palavras, o STJ original ficou em 2,2186, `vocab_stjiris` em 1,9410 (queda 0,1251) e `vocab_bertimbau_large` em 2,0347 (queda 0,0829).

O portão de 0,10, neste recorte pareado, passa em `vocab_stjiris` e fica aquém em `vocab_bertimbau_large`. O ciclo cased usa `vocab_stjiris`. Essas taxas não substituem o 1,3971 do `vocab.txt` do experimento 04.
