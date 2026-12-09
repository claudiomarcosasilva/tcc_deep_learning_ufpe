# Relatório NER-10 — compatibilidade do base_test BIOES

Host desta leitura: Demiurgo-dev. O arquivo lido foi `dados_experimentos/ner/bioes_menor/base_test.jsonl`. A cabeça do ponto é `dominguesm/legal-bert-ner-base-cased-ptbr`. O juízo das métricas continua pendente: o jsonl de retorno ainda não tem linha de resultado.

## O arquivo

| fato | valor |
|---|---|
| linhas | 1.000 |
| chaves | `id`, `processo`, `tokens`, `ner_tags` |
| tokens e tags do mesmo tamanho | 1.000 |
| token com espaço interno | 0 |
| quebra de BIOES | 0 |
| documentos sem entidade | 0 |
| spans | 7.483 |
| tokens por documento | mediana 261, p90 1.437, máximo 18.822 |

Os prefixos das tags fecham: 6.590 `B`, 6.590 `E`, 893 `S`, 26.201 `I`.

O `--conferir` do script juntou os tokens com um espaço e obteve 7.483 spans. É esse ouro que a inferência compara:

| rótulo | spans |
|---|---:|
| POLO_ATIVO | 1.115 |
| ADVOGADO | 1.090 |
| OAB | 1.044 |
| NUMERO_PROCESSO | 1.000 |
| MAGISTRADO | 979 |
| POLO_PASSIVO | 883 |
| DATA_HORA | 666 |
| PRAZO | 280 |
| TERCEIRO | 168 |
| ORGAO_JULGADOR | 166 |
| VALOR_CAUSA | 92 |

Essa reconstrução, um espaço entre tokens, é a string que a inferência recebe. O offset do span é o dessa string.

## Cabeça

O `id2label` publicado no `config.json` do checkpoint é `O`, `PESSOA`, `ORGANIZACAO`, `LOCAL`, `TEMPO`, `LEGISLACAO`, `JURISPRUDENCIA`. O encoder é base: 12 camadas, hidden 768, vocabulário 29.794. `do_lower_case` é false. O script carrega o tokenizer desse checkpoint.

Na camada de papel o ouro continua `POLO_ATIVO`, `POLO_PASSIVO`, `ADVOGADO`, `MAGISTRADO` e os outros rótulos crus. A cabeça não emite esses nomes. `f1_pje`, `f1_polo_ativo`, `f1_advogado` e `f1_magistrado` medem esse desencontro. O mapa LeNER já escrito no avaliador antigo cobre polo, advogado, terceiro, órgão, prazo e data. `NUMERO_PROCESSO`, `MAGISTRADO`, `OAB` e `VALOR_CAUSA` ficam sem par na camada `f1_lener`.

## O que é a mesma condição

A massa nomeada para este ponto é este `base_test.jsonl`. A janela deste ponto é 512 com stride 64. O batch que o script declara para o passe inteiro é 8. As métricas que o retorno grava são informativas: overlap de menção, exact de menção, F1 no tagset LeNER, F1 de rótulo cru e o exact de `POLO_ATIVO`, `ADVOGADO` e `MAGISTRADO`.

O NER-04, fine-tuning depois do DAPT, lê outro JSONL: campo `texto`, campo `spans`, vista de cabeça ou cauda, truncamento em 512. A linha desse ponto neste `base_test.jsonl` não existe. A comparação das duas cabeças espera as duas predições neste mesmo texto reconstruído e nestas mesmas métricas.

## O acervo de 279 mil

Em `dados_experimentos/ner/bioes/` os arquivos são `train.jsonl`, `validation.jsonl` e `test.jsonl`. Não há `base_test.jsonl` nessa pasta. `test.jsonl` tem 273.927.259 bytes. A primeira linha dele tem as mesmas quatro chaves, com `tokens` e `ner_tags` do mesmo tamanho. A contagem de linhas desse arquivo não entrou neste ponto.

## Passe

No Demiurgo o script recusa `--limite 0`. O comando do arquivo inteiro está em `fluxo_ativacao.md` e roda no `192.168.15.15`. As predições vão para `/volume/sdb1/checkpoints_tcc/ner10_zeroshot_legal/`. O jsonl de retorno vai para `resumo_experimentos/ner/zeroshot/experimento_02.jsonl`.
