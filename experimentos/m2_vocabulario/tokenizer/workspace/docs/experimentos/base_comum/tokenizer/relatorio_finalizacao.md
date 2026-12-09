# Fechamento — base_comum/tokenizer

Relatório para o documentador do TCC. Os números do jsonl saem dos arquivos já depositados em `resumo_experimentos/base_comum/tokenizer/` e em `resumo_experimentos/base_comum/tokenizer/acervo_1024000/`. O juízo da tabela de `resumo.md` foi reescrito por `python3 novos_experimentos/base_comum/atualizar_acompanhamento.py` e não foi reaberto para a extensão cased. Os números de BERTimbau e STJ IRIS no jsonl permanecem. Qwen e RoBERTa entram com o retorno BPE do prefixo de 1.024.000 documentos. A extensão por seções e as quatro fertilidades cased estão na seção 6: foram chamadas à mão e não têm linha no jsonl.

As taxas abaixo repetem o JSON com vírgula decimal. A coluna «palavras em 512» é o cálculo `512 / tokens_por_palavra` com a taxa de quatro casas do arquivo, arredondada a uma casa. Esse cálculo descreve a janela; o campo `palavras_a_mais_na_janela` continua pendente no juízo porque o JSON de fertilidade não traz esse nome. A linha do tempo e os dois tokenizadores que seguem para a adaptação estão nas seções 7 e 8.

## 1. O que fechou e o que continua pendente

Fechou com artefato no depósito e, onde a expectativa pede número, com linha no jsonl:

| ponto | id | o que o depósito mostra |
|---|---|---|
| experimento_01 | BC-01 | Fertilidade de BERTimbau e STJ IRIS nos prefixos de 20.000 e de 1.024.000 documentos. As duas taxas entraram no jsonl. |
| experimento_02 | BC-02 | `02_candidatos_vocabulario.py` não varre o acervo. Com `--executar`, reabre os diffs do 01.6 nos três dicionários. Não grava `candidatos_vocabulario.json` a partir de `selecao_6000.json`. O jsonl segue sem métrica de candidatos. |
| experimento_03 | BC-03 | `vocab_bertimbau/` (67.030, 37.236 novos, base), `vocab_bertimbau_large/` (67.030, as mesmas 37.236, large) e `vocab_stjiris/` (67.212, 37.418 novos). Sem cabeça de MLM. A fertilidade dessa extensão está fora do jsonl, na seção 6. |
| experimento_04 | BC-09 | WordPiece de 32.768 no piloto e de 35.768 no retreino, com fertilidade fora de `ids_treino.json`. |
| experimento_05 | BC-10 | Transferência gravada sem realizar a troca do vocabulário: `copiados` 5, `novos` 0, `vocabulario` 5, `vocab_size` 5, embedding `[5, 1024]`. O encoder large continua (391 tensores, 1,2 GB). Leu o `tokenizer.json` de 5 especiais. O ciclo cased é `vocab_stjiris`. |
| experimento_06 | BC-11 | BPE original de `Qwen/Qwen2.5-1.5B-Instruct` no prefixo de 1.024.000: 2,3937. Não há taxa de `Qwen/Qwen3-4B-Base`. |
| experimento_07 | BC-12 | BPE original da RoBERTa, 2,5681, e BPE estendido, 2,3312, no mesmo prefixo. |
| experimento_08 | BC-13 | Nova tentativa às 02:10 (America/Sao_Paulo) aponta `Qwen/Qwen3-4B-Base`. Só há protocolo, sem tokenizer e sem taxa estendida. |
| experimento_09 | BC-14 | Acréscimo ao BPE da RoBERTa: 200 termos novos, `vocab_size` 150.200. |

Juízo que o atualizador gravou em `resumo.md`:

| id_metrica | retorno | juízo |
|---|---|---|
| tokens_por_palavra | 1.3971 | registrada |
| queda_relativa | 0.3168 | alcançada |
| palavras_a_mais_na_janela | — | pendente |
| tokens_por_palavra_bpe_qwen | 2.3937 | registrada |
| tokens_por_palavra_bpe_roberta | 2.5681 | registrada |
| tokens_por_palavra_bpe_qwen_estendido | — | pendente |
| tokens_por_palavra_bpe_roberta_estendido | 2.3312 | registrada |
| queda_relativa_bpe_qwen | — | pendente |
| queda_relativa_bpe_roberta | — | pendente |

O atualizador fica com o último valor de cada métrica. Por isso o confronto mostra o WordPiece do retreino (1,3971 e 0,3168), medido em 18.907 documentos fora dos 1.024.000 ids de treino. A linha anterior do mesmo ponto traz o piloto: WordPiece 1,3987 e queda 0,3199 em 1.022.907 documentos. As duas passam o portão de 0,10. O veredito automático é o da última linha.

Continua pendente:

- `tokens_por_palavra_bpe_qwen_estendido` e `queda_relativa_bpe_qwen`. A corrida das 02:08 e 02:10 (America/Sao_Paulo) trocou o modelo do protocolo para `Qwen/Qwen3-4B-Base` em `bpe_qwen3/protocolo.json` e `bpe_qwen/protocolo.json`. As duas pastas continuam sem tokenizer, sem `termos_adicionados.json` e sem linha de resultado no jsonl. `fertilidade_bpe_qwen/` e `fertilidade_bpe_qwen3/` seguem com `Qwen/Qwen2.5-1.5B-Instruct` e a taxa 2,3937. Essa taxa não é medida do Qwen3.
- `queda_relativa_bpe_roberta`. O BPE estendido foi medido nos mesmos 1.024.000 documentos, com `held_out` false e `excluidos` 0. O script só grava a queda no held-out, fora de `ids_treino.json`. A diferença no mesmo prefixo, (2,5681 − 2,3312) / 2,5681 = 0,0922, fica abaixo de 0,10 e não entra no juízo.
- A amostra de 20.000 em `fertilidade.json` (Qwen 2,5178 e RoBERTa 2,8849) não é o retorno BC-11/BC-12. O retorno é o prefixo de 1.024.000.
- `tokenizer.json` do WordPiece, nas duas pastas, tem `model.vocab` com 5 peças: `[PAD]`, `[UNK]`, `[CLS]`, `[SEP]`, `[MASK]`. O vocabulário treinado está em `vocab.txt`.
- A transferência BC-10 leu esse `tokenizer.json`. `transferencia.json` registra `vocabulario` 5, `copiados` 5 e `novos` 0. `config.json` tem `vocab_size` 5. O tensor `embeddings.word_embeddings.weight` está com forma `[5, 1024]`. O encoder large continua, com 391 tensores e 1,2 GB. O efeito do WordPiece no STJ IRIS continua no `vocab.txt`. O checkpoint `stj_wordpiece_pje` não realiza a transferência. O ganho cased medido está em `vocab_stjiris`, seção 6.
- A hipótese escrita era 1,35 no WordPiece geral e 1,06 a 1,10 no PJe. O medido no último recorte é 1,3971. O juízo `registrada` anota esse número. O operador é informativo, então 1,06 não recebeu veredito de alcançada nem de frustrada.
- `palavras_a_mais_na_janela` permanece pendente.
- F1 de NER, tempo com padding fixo e a parcela da queda que é só minúscula não foram medidos. Estão na seção 5.

## 2. As duas amostragens

Há dois pares de recortes, e eles não são o mesmo conjunto de documentos.

O primeiro par é o prefixo de `--limite` do benchmark de fertilidade e da contagem de candidatos. Os dois arquivos concordam na quantidade de palavras: 7.526.781 no prefixo de 20.000 e 532.716.254 no prefixo de 1.024.000. BERTimbau e STJ IRIS empatam em todos os recortes em que os dois foram medidos. O prefixo de 20.000 em `fertilidade.json` também traz Qwen 2,5178 e RoBERTa 2,8849; esse par não é o retorno BPE. O retorno de Qwen e RoBERTa está na seção seguinte, no prefixo de 1.024.000.

A variação entre esses dois prefixos, com o mesmo tokenizador, é composição da amostra. Com as taxas de quatro casas, (2,2186 − 2,0563) / 2,2186 = 0,0732, cerca de 7,32%. Esse número não entra como `queda_relativa`.

O segundo par é a fertilidade depois do WordPiece, sempre fora de `ids_treino.json`. O piloto treinou 20.000 documentos (`ids_treino.json` tem 20.000 ids únicos) e foi medido em 1.022.907. O retreino treinou 1.024.000 (1.024.000 ids únicos) e foi medido em 18.907. Em cada arquivo, documentos medidos mais excluídos pelo treino somam 1.042.907.

### Fertilidade dos tokenizadores originais

Fonte: `fertilidade.json` na raiz do tokenizer e em `acervo_1024000/`. A variação contra o BERTimbau desta tabela é calculada das taxas do arquivo, `(taxa_bertimbau − taxa) / taxa_bertimbau`. O arquivo em si não guarda um campo de queda.

| recorte | tokenizador | documentos | palavras | tokens | tokens por palavra | variação contra o BERTimbau | palavras em 512 |
|---|---|---:|---:|---:|---:|---:|---:|
| 20.000 | BERTimbau | 20.000 | 7.526.781 | 16.698.658 | 2,2186 | 0 | 230,8 |
| 20.000 | STJ IRIS | 20.000 | 7.526.781 | 16.698.658 | 2,2186 | 0 | 230,8 |
| 1.024.000 | BERTimbau | 1.024.000 | 532.716.254 | 1.095.438.141 | 2,0563 | 0 | 249,0 |
| 1.024.000 | STJ IRIS | 1.024.000 | 532.716.254 | 1.095.438.141 | 2,0563 | 0 | 249,0 |

### BPE do Qwen e da RoBERTa

Mesmo prefixo de 1.024.000 documentos e 532.716.254 palavras do BERTimbau e do STJ IRIS a 2,0563. Fonte: `fertilidade_bpe_qwen/fertilidade.json`, `fertilidade_bpe_roberta/fertilidade.json` e `fertilidade_bpe_roberta_estendido/fertilidade.json`. `held_out` é false nos três. A variação contra o BERTimbau é cálculo das taxas, não o portão do BPE. O portão compara o BPE estendido com o BPE original do mesmo modelo, no held-out.

| tokenizador | documentos | palavras | tokens | tokens por palavra | variação contra o BERTimbau | palavras em 512 |
|---|---:|---:|---:|---:|---:|---:|
| Qwen/Qwen2.5-1.5B-Instruct, BPE original | 1.024.000 | 532.716.254 | 1.275.176.184 | 2,3937 | −0,1641 | 213,9 |
| rdenadai/BR_BERTo, BPE original | 1.024.000 | 532.716.254 | 1.368.081.579 | 2,5681 | −0,2489 | 199,4 |
| rdenadai/BR_BERTo, BPE com 200 termos | 1.024.000 | 532.716.254 | 1.241.861.977 | 2,3312 | −0,1337 | 219,6 |

O acréscimo da RoBERTa gravou 200 termos, `ja_eram_token` 0, `marcas_secao` false. `config.json` tem `vocab_size` 150.200, `hidden_size` 768 e 8 camadas. O primeiro termo é ESPECIAL e o último é RECOLHIMENTO, o corte da lista de candidatos do prefixo de 1.024.000.

A linha do Qwen nesta tabela é o Qwen2.5 já depositado. A tentativa nova, com protocolo gravado às 02:10 (America/Sao_Paulo), nomeia `Qwen/Qwen3-4B-Base` e não gravou fertilidade, tokenizer nem pesos. O juízo `tokens_por_palavra_bpe_qwen` 2,3937 permanece o do Qwen2.5. `tokens_por_palavra_bpe_qwen_estendido` continua pendente.

### Fertilidade depois do WordPiece

Fonte: `fertilidade_pos_retreino.json` na raiz e em `acervo_1024000/`. A queda do WordPiece é o campo `queda_relativa_contra_bertimbau` do próprio arquivo. BERTimbau e STJ IRIS foram medidos com o tokenizador cased. O arquivo declara `wordpiece_do_lower_case: true` e registra que a queda mistura o vocabulário novo com o efeito de ignorar a caixa.

| treino | vocabulário | tokenizador | documentos fora do treino | palavras | tokens | tokens por palavra | queda contra o BERTimbau | palavras em 512 |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| 20.000 ids | 32.768 | BERTimbau | 1.022.907 | 530.934.260 | 1.091.952.051 | 2,0567 | 0 | 248,9 |
| 20.000 ids | 32.768 | STJ IRIS | 1.022.907 | 530.934.260 | 1.091.952.051 | 2,0567 | 0 | 248,9 |
| 20.000 ids | 32.768 | WordPiece PJe | 1.022.907 | 530.934.260 | 742.613.365 | 1,3987 | 0,3199 | 366,1 |
| 1.024.000 ids | 35.768 | BERTimbau | 18.907 | 9.977.384 | 20.402.911 | 2,0449 | 0 | 250,4 |
| 1.024.000 ids | 35.768 | STJ IRIS | 18.907 | 9.977.384 | 20.402.911 | 2,0449 | 0 | 250,4 |
| 1.024.000 ids | 35.768 | WordPiece PJe | 18.907 | 9.977.384 | 13.938.919 | 1,3971 | 0,3168 | 366,5 |

O portão do experimento é queda relativa de pelo menos 0,10 no mesmo recorte, fora de `ids_treino.json`. Os dois held-outs passam: 0,3199 e 0,3168. A taxa absoluta do WordPiece fica em torno de 1,40. A hipótese 1,06 a 1,10 descrevia outro patamar. 1,40 é mais curto que o BERTimbau do mesmo recorte e ainda está acima de 1,10.

No jsonl, `tokens_por_palavra` e `queda_relativa` citam esses arquivos. O confronto usa a última linha, a do retreino.

## 3. Comparativo de vocabulário

A extensão por seções, gravada depois deste fechamento do jsonl, está nas três pastas abaixo. `BertTokenizerFast` lê `tokenizer.json`: 29.794 peças do WordPiece original em `model.vocab` e as grafias novas em `added_tokens`. Não há `vocab.txt` nessas pastas. O modelo salvo é `BertModel`, sem cabeça de MLM.

| pasta | base | novos | vocab_size | hidden | camadas | embeddings | pesos |
|---|---|---:|---:|---:|---:|---|---|
| `vocab_bertimbau/` | `neuralmind/bert-base-portuguese-cased` | 37.236 | 67.030 | 768 | 12 | `[67030, 768]` | `model.safetensors` 550 MB |
| `vocab_bertimbau_large/` | `neuralmind/bert-large-portuguese-cased` | 37.236, as do diff do base | 67.030 | 1024 | 24 | `[67030, 1024]` | `model.safetensors` 1,49 GB |
| `vocab_stjiris/` | `stjiris/bert-large-portuguese-cased-legal-mlm` | 37.418 | 67.212 | 1024 | 24 | `[67212, 1024]` | `model.safetensors` 1,49 GB |

`vocab_bertimbau_large` não é cópia do base: os vetores novos nascem dos subtokens do large. O diff do base (`corpus_secoes/bert-base-portuguese-cased_diff.json`, 15.000 tratadas e 37.236 grafias) foi filtrado contra `vocab_bertimbau/tokenizer.json` quando esse arquivo tinha 30.000 peças, as 29.794 mais 206 maiúsculas. O diff do STJ (`corpus_secoes/bert-large-portuguese-cased-legal-mlm_diff.json`, 15.000 tratadas e 37.418 grafias) foi filtrado contra `acervo_1024000/vocab_stj_iris.txt` (29.794). O STJ leva as maiúsculas frequentes que o base já tinha. O cache de seções tem 1.041.566 documentos. A seleção de 6.000 do 01.5 não é a lista da extensão. `02_candidatos_vocabulario.py` só reabre esses diffs.

A tabela seguinte é a extensão anterior de 206 termos, a que esse filtro do base leu. Ela não descreve o `vocab_size` gravado agora.

Os tamanhos abaixo estão nos arquivos daquela extensão anterior.

| vocabulário | tamanho | onde está |
|---|---:|---|
| BERTimbau antes da extensão | 29.794 | diferença entre `config.vocab_size` 30.000 e as 206 strings de `termos_adicionados.json` |
| Extensão anterior, a que o filtro leu | 30.000 | 29.794 do WordPiece mais 206 strings; o diff do base guarda `pecas_alvo` 30.000 |
| WordPiece do piloto | 32.768 | 32.768 linhas em `wordpiece_pje/vocab.txt`; `pecas_vocabulario` 32768 no JSON de fertilidade |
| WordPiece do retreino | 35.768 | 35.768 linhas em `acervo_1024000/wordpiece_pje/vocab.txt`; `pecas_vocabulario` 35768 |

`vocab_bertimbau` agora é o base de 12 camadas, hidden 768 e `vocab_size` 67.030. Não carrega no STJ IRIS. O large cased do ciclo é `vocab_stjiris`.

Na extensão anterior, `termos_adicionados.json` apontava a base `neuralmind/bert-base-portuguese-cased`.

As duas listas de termos têm 206 strings, sem duplicata: 200 palavras e as 6 marcas `[CABECALHO]`, `[/CABECALHO]`, `[CORPO]`, `[/CORPO]`, `[ASSINATURA_RODAPE]`, `[/ASSINATURA_RODAPE]`. A interseção das 206 strings é 176. As 6 marcas estão nas duas listas, então as palavras em comum são 170 e cada lista tem 30 palavras exclusivas.

Palavras só na extensão do prefixo de 20.000: ALVES, ANTERIORMENTE, APARECIDA, APELANTE, APRESENTADOS, CUMPRA-SE, EXCLUSIVAMENTE, EXPEDIDO, GOMES, IMPUGNACAO, INCLUSAO, INDEPENDENTEMENTE, INSCRICAO, INTERESSADO, INVALIDEZ, LIMA, LIQUIDACAO, LUIZ, MARTINS, MODALIDADE, PRECATORIO, PRESENCIAL, PROCESSOS, PROCURADOR, REALIZADAS, REGIMENTO, REQUERIDO, ROBERTO, SECRETARIA, TURMAS.

Palavras só na extensão do prefixo de 1.024.000: ADMINISTRATIVA, AMBIENTAIS, APELADO, AUTARQUIA, COMUM, CONCLUSAO, CORRECAO, CTPS, DEFICIENCIA, FORMULARIO, FUNDAMENTO, GRATUITA, HABITUAL, INCLUSIVE, INDICACAO, INDIVIDUAL, INTEGRIDADE, INTERESSE, MONETARIA, PARCELAS, PAULISTA, PRESCRICAO, PRESENTES, PREVISTA, PRIMEIRA, PROFISSIOGRAFICO, PROTECAO, RECOLHIMENTO, TEMPO, VIGENCIA.

`candidatos_vocabulario.json` é a lista antiga: 200 termos em cada recorte, o teto daquele script. O ponto 02 não a regrava a partir de `selecao_6000.json`. Todos estão acima do limiar de 20 ocorrências que promove termo na extensão: o mínimo da lista de 20.000 é 1.939 e o da lista de 1.024.000 é 129.066. O termo de corte gravado, o último da lista, é REALIZADAS (1.939) no prefixo de 20.000 e RECOLHIMENTO (129.066) no prefixo de 1.024.000. Os documentos e as palavras desses arquivos são os mesmos da fertilidade original (20.000 e 7.526.781; 1.024.000 e 532.716.254).

Na extensão anterior, as 6 marcas entravam no uso de MLM de texto já delimitado. A extensão com `arquitetura: secoes` passa `--sem-marcas` e não as acrescenta. NER e segmentação leem texto sem essas marcas. Os dois `vocab.txt` do WordPiece não contêm as marcas. O `protocolo.json` do WordPiece registra `marcas_secao: false` e `uso: ner_segmentacao_classificacao`.

O `protocolo.json` do retreino guarda `vocab_size` 35768 e `min_frequency` 2. O do piloto guarda `vocab_size` 32768 e `min_frequency` 2. O script copia o tamanho pedido e deixa `min_frequency` no valor padrão do ponto, então esse campo não prova frequência 2 nem frequência 60. Nenhum arquivo depositado registra 60. O tamanho comprovado é a contagem de linhas do `vocab.txt`.

## 4. Janela de 512 no STJ IRIS

O destino da transferência pedida é o STJ large: `stjiris/bert-large-portuguese-cased-legal-mlm`, `hidden_size` 1024, `num_hidden_layers` 24, `num_attention_heads` 16. Isso está no `config.json` de `stj_wordpiece_pje`, com `vocab_size` 5. O ciclo cased gravado é `vocab_stjiris`, hidden 1024 e `vocab_size` 67.212. `vocab_bertimbau` é o base de 12 camadas e hidden 768.

Se o STJ IRIS passasse a usar o `vocab.txt` cuja fertilidade foi medida, as palavras que cabem em 512 acompanhariam a taxa do mesmo recorte:

| recorte | BERTimbau e STJ IRIS hoje | WordPiece do `vocab.txt` | queda depositada | palavras a mais, na fração q/(1−q) |
|---|---:|---:|---:|---:|
| held-out do piloto de 20.000 | 248,9 | 366,1 | 0,3199 | 0,470 |
| held-out do retreino de 1.024.000 | 250,4 | 366,5 | 0,3168 | 0,464 |

A fração q/(1−q) usa a queda de quatro casas do arquivo. No piloto, 0,3199 / (1 − 0,3199) = 0,470. No retreino, 0,3168 / (1 − 0,3168) = 0,464. A projeção escrita de cerca de 0,27 acompanhava a hipótese de queda 0,215. A queda medida é maior, e a fração de palavras a mais também. Essa fração está calculada aqui e permanece pendente como métrica, porque o jsonl não tem `palavras_a_mais_na_janela`.

O checkpoint transferido não herda essa janela. Nos dois diretórios, `stj_wordpiece_pje/config.json` tem `vocab_size` 5, `transferencia.json` tem `vocabulario` 5, `copiados` 5 e `novos` 0, e `embeddings.word_embeddings.weight` tem forma `[5, 1024]`. O encoder large continua, com 391 tensores e 1,2 GB. O jsonl de BC-10 tem três linhas de resultado, todas com `copiados` 5 e `novos` 0. O `tokenizer.json` copiado para o STJ também tem 5 peças. Enquanto `config.vocab_size` for 5 e o `vocab.txt` tiver 32.768 ou 35.768 linhas, a matriz não é a do WordPiece PJe. O ganho de fertilidade do WordPiece fica no `vocab.txt`. O 05 gravado não realizou a transferência. O ciclo cased é `vocab_stjiris`, medido à parte na seção 6.

A causa do encolhimento está no artefato que o BC-10 lê. `AutoTokenizer` abre o `tokenizer.json` do WordPiece, e esse arquivo foi gravado só com os 5 especiais. O `vocab.txt` ao lado tem o vocabulário inteiro. A fertilidade pós-retreino leu o `vocab.txt` de propósito e deixou o `tokenizer.json` fechado.

## 5. Efeito que não foi medido

Três efeitos ficam fora deste fechamento.

F1 de NER, inclusive na cauda POLO_ATIVO, ADVOGADO e MAGISTRADO, não é métrica deste experimento. Nenhuma linha de jsonl deste ponto traz F1.

Tempo de treino ou de inferência com padding fixo em 512 também não foi medido. A atenção com comprimento fixo gasta o mesmo FLOP quando a sequência lógica encurta e o lote continua preenchido até 512. Os 35% a 40% de tempo da conversa continuam hipótese. Eles só existiriam num passo que usa o comprimento real.

A parcela da queda 0,3168 que é só minúscula não foi separada. O `vocab.txt` dos dois WordPiece não tem peça com maiúscula fora dos especiais. `fertilidade_pos_retreino.json` declara `wordpiece_do_lower_case: true` e a observação de que a queda mistura vocabulário e caixa. BERTimbau e STJ IRIS entram cased nessa comparação. Ao mesmo tempo, `tokenizer_config.json` e o normalizador de `tokenizer.json` registram minúsculas desligadas (`do_lower_case` false, `lowercase` false). Esse `tokenizer.json` tem 5 peças, então não é o tokenizador da medida de fertilidade. A medida forçou minúsculas ao abrir o `vocab.txt`. O número 0,3199 e o número 0,3168 já incluem os dois efeitos juntos. A parte da queda do WordPiece que sobraria com os dois lados em caixa não está nesses arquivos. A comparação cased, extensão contra o STJ original, está na seção 6.

O campo `min_frequency` 2 do protocolo, a hipótese 1,35 e a hipótese 1,06 a 1,10 também não devem ser lidos como medida. O tamanho do vocabulário e as taxas das tabelas é que estão nos arquivos.

## 6. Fertilidade da extensão cased, fora do jsonl

Estas taxas saíram de chamadas diretas de `02_benchmark_fertilidade.py`, sem `gravar()`. Não há linha no jsonl e o juízo da seção 1 não se move. Texto plano, os dois lados cased. A queda é `(taxa_stj − taxa) / taxa_stj`. O ciclo cased usa `vocab_stjiris`. A extensão do BERTimbau large ficou aquém de 0,10 neste recorte pareado. O WordPiece do 09 e a transferência do 05 continuam o outro caminho.

No recorte de 1.042.000 documentos e 540.879.878 palavras, o STJ original ficou em 2,0566, `vocab_stjiris` em 1,8305 (queda 0,1099) e `vocab_bertimbau_large` em 1,9008 (queda 0,0758). Arquivos: `acervo_1024000/fertilidade_stj_estendido/fertilidade.json` e `acervo_1024000/fertilidade_bertimbau_estendido/fertilidade.json`. Em 512 tokens esse recorte cabe 249 palavras no STJ original, 280 em `vocab_stjiris` e 269 em `vocab_bertimbau_large`. O 2,0566 é este recorte. O 2,0563 da seção 2 é o prefixo de 1.024.000 documentos.

No recorte de 20.000 documentos e 7.526.781 palavras, o STJ original ficou em 2,2186, `vocab_stjiris` em 1,9410 (queda 0,1251) e `vocab_bertimbau_large` em 2,0347 (queda 0,0829). A taxa 2,2186 confere com a fertilidade já conhecida desse prefixo. Arquivos: `fertilidade_stj_estendido/fertilidade.json` e `fertilidade_bertimbau_estendido/fertilidade.json`.

O portão de 0,10, neste recorte pareado, passa em `vocab_stjiris` e fica aquém em `vocab_bertimbau_large`. Essas taxas não substituem o 1,3971 do `vocab.txt` medido com minúsculas. A queda 0,3168 mistura vocabulário novo com perda de caixa e acento. Estas saídas não sobrescreveram o `fertilidade.json` da raiz.

## 7. Linha do tempo

O tokenizador que fecha o experimento não é o da primeira corrida. A ordem abaixo segue o que ficou no depósito e o que a conversa mudou no código. Os pontos BC-01 a BC-14 continuam os das seções 1 a 6. `01.5_preparacao_corpus_profiling.py` e `01.6_filtrar_corpus.py` não receberam id BC.

A subamostra depositada é a de 20.000 documentos, 7.526.781 palavras, taxa 2,2186 para BERTimbau e STJ IRIS. O prefixo seguinte, no mesmo benchmark, é o de 1.024.000 documentos, 532.716.254 palavras, taxa 2,0563. Não há arquivo de fertilidade com 2.000 documentos. A menção a uma intervenção de 2.000, na conversa que desenhou o experimento, comparava vocabulários. Ela não deixou recorte.

BERTimbau e STJ IRIS originais são cased. `do_lower_case` é false e o normalizador não põe o texto em minúsculas. Os dois empatam nesses prefixos porque, nesse texto, partem a palavra do mesmo jeito.

O WordPiece do 09 foi treinado com `BertWordPieceTokenizer()` e minúsculas ligadas no construtor. A fertilidade que produziu 1,3987 e 1,3971 abre o `vocab.txt` com `do_lower_case` true. O `tokenizer.json` ao lado foi gravado com `do_lower_case` false e só os 5 especiais. O `vocab.txt` não tem peça com maiúscula. A queda 0,3199, no held-out do piloto, e a queda 0,3168, no held-out do retreino, misturam vocabulário novo com a perda de caixa e de acento. Esse 1,3971 permanece o número do juízo. Ele descreve o `vocab.txt` em minúsculas. Não descreve o tokenizador cased que vai servir.

A transferência do 05 leu esse `tokenizer.json` de 5 peças. O depósito ficou com `copiados` 5, `novos` 0 e `vocab_size` 5. O encoder large continua no arquivo. O checkpoint `stj_wordpiece_pje` não realiza o WordPiece do `vocab.txt`.

A primeira extensão, a de 206 strings, é a lista que a seção 3 ainda documenta: 200 palavras e 6 marcas de seção. As palavras dessa lista estão em maiúsculas e sem acento (IMPUGNACAO, INCLUSAO, RECOLHIMENTO). O WordPiece original guarda caixa e acento. Uma peça `IMPUGNACAO` não é a superfície `impugnação`, e uma peça nova em minúscula, se o tokenizador fosse carregado com `do_lower_case` true, deixaria de coincidir com o original, que é false. Forçar minúsculas nesse tokenizador cased foi o erro de desenho. A extensão que serviria ao TAPT precisava nascer de palavras que o WordPiece de base ainda não tinha, em nenhuma caixa e em nenhum acento, e guardar cada grafia que o texto realmente usa.

`01.5_preparacao_corpus_profiling.py` lê os JSON segmentados. O manifesto `corpus_secoes/manifesto.json` registra 1.041.566 documentos, pesos corpo 1,5, cabeçalho 1 e assinatura 0,5, 6.000 vagas e 19.617 grafias selecionadas nessa etapa. A superfície fica com a caixa e o acento. A chave tratada só agrupa grafias da mesma palavra. Essa seleção de 6.000 não é a lista que entrou no tokenizador. `01.6_filtrar_corpus.py` fica com o termo ausente do vocabulário alvo mesmo quando a outra grafia já existe, com no mínimo 4 letras e 20 ocorrências no corpo, em 15.000 vagas tratadas. Os diffs guardam esse número: `bert-base-portuguese-cased_diff.json` tem 15.000 termos e 37.236 grafias; `bert-large-portuguese-cased-legal-mlm_diff.json` tem 15.000 termos tratados e 37.418 grafias. O 03 acrescenta cada grafia, inicializa o vetor pela média dos subtokens atuais, deixa `do_lower_case` false e não põe marca de seção.

A conta de `valida_token.py` sobre esses `tokenizer.json`, a mesma `limpa_resume` que tira acento e baixa a caixa, está em `valida_token_familias.json` e na seção 8. Nenhuma peça acrescentada cai numa forma que o original já cobria. As 15.000 chaves tratadas e as 15.001 formas novas diferem de uma unidade. Os dois números ficam como os arquivos os deram. Não foram arredondados um no outro.

Qwen e RoBERTa entraram porque a conversa quis ver se o BPE deles, estendido com termos do PJe, encurtaria a sequência mais do que o WordPiece cased. No prefixo de 1.024.000 os dois BPE originais ficam mais longos que o BERT: Qwen2.5 em 2,3937 e RoBERTa em 2,5681, contra 2,0563. A RoBERTa com 200 termos chega a 2,3312 no mesmo prefixo. A diferença (2,5681 − 2,3312) / 2,5681 = 0,0922 fica abaixo de 0,10, com `held_out` false, e o juízo da queda continua pendente. O Qwen3 só tem protocolo, sem taxa. Estender o BPE não mostrou, nestes arquivos, vantagem que justificasse servir esses tokenizadores junto dos BERT. Eles saem do produto deste experimento e, se voltarem, voltam na adaptação com o tokenizador que o próprio modelo já traz.

O S5-nano da Maritaca é continuação do Qwen3.5-4B, BPE de byte, cerca de 4,2 bilhões de parâmetros, como está em `docs/viabilidade_dapt_slm.md`. Esse documento já registra que copiar o WordPiece do PJe para ele não tem lugar: apaga a matriz lexical. A fertilidade do S5 neste PJe não foi medida. Ele não recebe `vocab_stjiris` nem `vocab_bertimbau`.

## 8. O que fica para servir

Dois tokenizadores cased, mais o original de 29.794 peças, que é o mesmo conjunto nas três famílias. BERTimbau base e BERTimbau large estendidos têm o mesmo conjunto de peças. Os pesos não são os mesmos: o base tem hidden 768 e 12 camadas, o large tem hidden 1024 e 24 camadas, e o vetor novo de cada um é a média dos subtokens do modelo que o recebeu. O STJ estendido não é esse conjunto: 279 superfícies só no STJ, 97 só no BERTimbau, 53 formas normalizadas de cada lado.

A unidade semântica é o token depois de minúscula e sem acento. Ela não entra no juízo. O juízo continua com 1,3971 e 0,3168, que são o WordPiece em minúsculas.

| família | arquivo | peças | unidades semânticas | colisões de caixa e acento | peças novas | formas novas | forma já coberta pelo original |
|---|---|---:|---:|---:|---:|---:|---:|
| as três, original | `tokenizadores/<família>/original/tokenizer.json` | 29.794 | 25.884 | 3.910 (13,12%) | 0 | 0 | — |
| `stj_iris` estendido | `tokenizadores/stj_iris/expandido/tokenizer.json` e `vocab_stjiris/` | 67.212 | 40.885 | 26.327 (39,17%) | 37.418 | 15.001 | 0 |
| `bertimbau` e `bertimbau_large` estendidos | `tokenizadores/bertimbau/expandido/` e `tokenizadores/bertimbau_large/expandido/` | 67.030 | 40.885 | 26.145 (39,00%) | 37.236 | 15.001 | 0 |

A corrida do depurador que o operador colou confirma a linha do STJ: base 29.794, total 67.212, únicos 40.885, colisões 26.327 (39,17%). O aviso do `BertForMaskedLM` nessa mesma corrida, `pooler` inesperado e `cls.predictions.*` ausente, descreve o checkpoint: `config` é `BertModel`. A cabeça de MLM não está no arquivo e nasce de novo quando alguém pede `BertForMaskedLM`. O vocabulário não é o que o aviso chama de corrompido. O TAPT que usar `vocab_stjiris` ou `vocab_bertimbau_large` treina essa cabeça.

Fertilidade desse produto, texto plano, os dois lados cased, já na seção 6. No recorte de 1.042.000 documentos ela é a taxa que interessa para dizer se a janela encurtou:

| tokenizador | tokens por palavra | queda contra o STJ original 2,0566 | palavras em 512 |
|---|---:|---:|---:|
| STJ original | 2,0566 | 0 | 249 |
| `vocab_stjiris` | 1,8305 | 0,1099 | 280 |
| `vocab_bertimbau_large` | 1,9008 | 0,0758 | 269 |

No recorte de 20.000 as taxas são 2,2186, 1,9410 (queda 0,1251) e 2,0347 (queda 0,0829). O portão de 0,10, neste par, passa no STJ estendido e fica aquém no BERTimbau large. A queda abaixo de 0,10 encerra a extensão do BERTimbau como ganho de janela já demonstrado. Os dois tokenizadores seguem assim mesmo para o teste de TAPT e de DAPT, ao lado do original, porque esse teste mede desempenho do encoder e não repete a fertilidade. O 1,3971 do `vocab.txt` não é candidato a esse teste: foi medido com minúsculas e o 05 não o instalou no STJ.

O que ainda pode melhorar, e não está medido:

- Registrar a fertilidade cased numa métrica própria, sem escrever por cima de `tokens_por_palavra` 1,3971.
- Separar, na queda 0,3168, a parte que é só caixa e acento.
- Medir o BERTimbau base estendido. As peças são as do large. A taxa 1,9008 é a do large.
- Repetir a extensão cased fora de `ids_treino.json`. As taxas da seção 6 são recortes pareados, com `held_out` que o benchmark da extensão não marcou como o held-out do WordPiece.
- Uma lista acima de 15.000 chaves tratadas, se o objetivo for fazer o BERTimbau passar de 0,10. Não há corrida dessa lista.
- F1 de NER e tempo com comprimento real. Padding 512 não corta FLOP de atenção.
- Taxa do `Qwen/Qwen3-4B-Base` e a queda da RoBERTa estendida no held-out. A do mesmo prefixo, 0,0922, já ficou abaixo de 0,10.

`valida_token.py` continua carregando o original e o estendido com `do_lower_case` false, imprime o tamanho e as unidades semânticas, e ainda carrega o `BertForMaskedLM` com `resize_token_embeddings` no comprimento de cada tokenizador. Antes desse carregamento grava `valida_token_familias.json`, para o relatório sobreviver se a cabeça de MLM falhar. O arquivo também guarda as peças acrescentadas, quantas delas já tinham forma no original, as formas novas e a comparação entre famílias.
