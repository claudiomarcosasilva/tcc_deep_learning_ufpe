> Registro original da ordem de execução no servidor `192.168.15.15`. Para rodar de forma autônoma, use [`COMO_RODAR.md`](../../../transf_experimentos/m2_vocabulario/tokenizer/workspace/COMO_RODAR.md) do workspace.

# Fluxo de ativação — tokenizer

## Ambiente

Os passos abaixo rodam no servidor de execução `192.168.15.15`. O Demiurgo-dev (`192.168.15.27`, RTX 3060 de 6 GB) não executa este fluxo: `recusar_treino_no_demiurgo()` encerra o treino lá.

Confira o host e os discos antes de gravar:

```bash
hostname -s
ip -4 -br addr show scope global
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python3 -c "import torch; print(torch.__version__, torch.cuda.get_device_name(0), torch.cuda.is_bf16_supported())"
findmnt -T /srv/refator/trabalho_tcc_deep/resumo_experimentos -o TARGET,SOURCE,OPTIONS
findmnt -T /datasets -o TARGET,SOURCE,OPTIONS
findmnt -T /volume/sdb1 -o TARGET,SOURCE,OPTIONS
df -hT / /datasets /volume/sdb1 /srv/refator/trabalho_tcc_deep/resumo_experimentos
```

O que precisa estar de pé:

| peça | valor neste host |
|---|---|
| GPU | RTX 5060 Ti, cerca de 15,5 GB, bf16 |
| Python | 3.14.4, PyTorch 2.13.0+cu130 |
| checkout | `/srv/refator/trabalho_tcc_deep` (`protocolo.REPO`; os treinadores saem de `scripts_experimentos/`) |
| leitura | `/datasets/dados_experimentos/` |
| depósito | `/srv/refator/trabalho_tcc_deep/resumo_experimentos/base_comum/tokenizer/` |

Fertilidade, protocolo, candidatos, vocabulário e embeddings deste experimento saem nesse depósito. A extensão cased gravou `vocab_bertimbau/`, `vocab_bertimbau_large/` e `vocab_stjiris/`. O ciclo cased usa `vocab_stjiris`. O WordPiece usa `wordpiece_pje/` (`vocab.txt`; o `tokenizer.json` dessa pasta tem 5 peças). `stj_wordpiece_pje/` é a transferência do experimento 05 no estado em que foi gravada: `vocab_size` 5, e esse passo não fornece o modelo do ciclo. A trilha de acréscimo ao BPE usa subpastas novas: `fertilidade_bpe_qwen/`, `fertilidade_bpe_roberta/`, `bpe_qwen/`, `bpe_roberta/`, `fertilidade_bpe_qwen_estendido/` e `fertilidade_bpe_roberta_estendido/`. Essa trilha não regrava `fertilidade.json`, `fertilidade_pos_retreino.json`, `vocab_bertimbau/`, `wordpiece_pje/` nem `stj_wordpiece_pje/`. O `--saida` não aponta para `/datasets_experimentos/entrada_ner/`, `/datasets_experimentos/entrada_ner/datasets_modelos/` nem `/volume/sdb1/checkpoints_tcc/`.

```bash
cd /srv/refator/trabalho_tcc_deep
python3 -c "import transformers, tokenizers, peft; print('ok')"
```

O cache do Hugging Face fica no disco `/`. Não aponte cache, checkpoint nem temporário para `/volume/sdb2` nem para `/datasets`. Encoder usa bf16, `num_workers=8` e `pin_memory`. Qwen usa QLoRA nf4 em 4-bit. O pré-treino causal tenta FlashAttention-2 e cai para a atenção padrão se o pacote não carregar. O fine-tuning de resumo exige FlashAttention-2.

Pacotes que o import pede, se o comando acima falhar: `torch`, `transformers`, `tokenizers`, `peft`, `bitsandbytes`. Não instale outra CUDA por cima da 13.0.

No fim:

```bash
python3 novos_experimentos/base_comum/atualizar_acompanhamento.py
```

Esse comando lê `/srv/refator/trabalho_tcc_deep/resumo_experimentos/` e reescreve `metricas.md`, `resultados.md` e o confronto de `resumo.md` no checkout em que rodou.

## Ordem

A fertilidade já medida continua no texto plano de `textos_limpos_total`. O vocabulário novo nasce de `segmentados/json`, a mesma pasta da amostra de corpos. O ciclo cased é a extensão por média em `vocab_stjiris`: no recorte pareado, texto plano e os dois lados cased, a queda contra o STJ original passa de 0,10. `vocab_bertimbau_large` fica aquém nesse mesmo recorte. O WordPiece do 09 e a transferência do 05 são o outro caminho, vocabulário novo em minúsculas e matriz reescrita por inteiro. A fertilidade dessa extensão foi chamada à mão e não entrou no jsonl.

A amostra `08_amostra_corpos.py` guarda só o corpo, com cota proporcional ao último parêntese do nome e piso de 20 documentos. O limite de 125.000 está em `resumo_experimentos/base_comum/adaptacao/corpos_125000/`. Os quartis desse manifesto descrevem o tamanho do corpo. Eles não entram na cota nem neste tokenizer. `(Sentença)` vira `_sentenca`. `(Sentenca tipo E)` vira `_sentencatipoe`. Quando o título tem um parêntese no meio, o campo `tipo_documento` do JSON pode ter ficado com o primeiro. A vaga usa o último. Esse desencontro entra em `divergencias_tipo_documento`.

### 1. Fertilidade — experimento 01

Textos fora de `ids_treino.json`. Como esse arquivo ainda não existe, o recorte é o limite de 20.000, não o acervo inteiro.

```bash
python3 novos_experimentos/base_comum/tokenizer/01_fertilidade_tokenizers.py \
  --textos /datasets/dados_experimentos/textos_limpos_total \
  --saida /srv/refator/trabalho_tcc_deep/resumo_experimentos/base_comum/tokenizer \
  --limite 20000 --executar
```

| saída | caminho |
|---|---|
| taxa por tokenizer | `/srv/refator/trabalho_tcc_deep/resumo_experimentos/base_comum/tokenizer/fertilidade.json` |
| protocolo | `/srv/refator/trabalho_tcc_deep/resumo_experimentos/base_comum/tokenizer/protocolo.json` |
| retorno | `/srv/refator/trabalho_tcc_deep/resumo_experimentos/base_comum/tokenizer/experimento_01.jsonl` |

Qwen e RoBERTa não entram neste passo. `--incluir-qwen` e `--incluir-roberta` são ablações.

### 1.5. Corpus por seção

Lê `textos.cabecalho`, `textos.corpo` e `textos.assinatura_rodape`. Não lê o ChatML nem o texto delimitado com marcas. A superfície guarda caixa e acento. A chave tratada só reúne as grafias: `decisao` aponta para `DECISÃO`, `decisão` e `Decisão`. O peso é 1,5 no corpo, 1 no cabeçalho e 0,5 na assinatura. As 6.000 vagas seguem a proporção de documentos de cada tipo e cada tipo fica com pelo menos 25% da vaga média. Número de processo e conectivo curto permanecem no cache e ficam fora das 6.000. Sem `--refazer`, a segunda chamada reabre o cache.

```bash
python3 novos_experimentos/base_comum/tokenizer/01.5_preparacao_corpus_profiling.py \
  --origem /datasets/dados_experimentos/segmentados/json \
  --saida /srv/refator/trabalho_tcc_deep/resumo_experimentos/base_comum/tokenizer/corpus_secoes \
  --limite 20000 --executar
```

| saída | caminho |
|---|---|
| conjuntos com caixa e acento | `corpus_secoes/corpus_cabecalho.txt`, `corpus_corpo.txt`, `corpus_assinatura_rodape.txt` |
| dicionário tratado → grafias | `corpus_secoes/dic_corpus_cabecalho.json`, `dic_corpus_corpo.json`, `dic_corpus_assinatura_rodape.json` |
| frequência total, por seção e por tipo | `corpus_secoes/profiling_palavras.jsonl` |
| 6.000 chaves e as grafias | `corpus_secoes/selecao_6000.json` |
| documentos, tipos e divergências | `corpus_secoes/manifesto.json` |

O prefixo desses caminhos é `/srv/refator/trabalho_tcc_deep/resumo_experimentos/base_comum/tokenizer/`. No Demiurgo, sem `--limite` de até 20.000, o script recusa `segmentados/json`. O acervo inteiro é `--limite 0` no servidor de treino. O cache depositado é esse acervo: 1.041.566 documentos (`manifesto.json`, `limite` 1.041.566). A seleção de 6.000 em `selecao_6000.json` não é a lista da extensão.

### 1.6. Filtro pelo tokenizer alvo

Não relê o acervo. Compara o vocab do STJ IRIS com o do BERTimbau-base e, para cada um, fica com as palavras do cache que esse tokenizer ainda parte. Entram palavras com mais de três letras, ocorrência no corpo de pelo menos 20 e score alto. O piso pedido é 5% das vagas por tipo; com muitos tipos o piso efetivo encolhe até a maior cota igual que cabe. O que sobra entra pelo score. `--novos` é o tamanho da lista. A grafia fica de fora quando o tokenizer já tem essa palavra, também se a diferença for só a caixa ou o acento. A contagem da linha continua sendo a da palavra tratada.

```bash
python3 novos_experimentos/base_comum/tokenizer/01.6_filtrar_corpus.py \
  --cache /srv/refator/trabalho_tcc_deep/resumo_experimentos/base_comum/tokenizer/corpus_secoes \
  --novos 15000 --executar
```

| saída | caminho |
|---|---|
| diferença e grafias do STJ IRIS | `corpus_secoes/bert-large-portuguese-cased-legal-mlm_diff.json` |
| diferença e grafias do BERTimbau-base | `corpus_secoes/bert-base-portuguese-cased_diff.json` |

Um caminho local, como `vocab_bertimbau/tokenizer.json` ou um `vocab.txt`, entra com `--alvo` repetido. O prefixo é o mesmo depósito do tokenizer.

Cada `tratada` escolhida abre `dic_corpus_corpo.json`, `dic_corpus_cabecalho.json` e `dic_corpus_assinatura_rodape.json`. Os itens dessas listas que o alvo ainda não tem formam `vocab_extensao`. `candidatos_frequentes` repete essa lista, com a contagem da palavra tratada.

Os diffs depositados têm 15.000 tratadas. `corpus_secoes/bert-base-portuguese-cased_diff.json` tem 37.236 grafias e foi filtrado contra `vocab_bertimbau/tokenizer.json`, que já tinha 206 peças maiúsculas além das 29.794 (`pecas_alvo` 30.000). `corpus_secoes/bert-large-portuguese-cased-legal-mlm_diff.json` tem 37.418 grafias e foi filtrado contra `acervo_1024000/vocab_stj_iris.txt` (29.794). O STJ leva as maiúsculas frequentes que o base já tinha.

### Papel do 02 — experimento 02

`02_candidatos_vocabulario.py` (BC-02) não varre o acervo e não grava `candidatos_vocabulario.json` a partir de `selecao_6000.json`. Sem `--executar`, grava o protocolo e aponta a lista em `vocab_extensao`. Com `--executar`, reabre esses diffs nos três dicionários. O legado `scripts_experimentos/preparacao_modelo/01_candidatos_vocabulario.py` não é chamado por ninguém.

### 2. Extensão por média — experimento 03

A fonte dos termos é `vocab_extensao` quando o diff a traz. `candidatos_frequentes` repete essa lista e só vira fonte se `vocab_extensao` não existir. Com `vocab_extensao`, ou com `arquitetura: secoes`, o teto é o tamanho da lista: o script não corta em 4.000. O corte de 4.000 fica no caminho `candidatos_frequentes` sem essa arquitetura, e o mínimo continua 20 ocorrências.

Marcas de seção ficam de fora. O legado só as acrescenta com `--marcas-secao`. O ponto passa `--sem-marcas`, que tem precedência. NER e segmentação leem texto sem essas marcas.

Cada grafia entra com `add_tokens`. O vetor novo é a média dos subtokens do modelo carregado e fica na linha do id que essa chamada atribui. O tamanho antigo da matriz não entra nessa conta: matriz e tokenizer podem divergir. Termo que cai no desconhecido recebe a média da matriz. A gravação é um `BertModel`, sem cabeça de MLM. `BertTokenizerFast.from_pretrained` lê `tokenizer_config.json` e `tokenizer.json`. O WordPiece original de 29.794 fica em `model.vocab` e as grafias novas ficam em `added_tokens`. Essas pastas não têm `vocab.txt`.

Se `--saida` já tem `tokenizer.json` cobrindo os termos pedidos, o script para e não reescreve os pesos. `vocab_bertimbau/`, `vocab_bertimbau_large/` e `vocab_stjiris/` são esse caso. Regravar pede `--refazer` e não faz parte desta ativação. `tokens_adicionados.joblib`, ao lado, é o mapa grafia → id dos tokens acrescentados. `from_pretrained` continua em `tokenizer.json`.

O ciclo cased usa `vocab_stjiris`. No recorte pareado, texto plano e os dois lados cased, a queda contra o STJ original passa de 0,10 nessa pasta e fica aquém em `vocab_bertimbau_large`. O 1,3971 do WordPiece não entra nesta conta.

No recorte de 1.042.000 documentos e 540.879.878 palavras, o STJ original ficou em 2,0566, `vocab_stjiris` em 1,8305 (queda 0,1099) e `vocab_bertimbau_large` em 1,9008 (queda 0,0758). Arquivos: `acervo_1024000/fertilidade_stj_estendido/fertilidade.json` e `acervo_1024000/fertilidade_bertimbau_estendido/fertilidade.json`. Em 512 tokens esse recorte cabe 249 palavras no STJ original, 280 em `vocab_stjiris` e 269 em `vocab_bertimbau_large`.

No recorte de 20.000 documentos e 7.526.781 palavras, o STJ original ficou em 2,2186, `vocab_stjiris` em 1,9410 (queda 0,1251) e `vocab_bertimbau_large` em 2,0347 (queda 0,0829). A taxa 2,2186 confere com a fertilidade já conhecida desse prefixo. Arquivos: `fertilidade_stj_estendido/fertilidade.json` e `fertilidade_bertimbau_estendido/fertilidade.json`.

Essas quatro corridas foram chamadas à mão em `02_benchmark_fertilidade.py`, sem `gravar()`, e não sobrescreveram o `fertilidade.json` da raiz. Sem linha no jsonl, o juízo de `queda_relativa` não se move.

```bash
python3 novos_experimentos/base_comum/tokenizer/03_estender_vocabulario.py \
  --modelo neuralmind/bert-base-portuguese-cased \
  --candidatos /srv/refator/trabalho_tcc_deep/resumo_experimentos/base_comum/tokenizer/corpus_secoes/bert-base-portuguese-cased_diff.json \
  --saida /srv/refator/trabalho_tcc_deep/resumo_experimentos/base_comum/tokenizer/vocab_bertimbau \
  --confirmar --executar
```

`vocab_bertimbau_large` repete o diff do base. Os vetores novos nascem dos subtokens do large. Não é uma cópia do base.

```bash
python3 novos_experimentos/base_comum/tokenizer/03_estender_vocabulario.py \
  --modelo neuralmind/bert-large-portuguese-cased \
  --candidatos /srv/refator/trabalho_tcc_deep/resumo_experimentos/base_comum/tokenizer/corpus_secoes/bert-base-portuguese-cased_diff.json \
  --saida /srv/refator/trabalho_tcc_deep/resumo_experimentos/base_comum/tokenizer/vocab_bertimbau_large \
  --confirmar --executar
```

`vocab_stjiris` usa o diff do STJ.

```bash
python3 novos_experimentos/base_comum/tokenizer/03_estender_vocabulario.py \
  --modelo stjiris/bert-large-portuguese-cased-legal-mlm \
  --candidatos /srv/refator/trabalho_tcc_deep/resumo_experimentos/base_comum/tokenizer/corpus_secoes/bert-large-portuguese-cased-legal-mlm_diff.json \
  --saida /srv/refator/trabalho_tcc_deep/resumo_experimentos/base_comum/tokenizer/vocab_stjiris \
  --confirmar --executar
```

| pasta | base | novos | vocab_size | hidden | camadas | embeddings | pesos |
|---|---|---:|---:|---:|---:|---|---|
| `vocab_bertimbau/` | `neuralmind/bert-base-portuguese-cased` | 37.236 | 67.030 | 768 | 12 | `[67030, 768]` | `model.safetensors` 550 MB |
| `vocab_bertimbau_large/` | `neuralmind/bert-large-portuguese-cased` | 37.236, as do diff do base | 67.030 | 1024 | 24 | `[67030, 1024]` | `model.safetensors` 1,49 GB |
| `vocab_stjiris/` | `stjiris/bert-large-portuguese-cased-legal-mlm` | 37.418 | 67.212 | 1024 | 24 | `[67212, 1024]` | `model.safetensors` 1,49 GB |

O retorno do ponto continua em `experimento_03.jsonl`. Sem `vocab_extensao` e sem `arquitetura: secoes`, o caminho `candidatos_frequentes` corta em 4.000. Marcas de seção só entram no legado com `--marcas-secao`. Rodar de novo os três comandos acima, sem `--refazer`, encontra a cobertura e deixa `model.safetensors`, `tokenizer.json`, `config.json` e `termos_adicionados.json` como estão.

### 4. WordPiece do PJe — experimento 04

Piloto de 20.000 textos, vocabulário 32.768. O acervo inteiro (`--limite 0 --confirmar`) não faz parte desta ativação.

```bash
python3 novos_experimentos/base_comum/tokenizer/09_treinar_wordpiece.py \
  --origem /datasets/dados_experimentos/textos_limpos_total \
  --saida /srv/refator/trabalho_tcc_deep/resumo_experimentos/base_comum/tokenizer/wordpiece_pje \
  --limite 20000 --vocab-size 32768 --min-frequency 2 \
  --executar
```

| saída | caminho |
|---|---|
| vocabulário | `/srv/refator/trabalho_tcc_deep/resumo_experimentos/base_comum/tokenizer/wordpiece_pje/vocab.txt` |
| ids que treinaram o vocabulário | `/srv/refator/trabalho_tcc_deep/resumo_experimentos/base_comum/tokenizer/wordpiece_pje/ids_treino.json` |
| retorno | `/srv/refator/trabalho_tcc_deep/resumo_experimentos/base_comum/tokenizer/experimento_04.jsonl` |

A fertilidade que decide o WordPiece mede documentos fora de `ids_treino.json`. Repita o passo 1 com outro recorte depois deste arquivo existir.

`09_treinar_wordpiece.py` não usa `vocab_bertimbau_large` nem o STJ. Treina `BertWordPieceTokenizer()` do zero nos `.txt`, com minúsculas ligadas no construtor, e grava `wordpiece_pje/vocab.txt`. O `tokenizer.json` dessa pasta tem 5 peças. O 1,3971 continua a taxa desse `vocab.txt` medida com minúsculas. A queda 0,3168 mistura vocabulário novo com perda de caixa e acento. As taxas da extensão cased não substituem esse número.

### 5. Transferência de embeddings — experimento 05

Só depois do passo 4. O experimento 05 usa dois tokenizers. `--modelo` é o STJ, dono dos pesos e tokenizer antigo: copia o vetor do token que já existe, usa a média dos subtokens quando não existe, e a média global no resto. `--tokenizer-novo` `wordpiece_pje` é o tokenizer que passa a valer e que foi gravado. Este passo troca o vocabulário inteiro pelo WordPiece em minúsculas. O 03 acrescenta grafias ao WordPiece cased. São caminhos diferentes.

Do jeito que a pasta está, o 05 não fornece o modelo do ciclo. `transferencia.json` registra `copiados` 5, `novos` 0 e `vocabulario` 5. `vocab_size` 5. O embedding ficou `[5, 1024]`. O encoder large continua, com 391 tensores e 1,2 GB. A leitura foi o `tokenizer.json` de `wordpiece_pje/` (5 especiais), não o `vocab.txt`. O tokenizer cased estendido do STJ é `vocab_stjiris`.

```bash
python3 novos_experimentos/base_comum/tokenizer/10_transferir_embeddings.py \
  --modelo stjiris/bert-large-portuguese-cased-legal-mlm \
  --tokenizer-novo /srv/refator/trabalho_tcc_deep/resumo_experimentos/base_comum/tokenizer/wordpiece_pje \
  --saida /srv/refator/trabalho_tcc_deep/resumo_experimentos/base_comum/tokenizer/stj_wordpiece_pje \
  --confirmar --executar
```

| saída | caminho |
|---|---|
| modelo com a matriz reescrita | `/srv/refator/trabalho_tcc_deep/resumo_experimentos/base_comum/tokenizer/stj_wordpiece_pje/` |
| registro da cópia | `/srv/refator/trabalho_tcc_deep/resumo_experimentos/base_comum/tokenizer/stj_wordpiece_pje/transferencia.json` |
| retorno | `/srv/refator/trabalho_tcc_deep/resumo_experimentos/base_comum/tokenizer/experimento_05.jsonl` |

## Acréscimo ao BPE do Qwen e da RoBERTa

Esta trilha não troca o tokenizer pelo WordPiece do PJe. O held-out desse WordPiece já mediu 1,3987 contra BERTimbau 2,0567 em 1.022.907 documentos (treino de 20.000, 32.768 peças, queda 0,3199) e 1,3971 contra BERTimbau 2,0449 em 18.907 documentos (treino de 1.024.000, 35.768 peças, `min_frequency` 60, queda 0,3168). Esse `vocab.txt` não carrega no Qwen nem na RoBERTa. O `tokenizer.json` do WordPiece ainda tem 5 peças, e a transferência do experimento 05 gravou `vocab_size` 5. Esta trilha não reabre esse passo.

A amostra de 20.000 documentos em `fertilidade.json` (7.526.781 palavras) registrou Qwen 2,5178 e RoBERTa 2,8849, contra BERTimbau e STJ IRIS 2,2186. Isso também não passa o portão: a queda que decide é a do BPE estendido contra o BPE original do mesmo modelo, no held-out, fora de `ids_treino.json`, de pelo menos 0,10.

Os quatro scripts compartilham `novos_experimentos/base_comum/tokenizer/bpe_trilha.py`. Um modelo por ponto. Sem `--executar` o script só grava o protocolo. O cálculo com `transformers` e a cópia das linhas novas rodam no `192.168.15.15`.

A fertilidade do BPE original e a fertilidade posterior são o mesmo script, com outra `--saida`. As duas chamadas usam os mesmos `--textos`, `--limite` e `--ids-treino`. Sem uma lista que deixe documento de fora, a taxa pode ser gravada e a queda do portão não entra no jsonl.

### 6. Fertilidade do BPE do Qwen — experimento 06

```bash
python3 novos_experimentos/base_comum/tokenizer/11_fertilidade_bpe_qwen.py \
  --textos /datasets/dados_experimentos/textos_limpos_total \
  --saida /srv/refator/trabalho_tcc_deep/resumo_experimentos/base_comum/tokenizer/fertilidade_bpe_qwen \
  --limite 20000 --executar
```

Quando houver `ids_treino.json`, a mesma chamada leva `--ids-treino` nesse arquivo. O recorte medido é o primeiro `--limite` de textos fora dessa lista, em ordem de caminho.

| saída | caminho |
|---|---|
| taxa do BPE original | `/srv/refator/trabalho_tcc_deep/resumo_experimentos/base_comum/tokenizer/fertilidade_bpe_qwen/fertilidade.json` |
| documentos medidos | `/srv/refator/trabalho_tcc_deep/resumo_experimentos/base_comum/tokenizer/fertilidade_bpe_qwen/ids_medidos.json` |
| retorno | `/srv/refator/trabalho_tcc_deep/resumo_experimentos/base_comum/tokenizer/experimento_06.jsonl` |

### 7. Fertilidade do BPE da RoBERTa — experimento 07

```bash
python3 novos_experimentos/base_comum/tokenizer/12_fertilidade_bpe_roberta.py \
  --textos /datasets/dados_experimentos/textos_limpos_total \
  --saida /srv/refator/trabalho_tcc_deep/resumo_experimentos/base_comum/tokenizer/fertilidade_bpe_roberta \
  --limite 20000 --executar
```

| saída | caminho |
|---|---|
| taxa do BPE original | `/srv/refator/trabalho_tcc_deep/resumo_experimentos/base_comum/tokenizer/fertilidade_bpe_roberta/fertilidade.json` |
| retorno | `/srv/refator/trabalho_tcc_deep/resumo_experimentos/base_comum/tokenizer/experimento_07.jsonl` |

O `--ids-treino`, quando existir, é o mesmo arquivo do passo 6.

### 8. Acréscimo ao BPE do Qwen — experimento 08

Este passo grava o tokenizer estendido. Não espera a queda de 0,10 e não lê a amostra 2,5178 contra 2,2186. `--confirmar` só registra que o portão continua na fertilidade posterior. O teto é 4.000 termos, no máximo 5.000. O limiar de promoção é 20 ocorrências. Hapax de número CNJ e as marcas de seção ficam de fora. A string só entra se este BPE ainda a parte; a linha nova é a média desses ids. O `--candidatos` abaixo ainda aponta para `candidatos_vocabulario.json`. O ponto 02 não grava mais esse arquivo a partir de `selecao_6000.json`.

```bash
python3 novos_experimentos/base_comum/tokenizer/13_acrescentar_bpe_qwen.py \
  --candidatos /srv/refator/trabalho_tcc_deep/resumo_experimentos/base_comum/tokenizer/candidatos_vocabulario.json \
  --saida /srv/refator/trabalho_tcc_deep/resumo_experimentos/base_comum/tokenizer/bpe_qwen \
  --confirmar --executar
```

| saída | caminho |
|---|---|
| tokenizer e linhas novas | `/srv/refator/trabalho_tcc_deep/resumo_experimentos/base_comum/tokenizer/bpe_qwen/` |
| retorno | `/srv/refator/trabalho_tcc_deep/resumo_experimentos/base_comum/tokenizer/experimento_08.jsonl` |

### 9. Acréscimo ao BPE da RoBERTa — experimento 09

A mesma regra, no BPE de `rdenadai/BR_BERTo`.

```bash
python3 novos_experimentos/base_comum/tokenizer/14_acrescentar_bpe_roberta.py \
  --candidatos /srv/refator/trabalho_tcc_deep/resumo_experimentos/base_comum/tokenizer/candidatos_vocabulario.json \
  --saida /srv/refator/trabalho_tcc_deep/resumo_experimentos/base_comum/tokenizer/bpe_roberta \
  --confirmar --executar
```

| saída | caminho |
|---|---|
| tokenizer e linhas novas | `/srv/refator/trabalho_tcc_deep/resumo_experimentos/base_comum/tokenizer/bpe_roberta/` |
| retorno | `/srv/refator/trabalho_tcc_deep/resumo_experimentos/base_comum/tokenizer/experimento_09.jsonl` |

### 10. Fertilidade posterior — de novo os experimentos 06 e 07

A decisão de seguir o tokenizer estendido lê esta medida. É o mesmo script do passo 6 ou 7, com `--tokenizer` na pasta do acréscimo e `--referencia` na fertilidade do BPE original. Os documentos têm de ser os de `ids_medidos.json` da referência.

```bash
python3 novos_experimentos/base_comum/tokenizer/11_fertilidade_bpe_qwen.py \
  --textos /datasets/dados_experimentos/textos_limpos_total \
  --tokenizer /srv/refator/trabalho_tcc_deep/resumo_experimentos/base_comum/tokenizer/bpe_qwen \
  --referencia /srv/refator/trabalho_tcc_deep/resumo_experimentos/base_comum/tokenizer/fertilidade_bpe_qwen/fertilidade.json \
  --saida /srv/refator/trabalho_tcc_deep/resumo_experimentos/base_comum/tokenizer/fertilidade_bpe_qwen_estendido \
  --limite 20000 --executar
```

```bash
python3 novos_experimentos/base_comum/tokenizer/12_fertilidade_bpe_roberta.py \
  --textos /datasets/dados_experimentos/textos_limpos_total \
  --tokenizer /srv/refator/trabalho_tcc_deep/resumo_experimentos/base_comum/tokenizer/bpe_roberta \
  --referencia /srv/refator/trabalho_tcc_deep/resumo_experimentos/base_comum/tokenizer/fertilidade_bpe_roberta/fertilidade.json \
  --saida /srv/refator/trabalho_tcc_deep/resumo_experimentos/base_comum/tokenizer/fertilidade_bpe_roberta_estendido \
  --limite 20000 --executar
```

Se a chamada original levou `--ids-treino`, a posterior leva o mesmo arquivo. Sem essa lista, ou sem documento excluído, o jsonl fica sem `queda_relativa_bpe_qwen` e sem `queda_relativa_bpe_roberta`. Lista diferente da original interrompe a medida: os documentos têm de coincidir. O retorno continua em `experimento_06.jsonl` e `experimento_07.jsonl`.

### 11. Assentamento dos pesos — bloqueado

QLoRA do Qwen e MLM da RoBERTa não têm script neste experimento. Esse passo gravaria checkpoint e fica na adaptação. Só abre se a queda do passo 10, no held-out, for de pelo menos 0,10. A amostra 2,5178 contra 2,2186 não abre esse passo, nem o held-out do WordPiece.
