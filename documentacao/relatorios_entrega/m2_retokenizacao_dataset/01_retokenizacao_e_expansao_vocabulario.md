# M2 — Desdobramento 1: Retokenização, Expansão de Vocabulário Cased e Inicialização de Embeddings

Este documento consolida os experimentos da frente `base_comum/tokenizer` (`BC-01` a `BC-14`, `01.5`, `01.6`), a cadeia reprodutível de scripts em [`scripts_experimentos/preparacao_modelo/`](../../../experimentos/m2_dataset/dataset_creator/workspace/scripts_experimentos/preparacao_modelo/03_estender_vocabulario.py) e as medições consolidadas em `docs/experimentos/base_comum/tokenizer/relatorio_finalizacao.md` (a fonte ficou no repositório de laboratório) e [`valida_token_familias.json`](../../../estatisticas/m2_vocabulario/tokenizer/valida_token_familias.json).

---

## 1. Diagnóstico Inicial dos Tokenizadores de Partida (`BC-01`)

Os backbones bidirecionais adotados no projeto — **`BERTimbau-large`** (`neuralmind/bert-large-portuguese-cased`) e **`STJ-IRIS`** (`stjiris/bert-large-portuguese-cased-legal-mlm`) — compartilham exatamente o mesmo vocabulário WordPiece *cased* (`do_lower_case=False`):

- **Tamanho original:** **`29.794` peças** (equivalentes a **`25.884` unidades semânticas** após normalização de caixa e acento; `3.910` colisões de caixa/acento, ou `13,12%`).
- **Fertilidade inicial medida no PJe TRF3 (`02_benchmark_fertilidade.py`):**
  - Recorte pareado de **`1.042.000` documentos** (`540.879.878` palavras): **`1.112.373.056` tokens** → **`2,0566` tokens/palavra** (`249,0` palavras úteis por janela de `512` tokens).
  - Prefixo de **`1.024.000` documentos** (`532.716.254` palavras): **`2,0563` tokens/palavra** (`1.095.438.141` tokens).
  - Subamostra de **`20.000` documentos** (`7.526.781` palavras): **`2,2186` tokens/palavra** (`230,8` palavras por janela de `512`).

Como siglas jurídicas/previdenciárias (`INSS`, `CNIS`, `RMI`, `DIB`, `DER`, `OAB`, `RPV`, `CEAB`), verbetes forenses e flexões nominais são fragmentados em várias subpalavras sem conteúdo semântico autônomo, a janela fixa de `512` posições sofre truncamento prematuro em sentenças, decisões e acórdãos.

---

## 2. Engenharia da Extensão Cirúrgica *Cased* e Inicialização Informada (`01.5`, `01.6`, `03_estender_vocabulario.py`)

Em vez de substituir a matriz lexical do zero, os scripts `01.5_preparacao_corpus_profiling.py`, `01.6_filtrar_corpus.py` e [`scripts_experimentos/preparacao_modelo/03_estender_vocabulario.py`](../../../experimentos/m2_dataset/dataset_creator/workspace/scripts_experimentos/preparacao_modelo/03_estender_vocabulario.py) executaram uma extensão cirúrgica preservando caixa e acentuação (`do_lower_case=False`):

1. **Profiling Seccional Ponderado (`1.041.566` documentos segmentados do M1):** atribuiu-se peso **`1,5` ao `corpo`**, **`1,0` ao `cabecalho`** e **`0,5` à `assinatura_rodape`**.
2. **Critério de Seleção (`01.6_filtrar_corpus.py` e `selecionar_termos`):** selecionaram-se termos completamente ausentes do vocabulário alvo (mesmo em outra caixa/acento), com mínimo de **`4` caracteres** e **`>= 20` ocorrências no corpo**, dentro de `15.000` chaves tratadas (**`15.001` unidades semânticas novas** distintas após normalização, com **`0` formas já cobertas pelo vocabulário original**). Em `03_estender_vocabulario.py`, o campo `vocab_extensao` (ou `arquitetura: "secoes"`) ignora o teto legado `TETO_CAMINHO_ANTIGO = 4000` para injetar a lista completa.
3. **Preservação de Grafias Reais e Flag `--sem-marcas`:** todas as grafias observadas no corpus foram adicionadas como `added_tokens` em `tokenizer.json`, enquanto as 6 tags estruturais `TOKENS_SECAO` (`[CABECALHO]`, `[/CABECALHO]`, `[CORPO]`, `[/CORPO]`, `[ASSINATURA_RODAPE]`, `[/ASSINATURA_RODAPE]`) ficaram deliberadamente de fora por padrão (`--sem-marcas` com precedência sobre `--marcas-secao`), mantendo compatibilidade direta com NER e texto plano.
4. **Inicialização Informada pela Média dos Subtokens (`estender` em `03_estender_vocabulario.py`):** para evitar choque de gradiente na camada de entrada durante o DAPT (Tai et al., 2020; Hewitt, 2021; Minixhofer et al., 2022; Hong et al., 2021 — *AVocaDo*; Dobler & de Melo, 2023 — *FOCUS*), cada novo termo $t$ é decomposto em seus subtokens originais $S(t)$ via `_subtokens(tokenizer, termo, unk, linhas)` (removendo `unk_token_id` e índices fora da matriz base) e inicializado em precisão `float32`:
   $$\mathbf{e}_{\text{novo}}(t) = \begin{cases} \dfrac{1}{|S(t)|} \sum_{s \in S(t)} \mathbf{e}(s), & \text{se } S(t) \neq \emptyset \\ \bar{\mathbf{e}} = \dfrac{1}{|\mathcal{V}_{\text{base}}|} \sum_{v \in \mathcal{V}_{\text{base}}} \mathbf{e}(v), & \text{se } S(t) = \emptyset \end{cases}$$
   Em seguida, o vetor é convertido ao `dtype` da matriz (`novo_peso[id_linha] = vetor.to(dtype=novo_peso.dtype)`). Em `03_estender_vocabulario.py`, o fallback é exatamente a média global `peso.mean(dim=0)` (enquanto nas rodadas finais de M3 com ruído regulador para os `16` tokens sem subwords aplicou-se dispersão $\sigma = 0,01$).
5. **Proteções de Integridade de Índices e Persistência (`_ids_atribuidos`, `tokens_adicionados.joblib`):**
   - `linhas = max(len(tokenizer), max(ids) + 1)` antes de `modelo.resize_token_embeddings(linhas)`, prevenindo desalinhamento caso `add_tokens` atribua índices além de `len(tokenizer)` ou repita IDs / caia em `unk_token_id` ou `< antes`.
   - Persistência dupla ao lado dos pesos: `termos_adicionados.json` (com `"inicializacao": "media_dos_subwords"`) e [`tokens_adicionados.joblib`](../../../experimentos/m2_dataset/dataset_creator/workspace/scripts_experimentos/preparacao_modelo/03_estender_vocabulario.py#L36) (mapa `grafia -> id`), além de guarda de idempotência (`ja_cobre`, exigindo `--refazer` para sobrescrever pesos).

### Dimensão dos Vocabulários *Cased* Gerados (`valida_token_familias.json`)

| Família / Checkpoint | Base | Peças Totais | Unidades Semânticas | Colisões Caixa/Acento | Peças Novas | Formas Novas |
|---|---|---:|---:|---:|---:|---:|
| **Original (`stj_iris` / `bertimbau`)** | `29.794` padrão | `29.794` | `25.884` | `3.910` (`13,12%`) | `0` | `0` |
| **`vocab_stjiris` (Estendido)** | `stjiris/bert-large-portuguese-cased-legal-mlm` | **`67.212`** | `40.885` | `26.327` (`39,17%`) | **`+37.418`** | `15.001` |
| **`vocab_bertimbau_large` / `vocab_bertimbau`** | `neuralmind/bert-large-portuguese-cased` / `base` | **`67.030`** | `40.885` | `26.145` (`39,00%`) | **`+37.236`** | `15.001` |

*(Diferença entre as duas famílias: `53` formas normalizadas exclusivas de cada lado — `279` superfícies exclusivas no `STJ-IRIS` vs `97` no `BERTimbau` — devido à filtragem contra `vocab_stj_iris.txt` de `29.794` peças).*

---

## 3. Cadeia Reprodutível de Scripts em `scripts_experimentos/preparacao_modelo/`

| Script | Papel no Pipeline de Vocabulário | Entradas e Regras Determinísticas | Artefatos Produzidos |
|---|---|---|---|
| **[`01_candidatos_vocabulario.py`](../../../experimentos/m2_dataset/dataset_creator/workspace/scripts_experimentos/preparacao_modelo/01_candidatos_vocabulario.py)** | Levantamento exploratório de termos processuais e siglas fatiados | Regex `_PALAVRA` (`>=4` letras, filtrando `>=8` chars ou MAIÚSCULAS normalizadas NFKD), `_SIGLA` (`[A-Z]{2,8}`) e `25` `TERMOS_ESPERADOS` de controle (`EXEQUENTE`, `LITISCONSORTE`, `RPV`, `CEAB`, `INSS`, `ACÓRDÃO`) | `candidatos_vocabulario.json` |
| **[`02_benchmark_fertilidade.py`](../../../experimentos/m2_dataset/dataset_creator/workspace/scripts_experimentos/preparacao_modelo/02_benchmark_fertilidade.py)** | Medição comparativa de fertilidade (`tokens / palavra`) | Palavras via `texto.split()`; tokens via `tokenizer(texto, add_special_tokens=False, truncation=False)` sem simular números sem `transformers` | `fertilidade.json` |
| **[`03_estender_vocabulario.py`](../../../experimentos/m2_dataset/dataset_creator/workspace/scripts_experimentos/preparacao_modelo/03_estender_vocabulario.py)** | Extensão lexical *cased* e inicialização pela média dos subwords | Seleção `vocab_extensao` / `candidatos_frequentes`, controle `--marcas-secao` vs `--sem-marcas`, `resize_token_embeddings`, guarda `ja_cobre` / `--refazer` | `tokenizer.json`, pesos `AutoModel`, `termos_adicionados.json`, `tokens_adicionados.joblib` |
| **[`04_fertilidade_pos_retreino.py`](../../../experimentos/m2_dataset/dataset_creator/workspace/scripts_experimentos/preparacao_modelo/04_fertilidade_pos_retreino.py)** | Validação estritamente *held-out* do WordPiece retreinado | Exclui `ids_treino.json` (`fora_do_treino`); carrega `BertTokenizerFast(vocab_file=vocab, do_lower_case=True)` sem ler o `tokenizer.json` incompleto de `5` peças; bloqueia sobrescrita de `fertilidade.json`; avalia `PORTA_QUEDA = 0,10` | `fertilidade_pos_retreino.json` |

---

## 4. Comparativo Completo de Fertilidade e Ganho na Janela de `512` Tokens

| Recorte Avaliado | Tokenizador | Vocabulário | Documentos | Palavras | Tokens | Tokens / Palavra | Queda Relativa | Palavras em `512` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Pareado *Cased* (`1,042M`) | `STJ-IRIS` / `BERTimbau` Original | `29.794` | `1.042.000` | `540.879.878` | `1.112.373.056` | **`2,0566`** | `0,00%` | **`249,0`** |
| Pareado *Cased* (`1,042M`) | **`vocab_stjiris` (Estendido Cased)** | **`67.212`** | `1.042.000` | `540.879.878` | **`990.090.769`** | **`1,8305`** | **`-10,99%`** (`-122,3M` tok) | **`280,0`** (`+31,0`) |
| Pareado *Cased* (`1,042M`) | **`vocab_bertimbau_large` (Estendido)** | **`67.030`** | `1.042.000` | `540.879.878` | **`1.028.089.318`** | **`1,9008`** | **`-7,58%`** (`-84,3M` tok) | **`269,0`** (`+20,0`) |
| Pareado *Cased* (`20k`) | `STJ-IRIS` Original | `29.794` | `20.000` | `7.526.781` | — | `2,2186` | `0,00%` | `230,8` |
| Pareado *Cased* (`20k`) | `vocab_stjiris` (Estendido Cased) | `67.212` | `20.000` | `7.526.781` | — | `1,9410` | `-12,51%` | `263,8` |
| Pareado *Cased* (`20k`) | `vocab_bertimbau_large` (Estendido) | `67.030` | `20.000` | `7.526.781` | — | `2,0347` | `-8,29%` | `251,6` |
| *Held-out* WordPiece Piloto | `WordPiece PJe` (*lower-case*) | `32.768` | `1.022.907` | `530.934.260` | — | `1,3987` | `-31,99%` | `366,1` |
| *Held-out* WordPiece Retreino | `WordPiece PJe` (*lower-case*) | `35.768` | `18.907` | `9.977.384` | — | **`1,3971`** | **`-31,68%`** | **`366,5`** |
| Prefixo BPE (`1,024M`) | `Qwen2.5-1.5B-Instruct` (BPE orig.) | `151.643` | `1.024.000` | `532.716.254` | — | `2,3937` | `+16,41%` vs BERT | `213,9` |
| Prefixo BPE (`1,024M`) | `BR_BERTo` RoBERTa (orig. / `+200`) | `150.000` / `150.200` | `1.024.000` | `532.716.254` | — | `2,5681` / `2,3312` | `-9,22%` interna | `199,4` / `219,6` |

> **Verificação quantitativa exata:** com a redução de fertilidade *cased* de `2,0566` para `1,8305` (`-10,99%`), cada janela de `512` tokens no `vocab_stjiris` comporta **`280,0` palavras** contra **`249,0` palavras** no tokenizador original (`+31,0` palavras por janela, ou **`+12,45%`** de capacidade lexical sem perda de caixa/acento), economizando `122.282.287` tokens no acervo de `1,042M` documentos e superando o portão de `10%` de redução definido para o experimento.

---

## 5. Auditoria Crítica e Decisões de Produto

1. **Por que o WordPiece PJe retreinado (`1,3971`) não substituiu o `vocab_stjiris`:** conforme documentado no próprio [`04_fertilidade_pos_retreino.py`](../../../experimentos/m2_dataset/dataset_creator/workspace/scripts_experimentos/preparacao_modelo/04_fertilidade_pos_retreino.py#L29-L33) (`wordpiece_do_lower_case: true`) e em `tokenizer/relatorio_finalizacao.md` (Seções 5 e 7), o `vocab.txt` do WordPiece PJe foi treinado em minúsculas, misturando o ganho de vocabulário jurídico com o efeito de ignorar caixa e acento; além disso, o `tokenizer.json` gravado continha apenas `5` peças especiais e a tentativa `BC-10` não executou transferência da matriz lexical. Assim, `1,3971` permanece registrado como teto teórico em *lower-case*, enquanto `vocab_stjiris` (`67.212`) e `vocab_bertimbau_large` (`67.030`) seguiram para o DAPT no M3.
2. **Descarte da extensão BPE (`Qwen` / `RoBERTa`):** `Qwen2.5` (`2,3937`) e `BR_BERTo` (`2,5681 → 2,3312`, `-9,22%` abaixo de `PORTA_QUEDA = 0,10`) fragmentaram mais que o BERT original; no `S5-nano` (`maritaca-ai/S5-nano`, BPE de byte sobre Qwen3.5-4B), copiar WordPiece PJe apagaria a matriz lexical pré-treinada.
3. **Interação com o comprimento real e *packing*:** reduzir a fertilidade só economiza FLOPs de atenção ($O(L^2)$) quando combinado com *sequence packing* ou *dynamic padding*, reduzindo o número total de janelas geradas (efeito posteriormente confirmado nos *buckets* de NER e Classificação, com reduções de `-9,07%` e `-4,14%` em janelas/tokens).
