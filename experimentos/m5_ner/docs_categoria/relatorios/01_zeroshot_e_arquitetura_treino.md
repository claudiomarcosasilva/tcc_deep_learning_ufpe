# Setor 1 — Linha do Tempo, Proêmio Zero-Shot, Formato `BIOES`, Preparação e Distribuição dos *Buckets*

Este documento apresenta, em **ordem cronológica**, toda a preparação experimental da trilha de NER: (1) o **Zero-Shot como proêmio cego** — que diagnosticou a inviabilidade de rótulos genéricos e forneceu o indício decisivo pró-arquitetura **`BERT Large (24 camadas)`** + expansão vocabular/DAPT (`STJ-IRIS 67,2k`); (2) a escolha de **`BIOES`** como formato ótimo de fronteira; (3) a preparação *zero leakage* em `bioes_cnj20` e a **distribuição física detalhada dos *buckets* (`np.memmap`)**; e (4) a sequência de **testes de *smoke*** até o *Full Fine-Tuning* na `NVIDIA L40`.

---

## Linha do Tempo Cronológica da Trilha NER

| Ordem | Marco / Fase (Data UTC) | Objetivo / Resultado Decisivo |
| :---: | --- | --- |
| **1** | **Base Comum — Tokenizador e DAPT (`12/11/2026`)** | Expansão WordPiece cased (`29.794 → 67.212` no STJ-IRIS; `-10,99%` tokens/palavra em `1,042M` docs, único a bater o portão de `10%`) e DAPT MLM |
| **2** | **Proêmio Zero-Shot (`NER-01` ref. → `NER-10` [21/11] → `NER-11` [23/11])** | Comparação cega `Large (24 cam.)` vs. `Base (12 cam.)` em menção jurídica (`recall 0,8398` vs. `0,6663–0,7997`); `f1_papel = 0,0000` comprova necessidade de SFT |
| **3** | **Dataset `bioes_cnj20` (`30/11 08:29 UTC`)** | Saneamento de `279.323` docs (`75.310` `CNJ-20`), `0` colisões, `0` quebras `BIOES`, balanceamento do treino para `109.007` docs |
| **4** | **Shards `bioes_buckets` (`30/11 12:16–12:22 UTC`)** | Geração em disco via `np.memmap` nos `3` tokenizadores (`8` treino + `4` val + `4` teste), `descarta_spillover = false` |
| **5** | **Série de *Smokes* (`15k × 1 ép.`)** | Smoke 1 (`bf16` puro → *underflow* em `0,7883`) → Smoke 2 (`NER-14`, `fp32+bf16` → `0,8804`) → Bateria Smoke L40 (`stjiris` líder em `strict_macro` e `raros`) |
| **6** | **Ablação Full L40 (`30/11`, `3` épocas × `109.007` docs)** | Duelo `ner_stjiris` (`NER-16`) vs. `ner_bert` (`NER-15`) vs. `ner_stjiris_desotimizado` (`NER-17`) → **seleção de `ner_stjiris`** |

---

## 1. Proêmio Experimental: Zero-Shot como Teste Cego e Indício Arquitetural (`NER-01`, `NER-10`, `NER-11`)

Antes de treinar qualquer modelo ou executar *smokes*, foram executadas avaliações **zero-shot em regime cego** com modelos públicos já treinados em corpus jurídico brasileiro (`LeNER-Br` / `Legal-BERT`). Essa etapa funcionou como **proêmio exploratório** para responder a duas perguntas prévias: (a) um modelo genérico resolve os papéis processuais do PJe? e (b) **qual arquitetura-base (profundidade/família) apresenta maior aplicabilidade natural ao texto processual do TRF3?**

| Experimento | Modelo Público (Tagset LeNER: `7` classes) | Camadas / Hidden | Vocab | Massa Avaliada | `mencao_overlap` (`R / P / F1`) | `f1_mencao_exact` | `f1_lener` | `f1_papel` (PJe) |
| --- | --- | :---: | ---: | --- | :---: | ---: | ---: | ---: |
| **`NER-01`** *(ref. prévia, [`experimento_01.md`](../../zeroshot/workspace/docs/experimentos/ner/zeroshot/experimento_01.md))* | `pierreguillou/ner-bert-large-cased-pt-lenerbr` | **`24` / `1024`** | `29.794` | Validação PJe *(recorte prévio)* | `R =` **`0,8398`** *(c/ tipo `0,7057`)* | — | — | **`0,0000`** |
| **`NER-10`** *(21/11/2026)* | `dominguesm/legal-bert-ner-base-cased-ptbr` | `12` / `768` | `29.794` | `27.932` docs (`211.141` spans) | `0,6663 / 0,2933 / 0,4073` (`2,23M` preds) | `0,1258` | `0,0363` | **`0,0000`** |
| **`NER-11`** *(23/11/2026)* | `pierreguillou/ner-bert-base-cased-pt-lenerbr` | `12` / `768` | `29.794` | `27.932` docs (`211.141` spans) | `0,7997 / 0,3661 / 0,5023` (`2,71M` preds) | `0,1243` | `0,0348` | **`0,0000`** |

### O que o proêmio zero-shot definiu para toda a trilha
1. **Definição pela arquitetura `BERT Large` (`24` camadas, `hidden = 1024`) sobre `BERT Base` (`12` camadas):** em teste cego zero-shot, o backbone `Large` de `24` camadas (`NER-01`) demonstrou a maior sensibilidade de recuperação de menções jurídicas (`recall_mencao_overlap = 0,8398` e `recall com tipo = 0,7057`), superando os modelos `Base` de `12` camadas (`0,7997` no `NER-11` e `0,6663` no `NER-10`). Esse indício cego motivou descartar variantes `Base` na etapa supervisionada e padronizar os três competidores (`modelo_stj`, `modelo_bert` e `modelo_stj_desotimizado`) na família **`Large` (24 camadas)**.
2. **Adoção de `STJ-IRIS + DAPT + vocabulário estendido (67.212)`:** definida a família `Large (24 camadas)`, a escolha inicial de candidato recaiu sobre o `STJ-IRIS` pós-DAPT com extensão cased para `67.212` tokens ([`tokenizer.md`](../../../m2_vocabulario/tokenizer/workspace/docs/experimentos/base_comum/tokenizer.md)), pois no benchmark prévio de `1,042M` documentos apenas o `STJ-IRIS` estendido ultrapassou a meta de `-10%` de redução de fertilidade (`2,0566 → 1,8305` tokens/palavra = **`-10,99%`**, contra `-7,58%` no `BERTimbau Large` estendido), permitindo acomodar mais contexto jurídico em janelas de `512` tokens sem perda de caixa/acento.
3. **Lacuna ontológica irreversível em zero-shot (`f1_papel = 0,0000`):** além da incapacidade de distinguir papéis sintáticos de uma `PESSOA` (`POLO_ATIVO` vs. `POLO_PASSIVO` vs. `ADVOGADO` vs. `MAGISTRADO` vs. `TERCEIRO`), `87.727` spans ouro (`41,55%`, cobrindo `NUMERO_PROCESSO`, `MAGISTRADO`, `OAB`, `VALOR_CAUSA`) nem existem no tagset LeNER, enquanto `1,58M–1,72M` falsos positivos são disparados em citações genéricas.

---

## 2. Escolha do Formato `BIOES` (Formato Ótimo) e Decodificador `ViterbiBIOES`

### Por que `BIOES` é o melhor formato possível para o NER processual
- Comparado ao `IO` (incapaz de separar entidades adjacentes do mesmo tipo, como dois autores ou dois advogados listados em sequência no cabeçalho do PJe) e ao `BIO` tradicional (no qual o término de uma entidade composta só é inferido implicitamente quando surge `O` ou novo `B-`), o esquema **`BIOES`** (*Begin / Inside / Outside / End / Single*) **ancora explicitamente as duas bordas** de entidades multi-palavra (`B-...` na abertura, `E-...` no fechamento) e isola entidades unitárias em tag dedicada (`S-...`).
- Em peças jurídicas em que `ADVOGADO`, `OAB`, `POLO_ATIVO` e `ORGAO_JULGADOR` aparecem colados em blocos densos de cabeçalho ou qualificação, a supervisão explícita de `E-` reduz ambiguidade de limite (*exact span matching*).
- Sobre as **11 classes de entidade** do PJe, foram observadas **`40` tags válidas** ([`label_map.json`](../../../../resumo_experimentos/ner/bioes_buckets/stjiris/label_map.json)): `O` (1), `B-/I-/E-` para todas as `11` classes ($3 \times 11 = 33$) e `S-` para as `6` classes que ocorrem em token lexical único (`OAB`, `POLO_ATIVO`, `POLO_PASSIVO`, `PRAZO`, `TERCEIRO`, `VALOR_CAUSA`), totalizando `1 + 33 + 6 = 40`.

### Papel crítico do `ViterbiBIOES` (`40 × 40`)
Em predições independentes por token (*argmax* cru), surgem transições sintaticamente impossíveis (ex.: `O → I-POLO_ATIVO` ou `B-ADVOGADO → E-OAB`):
- Nos *smokes* (`15k × 1 ép`), o *argmax* cru produziu **`20.649` a `25.112` violações** nos `28.012` documentos de teste.
- Nos modelos completos (`3 ép`), o *argmax* cru ainda produziu **`5.099` (`ner_stjiris`), `5.517` (`ner_bert`) e `5.895` (`ner_stjiris_desotimizado`)** violações.
- Com programação dinâmica **`ViterbiBIOES`** sobre a matriz `40 × 40` de transições legais, todas as violações foram zeradas (`0`), com **`ner_stjiris` exibindo `-13,5%` menos ruído sintático pré-Viterbi** que o controle desotimizado.

---

## 3. Preparação (`bioes_cnj20`) e Distribuição Detalhada dos *Buckets* (`bioes_buckets`)

### 3.1 Saneamento, *Zero Leakage* por `CNJ-20` e Balanceamento (`30/11 08:29 UTC`)
Consolidado em `01_reorganizar_bioes_cnj20.py` ([`manifesto_bioes_cnj20.json`](../../../../resumo_experimentos/ner/bioes_cnj20/manifesto_bioes_cnj20.json)):
- **Universo:** **`279.323` documentos** em **`75.310` processos CNJ-20 únicos** (`0` colisões entre splits, `0` quebras `BIOES`, `0` tags OOV).
- **Splits:** `train_balanceado.jsonl` (**`109.007`** docs / `53.078` `CNJ-20`, elevando peças deduplicadas de `49,51% → 66,09%`, peças longas `>400` tokens de `31,19% → 43,41%` e entropia de tipos de `0,5440 → 0,5578`), `validation.jsonl` (**`27.824`** docs / `7.531` `CNJ-20`), `test.jsonl` (**`28.012`** docs / `7.531` `CNJ-20`) e `ids_cnj20_livres.jsonl` (**`128.243`** docs / `34.235` `CNJ-20` reservados para DAPT/TAPT sem vazamento).

### 3.2 Distribuição Física dos *Buckets* (`np.memmap`, `30/11 12:16–12:22 UTC`)
O empacotador `dataset_creator_bert_ner.py` fatiou os documentos em janelas deslizantes (`max_length = 512`, `stride = 64`, `descarta_spillover = false`, `pad_to_multiple_of = 8`), particionando em **`8` shards de treino**, **`4` de validação** e **`4` de teste** ordenados por comprimento de sequência.

#### Distribuição por shard do modelo vencedor (`stjiris`, `67.212` tokens)

| Split / Shard | Documentos | Janelas | Faixa `min..max` tokens | Preenchimento Médio | Tokens Úteis Totais |
| --- | ---: | ---: | :---: | ---: | ---: |
| `buckets_treino / bucket_000` | `41.569` | `41.569` | `67 .. 299` | `37,68%` | `8.019.339` |
| `buckets_treino / bucket_001` | `41.569` | `41.569` | `299 .. 405` | `68,34%` | `14.545.761` |
| `buckets_treino / bucket_002` | `28.923` | `41.569` | `405 .. 512` | `92,99%` | `19.790.686` |
| `buckets_treino / bucket_003` | `10.059` | `41.569` | `512 .. 512` | `100,00%` | `21.283.328` |
| `buckets_treino / bucket_004` | `10.278` | `41.569` | `512 .. 512` | `100,00%` | `21.283.328` |
| `buckets_treino / bucket_005` | `9.888` | `41.569` | `512 .. 512` | `100,00%` | `21.283.328` |
| `buckets_treino / bucket_006` | `10.090` | `41.568` | `512 .. 512` | `100,00%` | `21.282.816` |
| `buckets_treino / bucket_007` | `10.069` | `41.568` | `512 .. 512` | `100,00%` | `21.282.816` |
| **Subtotal Treino (`stjiris`)** | `109.007` *(únicos)* | **`332.550`** | `67 .. 512` | `87,38%` *(médio)* | **`148.771.402`** |
| `buckets_validacao / 000..003` (`4` shards) | `27.824` *(únicos)* | **`66.045`** | `67..352`, `352..512`, `512` (×2) | `49,7%` / `87,3%` / `100%` | **`28.486.830`** |
| `buckets_teste / 000..003` (`4` shards) | `28.012` *(únicos)* | **`64.865`** | `67..349`, `349..512`, `512` (×2) | `49,4%` / `86,1%` / `100%` | **`27.858.227`** |

#### Comparativo de distribuição e compressão entre os `3` tokenizadores

| Par Modelo–Tokenizador | Vocab | Fronteiras `bucket_000 / 001 / 002` | Janelas Treino | Janelas Val / Teste | Tokens Úteis (`3` splits) | Redução vs. `desot` |
| --- | ---: | :---: | ---: | ---: | ---: | --- |
| `stjiris_desotimizado` | `29.794` | `67..324` / `324..453` / `453..512` (`5` shards de `512`) | `365.700` | `72.718` / `71.345` | `230.000.451` | *baseline (`0%`)* |
| `bertimbau_large` | `67.030` | `67..311` / `311..422` / `422..512` (`5` shards de `512`) | `341.589` | `67.840` / `66.599` | `212.437.488` | **`-6,59%` jan. / `-7,64%` tok** |
| **`stjiris`** | `67.212` | **`67..299` / `299..405` / `405..512`** (`5` shards de `512`) | **`332.550`** | **`66.045` / `64.865`** | **`205.116.459`** | **`-9,07%` jan. / `-10,82%` tok** |

*(Observa-se o efeito direto da compressão vocabular nas bordas: no `stjiris`, `bucket_000` e `bucket_001` encerram em `299` e `405` subtokens contra `324` e `453` no desotimizado — deslocando documentos maiores para dentro de janelas únicas e cortando `33.150` janelas só no treino.)*

---

## 4. Testes de *Smoke* (Ordem Cronológica), Correção Numérica e Escolha do `STJ-IRIS`

### 4.1 Descoberta do *Underflow* em `bf16` puro (`Smoke 1` → `NER-14`)
Experimentações iniciais da trilha (`experimento_01..04`) haviam testado LoRA com truncamento em amostra reduzida antes de migrar para **Full Fine-Tuning** pós-DAPT sobre `bioes_buckets`. Na primeira validação *smoke* (`15k × 1 ép.`) com `bertimbau_large`, carregar os pesos em `bfloat16` puro estagnou o `AdamW` por *underflow* em `step ~750`:

| Iteração Smoke (`15k` docs × `1` ép.) | Precisão | `train_loss` final | `f1_cauda` | `strict_micro` | `strict_macro` |
| --- | --- | ---: | ---: | ---: | ---: |
| **Smoke 1 (diagnóstico de falha)** | `bf16` puro | `0,0512` *(travado)* | `0,7883` | `0,7026` | `0,6068` |
| **Smoke 2 (`NER-14` corrigido, val 1 ép)** | **`fp32` master + `autocast bf16`** | **`0,0152`** | **`0,8907`** *(`+10,24 pp`)* | **`0,8771`** *(`+17,45 pp`)* | **`0,8510`** *(`+24,42 pp`)* |

### 4.2 Bateria *Smoke* Comparativa (`15k × 1 ép.`, Teste Cego `28.012` docs) e Seleção do Modelo
Resolvida a precisão numérica, rodou-se a bateria *smoke* controlada dos três pares na **NVIDIA L40**:
- `smoke_stjiris` (`67,2k + DAPT`): `f1_cauda = 0,8951`, **`strict_macro = 0,8763` (líder)**, **`f1_macro_raros = 0,8326` (`+2,45 pp` sobre `desot` e `+2,86 pp` sobre `bert`)**, **`20.649` violações cruas pré-Viterbi (menor de todos)**.
- `smoke_bertimbau` (`67,0k + DAPT`): `f1_cauda = 0,8931`, `strict_macro = 0,8648`, `f1_macro_raros = 0,8040`, `25.112` violações cruas.
- `smoke_stjiris_desotimizado` (`29,8k`): `f1_cauda = 0,8979`, `strict_macro = 0,8684`, `f1_macro_raros = 0,8081`, `22.246` violações cruas.

Na etapa seguinte (**Full L40**, `109.007 × 3` épocas, ver [Setor 2](02_comparativo_modelos_e_convergencia.md)), a diferença de qualidade estabilizou em **empate técnico** ($\Delta = 0,20\text{ pp} < 0,50\text{ pp}$), consolidando **`ner_stjiris` (`STJ-IRIS + DAPT + vocabulário estendido 67,2k`)** como modelo selecionado por unir teto pleno de qualidade (`f1_cauda = 0,9486`, `strict_macro = 0,9526`), menor taxa de erro sintático pré-Viterbi (`-13,5%`), **economia de `-9,63%` em tempo de GPU (`-33,3 min`)** e **`+7,51%` maior vazão de inferência (`52,13 docs/s`)**.

### Configuração Padronizada Oficial (NVIDIA L40, 48 GB)
- **Precisão:** pesos mestres e estados do otimizador em `fp32` + `torch.autocast(dtype=torch.bfloat16)` + `TF32` + `SDPA`.
- **Lotes & Épocas:** `epocas = 3`, `eval_cada_epoca = 0.5` (`6` validações, seleção por `f1_cauda`), `batch_micro = 32 × accum = 1` (**lote efetivo = `32`**), `batch_eval = 128`, `--sem-gradient-checkpointing`, `workers = 8`, `seed = 42`.
- **Otimizador:** `AdamW`, `lr_encoder = 2e-5`, `lr_cabeca = 1e-4`, *cosine decay* com `warmup_ratio = 0.06`, `weight_decay = 0.01`, `max_grad_norm = 1.0`.
