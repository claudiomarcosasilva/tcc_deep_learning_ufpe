# 01. Cronologia, Piso Heurístico (`SEG-01`), Distribuição dos *Buckets* e Rotulagem Densa em 3 Estados Contíguos

Este documento apresenta, em **ordem cronológica**, a evolução metodológica e de engenharia da trilha de segmentação estrutural: (1) o proêmio exploratório (`SBERT` de layout + piso heurístico `SEG-01`); (2) a **prospecção bibliográfica e arquitetural** da **Rotulagem Densa em 3 Estados Contíguos (`CABECALHO` / `CORPO` / `ASSINATURA`) com Decodificação Viterbi Monotônica ($0 \to 1 \to 2$)** *(Dense 3-State Sequence Labeling; forma curta: **`3-Estados Denso`** / Estados Planos (3 classes))*; (3) o particionamento `CNJ-20` *zero leakage* (`SEG-D01`) e a **distribuição física completa dos *buckets* (`np.memmap`)** com a auditoria forense do bug `old/`; e (4) o ciclo *Smoke v2 → Full L40* que fundamentou a seleção do **`STJ-IRIS + DAPT + vocabulário estendido (67,2k)`**.

---

## Linha do Tempo Cronológica da Trilha de Segmentação

| Ordem | Marco / Fase (Data UTC) | Objetivo / Achado Principal |
| :---: | --- | --- |
| **1** | **Base Comum — Tokenizador `STJ-IRIS 67,2k` + DAPT (`12/11/2026`+)** | Vocabulário cased estendido (`29.794 → 67.212`, queda `-10,99%` em fertilidade) e backbone `Large (24 camadas)` pós-DAPT herdados da fase comum |
| **2** | **Proêmio `SBERT` + Piso `SEG-01` (`06/11` e reavaliação cega)** | `Sentence-BERT` atingiu `k-NN = 0,8912` em layout sem delimitar offsets; âncoras (`SEG-01`) deixam `64,70%` do teste em `fallback` |
| **3** | **Prospecção `3-Estados Denso` + Viterbi Monotônico ($0 \to 1 \to 2$)** | Formulação via classificação densa por token + reconciliação triangular (`stride=64`) + DP monotônica garantidora de `0` violações |
| **4** | **Dataset `dataset_cnj20` (`SEG-D01`, `01/12 11:33 UTC`)** | `250.000` docs alinhados (`90.401` processos `CNJ-20`), `0` colisões, `0` gaps geométricos, `TV tipo_documento = 0,001065` |
| **5** | **Buckets `v1` + *Smokes* `old/` (`01/12 11:54–13:34 UTC`)** | Primeira geração de buckets gerou truncamento silencioso de cauda: *smokes* `old/` acusaram `ASSINATURA ±80 = 57,2%–61,0%` |
| **6** | **Buckets `v2` (`01/12 14:45–14:57 UTC`) + *Smokes v2* (`16:12–17:03 UTC`)** | Trava `--min-cobertura-assinatura 0.98` restaurou `ASSINATURA = 100,00%` e economia real de **`-9,83%` tokens** no `stjiris` |
| **7** | **Ablação Full L40 (`01/12 23:05` → `02/12 11:55 UTC`)** | `seg_stjiris` (`SEG-05`) vs. `seg_bert` (`SEG-06`) vs. `seg_stjiris_desotimizado` (`SEG-07`) → **escolha de `seg_stjiris`** |

---

## 1. Por que Heurísticas e Âncoras (`SEG-01`) São Insuficientes

O script [`01_baseline_ancoras.py`](../../../transf_experimentos/m5_segmentacao/fronteira/workspace/novos_experimentos/segmentacao/fronteira/01_baseline_ancoras.py) implementa o piso determinístico esperado antes de qualquer encoder neural:
- **Início de `CORPO`:** primeira linha iniciada por `"Vistos"`, `"VISTOS"`, `"RELATÓRIO"`, `"Relatório"`, `"Trata-se"` ou `"Cuida-se"`.
- **Início de `ASSINATURA`:** última linha contendo `"Documento assinado eletronicamente"`, `"Assinado eletronicamente"`, `"Juiz Federal"`, `"Juíza Federal"`, `"Desembargador"` ou `"Desembargadora"`.
- **Regra de descarte (`fallback`):** caso qualquer uma das duas marcas falte ou apareça invertida, o documento não recebe partição válida.

*(Nota de contexto: conforme documentado no próprio cabeçalho de `SEG-01`, o experimento prévio com Sentence-BERT já havia demonstrado separação por layout com `k-NN = 0,8912`, porém sem capacidade de delimitar offsets de caractere.)*

Aplicando [`01_baseline_ancoras.py`](../../../transf_experimentos/m5_segmentacao/fronteira/workspace/novos_experimentos/segmentacao/fronteira/01_baseline_ancoras.py) diretamente sobre os **`25.002` documentos** do teste cego (``dataset_cnj20/test.jsonl`` (não depositado em `transf_estatisticas`)), observa-se o abismo entre o piso simbólico e os encoders treinados:

| Regime de Leitura sobre o Teste Cego (`N = 25.002`) | Documentos | `CORPO ±80` | `ASSINATURA ±80` | Ambas Fronteiras `±80` | `Span Exato` (match perfeito) |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Condicional (`regra = "ancora"`)** | `8.825` (`35,30%`) | `0,9123` (`91,23%`) | `1,0000` (`100,00%`) | `0,9123` (`91,23%`) | `0,4220` (`11.173 / 26.475` spans) |
| **Incondicional (`16.177` fallbacks = erro)** | **`25.002` (`100,00%`)** | **`0,3220` (`32,20%`)** | **`0,3530` (`35,30%`)** | **`0,3220` (`32,20%`)** | **`0,1490` (`11.173 / 75.006` spans)** |
| **Encoders Fine-Tuned (`SEG-05`..`07`, referência)** | **`25.002` (`100,00%`)** | **`0,9961–0,9969`** | **`1,00000`** | **`0,9961–0,9969`** | **`0,9930–0,9936` (`Span Exato F1`)** |

**Conclusão diagnóstica do `SEG-01`:**
1. **`64,70%` de cegueira estrutural (`16.177 / 25.002` docs):** certidões, termos de audiência, atos ordinatórios, decisões sem fórmula *"Vistos"* ou peças com assinatura abreviada fogem das expressões fixas e caem em `fallback`.
2. **Deslocamento fino mesmo quando a âncora dispara:** mesmo nos `35,30%` de documentos onde ambas as âncoras existem, a regra acerta apenas `42,20%` dos spans exatos em caracteres (erros por ementa anterior ao *"RELATÓRIO"*, preâmbulos de autuação ou variações de parágrafo).

---

## 2. Engenharia do Dataset `dataset_cnj20` (`SEG-D01`): *Zero Leakage* e Estratificação

O estágio [`01_preparar_dataset_segmentacao_cnj20.py`](../../../transf_experimentos/m5_segmentacao/dataset_cnj20/workspace/novos_experimentos/segmentacao/dataset_segmentacao_cnj20/01_preparar_dataset_segmentacao_cnj20.py) gerou a massa canônica em [`resumo_experimentos/segmentacao/dataset_cnj20/`](../../../transf_estatisticas/m5_segmentacao/dataset_cnj20) cruzando `dapt_mlm_250000` com `dados_experimentos/segmentados/posicoes` (ver [`manifesto_segmentacao_cnj20.json`](../../../transf_estatisticas/m5_segmentacao/dataset_cnj20/manifesto_segmentacao_cnj20.json)).

### Garantias de integridade e isolamento
- **Alinhamento geométrico integral:** `250.000` documentos lidos e `250.000` validados — **`0` duplicados**, **`0` posições ausentes**, **`0` desalinhamentos geométricos**, **`0` gaps ou bordas não residuais** e **`0` divergências de comprimento em caracteres**.
- **Prevenção estrita de vazamento de rótulo:** o texto de entrada é integralmente texto plano sem inserção de tokens artificiais como `[CABECALHO]`, `[CORPO]` ou `[ASSINATURA]`.
- **Isolamento estrito por processo (`CNJ-20`):** `90.401` processos únicos distribuídos com **`0` colisões** (`colisoes_train_test = 0`, `colisoes_train_validation = 0`, `colisoes_validation_test = 0`).

| Split | Documentos | `CNJ-20` únicos | Nº Tipos distintos | Tamanho médio (chars) | Mediana (chars) | Tokens MLM médio | Tamanho JSONL (MB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`train`** (`80%`) | `199.996` | `72.319` | `119` | `5.079,1` | `1.406` | `1.058,1` | `1.118,2` (`1.172.495.951 B`) |
| **`validation`** (`10%`) | `25.002` | `9.041` | `61` | `5.076,8` | `1.403` | `1.057,7` | `139,7` (`146.528.907 B`) |
| **`test`** (`10%`) | `25.002` | `9.041` | `59` | `5.013,6` | `1.395` | `1.044,5` | `138,2` (`144.893.085 B`) |
| **Total** | **`250.000`** | **`90.401`** | `119` *(no treino)* | `~5.072` | `~1.405` | `~1.057` | **`1.396,1` MB** |

### Preservação estratificada (`Distância de Variação Total — TV ≤ 0,02`)
| Dimensão Estratificada | `TV (train vs. test)` | `TV (train vs. validation)` | Limiar TCC |
| --- | ---: | ---: | ---: |
| `tipo_documento` | `0,001065` | `0,001092` | `<= 0,020` |
| `faixa_curriculum` (`facil` / `intermediario` / `dificil`) | `0,000010` | `0,000035` | `<= 0,020` |
| `classe_densidade` (`baixo` / `medio` / `alto` / `altissimo`) | `0,000050` | `0,000030` | `<= 0,020` |
| `bucket_mlm_64` (`33` faixas de comprimento) | `0,008818` | `0,009689` | `<= 0,020` |

---

## 3. Engenharia de *Buckets* `np.memmap` (`SEG-D02`) e Auditoria do Bug em `old/`

O gerador [`02_gerar_buckets_segmentacao.py`](../../../transf_experimentos/m5_segmentacao/dataset_cnj20/workspace/novos_experimentos/segmentacao/dataset_segmentacao_cnj20/02_gerar_buckets_segmentacao.py) pré-tokeniza os `3` splits com `offset_mapping`, empacota em janelas deslizantes (`max_length = 512`, `stride = 64`, ordenamento `por_comprimento` em `8` *buckets* de treino + `2` de validação + `2` de teste) e grava os vetores `char_starts`, `char_ends`, `doc_idx`, `win_idx`, `labels` e `tem_fronteira` diretamente em disco via `np.memmap`.

### 3.1 O Incidente `old/` e o Papel Decisivo do Smoke Test

Na primeira geração preliminar dos *buckets* (registrada em [`dataset_segmentacao_cnj20/experimento_02.jsonl`](../../../transf_estatisticas/m5_segmentacao/dataset_cnj20/experimento_02.jsonl) às `2026-12-01T11:54:29Z`), cada modelo possuía apenas `289k–304k` janelas de treino (`289.298` `stjiris`, `293.950` `bertimbau_large`, `304.270` `stjiris_desotimizado`), indicando redução inicial de `7,33%`. Os *smoke tests* executados logo depois às `13:34 UTC` (hoje preservados para auditoria em ``modelos_treinados/old/`` (não depositado em `transf_estatisticas`)) revelaram imediatamente uma **anomalia severa na fronteira de `ASSINATURA`**:

| Indicador no Teste Cego (`n = 25.002`) | Smoke `v1` (`old/seg_smoke_stjiris`) | Smoke `v2` Oficial (`seg_smoke_stjiris`) | Causa Diagnóstica |
| --- | ---: | ---: | --- |
| Horário de execução (UTC) | `2026-12-01 13:34` | `2026-12-01 16:12` | *Buckets* regenerados entre `14:45` e `14:57 UTC` |
| Janelas no smoke treino (`15k` docs) | `23.180` | `33.572` (`+44,8%`) | Remoção do corte prematuro nas janelas de cauda |
| Tokens avaliados no teste (`n = 25.002`) | `10.450.041` | `33.235.098` (`3,18×`) | Cobertura integral do corpo e cauda das peças |
| Tokens `CORPO` / `ASSINATURA` no teste | `4,91M` / `1,25M` | `26,77M` / `2,13M` | No `v1`, `~41%` das assinaturas finais ficavam de fora |
| `taxa_fronteira_assinatura (±80)` | **`0,609871` (`60,99%`)** *(bert `60,0%`, desot `57,2%`)* | **`1,000000` (`100,00%`)** | Salto de **`+39,01 pp`** apenas por integridade dos dados |
| `erro_caracteres_assinatura p99` | `286,0` chars *(média `88,41`)* | **`0,0` chars** *(média `0,01`)* | Sem truncamento, a cauda é detectada na letra exata |
| `IoU Macro` / `Span Exato F1` | `0,85679` / `0,72158` | **`0,99696` / `0,97600`** | Impediu desperdiçar `~17 h` de L40 em *buckets* defeituosos |

Após o achado, o gerador recebeu a trava de segurança **`--min-cobertura-assinatura 0.98`** (bloqueando qualquer execução cuja cobertura de `label = 2` fique abaixo de `98%`) e os *buckets* definitivos foram regenerados com sucesso (`14:45–14:57 UTC`).

### 3.2 Volume Definitivo e Distribuição Completa dos *Buckets* `v2` (`buckets_cnj20`)

Os *buckets* definitivos foram estruturados por ordenação de comprimento (`--agrupamento por_comprimento`, `max_length = 512`, `stride = 64`) em **`8` shards de treino**, **`2` de validação** e **`2` de teste** via `np.memmap`.

#### Distribuição por shard do modelo vencedor (`stjiris`, `67.212` tokens)

| Split / Shard | Documentos | Janelas Totais | Janelas c/ Fronteira | Faixa `min..max` tokens | Preenchimento Médio | Tokens Úteis |
| --- | ---: | ---: | ---: | :---: | ---: | ---: |
| `buckets_treino / bucket_000` | `50.081` | `50.081` | `50.081` (`100%`) | `67 .. 242` | `30,70%` | `7.872.261` |
| `buckets_treino / bucket_001` | `50.081` | `50.081` | `50.080` (`100%`) | `242 .. 315` | `54,86%` | `14.066.987` |
| `buckets_treino / bucket_002` | `50.081` | `50.081` | `50.081` (`100%`) | `315 .. 388` | `68,25%` | `17.499.113` |
| `buckets_treino / bucket_003` | `49.693` | `50.081` | `49.822` (`99,5%`) | `388 .. 512` | `86,90%` | `22.282.438` |
| `buckets_treino / bucket_004` | `22.296` | `50.081` | `28.305` (`56,5%`) | `512 .. 512` | `100,00%` | `25.641.472` |
| `buckets_treino / bucket_005` | `22.388` | `50.080` | `26.288` (`52,5%`) | `512 .. 512` | `100,00%` | `25.640.960` |
| `buckets_treino / bucket_006` | `21.368` | `50.080` | `25.285` (`50,5%`) | `512 .. 512` | `100,00%` | `25.640.960` |
| `buckets_treino / bucket_007` | `23.110` | `50.080` | `26.245` (`52,4%`) | `512 .. 512` | `100,00%` | `25.640.960` |
| `buckets_validacao / 000 + 001` | `25.002` *(únicos)* | `83.281` | `37.878` (`45,5%`) | `67..512` / `512` | `76,20%` / `100%` | `37.566.474` |
| `buckets_teste / 000 + 001` | `25.002` *(únicos)* | `82.382` | `37.899` (`46,0%`) | `67..512` / `512` | `75,78%` / `100%` | `37.072.182` |

#### Comparativo de distribuição e compressão entre os `3` tokenizadores

| Split / Indicador | `stjiris` (`67.212` vocab) | `bertimbau_large` (`67.030` vocab) | `stjiris_desotimizado` (`29.794` vocab) | Economia `stjiris` vs. `desot` |
| --- | ---: | ---: | ---: | ---: |
| **Cortes de comprimento (`bucket_000..003`)** | `242 / 315 / 388 / 512` | `247 / 329 / 404 / 512` | `244 / 350 / 431 / 512` | Mais peças cabem sem quebrar janela |
| **Janelas de Treino** *(com fronteira)* | **`400.645`** *(306.187)* | `409.689` *(313.834)* | `431.111` *(330.755)* | **`-7,07%`** (`-30.466` janelas) |
| **Tokens Úteis (Treino)** | **`164.285.151`** | `169.912.178` | `181.704.658` | **`-9,59%`** (`-17,42M` tokens) |
| **Janelas de Validação** *(tokens)* | **`83.281`** (`37,57M`) | `85.475` (`38,81M`) | `91.341` (`41,91M`) | **`-8,82%`** (`-10,36%` tokens) |
| **Janelas de Teste** *(tokens)* | **`82.382`** (`37,07M`) | `84.493` (`38,30M`) | `90.193` (`41,34M`) | **`-8,66%`** (`-10,33%` tokens) |
| **Total Corpus (`3` splits)** | **`566.308` janelas · `238,92M` tok** | `579.657` janelas · `247,02M` tok | `612.645` janelas · `264,96M` tok | **`-7,56%` janelas · `-9,83%` tokens** |

> **Nota sobre o confronto `reducao_pct_tokens_stjiris_vs_original`:** o registro combinado inicial das `11:54 UTC` gravou `7,33%` (marcado como *frustrada* diante da expectativa teórica de `10%`) ainda sobre os *buckets* `v1` truncados; nos *buckets* `v2` integrais usados em todo o treinamento e avaliação oficial, a redução efetiva alcança **`9,83%` em tokens totais** (`10,33%` no teste cego e `10,36%` na validação), praticamente empatando com a meta de `10%`.

---

## 4. Prospecção, Literatura e Vantagens da **Rotulagem Densa em 3 Estados Contíguos** (`3-Estados Denso`) com Viterbi Monotônico

### 4.1 Fundamentação na Literatura e Prospecção de Alternativas

A segmentação estrutural de peças judiciais longas enfrenta restrições distintas da segmentação de documentos curtos ou artigos científicos: um documento do PJe pode ultrapassar dezenas de milhares de caracteres e obedecer a uma ordenação física invariante (`CABECALHO` $\to$ `CORPO` $\to$ `ASSINATURA`). Na literatura de NLP Jurídico:
- **Bhattacharya et al. (2019)** e **Kalamkar et al. (2022)** demonstram a eficácia de modelos neurais sequenciais para papéis retóricos em decisões judiciais, porém assumindo segmentação prévia por sentenças — premissa frágil em acervos escaneados/HTML convertidos onde `\n` é irregular ou quebra no meio de tabelas/cabeçalhos.
- **Malik et al. (NLLP / EMNLP 2022)** (*Semantic Segmentation of Legal Documents via Rhetorical Roles*) formalizam a transição entre seções jurídicas e propõem sinais auxiliares de troca de rótulo (*Label Shift*), mostrando que a codificação densa com coerência sequencial reduz ruído de fronteira.
- **Viterbi (1967)** e **Lafferty et al. (2001, CRFs)** estabelecem a decodificação por programação dinâmica como mecanismo ótimo $O(T \cdot |S|^2)$ para impor restrições estruturais sobre sequências de log-probabilidades locais.

Durante a prospecção do projeto, cinco formulações alternativas foram contrastadas com a solução adotada:

| Alternativa Prospectada | Limitação Crítica no PJe/TRF3 | Solução Adotada (**Rotulagem Densa em 3 Estados Contíguos + Viterbi Monotônico**) |
| --- | --- | --- |
| **1. Âncoras / Regex (`SEG-01`)** | Só dispara em `35,30%` do teste (`64,70%` em `fallback`); acerta apenas `14,90%` dos spans | Generaliza para `100%` dos formatos (`99,66% CORPO`, `100,0% ASSINATURA`) |
| **2. Classificador por sentença isolada** | Falha quando cabeçalho e corpo dividem a mesma linha ou há `\n` espúrio; perde precisão de caractere | Rotulagem **subtoken a subtoken** preservando `char_start` e `char_end` exatos |
| **3. Regressão direta de 2 ponteiros `(b1, b2)`** | Incompatível com peças `>512` tokens que excedem a janela do Transformer | Fatiamento completo com *sliding window* (`512`, `stride=64`) e reconciliação triangular |
| **4. Classificação densa com `argmax` cru** | Gera saltos/retrocessos impossíveis no miolo (`287–327` violações no full; `1.350–1.846` nos smokes) | **Viterbi Monotônico ($0 \to 1 \to 2$)** garante **`0` violações** em tempo $O(T)$ |
| **5. CRF linear irrestrito no treino** | Adiciona sobrecarga computacional no treino em `493M` tokens e permite retrocessos se a matriz não for mascarada | Treino leve com `CrossEntropyLoss` + DP determinística restrita na inferência (zero hiperparâmetros extras) |

### 4.2 Formulação `3-Estados Denso` e Reconciliação Triangular

Cada encoder (`AutoModelForTokenClassification`, `num_labels = 3`) é otimizado no treino com `CrossEntropyLoss(ignore_index = -100)` sobre tokens válidos (`[CLS]`, `[SEP]` e `[PAD]` mascarados). Como documentos longos atravessam múltiplas janelas de `512` tokens (`stride = 64`), a função `reconciliar_janelas_segmentacao()` em [`telemetria_segmentacao.py`](../../../transf_experimentos/m5_segmentacao/finetune/workspace/novos_experimentos/segmentacao/finetune/telemetria_segmentacao.py) agrega as log-probabilidades de todas as janelas sobrepostas para cada par único `(char_start, char_end)` usando **peso triangular**:

$$w_k = \max\big(1,\ \min(d_{\text{esq},k},\ d_{\text{dir},k})\big)$$

onde $d_{\text{esq},k}$ e $d_{\text{dir},k}$ são as distâncias do subtoken $k$ às bordas internas da janela (com preservação integral na primeira borda do documento e na última borda da peça), atenuando incertezas causadas pelo corte abrupto no limite dos `512` tokens.

### 4.3 Programação Dinâmica: Viterbi Monotônico (`0 → 1 → 2`)

Após a reconciliação em sequência única ao longo do documento, `viterbi_monotonico_3estados()` resolve em $O(T)$ a partição ótima global restringindo as transições possíveis:
- **Permitidas:** `0 → 0`, `0 → 1`, `1 → 1`, `1 → 2`, `2 → 2`.
- **Proibidas estruturalmente ($\Delta \notin \{0, 1\}$):** regressões (`1 → 0`, `2 → 1`, `2 → 0`) e salto direto (`0 → 2` sem corpo).

Na prática sobre os `25.002` documentos de teste, o `argmax` cru ainda produz **centenas de violações pontuais** por ruído local em cabeçalhos extensos ou anexos intermediários, enquanto o Viterbi elimina **`100%`** das inconsistências:

| Modelo (Teste Cego, `25.002` docs) | Violações do `argmax` cru | Violações após Viterbi Monotônico | Redução de Ilegalidades |
| --- | ---: | ---: | ---: |
| **`seg_smoke_stjiris` / `bert` / `desot`** | `1.350` / `1.846` / `1.552` | **`0` / `0` / `0`** | **`-100%`** |
| **`seg_stjiris` (`SEG-05`)** | `287` | **`0`** | **`-100%`** |
| **`seg_bert` (`SEG-06`)** | `327` | **`0`** | **`-100%`** |
| **`seg_stjiris_desotimizado` (`SEG-07`)** | `308` | **`0`** | **`-100%`** |

### 4.4 Posição Técnica sobre a Ablação *Label Shift* (`SEG-08`, Malik et al., 2022)

O script [`05_treinar_avaliar_segmentacao.py`](../../../transf_experimentos/m5_segmentacao/finetune/workspace/novos_experimentos/segmentacao/finetune/05_treinar_avaliar_segmentacao.py) já contém implementada a ablação `--usar-label-shift` (cabeça binária auxiliar inspirada em Malik et al., NLLP/EMNLP 2022, com `lambda_shift = 0,5`, `pos_weight_shift = 15,0` e `peso_shift_viterbi = 1,0` somado aos arcos `0 → 1` e `1 → 2`). Contudo, após os resultados de `SEG-05..07`, **a execução completa de `SEG-08` tornou-se cientificamente redundante neste ciclo** por três evidências empíricas objetivas:
1. **`ASSINATURA` já atingiu o teto absoluto (`1,00000`):** `25.002` de `25.002` documentos com `0` caracteres de erro em todos os três modelos base (`1 → 2` já saturado em `100%`).
2. **`CORPO` já opera em `99,66%–99,69%` (`±80`) e `99,01%–99,04%` (`0 chars exato`):** margem restante inferior a `0,35 pp`.
3. **Núcleo irredutível consensual:** dos `78–98` erros (`>80 chars`) por modelo, **`56` documentos falham simultaneamente nos 3 backbones distintos** (sobretudo `_termodeaudiencia`, `_certidao` e `_decisao` de estrutura atípica), indicando limite intrínseco da rotulação de referência (*label noise* / ambiguidade estrutural), não ausência de sinal de transição na cabeça classificadora.

---

## 5. Receita Efetiva de Treinamento e Ambiente Computacional (`NVIDIA L40`)

| Parâmetro / Recurso | Configuração Oficial Realizada (`SEG-05`, `SEG-06`, `SEG-07`) | Smoke `v2` (`15k / 3k`) |
| --- | --- | --- |
| **Host / Hardware** | `pje-inference` · `NVIDIA L40` (`45.457,6 MB` VRAM) · `AMD EPYC 7773X` (`14` threads) · `70,76 GB` RAM | Idêntico (`L40`) |
| **Stack de Software** | PyTorch `2.8.0+cu128` · Transformers `5.24.1` · CUDA `12.8` · `SDPA` + `TF32` | Idêntico |
| **Precisão Numérica** | `fp32_pesos_bf16_autocast` (`fp32 master` + `autocast bf16`, zero *underflow*) | Idêntico |
| **Regime de Adaptação** | **Full Fine-Tuning** (`100%` treinável: `371,67M` `stjiris`; `371,48M` `bert`; `333,35M` `desot`) | Idêntico |
| **Épocas / Lote Efetivo** | **`3` épocas** · `batch = 32` · `accum = 1` · `gradient_checkpointing = False` | `1` época · `batch = 32` |
| **Otimizador e Schedule** | AdamW (`lr = 2e-5`, `weight_decay = 0,01`, *cosine decay*, `warmup_ratio = 0,06`, `seed = 42`) | Idêntico |
| **Passos Totais** | `37.575` (`stjiris`) · `38.424` (`bert`) · `40.437` (`desot`) | `1.052` · `1.079` · `1.138` |
| **VRAM Pico (Alocada / Reservada)** | `21,76 / 27,24 GB` (`stjiris`) · `21,76 / 27,69 GB` (`bert`) · `21,33 / 29,98 GB` (`desot`) | `21,33–21,76 GB` alocada |
| **Checkpoint Salvo (`melhor_checkpoint`)** | `1.425,08 MB` (`stjiris`) · `1.424,34 MB` (`bert`) · `1.272,32 MB` (`desot`) | Mesmo tamanho por backbone |

---

## 6. Síntese da Cadeia de Decisão pelo `STJ-IRIS + DAPT + Vocabulário Estendido (67,2k)`

1. **Partida em `tokenizer.md` + DAPT (`Large`, 24 camadas):** único tokenizador cased a romper `-10%` de fertilidade em `1,042M` documentos (`-10,99%`), reduzindo subsequentemente os *buckets* `v2` da segmentação em **`-9,83%` de tokens totais** e **`-7,56%` de janelas**.
2. **Validação rápida via *Smokes v2* após correção de `old/`:** corrigido o truncamento de cauda, `seg_smoke_stjiris` atingiu `ASSINATURA = 100,0%` e `CORPO ±80 = 0,9908` em `11,00 min` (`11,00m` vs. `12,83m` do BERTimbau e `12,30m` do desotimizado).
3. **Consolidação na Ablação Full L40 ([Setor 2](02_comparativo_modelos_e_convergencia.md)):** frente ao empate estatístico com o desotimizado em `CORPO ±80` (McNemar `p = 0,2912`, `Δ = 0,032 pp`), **`seg_stjiris`** vence em **precisão no caractere exato (`99,044%`)**, **`Span Exato F1` (`0,993627`)**, **calibração (`ECE = 0,000435`, sem degradação de NLL na época 3)**, **menor ruído pré-Viterbi (`287` vs. `308`/`327`)**, **`-8,77%` de tempo de treino (`339,9 min`)** e **`+9,58%` de vazão (`39,24 docs/s`)**.
