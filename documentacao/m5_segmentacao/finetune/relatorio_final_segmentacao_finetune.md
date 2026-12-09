# Relatório Final Consolidado — Fine-Tuning de Segmentação Estrutural (`3-Estados Denso` / Viterbi Monotônico, `CNJ-20`)

Relatório técnico e acadêmico consolidado de todo o ciclo de **Segmentação Estrutural de Papéis Processuais** sobre o corpus do PJe/TRF3 (`250.000` documentos, `90.401` processos `CNJ-20` disjuntos), formulada metodologicamente como **Rotulagem Densa em 3 Estados Contíguos (`CABECALHO` / `CORPO` / `ASSINATURA`) com Decodificação Viterbi Monotônica ($0 \to 1 \to 2$)** *(em inglês: Dense 3-State Sequence Labeling; forma curta em quadros: **`3-Estados Denso`** / Estados Planos (3 classes))*. Reúne em **ordem cronológica** o proêmio (`SBERT` / `SEG-01`), a fundamentação na literatura, a distribuição dos `buckets_cnj20` (`v1 old/ → v2`), os *smokes* com prova de extrapolação (`35×`), as curvas ROC/PR/calibração, o teste pareado de McNemar e o **duelo completo de 3 épocas em `NVIDIA L40 (48 GB)`** entre [`seg_stjiris`](../../../transf_estatisticas/m5_segmentacao/finetune/modelos_treinados/seg_stjiris), [`seg_bert`](../../../transf_estatisticas/m5_segmentacao/finetune/modelos_treinados/seg_bert) e [`seg_stjiris_desotimizado`](../../../transf_estatisticas/m5_segmentacao/finetune/modelos_treinados/seg_stjiris_desotimizado).

---

## 1. Sumário Executivo, Confronto Oficial e Achados Principais

1. **Superação radical do piso heurístico por âncoras (`SEG-01`):** [`01_baseline_ancoras.py`](../../../transf_experimentos/m5_segmentacao/fronteira/workspace/novos_experimentos/segmentacao/fronteira/01_baseline_ancoras.py) cobre apenas **`35,30%`** do teste cego (`8.825 / 25.002` documentos; `16.177` caem em `fallback`), rendendo **`32,20%`** incondicional em `CORPO ±80` e **`14,90%`** de *match* exato de spans — contra **`99,61%–99,69%`** e **`99,30%–99,36%` (`Span Exato F1`)** nos encoders treinados.
2. **Valor diagnóstico imediato dos *Smokes* (`old/` → `v2`):** o *smoke v1* (`old/`) denunciou em `5,5 min` um truncamento silencioso de cauda (`ASSINATURA ±80 = 57,2%–61,0%`, `10,45M` tokens), motivando a trava `--min-cobertura-assinatura 0.98` na regeneração dos *buckets* `v2` e elevando `ASSINATURA` para **`100,0000%` (`0` caracteres de erro em `25.002/25.002` docs)** antes das `~18 h` de treino na L40.
3. **Empate estatístico em qualidade espacial + liderança operacional de `seg_stjiris` (`67,2k + DAPT`):**
   - **`seg_stjiris` (`SEG-05`, `67.212` vocab):** `CORPO ±80 = 0,99656`, `ASSINATURA ±80 = 1,00000`, **líder em borda exata `0 chars` (`99,0441%`, `24.763/25.002`)**, **líder em `Span Exato F1` (`0,993627`)**, **`IoU Macro = 0,998824`**, **`ECE = 0,000435` (líder)**, **`ROC-AUC = 0,999951` (líder)**, **`-8,77%` tempo de treino (`339,94 min`)** e **`+9,58%` vazão (`39,24 docs/s`)**.
   - **`seg_bert` (`SEG-06`, `67.030` vocab):** `CORPO ±80 = 0,99608`, `Span Exato F1 = 0,992961`, `IoU = 0,998801`, `NLL = 0,003288`, `351,57 min` (`38,55 docs/s`).
   - **`seg_stjiris_desotimizado` (`SEG-07`, `29.794` vocab):** `CORPO ±80 = 0,99688` *(empate estatístico completo vs. `seg_stjiris`: McNemar pareado `p = 0,2912` em `±80` e `p = 0,4880` em `0 chars`)*, `IoU = 0,998929`, porém com platô/leve piora de `NLL` na época 3 (`0,002770 → 0,002775`; teste `0,004243`) e **`+9,6%` mais lento** (`372,61 min`, `35,81 docs/s`).
4. **Confronto oficial com as expectativas (`finetune/expectativas.md`):** todas as 6 métricas com limiar foram amplamente superadas: `CORPO ±80 >= 0,90` (`0,9961–0,9969`), `ASSINATURA ±80 >= 0,95` (`1,00000`), `Ambas ±80 >= 0,88` (`0,9961–0,9969`), `Violações <= 0` (`0` pós-Viterbi vs. `287–327` cruas), `IoU Macro >= 0,92` (`0,9988–0,9989`) e `ECE <= 0,03` (`0,000435–0,000454`).

---

## 2. Glossário e Legendas de Termos Técnicos e Acadêmicos

| Termo / Sigla | Definição operacional neste TCC |
| --- | --- |
| **`3-Estados Denso`** *(forma curta)* | Designação abreviada em quadros e gráficos para a formulação **Rotulagem Densa em 3 Estados Contíguos** (*Estados Planos em 3 classes*). |
| **Rotulagem Densa em 3 Estados Contíguos (`CABECALHO` / `CORPO` / `ASSINATURA`) com Decodificação Viterbi Monotônica ($0 \to 1 \to 2$)** | *Dense 3-State Sequence Labeling*: classificação densa subtoken a subtoken com `AutoModelForTokenClassification` sem tags sintéticas no texto, reconciliação triangular de janelas e programação dinâmica monotônica retornando offsets exatos em caracteres. |
| **Viterbi Monotônico ($0 \to 1 \to 2$)** | Algoritmo de programação dinâmica em $O(T)$ que só autoriza transições em $\{0\to 0, 0\to 1, 1\to 1, 1\to 2, 2\to 2\}$, garantindo **`0` regressões (`1→0`, `2→1`, `2→0`) ou saltos (`0→2`)**. |
| **Violações Monotônicas do `argmax` Cru** | Quantidade de transições estruturalmente ilegais produzidas por `argmax(logits)` antes do Viterbi (`287–327` no full; `1.350–1.846` nos smokes). |
| **Reconciliação Triangular (`stride = 64`)** | Ponderação de log-probabilidades em janelas sobrepostas de `512` tokens proporcional à distância às bordas internas ($w_k = \max(1, \min(d_{\text{esq}}, d_{\text{dir}}))$). |
| **Piso por Âncoras (`SEG-01`)** | Regra determinística de linha (`Vistos`, `RELATÓRIO`, `Trata-se`, `Cuida-se` e assinatura eletrônica); marca `fallback` quando ausente ou invertida. |
| **Tolerância `±k` chars / `0 chars` / `Span Exato F1`** | Critérios espaciais em caracteres ($|\hat{b} - b_{\text{ouro}}| \le k$), coincidência literal ($k = 0$) e micro-F1 dos 3 intervalos `(start, end, label)`. |
| **`IoU Macro`** | Média aritmética da Interseção sobre União (Jaccard) nas seções `CABECALHO`, `CORPO` e `ASSINATURA`. |
| ***Label Shift* (`SEG-08`, Malik et al., 2022)** | Cabeça linear auxiliar binária opcional de detecção de fronteira (`--usar-label-shift`, `lambda_shift = 0,5`, `pos_weight = 15,0`). |
| **Truncamento Silencioso (`old/`) e `--min-cobertura-assinatura`** | Perda de janelas finais detectada nos *smokes v1*, bloqueada na v2 ao exigir `>= 98%` de presença do rótulo `2`. |
| **Particionamento `CNJ-20` e `TV`** | Isolamento por processo de `20` dígitos (`90.401` processos, `0` colisões) com Distância de Variação Total $TV \le 0,02$ em tipo, currículo, densidade e comprimento. |
| **Teste Pareado Exato de McNemar** | Comparação estatística não-paramétrica sobre os `25.002` documentos pareados avaliando se diferenças entre dois modelos excedem o acaso. |
| **Limiar de efeito prático ($\Delta > 0,005$)** | Diferenças inferiores a `0,5 pp` no teste completo definem empate técnico, decidindo-se por precisão exata, calibração e eficiência computacional. |

---

## 3. Linha do Tempo, Literatura do Viterbi Monotônico e Distribuição dos *Buckets* (`buckets_cnj20`)

### 3.1 Ordem Cronológica Completa da Trilha

| Ordem | Marco / Experimento (Data UTC) | Massa / Escopo | Resultado / Decisão Gerada |
| :---: | --- | --- | --- |
| **1** | **Base Comum — Tokenizador `STJ-IRIS 67,2k` + DAPT (`12/11`+)** | `1,042M` docs | Extensão cased `-10,99%` tokens/palavra + encoders `Large (24 camadas)` pós-DAPT |
| **2** | **Proêmio `SBERT` + Piso `SEG-01` (`06/11` / teste `25k`)** | `25.002` docs teste | `SBERT` atingiu `k-NN = 0,8912` sem offsets; `SEG-01` deixou **`64,70%` em `fallback`** (`32,20%` incondicional) |
| **3** | **Prospecção `3-Estados Denso` + Viterbi Monotônico** | Arquitetura `0→1→2` | Escolha da formulação densa por subtoken + DP monotônica em vez de sentença isolada / CRF pesado |
| **4** | **Dataset `dataset_cnj20` (`SEG-D01`, `01/12 11:33Z`)** | `250.000` docs (`90.401` `CNJ-20`) | `199.996` treino / `25.002` val / `25.002` teste; **`0` colisões**, `0` desalinhamentos, `TV = 0,001065` |
| **5** | **Buckets `v1` + *Smoke v1* `old/` (`01/12 11:54–13:34Z`)** | `289k–304k` jan. / `10,45M` test | `Smoke` capturou truncamento de cauda (`ASSINATURA = 57,2%–61,0%`, `p99 = 286 chars`) |
| **6** | **Buckets `v2` (`14:45–14:57Z`) + *Smokes v2* (`16:12–17:03Z`)** | `566k–613k` janelas totais | `--min-cobertura-assinatura 0.98` levou `ASSINATURA` a **`100,00%`** e `STJ-IRIS` a `-9,83%` tokens |
| **7a** | **Full `seg_stjiris` (`SEG-05`, `01/12 23:05Z`)** | `199.996 × 3` ép. (`37.575` steps) | `CORPO ±80 = 0,99656`, **`Span F1 = 0,99363`**, **`339,94 min` (`-8,8%`)**, **`39,24 docs/s`** → **Selecionado** |
| **7b** | **Full `seg_bert` (`SEG-06`, `02/12 05:19Z`)** | `199.996 × 3` ép. (`38.424` steps) | `CORPO ±80 = 0,99608`, `Span F1 = 0,99296`, `NLL = 0,00329`, `351,57 min` (`38,55 docs/s`) |
| **7c** | **Full `seg_stjiris_desotimizado` (`SEG-07`, `02/12 11:55Z`)** | `199.996 × 3` ép. (`40.437` steps) | `CORPO ±80 = 0,99688` *(McNemar `p=0,29` vs `stj`)*, platô `NLL` ep 3, `372,61 min` (`35,81 docs/s`) |

### 3.2 Prospecção, Literatura e Justificativa do `3-Estados Denso` + Viterbi Monotônico

Baseando-se na literatura de segmentação retórica/estrutural jurídica — **Bhattacharya et al. (2019)**, **Kalamkar et al. (2022)**, **Malik et al. (NLLP/EMNLP 2022)** e no formalismo clássico de programação dinâmica sequencial (**Viterbi, 1967**; **Lafferty et al., 2001**) — a formulação **Rotulagem Densa em 3 Estados Contíguos (`CABECALHO` / `CORPO` / `ASSINATURA`) com Decodificação Viterbi Monotônica ($0 \to 1 \to 2$)** superou cinco alternativas prospectadas:
1. *Âncoras/Regex (`SEG-01`):* falha em `64,70%` do teste (`14,90%` *exact span*).
2. *Classificação por sentença:* quebra em HTML convertido com `\n` irregular e não tem resolução de caractere.
3. *Regressão de 2 offsets `(b1, b2)`:* não escala acima de `512` tokens (*sliding window*).
4. *`argmax` cru por token:* gera `287–327` saltos/retrocessos ilegais no full (`1.350–1.846` nos smokes).
5. *CRF irrestrito no treino:* adiciona custo computacional em `493M–545M` tokens e exige mascaramento equivalente na transição.
Com `CrossEntropyLoss` no treino + reconciliação triangular (`stride = 64`) + DP monotônica na inferência, garante-se **`0` violações em tempo linear $O(T)$** sem parâmetros extras. Já a ablação **`SEG-08` (*Label Shift*, Malik et al., 2022)** — pronta em [`05_treinar_avaliar_segmentacao.py`](../../../transf_experimentos/m5_segmentacao/finetune/workspace/novos_experimentos/segmentacao/finetune/05_treinar_avaliar_segmentacao.py) — foi dispensada neste ciclo porque `ASSINATURA` já atingiu `100,00%` e `56` dos `78–98` erros de `CORPO` são consensuais entre os 3 backbones.

### 3.3 Distribuição Física dos *Buckets* `v2` (`bucket_000..bucket_007` + Val/Teste)

| Split / Shard (`stjiris`, `67.212` vocab) | Docs | Janelas Totais | c/ Fronteira | Faixa Tokens | Preenchimento | Tokens Úteis |
| --- | ---: | ---: | ---: | :---: | ---: | ---: |
| `buckets_treino / bucket_000` | `50.081` | `50.081` | `50.081` (`100%`) | `67 .. 242` | `30,70%` | `7.872.261` |
| `buckets_treino / bucket_001` | `50.081` | `50.081` | `50.080` (`100%`) | `242 .. 315` | `54,86%` | `14.066.987` |
| `buckets_treino / bucket_002` | `50.081` | `50.081` | `50.081` (`100%`) | `315 .. 388` | `68,25%` | `17.499.113` |
| `buckets_treino / bucket_003` | `49.693` | `50.081` | `49.822` (`99,5%`) | `388 .. 512` | `86,90%` | `22.282.438` |
| `buckets_treino / bucket_004..007` (`4` shards de `512`) | `21.368–23.110`/sh | `200.321` | `106.123` (`53,0%`) | `512 .. 512` | `100,00%` | `102.564.352` |
| `buckets_validacao / 000 + 001` | `25.002` *(únicos)* | `83.281` | `37.878` (`45,5%`) | `67..512` / `512` | `76,2%` / `100%` | `37.566.474` |
| `buckets_teste / 000 + 001` | `25.002` *(únicos)* | `82.382` | `37.899` (`46,0%`) | `67..512` / `512` | `75,8%` / `100%` | `37.072.182` |
| **Total `stjiris` (`3` splits)** | `250.000` | **`566.308`** | `381.964` | `67 .. 512` | — | **`238.923.807` (`-9,83%`)** |
| `bertimbau_large` (`67.030`) vs. `desot` (`29.794`) | `250.000` | `579.657` / `612.645` | — | cortes `404` / `431` em b3 | — | `247,02M` (`-6,77%`) / `264,96M` |

---

## 4. Testes de Viabilidade (*Smokes*), Extrapolação (`35×`) e Dispersão

Estudo detalhado em [`comparacao_modelos_sondagem_seg.md`](comparacao_modelos_sondagem_seg.md). Escalar de `15k × 1 ép.` para `200k × 3 ép.` (`34,90×–35,08×` tokens vistos) validou a previsibilidade do pipeline com precisão notável:

![Extrapolação linear, VRAM, dispersão e distribuição dos buckets](../../../transf_estatisticas/m5_segmentacao/finetune/modelos_treinados/extrapolacao_smoke_vs_full_seg.png)

- **Tempo líquido de gradiente (`tok / tps_med`):** previsto via Smoke com desvio entre **`-1,21%` e `+2,00%`** (`stjiris`: `282,34m` proj. vs. `285,80m` real; `bert`: `294,77m` vs. `296,30m`; `desot`: `319,53m` vs. `313,26m`).
- **Invariância de VRAM e inferência:** VRAM alocada variou no máximo **`+2,9 MB`** (`0,0 MB` no `stjiris`!) e a vazão de teste manteve-se exata (**`39,24 → 39,24 docs/s`** no `stjiris`).
- **Contração da dispersão (`Smoke v2 → Full`):** `_acordao` `2,56 → 0,63 pp` (`-76%`), `CORPO ±80` `0,19 → 0,08 pp` (`-58%`), `Erro p99 CORPO` `42 → 1 ch` (`-98%`), `Violações argmax` `496 → 40` (`-92%`).

---

## 5. Comparativo Integral dos 3 Modelos Completos, Curvas e Teste de McNemar

![Comparativo de curvas de treinamento, validação e eficiência na NVIDIA L40](../../../transf_estatisticas/m5_segmentacao/finetune/modelos_treinados/comparativo_curvas_seg_full.png)

### 5.1 Placar Completo no Teste Cego Integral (`n = 25.002` documentos)

| Dimensão / Métrica | `seg_stjiris` (`SEG-05`) | `seg_bert` (`SEG-06`) | `seg_stjiris_desotimizado` (`SEG-07`) | Leitura / Líder |
| --- | ---: | ---: | ---: | --- |
| **Vocabulário / Parâmetros (`checkpoint`)** | `67.212` · `371,67M` (`1,43 GB`) | `67.030` · `371,48M` (`1,42 GB`) | **`29.794`** · **`333,35M`** (`1,27 GB`) | `-7,56%` janelas no `stjiris` |
| **Tokens Avaliados / `OOV [UNK]`** | `33,24M` · `0,1857%` | `34,32M` · `0,2925%` | `36,99M` · **`0,0341%`** | Menos tokens totais no `stjiris` |
| **`CORPO ±80 chars` (Validação / Teste)** | `0,99644` / `0,99656` | `0,99648` / `0,99608` | `0,99652` / **`0,99688`** | **Empate McNemar `p = 0,2912`** |
| **`ASSINATURA ±80 chars` (`0 chars` = `100%`)** | **`1,00000`** | **`1,00000`** | **`1,00000`** | **`25.002 / 25.002` exatos nos 3** |
| **`CORPO` Exato `0 chars` / `Span Exato F1`** | **`99,0441%` / `0,993627`** | `98,9441%` / `0,992961` | `99,0081%` / `0,993387` | **`seg_stjiris`** líder absoluto |
| **`IoU Macro` / `Macro F1 Token`** | `0,998824` / `0,999025` | `0,998801` / `0,998993` | **`0,998929` / `0,999078`** | Empate na 4ª casa |
| **`NLL` / `ECE` / `Brier Score` (Teste)** | `0,00349` / **`0,000435` / `0,001192`** | **`0,00329`** / `0,000437` / `0,001197` | `0,00424` / `0,000454` / `0,001282` | `desot` degrada `NLL` na época 3 |
| **`ROC-AUC Macro OvR` / `PR-AUC Macro`** | **`0,999951`** / `0,999901` | `0,999933` / **`0,999912`** | `0,999919` / `0,999874` | **`seg_stjiris`** lidera ROC |
| **Violações `argmax` cru → Viterbi** | **`287 → 0`** | `327 → 0` | `308 → 0` | **`seg_stjiris`** menos ruído cru |
| **Duração Total Treino (L40) / `tok/s`** | **`339,94 min`** · `28.741` | `351,57 min` · `28.672` | `372,61 min` · `29.003` | **`-32,67 min` (`-8,77%`)** vs `desot` |
| **Inferência Teste (`docs/s` / `batch p50`)** | **`39,24 docs/s`** · `1.215,5 ms` | `38,55 docs/s` · **`1.201,8 ms`** | `35,81 docs/s` · `1.210,6 ms` | **`+9,58% docs/s`** no `seg_stjiris` |

### 5.2 Convergência por Época (`Val n = 25.002`) e Teste Pareado de McNemar (`Teste n = 25.002`)
- **Curvas (`ep1 → ep2 → ep3`):** `seg_stjiris` reduz monotonicamente o `eval_loss_nll` (`0,003437 → 0,002801 → 0,002575`, `CORPO ±80: 0,99384 → 0,99596 → 0,99644`), tal como `seg_bert` (`0,005763 → 0,003002 → 0,002550`); já `seg_stjiris_desotimizado` estagna e sobe discretamente o `NLL` na 3ª época (`0,004463 → 0,002770 → 0,002775`).
- **McNemar Pareado Exato (`±80 chars` e `0 chars`):** em `±80`, `desot` vs. `stjiris` marca `26` vs. `18` discordâncias (**`p = 0,2912`**, empate estatístico), enquanto a linhagem STJ-IRIS supera `seg_bert` (`desot` vs `bert`: `33` vs. `13`, `p = 0,0045`); na borda exata **`0 chars`**, **`seg_stjiris` vence estatisticamente `seg_bert`** (`75` vs. `50`, **`p = 0,0314`**) e empata numericamente à frente do `desot` (`71` vs. `62`, `p = 0,4880`).

---

## 6. Curvas ROC, *Precision–Recall*, Calibração (15 Bins) e Matriz de Confusão

![Curvas ROC, PR Macro, PR por seção e diagrama de confiabilidade](../../../transf_estatisticas/m5_segmentacao/finetune/modelos_treinados/curvas_roc_pr_calibracao_seg.png)

*(Cópia espelhada em [`resumo_experimentos/segmentacao/finetune/modelos_treinados/curvas_roc_pr_calibracao_seg.png`](../../../transf_estatisticas/m5_segmentacao/finetune/modelos_treinados/curvas_roc_pr_calibracao_seg.png).)*

| Estado (`n = 33,2M–37,0M` tokens) | `seg_smoke_stjiris` (`ROC` / `PR` / `F1` / `IoU`) | **`seg_stjiris` Full** (`P / R / F1 / IoU / ROC / PR`) | `seg_bert` (`F1 / IoU`) | `seg_desot.` (`F1 / IoU`) |
| --- | :---: | :---: | :---: | :---: |
| **`0 — CABECALHO`** | `0,99977 / 0,99905 / 0,9944 / 0,9942` | `0,9970 / 0,9980 / 0,9975 / 0,9979 /` **`0,99992 / 0,99973`** | `0,9974 / 0,9978` | **`0,9976 / 0,9981`** |
| **`1 — CORPO`** | `0,99984 / 0,99996 / 0,9991 / 0,9967` | `0,9997 / 0,9995 /` **`0,9996`** `/ 0,9986 /` **`0,99993 / 0,99998`** | `0,9996 / 0,9986` | **`0,9996 / 0,9987`** |
| **`2 — ASSINATURA`** | `1,00000 / 1,00000 / 1,0000 / 1,0000` | **`1,0000 / 1,0000 / 1,0000 / 1,0000 / 1,00000 / 1,00000`** | `1,0000 / 1,0000` | `1,0000 / 1,0000` |

- **Matriz de Confusão (`seg_stjiris`, `33.235.098` tokens):** **`0` erros em `2.125.664` tokens de `ASSINATURA`** e zero falsos positivos entre `CABECALHO ↔ ASSINATURA` nos `3` modelos completos; toda confusão residual resume-se à fronteira local `CABECALHO ↔ CORPO` (`8.892` e `12.959` tokens adjacentes).
- **Confiabilidade (`reliability_diagram`):** em `seg_stjiris`, o bin `[0,93–1,00]` agrupa `33.210.645` tokens (`99,93%` do teste) com `confiança = 0,999937` e `acurácia = 0,999581` (`gap = 0,000356`, `ECE = 0,000435`).

---

## 7. Anatomia das Fronteiras (`0..±160` Chars), Cortes Estruturais e Erros Consensuais

![Evolução, curvas de tolerância 0 a 160 chars, cortes por comprimento e tipos desafiadores](../../../transf_estatisticas/m5_segmentacao/finetune/modelos_treinados/comparativo_fronteiras_tolerancias_seg.png)

- **Tolerâncias estritas de `CORPO` (`seg_stjiris` / `seg_bert` / `seg_desot.`):** `0 chars`: **`99,044%`** / `98,944%` / `99,008%`; `≤5`: **`99,228%`** / `99,136%` / `99,196%`; `≤20`: `99,456%` / `99,388%` / **`99,500%`**; `≤80`: `99,656%` (`86` err) / `99,608%` (`98` err) / **`99,688%`** (`78` err); `p99`: `0 / 1 / 0` chars; `ASSINATURA = 100,00%` com `0` chars de erro nos 3 modelos. Viés direcional simétrico (`seg_stjiris >80 ch`: `42` antecipações vs. `44` atrasos).
- **Cortes por currículo e comprimento:** `facil (0–900 ch)` `99,97%`, `intermediario (901–2400 ch)` `99,64%`, `2401–6000 ch` `99,29%` (pico de dificuldade por atas e decisões interlocutórias heterogêneas), `>6000 ch` `99,57%–99,65%`.
- **Tipos documentais e `56` erros consensuais:** dos `15` maiores tipos, **`7` fecham em `100,00%`** nos `3` modelos; o principal foco de erro é `_termodeaudiencia` (`n=387`, `94,32%–95,09%`) e `_acordao` (`n=1.756`, `98,80%–99,43%`). Dos `78–98` erros `>80 chars`, **`56` documentos falham simultaneamente nos 3 backbones** (`_termodeaudiencia = 13`, `_certidao = 10`, `_decisao = 10`, `_despacho = 8`), caracterizando o teto estrutural de ambiguidade na base.

---

## 8. Decisão Final e Síntese Transversal no TCC

- **Modelo selecionado para a Segmentação no TCC:** **`seg_stjiris` (`STJ-IRIS Large 24 camadas + DAPT + vocabulário 67.212` + `3-Estados Denso` + Viterbi Monotônico $0 \to 1 \to 2$)** em [`resumo_experimentos/segmentacao/finetune/modelos_treinados/seg_stjiris/melhor_checkpoint/`](../../../transf_estatisticas/m5_segmentacao/finetune/modelos_treinados/seg_stjiris).
- **Alinhamento nos `3` pilares do TCC:** somado ao [`ner_stjiris`](../../m5_ner/finetune/relatorio_final_ner_finetune.md) (NER) e ao [`stjiris_tapt`](../../m5_classificacao/tipo_fino/relatorio_final_classificacao_tipo_fino.md) (Classificação), confirma-se a arquitetura unificada **`STJ-IRIS (67,2k)`**: com janela deslizante sem perda de tokens (`Segmentação` e `NER`) preserva-se o teto de qualidade com **`~8,8%–9,6%` menos tempo de GPU e `+7,5%–9,6% docs/s`**, enquanto sob teto rígido de `512` tokens (`Classificação`) a mesma compressão vocabular entrega **`+0,64 pp` no F1-Macro global** e **`+5,15 pp` nos documentos truncados (`>512`)**.
