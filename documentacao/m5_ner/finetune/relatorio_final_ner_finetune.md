# Relatório Final Consolidado — Fine-Tuning NER Jurídico em Papéis Processuais (`BIOES` / `CNJ-20`)

Relatório técnico e acadêmico consolidado de todo o ciclo de **Reconhecimento de Entidades Nomeadas (NER)** sobre o corpus do PJe/TRF3 (`279.323` documentos em `75.310` processos `CNJ-20` disjuntos), cobrindo em **ordem cronológica** do proêmio Zero-Shot (`NER-01`, `NER-10`, `NER-11`) à escolha do formato **`BIOES` + `ViterbiBIOES`**, distribuição física dos *buckets* (`bioes_buckets`), testes de viabilidade em *smoke* com prova de extrapolação (`22,2×`), curvas ROC/PR/calibração e o **duelo completo de 3 épocas em `NVIDIA L40 (48 GB)`** entre [`ner_stjiris`](../../../transf_estatisticas/m5_ner/finetune/modelos_treinados/ner_stjiris), [`ner_bert`](../../../transf_estatisticas/m5_ner/finetune/modelos_treinados/ner_bert) e [`ner_stjiris_desotimizado`](../../../transf_estatisticas/m5_ner/finetune/modelos_treinados/ner_stjiris_desotimizado).

---

## 1. Sumário Executivo e Achados Principais

1. **Superação total do piso Zero-Shot (`0,0000` → `~0,950`):** modelos públicos pré-treinados (`LeNER-Br` / `Legal-BERT-NER`) obtiveram **`0,0000`** em papéis processuais (`f1_papel`, `f1_pje`) sobre `27.932` documentos por incompatibilidade ontológica (`41,55%` do ouro sem par no LeNER), tornando a supervisão direta em **`BIOES`** condição indispensável.
2. **Empate técnico em F1 no treino completo (`n = 28.012` teste cego, $\Delta < 0,005$):**
   - **`ner_stjiris`** (`NER-16`, `modelo_stj` `67,2k` + DAPT): **`f1_cauda = 0,9486`**, `strict_micro = 0,9499`, `strict_macro = 0,9526`, `f1_macro_raros = 0,9575`, **`ROC-AUC entidades = 0,999942` (líder)**.
   - **`ner_bert`** (`NER-15`, `modelo_bert` `67,0k` + DAPT): `f1_cauda = 0,9480`, `strict_micro = 0,9497`, **`strict_macro = 0,9531` (líder)**, **`f1_macro_raros = 0,9587` (líder)**.
   - **`ner_stjiris_desotimizado`** (`NER-17`, `29,8k` controle sem expansão/ordenação): **`f1_cauda = 0,9506`**, **`strict_micro = 0,9514`**, `strict_macro = 0,9528`, `ECE = 0,00196`, porém **`+10,7%` mais lento** e saturado precocemente na época `2,0`.
   - **Dispersão (*spread*):** $\Delta f_{1,\text{cauda}} = 0,25\text{ pp}$ e $\Delta \text{strict\_macro} = 0,05\text{ pp}$ entre os `3` modelos — bem abaixo do limiar de efeito prático ($\Delta > 0,50\text{ pp}$) adotado pelo protocolo.
3. **Escolha inequívoca do modelo de produção (`ner_stjiris` — `STJ-IRIS 67,2k + DAPT`):** sob empate estatístico de extração, **`ner_stjiris`** reduz a carga do corpus em **`-9,07%` janelas (`-10,82%` tokens)**, produz o **menor ruído sintático pré-Viterbi (`5.099` vs. `5.517`/`5.895` violações cruas, `-13,5%`)**, lidera na fatia **`deduplicado` (`f1_cauda = 0,9788`)**, consome **`-9,63%` menos tempo de L40 (`312,31 min` vs. `345,59 min`)** e entrega **`52,13 docs/s` (`+7,51%` mais rápido na inferência)**.
4. **Prova de extrapolação `Smoke → Full` (`22,2×` tokens):** os *smokes* (`15k × 1 ép.`) anteciparam o tempo líquido do treino completo com erro conservador de **`+3,73%` a `+4,64%`**, invariância de VRAM (`Δ ≤ 1,3 MB`), manutenção exata do ranking de vazão (`stj > bert > desot`) e contração esperada da dispersão inter-modelos de `47%` a `97%`.

---

## 2. Glossário e Legendas de Termos Técnicos e Acadêmicos

| Termo / Sigla | Definição operacional neste TCC |
| --- | --- |
| **Ablação (Estudo Ablativo)** | Comparação controlada mantendo tarefa, hiperparâmetros e splits `CNJ-20` idênticos e variando apenas a base pré-treinada (`modelo_stj 67,2k` vs. `modelo_bert 67,0k` vs. `modelo_stj_desotimizado 29,8k` / `BC-05`) para isolar efeitos causais. |
| **Proêmio Zero-Shot (`NER-01/10/11`)** | Inferência cega de modelos públicos pré-treinados (`LeNER-Br`, `Legal-BERT-NER`) antes dos *smokes*, medindo o desencontro ontológico (`f1_papel = 0`) e comparando `BERT Large (24 camadas)` vs. `Base (12 camadas)`. |
| **Esquema `BIOES`** | Marcação sequencial de 5 prefixos por token: **B** (*Begin*), **I** (*Inside*), **O** (*Outside*), **E** (*End*) e **S** (*Single-token*), ancorando explicitamente início e fim de entidades compostas e unitárias (`40` tags válidas para `11` classes). |
| **Decodificador `ViterbiBIOES`** | Programação dinâmica em matriz `40 × 40` de transições admissíveis aplicada sobre as log-probabilidades do modelo, garantindo **`0` transições ilegais** (`O → I-`, `B-X → E-Y`). |
| **Sliding Window (`512 / 64`)** | Fatiamento em janelas de até `512` tokens com *stride* de `64` tokens sem descarte de cauda (`descarta_spillover = false`), preservando contexto integral em documentos longos. |
| **Particionamento `CNJ-20`** | Isolamento estrito de `treino / validação / teste` pelos 20 dígitos do número do processo (`75.310` processos, **`0` colisões**). |
| **Peso Mestre `fp32` + `autocast bf16`** | Pesos e momentos do `AdamW` mantidos em `float32` (prevenindo o *underflow* visto no Smoke 1 em `bf16` puro) e computação em Tensor Cores `bfloat16` + `SDPA` + `TF32`. |
| **`f1_cauda`** | Métrica primária do protocolo NER: média aritmética do F1 estrito dos 3 papéis estratégicos (`POLO_ATIVO`, `ADVOGADO`, `MAGISTRADO`). |
| **`strict_micro_f1` / `strict_macro_f1`** | Avaliação exata por *span* exigindo fronteira inicial, fronteira final e tipo idênticos ao ouro (`micro`: ponderado por spans; `macro`: peso igual às 11 classes). |
| **`f1_macro_raros`** | Média macro nas classes minoritárias/sensíveis (`VALOR_CAUSA`, `TERCEIRO`, `ORGAO_JULGADOR`, `PRAZO`). |
| **`boundary_error_rate`** | Fração de entidades preditas com interseção de tipo correto, porém deslocamento na borda inicial ou final. |
| **Curvas `ROC` e `Precision–Recall` (`PR-AUC`)** | Curvas avaliadas em grade de `100` limiares sobre todas as probabilidades de token; `PR-AUC` é particularmente discriminativa sob desbalanceamento positivo vs. `O`. |
| **Diagrama de Confiabilidade / `ECE` / `NLL` / `Brier`** | Curva de acurácia empírica por faixa de confiança (`15` bins) medindo o Erro Esperado de Calibração (`ECE`), entropia cruzada (`NLL`) e erro quadrático (`Brier`). |
| **Extrapolação Linear & Dispersão (*Spread*)** | Validação da previsibilidade de custo (`t_smoke × r_tokens ≈ t_full`) e medição do estreitamento ($\max - \min$) entre backbones quando o orçamento de tokens cresce `22,2×`. |
| **Limiar de efeito prático ($\Delta > 0,005$)** | Variações inferiores a `0,5 pp` (`0,005`) no teste completo caracterizam **empate técnico**, deslocando a decisão final para eficiência e estabilidade estrutural. |

---

## 3. Linha do Tempo Cronológica, Estudo sobre `BIOES`, Proêmio (`24` Camadas) e Distribuição dos *Buckets*

### 3.1 Ordem Cronológica Completa do Ciclo NER

| Ordem | Marco / Experimento (Timestamp UTC) | Escopo / Massa | Resultado / Decisão Estratégica |
| :---: | --- | --- | --- |
| **1** | **`base_comum/tokenizer` + DAPT (`12/11/2026`+)** | `1,042M` docs (`540,9M` palavras) | `STJ-IRIS` estendido (`67.212` cased) atinge **`-10,99%`** tokens/palavra (único a bater meta `-10%`, vs. `-7,58%` BERTimbau) |
| **2** | **Proêmio Zero-Shot (`NER-01` → `NER-10` [21/11] → `NER-11` [23/11])** | Validação PJe + `27.932` docs (`211.141` spans) | **`NER-01` (`BERT Large`, 24 camadas)** obteve `recall 0,8398` vs. `0,6663–0,7997` nos modelos Base (`12` camadas); `f1_papel = 0` impôs SFT em `BIOES` |
| **3** | **Dataset `bioes_cnj20` (`30/11 08:29 UTC`)** | `279.323` docs (`75.310` `CNJ-20`) | `0` colisões `CNJ-20`, `0` quebras `BIOES`, treino balanceado (`109.007` docs: `66,09%` dedup, `43,41%` `>400` tok) |
| **4** | **Shards `bioes_buckets` (`30/11 12:16–12:22 UTC`)** | `3` vocabs × (`8` train + `4` val + `4` test) | `stjiris`: `332.550` win treino (**`-9,07%`** vs `desot`), `205,12M` tok totais (**`-10,82%`**) |
| **5a** | **Smokes Diagnósticos (`bf16` → `NER-14`, `30/11 11:49Z`)** | `15k × 1` ép. (`3k` val/test) | Detectado *underflow* em `bf16` puro (`0,7883`) e destravado com `fp32+bf16` (`0,8804`) |
| **5b** | **Bateria Smoke L40 (`30/11 15:39–16:55 UTC`)** | `3` modelos (`15k × 1` → `28.012` teste) | `smoke_stjiris` liderou `strict_macro` (`0,8763`) e `raros` (`0,8326`, `+2,45 pp`); validou extrapolação (`+3,7%..+4,6%` erro) |
| **6a** | **Full `ner_stjiris` (`NER-16`, `30/11 16:59–22:12Z`)** | `109.007 × 3` ép. (`31.194` steps) | **`f1_cauda = 0,9486`**, `strict_macro = 0,9526`, **`312,31 min`** (`-9,6%`), **`52,13 docs/s`** → **Selecionado** |
| **6b** | **Full `ner_bert` (`NER-15`, `30/11 22:12Z – 01/12 03:33Z`)** | `109.007 × 3` ép. (`32.040` steps) | `f1_cauda = 0,9480`, **`strict_macro = 0,9531`**, `321,59 min`, `51,76 docs/s` |
| **6c** | **Full `ner_stjiris_desotimizado` (`NER-17`, `01/12 03:33–09:19Z`)** | `109.007 × 3` ép. (`34.296` steps) | **`f1_cauda = 0,9506`** *(empate técnico)*, `early stop` ep `2,0`, `345,59 min`, `48,49 docs/s` |

### 3.2 Por que Zero-Shot → `BERT Large (24 camadas)` e por que `BIOES` + `ViterbiBIOES`

- **Proêmio cego Zero-Shot (`NER-01`, `NER-10`, `NER-11`):** no teste cego prévio com modelos LeNER, `pierreguillou/ner-bert-large-cased-pt-lenerbr` (**24 camadas, hidden 1024**) recuperou **`0,8398`** das menções jurídicas (`0,7057` com tipo), superando `ner-bert-base` (`12` camadas: `0,7997`) e `legal-bert-ner-base` (`12` camadas: `0,6663`). Esse indício arquitetural de que peças extensas do PJe se beneficiam da maior capacidade contextual de 24 camadas fixou o padrão `Large` + `DAPT` (`STJ-IRIS` e `BERTimbau Large`), descartando os modelos `Base` de 12 camadas que só constavam nos esboços LoRA iniciais (`experimento_01`). Contudo, todos os zero-shots tiveram **`f1_papel = 0,0000`** (`87.727` spans sem classe equivalente e `1,58M–1,72M` falsos positivos), provando a obrigatoriedade do fine-tuning.
- **Escolha do formato `BIOES` (`40` tags válidas):** frente a `IO` (não separa entidades coladas da mesma classe) e `BIO` (fechamento implícito, gerando ambiguidade de cauda em `ORGAO_JULGADOR`, `POLO_ATIVO` e `ADVOGADO` + `OAB`), o **`BIOES`** marca explicitamente início (`B-`), interior (`I-`), fechamento (`E-`) e unicidade (`S-`). Das `40` tags observadas no corpus (`1 O + 33 B/I/E + 6 S` para `OAB`, `POLO_ATIVO`, `POLO_PASSIVO`, `PRAZO`, `TERCEIRO`, `VALOR_CAUSA`), a matriz `40 × 40` do **`ViterbiBIOES`** eliminou **`100%`** das transições ilegais (`20.649–25.112` nos smokes e `5.099–5.895` nos fulls).

### 3.3 Distribuição Completa dos *Buckets* Físicos (`bioes_buckets`, `np.memmap`)

Cada split foi tokenizado com `max_length = 512`, `stride = 64`, `descarta_spillover = false` e particionado em `8` *buckets* de treino, `4` de validação e `4` de teste ordenados por comprimento:

| Split / Shard (`stjiris`, `67.212` vocab) | Documentos | Janelas | Faixa `min..max` tokens | Preenchimento Médio | Tokens Úteis Totais |
| --- | ---: | ---: | :---: | ---: | ---: |
| `buckets_treino / bucket_000` | `41.569` | `41.569` | `67 .. 299` | `37,68%` | `8.019.339` |
| `buckets_treino / bucket_001` | `41.569` | `41.569` | `299 .. 405` | `68,34%` | `14.545.761` |
| `buckets_treino / bucket_002` | `28.923` | `41.569` | `405 .. 512` | `92,99%` | `19.790.686` |
| `buckets_treino / bucket_003` | `10.059` | `41.569` | `512 .. 512` | `100,00%` | `21.283.328` |
| `buckets_treino / bucket_004` | `10.278` | `41.569` | `512 .. 512` | `100,00%` | `21.283.328` |
| `buckets_treino / bucket_005` | `9.888` | `41.569` | `512 .. 512` | `100,00%` | `21.283.328` |
| `buckets_treino / bucket_006` | `10.090` | `41.568` | `512 .. 512` | `100,00%` | `21.282.816` |
| `buckets_treino / bucket_007` | `10.069` | `41.568` | `512 .. 512` | `100,00%` | `21.282.816` |
| **Total Treino / Val / Teste (`stjiris`)** | `109.007 / 27.824 / 28.012` | **`332.550 / 66.045 / 64.865`** | `67 .. 512` | `87,4%` *(treino)* | **`205.116.459`** (`-10,82%`) |
| `bertimbau_large` (`67.030`, comparativo) | mesmos | `341.589 / 67.840 / 66.599` | cortes `311 / 422 / 512` | `88,0%` *(treino)* | `212.437.488` (`-7,64%`) |
| `stjiris_desotimizado` (`29.794`, controle) | mesmos | `365.700 / 72.718 / 71.345` | cortes `324 / 453 / 512` | `88,8%` *(treino)* | `230.000.451` *(base)* |

---

## 4. Testes de Viabilidade (*Smokes*), Extrapolação Linear e Dispersão de Magnitude

A análise detalhada encontra-se em [`comparacao_modelos_sondagem_ner.md`](comparacao_modelos_sondagem_ner.md). Em síntese, escalar `22,2×` em carga (`15k × 1 ép.` → `109k × 3 ép.`) confirmou perfeitamente as projeções dos *smokes*:

![Extrapolação linear de tempo, memória e colapso da dispersão](../../../transf_estatisticas/m5_ner/finetune/modelos_treinados/extrapolacao_smoke_vs_full_ner.png)

- **Tempo líquido previsto (`t_smoke × r_tokens`) vs. real:** `stjiris` `255,01m → 245,83m` (`+3,73%` erro), `bertimbau` `264,06m → 253,94m` (`+3,99%`), `desot` `286,73m → 274,01m` (`+4,64%`) — leve ganho de vazão (`~29,1k → ~30,3k tok/s`) no regime longo.
- **Memória VRAM invariante:** diferença inferior a **`1,3 MB`** entre Smoke e Full (`21.766,6 → 21.767,9 MB` no `stjiris`).
- **Contração da dispersão entre modelos (`Smoke → Full`):** `ORGAO_JULGADOR` `4,78 → 0,14 pp` (`-97%`), `strict_macro` `1,15 → 0,05 pp` (`-96%`), `f1_macro_raros` `2,86 → 0,37 pp` (`-87%`), `f1_cauda` `0,48 → 0,25 pp` (`-47%`).

---

## 5. Comparativo Integral dos 3 Modelos Completos (`109.007 × 3` ép.) e Convergência

![Curvas de treinamento, convergência na validação e custo na L40](../../../transf_estatisticas/m5_ner/finetune/modelos_treinados/comparativo_curvas_ner_full.png)

### 5.1 Placar Completo no Teste Cego Integral (`n = 28.012` documentos)

| Dimensão / Métrica | `ner_stjiris` (`NER-16`) | `ner_bert` (`NER-15`) | `ner_stjiris_desotimizado` (`NER-17`) | Melhor / Veredito |
| --- | ---: | ---: | ---: | --- |
| **Vocabulário / Parâmetros** | `67.212` · `371,70M` | `67.030` · `371,52M` | **`29.794`** · **`333,39M`** | `desot` (`1.272,5 MB` vs `1.425 MB`) |
| **OOV `[UNK]` no teste** | `0,1719%` | `0,2637%` | **`0,0145%`** | Subtokens menores reduzem `[UNK]` |
| **`f1_cauda`** ★ | `0,9486` | `0,9480` | **`0,9506`** | **Empate técnico** (`Δ = 0,25 pp < 0,5`) |
| **`strict_micro_f1`** (`P / R`) | `0,9499` (`0,9194 / 0,9825`) | `0,9497` (`0,9175 /` **`0,9843`**) | **`0,9514`** (**`0,9230`** `/ 0,9817`) | **Empate técnico** (`Δ = 0,17 pp`) |
| **`strict_macro_f1`** (`P / R`) | `0,9526` (`0,9278 / 0,9805`) | **`0,9531`** (`0,9276 /` **`0,9817`**) | `0,9528` (**`0,9281`** `/ 0,9801`) | **Empate técnico** (`Δ = 0,05 pp`) |
| **`partial_match` / `type_match` F1** | `0,9501 / 0,9501` | `0,9499 / 0,9500` | **`0,9518 / 0,9518`** | Empate (`Δ = 0,19 pp`) |
| **`f1_macro_raros`** | `0,9575` | **`0,9587`** | `0,9549` | `ner_bert` / `ner_stjiris` (`+0,38 pp`) |
| **`ROC-AUC Macro Ent.` / `OvR`** | **`0,999942 / 0,999921`** | `0,999931 / 0,999908` | `0,999939 / 0,999919` | **`ner_stjiris`** |
| **`PR-AUC Macro` / `Token Acc`** | `0,9881` / `0,9953` | `0,9881` / `0,9953` | **`0,9890`** / **`0,9955`** | Empate na 3ª casa |
| **`NLL` / `ECE` / `Brier Score`** | `0,01580` / `0,00279` / `0,00755` | `0,01695` / `0,00268` / `0,00767` | **`0,01315` / `0,00196` / `0,00708`** | Todos `< 0,003 ECE` |
| **Violações `argmax` cru → Viterbi** | **`5.099 → 0`** | `5.517 → 0` | `5.895 → 0` | **`ner_stjiris`** (`-13,5%` vs `desot`) |
| **Steps / Tokens Treino (`3` ép.)** | **`31.194`** · **`446,31M`** | `32.040` · `461,56M` | `34.296` · `498,89M` | **`ner_stjiris`** (`-10,5%` tokens) |
| **Melhor Checkpoint (`época`)** | `2,5` (`step 25.995`) | `2,5` (`step 26.700`) | `2,0` (`step 22.864`, *early stop*) | `67k` evolui até `ep 2,5` |
| **Tempo Líquido / Val / Wall (L40)** | **`245,8m / 57,0m / 312,3m`** | `253,9m / 58,1m / 321,6m` | `274,0m / 61,5m / 345,6m` | **`ner_stjiris` (`-33,3 min`, `-9,6%`)** |
| **Inferência Teste (`docs/s` / `batch p50` / `post p50`)** | **`52,13`** · `615,7` · `3,79 ms` | `51,76` · **`611,6`** · **`3,68 ms`** | `48,49` · `612,0` · `3,89 ms` | **`ner_stjiris` (`+7,51% docs/s`)** |

---

## 6. Curvas ROC, *Precision–Recall*, Calibração (15 Bins) e Matriz de Confusão

![Curvas ROC, PR Macro, PR por entidade e diagrama de confiabilidade](../../../transf_estatisticas/m5_ner/finetune/modelos_treinados/curvas_roc_pr_calibracao_ner.png)

*(Cópia em [`resumo_experimentos/ner/finetune/modelos_treinados/curvas_roc_pr_calibracao_ner.png`](../../../transf_estatisticas/m5_ner/finetune/modelos_treinados/curvas_roc_pr_calibracao_ner.png).)*

### 6.1 Ranking Probabilístico e Desempenho por Entidade (`11` Classes no Teste Cego)

| Entidade (`n = 28.012` docs) | Suporte Spans | `smoke_stjiris` (`F1` / `PR-AUC` / `BE`) | **`ner_stjiris`** (`F1` / `ROC-AUC` / `PR-AUC` / `BE`) | `ner_bert` (`F1` / `PR-AUC`) | `ner_desot.` (`F1` / `PR-AUC`) |
| --- | ---: | :---: | :---: | :---: | :---: |
| `MAGISTRADO` ★ | `27.555` | `0,9999` / `1,0000` / `0,00%` | **`1,0000` / `1,00000` / `1,0000` / `0,00%`** | `1,0000` / `1,0000` | `1,0000` / `1,0000` |
| `NUMERO_PROCESSO` | `28.012` | `0,9998` / `1,0000` / `0,00%` | **`1,0000` / `1,00000` / `1,0000` / `0,00%`** | `1,0000` / `1,0000` | `1,0000` / `1,0000` |
| `PRAZO` *(rara)* | `8.247` | `0,9397` / `0,9897` / `0,10%` | `0,9869` / `0,99999` / `0,9964` / `0,01%` | **`0,9874`** / **`0,9977`** | `0,9846` / `0,9972` |
| `ORGAO_JULGADOR` *(rara)* | `5.111` | `0,8488` / `0,9535` / `9,96%` | `0,9778` / `0,99991` / `0,9954` / `0,43%` | **`0,9786`** / **`0,9971`** | `0,9771` / `0,9947` |
| `DATA_HORA` | `18.768` | `0,9267` / `0,9883` / `0,08%` | `0,9549` / `0,99996` / `0,9955` / `0,00%` | **`0,9595`** / **`0,9960`** | `0,9538` / `0,9950` |
| `TERCEIRO` *(rara)* | `5.081` | `0,8087` / `0,8169` / `1,99%` | **`0,9360`** / `0,99996` / `0,9737` / `0,06%` | `0,9298` / **`0,9774`** | `0,9305` / `0,9767` |
| `VALOR_CAUSA` *(rara)* | `2.583` | `0,7333` / `0,9363` / `12,70%` | `0,9293` / `0,99999` / **`0,9877`** / `0,15%` | **`0,9389`** / `0,9876` | `0,9275` / `0,9838` |
| `ADVOGADO` ★ | `30.546` | `0,8447` / `0,8725` / `0,23%` | `0,9270` / `0,99988` / `0,9820` / `0,01%` | `0,9256` / `0,9804` | **`0,9277`** / **`0,9834`** |
| `OAB` | `29.619` | `0,8466` / `0,8815` / `0,02%` | `0,9240` / `0,99996` / `0,9798` / `0,00%` | `0,9247` / `0,9775` | **`0,9274`** / **`0,9849`** |
| `POLO_PASSIVO` | `25.555` | `0,8504` / `0,8990` / `0,28%` | `0,9243` / `0,99982` / `0,9793` / `0,05%` | `0,9214` / `0,9792` | **`0,9281`** / **`0,9823`** |
| `POLO_ATIVO` ★ | `28.755` | `0,8407` / `0,8747` / `0,27%` | `0,9189` / `0,99988` / `0,9791` / `0,04%` | `0,9185` / `0,9761` | **`0,9239`** / **`0,9807`** |

### 6.2 Leitura da Matriz de Confusão (`12 × 12`) e Diagrama de Confiabilidade (`ner_stjiris`)
- **Confusão concentrada na fronteira `O ↔ Entidade`, zero troca entre papéis:** extraindo `confusion_matrix` de [`curvas_roc_pr_test.json`](../../../transf_estatisticas/m5_ner/finetune/modelos_treinados/ner_stjiris/curvas_roc_pr_test.json), os maiores fluxos fora da diagonal são **`O → POLO_PASSIVO` (`23.296` tokens)**, **`O → POLO_ATIVO` (`16.563`)**, **`O → ADVOGADO` (`15.946`)** e `DATA_HORA → O` (`8.130`), enquanto falsos negativos diretos nas partes são `7–9×` menores (`POLO_PASSIVO → O = 2.958`, `POLO_ATIVO → O = 2.189`, `ADVOGADO → O = 1.801`). Isso explica a assinatura **`Recall = 98,25%` vs. `Precision = 91,94%`**: o modelo neural recupera menções válidas no corpo textual que faltavam nos pseudo-labels do XML/Base64.
- **Confiabilidade em 15 bins (`reliability_diagram`):** no bin de máxima confiança `[0,93–1,00]`, que concentra **`19.019.408` tokens**, o desvio médio cai de **`0,00483`** no `smoke_stjiris` (`conf 0,99914`, `acc 0,99430`) para apenas **`0,00185`** no **`ner_stjiris`** (`conf 0,99977`, `acc 0,99792`), entregando `ECE global = 0,00279`.

---

## 7. Análise por Comprimento e Fatias Estruturais

![Desempenho por entidade e fatias de generalização no NER](../../../transf_estatisticas/m5_ner/finetune/modelos_treinados/comparativo_entidades_fatias_ner.png)

| Fatia Estrutural (`Teste Cego n = 28.012`) | `smoke_stjiris` (`f1_cauda`) | **`ner_stjiris`** (`f1_cauda`) | `ner_bert` (`f1_cauda`) | `ner_desot.` (`f1_cauda`) |
| --- | ---: | ---: | ---: | ---: |
| `geral` (`28.012` docs) | `0,8951` | `0,9486` | `0,9480` | **`0,9506`** |
| `deduplicado` (`13.752` docs) | `0,9520` | **`0,9788`** | `0,9784` | `0,9776` |
| `nao_deduplicado` | `0,8064` | `0,8941` | `0,8934` | **`0,9013`** |
| `curtos_ate_510` | `0,8778` | `0,9396` | `0,9381` | **`0,9421`** |
| `longos_gt_510` | `0,9394` | `0,9701` | **`0,9717`** | `0,9706` |
| `gt_512_tokens_f1` *(bucket comprimento)* | `0,9024` | `0,9556` | **`0,9586`** | `0,9553` |
| `curriculum_facil / interm. / dificil` | `0,849 / 0,902 / 0,931` | `0,954 / 0,933 / 0,967` | `0,948 / 0,933 / 0,968` | **`0,954 / 0,936 / 0,968`** |

A leitura de `errors_by_sequence_length_bucket` (`0–128: 0,9512`, `129–256: 0,9469`, `257–512: 0,9486`, **`>512: 0,9556`**) prova que o **`stride = 64` sem descarte de cauda** elimina totalmente a penalidade de truncamento observada em arquiteturas de janela única.

---

## 8. Decisão Final e Posição no Pipeline do TCC

- **Modelo selecionado para o NER no TCC:** **`ner_stjiris` (`STJ-IRIS Large 24 camadas + DAPT + vocabulário 67.212` + `BIOES` + `ViterbiBIOES`)**, disponível em [`resumo_experimentos/ner/finetune/modelos_treinados/ner_stjiris/melhor_checkpoint/`](../../../transf_estatisticas/m5_ner/finetune/modelos_treinados/ner_stjiris).
- **Justificativa sintética nas 3 trilhas do TCC:** integrando com [Segmentação (`seg_stjiris`)](../../m5_segmentacao/relatorios/00_indice_relatorio_segmentacao.md) e [Classificação de Tipo Fino (`stjiris_tapt`)](../../m5_classificacao/tipo_fino/relatorio_final_classificacao_tipo_fino.md), a linhagem unificada **`STJ-IRIS (67,2k)`** oferece empate técnico no topo em tarefas com janela deslizante (`Segmentação` e `NER`) com **`~9%–10%` menos custo computacional e maior vazão**, e converte essa mesma compressão vocabular em **ganho qualitativo real (`+0,64 pp` global e `+5,15 pp` em peças truncadas `>512`)** quando há teto rígido de contexto (`Classificação`).
