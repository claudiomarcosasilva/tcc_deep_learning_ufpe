# 02. Comparativo Integral dos Modelos, Curvas de Convergência e Veredito Ablativo

Este relatório apresenta o confronto completo entre os três backbones treinados integralmente na `NVIDIA L40` ([`seg_stjiris`](../../../../resumo_experimentos/segmentacao/finetune/modelos_treinados/seg_stjiris/), [`seg_bert`](../../../../resumo_experimentos/segmentacao/finetune/modelos_treinados/seg_bert/) e [`seg_stjiris_desotimizado`](../../../../resumo_experimentos/segmentacao/finetune/modelos_treinados/seg_stjiris_desotimizado/)) sobre os `199.996` documentos de treino (`3` épocas) e avaliados no teste cego integral de **`25.002` documentos (`9.041` processos `CNJ-20` inéditos)**.

![Comparativo de curvas de treinamento, validação e eficiência na NVIDIA L40](figuras/comparativo_curvas_seg_full.png)

*(Cópia espelhada em [`resumo_experimentos/segmentacao/finetune/modelos_treinados/comparativo_curvas_seg_full.png`](../../../../resumo_experimentos/segmentacao/finetune/modelos_treinados/comparativo_curvas_seg_full.png).)*

---

## 1. Placar Comparativo Completo no Teste Cego (`n = 25.002` documentos)

| Dimensão / Métrica | `seg_stjiris` (`SEG-05`, `67,2k`) | `seg_bert` (`SEG-06`, `67,0k`) | `seg_stjiris_desotimizado` (`SEG-07`, `29,8k`) | Observação / Líder |
| --- | ---: | ---: | ---: | --- |
| **Vocabulário / Parâmetros** | `67.212` · `371,67M` | `67.030` · `371,48M` | `29.794` · `333,35M` | Base `29,8k` exige `+7,6%` janelas |
| **Janelas de Treino / Teste** | **`400.645` / `82.382`** | `409.689` / `84.493` | `431.111` / `90.193` | **`stjiris`** reduz `-7,1%` treino e `-8,7%` teste |
| **Tokens Avaliados / Taxa `OOV [UNK]`** | `33,24M` · `0,1857%` | `34,32M` · `0,2925%` | `36,99M` · **`0,0341%`** | Subtokens menores reduzem `[UNK]`, aumentam sequência |
| **`CORPO ±80 chars` (Validação / Teste)** | `0,99644` / `0,99656` | `0,99648` / `0,99608` | `0,99652` / **`0,99688`** | **Empate estatístico** `stjiris` × `desot` (`p = 0,2912`) |
| **`ASSINATURA ±80 chars`** | **`1,00000`** | **`1,00000`** | **`1,00000`** | **`25.002 / 25.002`** acertos exatos nos `3` modelos |
| **`taxa_fronteira_media_80`** | `0,99828` | `0,99804` | **`0,99844`** | Diferença `< 0,02 pp` |
| **`taxa_ambas_fronteiras_80`** | `0,99656` | `0,99608` | **`0,99688`** | Diferença `= 0,032 pp` (`8` docs em `25.002`) |
| **`CORPO` Erro Exato `0 chars`** | **`99,0441%`** (`24.763`) | `98,9441%` (`24.738`) | `99,0081%` (`24.754`) | **`seg_stjiris`** líder absoluto em borda exata |
| **`Span Exato F1` (Precision=Recall=F1)** | **`0,993627`** | `0,992961` | `0,993387` | **`seg_stjiris`** líder absoluto |
| **`IoU Macro`** | `0,998824` | `0,998801` | **`0,998929`** | Todos `> 0,9988` (meta `0,92`) |
| **`Erro CORPO` Médio / Mediana / `p99`** | `2,61` / `0` / **`0` ch** | `2,74` / `0` / `1` ch | **`2,40`** / `0` / **`0` ch** | `99%` das peças com `0` chars no `stjiris` e `desot` |
| **Violações `argmax` cru → Viterbi** | `287` → **`0`** | `327` → **`0`** | `308` → **`0`** | **`seg_stjiris`** tem o menor ruído antes do Viterbi |
| **`Macro F1 Token` / `Token Accuracy`** | `0,999025` / `0,999343` | `0,998993` / `0,999309` | **`0,999078`** / **`0,999346`** | Empate na 4ª casa decimal |
| **`NLL` / `ECE` / `Brier Score` (Teste)** | `0,003494` / **`0,000435`** / **`0,001192`** | **`0,003288`** / `0,000437` / `0,001197` | `0,004243` / `0,000454` / `0,001282` | **`stjiris`** melhor `ECE`/`Brier`; `desot` pior `NLL` |
| **`ROC-AUC Macro OvR` / `PR-AUC Macro`** | **`0,999951`** / `0,999901` | `0,999933` / **`0,999912`** | `0,999919` / `0,999874` | **`stjiris`** lidera ranking ROC global |
| **Passos (`steps`) / Tokens Vistos (Treino)** | **`37.575`** · **`492,86M`** | `38.424` · `509,74M` | `40.437` · `545,11M` | **`-9,59%`** tokens processados no `stjiris` |
| **Duração Total Treino (L40)** | **`339,94 min`** (`5 h 40 m`) | `351,57 min` (`5 h 52 m`) | `372,61 min` (`6 h 13 m`) | **`-32,67 min` (`-8,77%`)** vs. `desot` |
| **Inferência Teste (`tempo` / `docs/s` / `win/s`)** | **`637,18 s`** · **`39,24`** · `129,29` | `648,61 s` · `38,55` · `130,27` | `698,12 s` · `35,81` · `129,19` | **`+9,58%` mais rápido** por documento no `stjiris` |
| **Latência Batch (`eval=64`, `p50` / `p95`)** | `1.215,5` / `1.281,2 ms` | `1.201,8` / `1.264,4 ms` | `1.210,6` / `1.275,4 ms` | Latência por janela equivalente (~`129 win/s`) |

---

## 2. O Salto de Escala: *Smoke v2 (`15k × 1 ép.`)* → *Full (`200k × 3 ép.`)*

Comparando os três modelos completos com suas versões *smoke* equivalentes (mesmos *buckets* `v2`, mesma GPU L40 e mesmo conjunto de teste cego de `25.002` documentos):

| Métrica no Teste Cego (`N = 25.002`) | `stjiris`: Smoke → Full (`Δ`) | `bert`: Smoke → Full (`Δ`) | `desot`: Smoke → Full (`Δ`) |
| --- | ---: | ---: | ---: |
| **Duração Treino (`15k×1` → `200k×3`)** | `11,00m` → `339,94m` (`30,9×`) | `12,83m` → `351,57m` (`27,4×`) | `12,30m` → `372,61m` (`30,3×`) |
| **`CORPO ±80 chars`** | `0,99076 → 0,99656` (**`+0,58 pp`**) | `0,98956 → 0,99608` (**`+0,65 pp`**) | `0,99148 → 0,99688` (**`+0,54 pp`**) |
| **`Span Exato F1`** | `0,97600 → 0,99363` (**`+1,76 pp`**) | `0,97614 → 0,99296` (**`+1,68 pp`**) | `0,97672 → 0,99339` (**`+1,67 pp`**) |
| **`IoU Macro`** | `0,99696 → 0,99882` (`+0,19 pp`) | `0,99683 → 0,99880` (`+0,20 pp`) | `0,99720 → 0,99893` (`+0,17 pp`) |
| **`Erro Médio CORPO` (chars)** | `5,52 → 2,61` (**`-52,7%`**) | `6,10 → 2,74` (**`-55,1%`**) | `5,18 → 2,40` (**`-53,7%`**) |
| **`Erro p99 CORPO` (chars)** | `62,99 → 0,00` (**colapso a `0`**) | `95,00 → 1,00` (**`-98,9%`**) | `53,00 → 0,00` (**colapso a `0`**) |
| **Violações `argmax` cru** | `1.350 → 287` (**`-78,7%`**) | `1.846 → 327` (**`-82,3%`**) | `1.552 → 308` (**`-80,2%`**) |
| **`NLL` (entropia de teste)** | `0,00734 → 0,00349` (`-52,4%`) | `0,00744 → 0,00329` (`-55,8%`) | `0,00719 → 0,00424` (`-41,0%`) |

**Leitura do salto de escala:** embora `CORPO ±80` já nascesse em `~99%` no *smoke* de apenas `11–13 minutos` (`15k × 1 época`), escalar para `100%` dos processos (`200k × 3 épocas`) **corta o erro médio de fronteira pela metade (`-53%` a `-55%`)**, derruba o percentil `p99` da faixa de `53–95` caracteres para **`0–1` caractere**, reduz em **`~80%` as violações internas antes do Viterbi** e eleva o **`Span Exato F1` de `97,6%` para `99,3%–99,4%`**.

---

## 3. Análise das Curvas de Convergência e Estabilidade (`Época 1 → Época 3`)

### 3.1 Evolução na Validação Integral (`n = 25.002` docs, `curvas_treino.jsonl`)

| Época (Checkpoint) | Métrica na Validação | `seg_stjiris` | `seg_bert` | `seg_stjiris_desotimizado` |
| --- | --- | ---: | ---: | ---: |
| **Fim Época 1** (`s12525` / `12808` / `13479`) | `CORPO ±80` / `IoU Macro` | `0,99384` / `0,998218` | `0,99280` / `0,997973` | **`0,99444`** / `0,998186` |
| **Fim Época 1** | `eval_loss_nll` / `ECE` | **`0,003437`** / **`0,000224`** | `0,005763` / `0,002118` | `0,004463` / `0,000471` |
| **Fim Época 2** (`s25050` / `25616` / `26958`) | `CORPO ±80` / `IoU Macro` | `0,99596` / `0,998685` | `0,99584` / `0,998620` | **`0,99632`** / **`0,998818`** |
| **Fim Época 2** | `eval_loss_nll` / `ECE` | `0,002801` / `0,000381` | `0,003002` / `0,000402` | **`0,002770`** / **`0,000318`** |
| **Fim Época 3** (`s37575` / `38424` / `40437`) | `CORPO ±80` / `IoU Macro` | `0,99644` / `0,998861` | `0,99648` / `0,998845` | **`0,99652`** / **`0,998911`** |
| **Fim Época 3** | `eval_loss_nll` / `ECE` | `0,002575` / `0,000350` | **`0,002550`** / **`0,000330`** | `0,002775` / `0,000351` |
| **Dinâmica `train_loss`** | Início (`step 1`) → Fim (`3.0`) | `1,21342` → `0,00002` | `1,25260` → `0,00015` | `1,36954` → `0,00001` |
| **Estabilidade (`grad_norm`)** | Mediana / Máximo | `0,024` / `10,673` | `0,020` / `9,527` | `0,018` / `12,278` |

### 3.2 Três Tendências Fundamentais das Curvas

1. **Vantagem imediata de calibração do `DAPT STJ-IRIS` na Época 1:** já ao completar a primeira passada, `seg_stjiris` entrega `eval_loss_nll = 0,003437` (`-40,4%` vs. `0,005763` de `seg_bert`) e `ECE = 0,000224` (`9,5×` melhor calibrado que `seg_bert` com `0,002118`), além de superar a meta final (`0,90`) em `+9,38 pp`.
2. **Sinal de saturação de `NLL` no modelo desotimizado vs. descida contínua nos modelos `67k` (Painel C):** entre a Época 2 e a Época 3, tanto `seg_stjiris` (`0,002801 → 0,002575`) quanto `seg_bert` (`0,003002 → 0,002550`) continuam reduzindo a entropia de validação; em contraste, **`seg_stjiris_desotimizado` estagna e sobe levemente (`0,002770 → 0,002775`)**. Essa sobre-confiança residual explica por que no teste cego o `desotimizado` exibe `NLL = 0,004243` (`+21,4%` pior que `0,003494` do `stjiris`) e `Brier = 0,001282` (contra `0,001192`).
3. **Generalização fiel (Validação → Teste Cego):** `seg_stjiris` (`0,99644 → 0,99656`, `+0,012 pp`) e `seg_stjiris_desotimizado` (`0,99652 → 0,99688`, `+0,036 pp`) sustentam a acurácia espacial fora da validação sem qualquer degradação de fronteira, enquanto `seg_bert` recua discretamente (`0,99648 → 0,99608`, `-0,040 pp`).

---

## 4. Veredito Estatístico (McNemar Pareado) e Decisão Ablativa

Como as diferenças entre os três modelos completos no teste cego estão na casa de centésimos de ponto percentual (`0,99608` a `0,99688`), aplicou-se o **teste exato pareado de McNemar** documento a documento sobre todos os **`25.002` casos de teste** ([`predicoes_test.jsonl`](../../../../resumo_experimentos/segmentacao/finetune/modelos_treinados/seg_stjiris/predicoes_test.jsonl)):

| Comparação Pareada (`A` vs. `B`) | Critério de Fronteira `CORPO` | Ambos Acertam | Só `A` Acerta | Só `B` Acerta | Ambos Erram | `p-valor` (McNemar Exato) | Veredito Estatístico |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `seg_stjiris` vs. `seg_bert` | Tolerância **`±80 chars`** | `24.887` | `29` | `17` | `69` | `0,1038` | Tendência pró-`stjiris` (empate em `α=0,05`) |
| `seg_stjiris_desotimizado` vs. `seg_stjiris` | Tolerância **`±80 chars`** | `24.898` | `26` | `18` | `60` | **`0,2912`** | **Empate estatístico completo** |
| `seg_stjiris_desotimizado` vs. `seg_bert` | Tolerância **`±80 chars`** | `24.891` | **`33`** | `13` | `65` | **`0,0045`** | Linhagem STJ-IRIS supera BERTimbau (`p < 0,01`) |
| **`seg_stjiris` vs. `seg_bert`** | **Exato `0 chars`** | `24.688` | **`75`** | `50` | `189` | **`0,0314`** | **`seg_stjiris` vence estatisticamente `seg_bert`** |
| `seg_stjiris` vs. `seg_stjiris_desotimizado` | Exato `0 chars` | `24.692` | **`71`** | `62` | `177` | `0,4880` | Empate estatístico |
| `seg_stjiris_desotimizado` vs. `seg_bert` | Exato `0 chars` | `24.678` | `76` | `60` | `188` | `0,1982` | Empate estatístico |

### Veredito Final do Duelo Ablativo

Sob o critério operacional do TCC ($\Delta > 0,005$) combinado ao teste de McNemar:
- **Qualidade espacial (`±80 chars` e `0 chars`):** `seg_stjiris` e `seg_stjiris_desotimizado` estão em **empate estatístico pleno** (`Δ = 0,032 pp`, `15×` menor que o limiar de `0,50 pp`, `p = 0,2912` em `±80`; vantagem numérica do `seg_stjiris` em `0 chars` exato e `Span Exato F1`).
- **Escolha de produção (`seg_stjiris`):** o vocabulário expandido jurídico (`67.212` tokens) + DAPT entrega a melhor combinação de **precisão exata (`Span F1 = 0,99363`, `0 chars = 99,04%`)**, **melhor calibração (`ECE = 0,000435`, `Brier = 0,001192`)**, **maior `ROC-AUC` (`0,999951`)**, **`-8,77%` de tempo de treinamento (`-32,7 min` na L40)** e **`+9,58%` maior vazão de inferência (`39,24` vs. `35,81 docs/s`)**.
