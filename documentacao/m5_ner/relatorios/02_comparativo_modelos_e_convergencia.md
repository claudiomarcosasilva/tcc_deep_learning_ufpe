# Setor 2 — Comparativo de Modelos, Convergência e Eficiência (`Smoke` vs. `Full 3 Épocas`)

Análise quantitativa completa dos **3 pares modelo–tokenizador** treinados integralmente na **NVIDIA L40 (48 GB)** (`109.007` docs de treino × `3` épocas, validação em `27.824` docs e teste cego integral em **`28.012` documentos**), em confronto direto com as prévias *smoke* (`15.000` docs × `1` época avaliadas no mesmo teste de `28.012` docs).

Artefatos-fonte: `resumo_experimentos/ner/finetune/modelos_treinados/{ner_stjiris,ner_bert,ner_stjiris_desotimizado,smoke_stjiris,smoke_bertimbau,smoke_stjiris_desotimizado}/`.

---

## 1. Tabela Comparativa Oficial — Treino Completo (`109.007 × 3 épocas`, Teste `28.012` docs)

*(Em **negrito**, o melhor resultado em cada linha.)*

| Dimensão / Métrica | `ner_stjiris` (`NER-16`) | `ner_bert` (`NER-15`) | `ner_stjiris_desotimizado` (`NER-17`) | Melhor / Leitura |
| --- | ---: | ---: | ---: | --- |
| **Checkpoint pai (DAPT)** | `modelo_stj` (dedup./ordenado) | `modelo_bert` (dedup./ordenado) | `modelo_stj_desotimizado` (`BC-05` bruto) | — |
| **Vocabulário / Parâmetros** | `67.212` / `371.703.848` | `67.030` / `371.517.480` | **`29.794`** / **`333.387.816`** | `-38,3M` params no `desot` |
| **Tamanho em disco (`melhor_checkpoint`)** | `1.425,23 MB` | `1.424,49 MB` | **`1.272,47 MB`** | `desot` (`-10,7%`) |
| **OOV `[UNK]` no teste** | `0,1719%` | `0,2637%` | **`0,0145%`** | subtokens menores no `desot` |
| **`f1_cauda` (Teste `n=28.012`)** ★ | `0,9486` | `0,9480` | **`0,9506`** | **Empate técnico** (`Δ = 0,25 pp < 0,5`) |
| **`strict_micro_f1`** *(Precision / Recall)* | `0,9499` *(0,9194 / 0,9825)* | `0,9497` *(0,9175 / **0,9843**)* | **`0,9514`** *(**0,9230** / 0,9817)* | **Empate técnico** (`Δ = 0,17 pp`) |
| **`strict_macro_f1`** *(Precision / Recall)* | `0,9526` *(0,9278 / 0,9805)* | **`0,9531`** *(0,9276 / **0,9817**)* | `0,9528` *(**0,9281** / 0,9801)* | **Empate técnico** (`Δ = 0,05 pp`) |
| **`strict_weighted_f1`** | `0,9508` | `0,9507` | **`0,9522`** | **Empate técnico** (`Δ = 0,15 pp`) |
| **`partial_match_f1` / `type_match_f1`** | `0,9501 / 0,9501` | `0,9499 / 0,9500` | **`0,9518 / 0,9518`** | **Empate técnico** |
| **`f1_macro_raros`** | `0,9575` | **`0,9587`** | `0,9549` | **`ner_bert` / `ner_stjiris`** (`+0,38 pp` vs desot) |
| **`token_accuracy`** | `0,9953` | `0,9953` | **`0,9955`** | Teto `99,5%` nos 3 |
| **`eval_loss_nll` (Teste)** | `0,01580` | `0,01695` | **`0,01315`** | **`desot`** |
| **`ece` / `brier_score` (Teste)** | `0,00279 / 0,00755` | `0,00268 / 0,00767` | **`0,00196 / 0,00708`** | **`desot`** *(todos `< 0,003`)* |
| **`roc_auc_macro_ovr` / `entidades`** | **`0,999921 / 0,999942`** | `0,999908 / 0,999931` | `0,999919 / 0,999939` | **`ner_stjiris`** |
| **`pr_auc_macro`** | `0,9881` | `0,9881` | **`0,9890`** | Empate (`Δ = 0,09 pp`) |
| **Violações BIOES (`argmax cru → Viterbi`)** | **`5.099 → 0`** | `5.517 → 0` | `5.895 → 0` | **`ner_stjiris`** (`-13,5%` vs desot) |
| **Janelas (Treino × `3` / Teste)** | **`332.550` / `64.865`** | `341.589` / `66.599` | `365.700` / `71.345` | **`ner_stjiris`** (`-9,1%` janelas) |
| **Tokens reais processados (3 ép.)** | **`446.314.206`** | `461.559.852` | `498.888.636` | **`ner_stjiris`** (`-10,5%` tokens) |
| **Passos totais executados (`steps`)** | **`31.194`** | `32.040` | `34.296` | **`ner_stjiris`** (`-9,0%` steps) |
| **Melhor checkpoint (`época / step`)** | `2,5` (`25.995`) | `2,5` (`26.700`) | `2,0` (`22.864`) | — |
| **VRAM pico alocado (Treino / Infer.)** | `21,26 GiB` / `4,01 GiB` | `21,26 GiB` / — | **`20,83 GiB`** / **`3,79 GiB`** | `-0,43 GiB` no `desot` |
| **Tempo treino líquido / Eval val (L40)** | **`245,83m / 57,02m`** | `253,94m / 58,14m` | `274,01m / 61,49m` | **`ner_stjiris`** |
| **Tempo Wall Total (L40)** | **`312,31m` (`5 h 12 min`)** | `321,59m` (`5 h 22 min`) | `345,59m` (`5 h 46 min`) | **`ner_stjiris` (`-33,3 min`, `-9,6%`)** |
| **Inferência Teste (`docs/s` / `ms/doc`)** | **`52,13` / `19,18 ms`** | `51,76` / `19,32 ms` | `48,49` / `20,62 ms` | **`ner_stjiris` (`+7,5%` mais rápido)** |

---

## 2. Evolução `Smoke (15k × 1 época)` → `Full (109k × 3 épocas)` sobre o Mesmo Teste (`28.012` docs)

| Modelo | Métrica | Smoke (`15k × 1 ép`) | Full (`109k × 3 ép`) | Ganho Líquido |
| --- | --- | ---: | ---: | ---: |
| **`stjiris`** (`67,2k`) | `f1_cauda` | `0,8951` | **`0,9486`** | **`+5,35 pp`** |
| | `strict_micro` / `strict_macro` | `0,8908 / 0,8763` | **`0,9499 / 0,9526`** | **`+5,91 / +7,63 pp`** |
| | `f1_macro_raros` | `0,8326` | **`0,9575`** | **`+12,49 pp`** |
| | `ece` / violações cruas | `0,0065 / 20.649` | **`0,0028 / 5.099`** | `-57% ECE` / `-75,3%` viol. |
| **`bertimbau_large`** (`67,0k`) | `f1_cauda` | `0,8931` | **`0,9480`** | **`+5,49 pp`** |
| | `strict_micro` / `strict_macro` | `0,8866 / 0,8648` | **`0,9497 / 0,9531`** | **`+6,31 / +8,83 pp`** |
| | `f1_macro_raros` | `0,8040` | **`0,9587`** | **`+15,47 pp`** |
| | `ece` / violações cruas | `0,0066 / 25.112` | **`0,0027 / 5.517`** | `-59% ECE` / `-78,0%` viol. |
| **`stjiris_desotimizado`** (`29,8k`) | `f1_cauda` | `0,8979` | **`0,9506`** | **`+5,27 pp`** |
| | `strict_micro` / `strict_macro` | `0,8909 / 0,8684` | **`0,9514 / 0,9528`** | **`+6,05 / +8,44 pp`** |
| | `f1_macro_raros` | `0,8081` | **`0,9549`** | **`+14,68 pp`** |
| | `ece` / violações cruas | `0,0055 / 22.246` | **`0,0020 / 5.895`** | `-64% ECE` / `-73,5%` viol. |

> **Leitura do salto de escala:** o maior impacto de ir de `15k × 1 ép` para `109k × 3 ép` não ocorreu apenas nas 3 classes de cauda (`+5,3` a `+5,5 pp`), mas sobretudo na **cauda rara (`+12,5` a `+15,5 pp` em `f1_macro_raros`)** e na consistência sintática BIOES (`-73,5%` a `-78,0%` de violações cruas antes mesmo do Viterbi).

---

## 3. Curvas de Treinamento e Taxas de Convergência (`ep 0.5 → ep 3.0`)

![Curvas comparativas dos 3 modelos completos na L40](../../../transf_estatisticas/m5_ner/finetune/modelos_treinados/comparativo_curvas_ner_full.png)

### Progressão completa nos 6 pontos de validação (`n = 27.824` docs)

| Modelo | Época (Step) | `train_loss` | `val_loss` | `f1_cauda` | `strict_micro` | `strict_macro` | `ece` | Violações cruas | Melhor? |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **`ner_stjiris`** | `0,5` (`5.199`) | `0,1081` | `0,0260` | **`0,9341`** | `0,9259` | `0,9178` | `0,00410` | `12.560` | sim |
| | `1,0` (`10.398`) | `0,0102` | `0,0163` | `0,9367` | `0,9357` | `0,9371` | `0,00301` | `9.720` | sim |
| | `1,5` (`15.597`) | `0,0080` | `0,0176` | `0,9401` | **`0,9404`** | `0,9434` | `0,00285` | **`6.907`** | sim |
| | `2,0` (`20.796`) | `0,0070` | `0,0190` | `0,9384` | `0,9384` | `0,9426` | `0,00329` | `6.008` | não |
| | **`2,5` (`25.995`)** | `0,0053` | `0,0164` | **`0,9486`** | `0,9485` | `0,9510` | `0,00273` | **`5.307`** | **sim ★** |
| | `3,0` (`31.194`) | `0,0049` | `0,0175` | `0,9445` | `0,9447` | `0,9486` | `0,00304` | **`5.207`** | não |
| **`ner_bert`** | `0,5` (`5.340`) | `0,1059` | `0,0245` | `0,9309` | **`0,9269`** | **`0,9245`** | `0,00417` | **`10.619`** | sim |
| | `1,0` (`10.680`) | `0,0101` | **`0,0160`** | **`0,9411`** | **`0,9409`** | **`0,9440`** | **`0,00217`** | **`8.647`** | sim |
| | `1,5` (`16.020`) | `0,0079` | `0,0195` | `0,9364` | `0,9358` | `0,9422` | `0,00332` | `7.387` | não |
| | `2,0` (`21.360`) | `0,0068` | `0,0167` | `0,9465` | `0,9476` | **`0,9517`** | `0,00274` | **`5.163`** | sim |
| | **`2,5` (`26.700`)** | `0,0051` | `0,0177` | **`0,9469`** | **`0,9475`** | `0,9512` | **`0,00269`** | `5.826` | **sim ★** |
| | `3,0` (`32.040`) | **`0,0048`** | `0,0186` | **`0,9468`** | **`0,9472`** | **`0,9514`** | `0,00284` | `5.521` | não |
| **`ner_stjiris_desot.`** | `0,5` (`5.716`) | `0,0998` | **`0,0217`** | `0,9248` | `0,9255` | `0,9228` | **`0,00369`** | `14.982` | sim |
| | `1,0` (`11.432`) | `0,0107` | `0,0184` | `0,9410` | `0,9385` | `0,9349` | `0,00286` | `10.193` | sim |
| | `1,5` (`17.148`) | `0,0084` | `0,0190` | **`0,9411`** | `0,9402` | **`0,9435`** | **`0,00250`** | `7.265` | sim |
| | **`2,0` (`22.864`)** | `0,0076` | **`0,0139`** | **`0,9501`** | **`0,9495`** | `0,9503` | **`0,00201`** | `5.951` | **sim ★** |
| | `2,5` (`28.580`) | `0,0058` | `0,0177` | `0,9475` | `0,9469` | `0,9492` | `0,00274` | `5.390` | não |
| | `3,0` (`34.296`) | `0,0054` | `0,0176` | `0,9471` | `0,9469` | `0,9501` | **`0,00266`** | `5.365` | não |

### Análise das tendências de convergência e ponto de parada ótimo
1. **Arranque inicial (`ep 0.5`):** `ner_stjiris` assumiu a ponta em `f1_cauda` (`0,9341` vs. `0,9309` do `bert` e `0,9248` do `desot`), mostrando vantagem lexical imediata na detecção dos papéis principais — embora `desot` fizesse `+10%` mais steps até `ep 0.5` (`5.716` vs. `5.199`).
2. **Saturação de perda sem overfitting destrutivo (`ep 2.0 → 3.0`):**
   - Em `train_loss`, todos caíram de `~3,9` (step 50) para **`0,0048 – 0,0054`** no fim da época 3.
   - Na validação, `ner_stjiris_desotimizado` atingiu seu pico na **`ep 2.0` (`0,9501`)** (oscilando `-0,30 pp` depois até `0,9471`), enquanto `ner_stjiris` e `ner_bert` atingiram o pico na **`ep 2.5`** (`0,9486` e `0,9469`), fechando com estabilidade até a `ep 3.0`.
   - O **early stopping implícito via restauração do melhor checkpoint** protegeu todos os modelos de qualquer leve oscilação de cauda da época final, resultando em generalização extremamente fiel entre validação e teste (`val 0,9486 → test 0,9486` em `ner_stjiris`; `0,9501 → 0,9506` em `desot`).

---

## 4. Veredito Ablativo Oficial ($\Delta > 0,005$)

- **Empate técnico em qualidade de extração (`F1`):** as diferenças entre `ner_stjiris`, `ner_bert` e `ner_stjiris_desotimizado` no teste cego completo (`28.012` docs) são de **`0,25 pp` em `f1_cauda` (`0,9480–0,9506`)**, **`0,17 pp` em `strict_micro` (`0,9497–0,9514`)** e **`0,05 pp` em `strict_macro` (`0,9526–0,9531`)** — todas **abaixo do critério de efeito prático ($\Delta > 0,005$)**. Com `109.007` documentos anotados e `3` épocas de *full fine-tuning*, qualquer um dos três backbones converge para o teto de `~0,95`.
- **Vitória objetiva de eficiência e infraestrutura para `ner_stjiris` (`67,2k`):**
  - **`-9,6%` no tempo total de treino** (`312,3 min` vs. `345,6 min`), **`-9,1%` menos janelas avaliadas** no teste (`64.865` vs. `71.345`), **`+7,5%` maior velocidade de inferência** (`52,13` vs. `48,49 docs/s`) e **`-13,5%` menos transições BIOES ilegais** antes do Viterbi (`5.099` vs. `5.895`).
  - Por outro lado, **`ner_stjiris_desotimizado` (`29,8k`)** é uma alternativa válida caso o orçamento de disco/VRAM seja o fator limitante (`-152 MB` em disco e `-0,43 GiB` VRAM de treino), mantendo exatamente o mesmo teto de F1.
