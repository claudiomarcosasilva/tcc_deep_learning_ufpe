# Comparação de Modelos em Sondagem (*Smoke*), Prova de Extrapolação e Dispersão — NER Jurídico (`BIOES` / `CNJ-20`)

Análise técnica dedicada à bateria de **testes de viabilidade (*smoke*)** do fine-tuning de NER em `NVIDIA L40 (48 GB)` ([`smoke_stjiris`](../../../transf_estatisticas/m5_ner/finetune/modelos_treinados/smoke_stjiris), [`smoke_bertimbau`](../../../transf_estatisticas/m5_ner/finetune/modelos_treinados/smoke_bertimbau) e [`smoke_stjiris_desotimizado`](../../../transf_estatisticas/m5_ner/finetune/modelos_treinados/smoke_stjiris_desotimizado)), contrastando o regime reduzido (`15.000` documentos de treino × `1` época) contra o **treino completo (`109.007` documentos × `3` épocas)** sobre exatamente os mesmos **`28.012` documentos do teste cego (`7.531` processos `CNJ-20` inéditos)**.

![Prova de extrapolação linear Smoke para Full e colapso da dispersão no NER](../../../transf_estatisticas/m5_ner/finetune/modelos_treinados/extrapolacao_smoke_vs_full_ner.png)

*(Cópia espelhada em [`resumo_experimentos/ner/finetune/modelos_treinados/extrapolacao_smoke_vs_full_ner.png`](../../../transf_estatisticas/m5_ner/finetune/modelos_treinados/extrapolacao_smoke_vs_full_ner.png).)*

---

## 1. Cronologia das Sondagens (*Smokes* Diagnósticos → Bateria L40)

Em ordem cronológica estrita, os *smokes* cumpriram duas missões sucessivas antes de comprometer ~16 horas totais de GPU L40 nos treinos completos:

1. **Smoke 1 (`ner_smoke_modelo_bert` — diagnóstico de *underflow* em `bf16` puro, `30/11` manhã):** carregou os pesos diretamente em `bfloat16` puro sobre `15k × 1` época. A partir do passo `750`, as atualizações do `AdamW` ($\eta \approx 2\times 10^{-5}$) colapsaram abaixo da mantissa de 7 bits do `bf16`, travando `train_loss = 0,0512` e limitando `f1_cauda = 0,7883` (`strict_macro = 0,6068`) na validação.
2. **Smoke 2 (`NER-14`, `30/11 11:49 UTC` — correção `fp32 master + autocast bf16`):** mantendo pesos e momentos do otimizador em `float32` com *autocast* `bfloat16` (`14.770 MB` VRAM, `batch 16×2`), o gradiente destravou até o passo `1.445`: `f1_cauda = 0,8907` (`val`) / **`0,8804`** no teste cego de `3.000` docs (`strict_micro = 0,8700`, `strict_macro = 0,8511`, `Viterbi 3.083 → 0`).
3. **Bateria Smoke L40 (`30/11 15:39–16:55 UTC` — comparação controlada em `bioes_buckets` sobre o teste cego integral de `28.012` docs):**
   - `smoke_stjiris`: `15:39:47Z → 16:04:04Z` (`24,27 min` wall; `11,47 min` treino líquido)
   - `smoke_bertimbau`: `16:04:09Z → 16:29:10Z` (`25,02 min` wall; `11,88 min` treino líquido)
   - `smoke_stjiris_desotimizado`: `16:29:16Z → 16:55:50Z` (`26,57 min` wall; `12,90 min` treino líquido)

---

## 2. Placar Comparativo dos 3 *Smokes* na L40 (`15k × 1 ép.`, Teste Cego `n = 28.012`)

| Eixo / Métrica (`n = 28.012` docs) | `smoke_stjiris` (`67,2k`) | `smoke_bertimbau` (`67,0k`) | `smoke_stjiris_desotimizado` (`29,8k`) | Líder no Smoke |
| --- | ---: | ---: | ---: | --- |
| **Vocabulário / Parâmetros** | `67.212` · `371,70M` | `67.030` · `371,52M` | **`29.794`** · **`333,39M`** | `desot` (`-38,3M` params) |
| **OOV `[UNK]` no teste** | `0,1719%` | `0,2637%` | **`0,0145%`** | subtokens menores no `desot` |
| **Janelas / Tokens Reais (1 ép. `15k`)** | **`44.961`** / **`20,07M`** | `46.222` / `20,76M` | `49.447` / `22,45M` | **`smoke_stjiris`** (`-10,6%` tok) |
| **Passos (`batch=32×1`)** | **`1.407`** | `1.447` | `1.547` | **`smoke_stjiris`** (`-9,0%` steps) |
| **`f1_cauda` (`POLO_ATIVO`, `ADVOGADO`, `MAGISTRADO`)** | `0,8951` | `0,8931` | **`0,8979`** | Empate técnico (`Δ = 0,28 pp`) |
| **`strict_micro_f1`** | `0,8908` | `0,8866` | **`0,8909`** | Empate (`Δ = 0,01 pp`) |
| **`strict_macro_f1`** | **`0,8763`** | `0,8648` | `0,8684` | **`smoke_stjiris`** (`+0,79 pp` vs desot) |
| **`f1_macro_raros`** (`TERCEIRO`, `VALOR_CAUSA`, `ORGAO`, `PRAZO`) | **`0,8326`** | `0,8040` | `0,8081` | **`smoke_stjiris`** (`+2,45 pp` vs desot) |
| **`ROC-AUC Macro Entidades` / `PR-AUC Macro`** | **`0,99945`** / **`0,9284`** | `0,99917` / `0,9178` | `0,99930` / `0,9282` | **`smoke_stjiris`** |
| **`ECE` / `NLL` / `Brier Score`** | `0,00652` / `0,0349` / `0,0180` | `0,00659` / `0,0360` / `0,0187` | **`0,00553`** / **`0,0307`** / **`0,0170`** | `smoke_stjiris_desotimizado` |
| **Violações `argmax` cru → `ViterbiBIOES`** | **`20.649 → 0`** | `25.112 → 0` | `22.246 → 0` | **`smoke_stjiris`** (`-7,2%` vs desot) |
| **Treino líquido / Wall Total (L40)** | **`11,47m` / `24,27m`** | `11,88m` / `25,02m` | `12,90m` / `26,57m` | **`smoke_stjiris`** (`-11,1%` net) |
| **Inferência Teste (`docs/s` / `batch p50`)** | **`53,36 docs/s`** / `604,3 ms` | `51,69 docs/s` / `603,4 ms` | `49,36 docs/s` / `610,6 ms` | **`smoke_stjiris`** (`+8,1% docs/s`) |
| **VRAM Alocada Pico (L40)** | `21.766,6 MB` (`21,26 GiB`) | `21.766,0 MB` (`21,26 GiB`) | **`21.329,3 MB`** (`20,83 GiB`) | `desot` (`-0,43 GiB`) |

---

## 3. Prova Matemática de Extrapolação Correta (`Smoke 15k×1` → `Full 109k×3`, Fator `22,2×`)

Os *smokes* foram desenhados especificamente para testar a previsibilidade operacional antes do investimento integral na L40 (`~16 h` combinadas). Confrontando as grandezas medidas no **Smoke** com as observadas no **Full**, verifica-se aderência quase exata em tempo, memória e vazão:

| Grandeza de Escala (`Smoke → Full`) | `stjiris` (`67,2k`) | `bertimbau` (`67,0k`) | `stjiris_desotimizado` (`29,8k`) | Interpretação de Engenharia |
| --- | ---: | ---: | ---: | --- |
| **Razão de Tokens Reais (`r_tok = Full / Smoke`)** | `446,31M / 20,07M` = **`22,24×`** | `461,56M / 20,76M` = **`22,23×`** | `498,89M / 22,45M` = **`22,22×`** | Escala volumétrica idêntica nas 3 famílias |
| **Razão de Janelas / Passos (`r_win` / `r_stp`)** | `22,19×` / `22,17×` | `22,17×` / `22,14×` | `22,19×` / `22,17×` | Estratificação proporcional fiel dos *buckets* |
| **Tempo Líquido Smoke (`train_net`)** | `11,47 min` (`688,0 s`) | `11,88 min` (`712,7 s`) | `12,90 min` (`774,3 s`) | — |
| **Tempo Líquido Projetado (`t_smoke × r_tok`)** | `255,01 min` | `264,06 min` | `286,73 min` | Estimativa linear direta sem ajuste |
| **Tempo Líquido Real Observado no Full** | **`245,83 min`** (`21,44×`) | **`253,94 min`** (`21,38×`) | **`274,01 min`** (`21,23×`) | Treino real foi **`3,7%–4,6%` mais rápido** |
| **Erro de Extrapolação Temporal** | **`+3,73%`** *(conservador)* | **`+3,99%`** *(conservador)* | **`+4,64%`** *(conservador)* | Amortização de *warmup* de kernels / *DataLoader* |
| **Vazão Média Treino (`Smoke → Full`)** | `29,17k → 30,26k tok/s` (`+3,7%`) | `29,13k → 30,29k tok/s` (`+4,0%`) | `29,00k → 30,34k tok/s` (`+4,6%`) | Ganho idêntico explica o erro conservador |
| **VRAM Alocada Pico (`Smoke → Full`)** | `21.766,6 → 21.767,9 MB` (**`+1,3 MB`**) | `21.766,0 → 21.766,3 MB` (**`+0,3 MB`**) | `21.329,3 → 21.329,1 MB` (**`-0,2 MB`**) | **Invariância absoluta de memória (`< 0,01%`)** |
| **Ranking de Inferência (`docs/s` no Teste `28k`)** | **`53,36` → `52,13`** | `51,69` → `51,76` | `49,36` → `48,49` | **Hierarquia `stj > bert > desot` 100% preservada** |

**Conclusão operacional da extrapolação:**
1. **Zero surpresa de OOM:** como o *Smoke* usa os mesmos *buckets* com janelas de até `512` tokens e `--batch 32`, a VRAM alocada de pico no treino completo variou menos que **`1,3 MB`** (`0,006%`), validando com margem exata o teto de memória da GPU.
2. **Previsibilidade temporal sub-5%:** multiplicar o tempo líquido do smoke pela razão de tokens (`22,2×`) previu a duração do treino de ~4,5 horas com desvio conservador entre **`+3,73%` e `+4,64%`**, porque os custos fixos iniciais (compilação JIT/SDPA e aquecimento dos `8` *workers*) se diluem nas corridas longas.

---

## 4. Análise da Dispersão de Magnitude de Treino (*Spread*: Smoke vs. Full)

Além do tempo e memória, o confronto pareado entre as duas magnitudes de dados (`20M–22M` vs. `446M–499M` tokens) quantifica o comportamento da **dispersão entre modelos** ($\text{Spread} = \max - \min$ e desvio-padrão populacional $\sigma$ entre os 3 backbones):

| Métrica no Teste Cego (`n = 28.012`) | Smoke: Valores (`stj / bert / desot`) | Spread Smoke (`σ`) | Full: Valores (`stj / bert / desot`) | Spread Full (`σ`) | Contração da Dispersão |
| --- | :---: | ---: | :---: | ---: | ---: |
| **`ORGAO_JULGADOR` F1** | `0,8488 / 0,8010 / 0,8238` | `4,78 pp` (`1,95`) | `0,9778 / 0,9786 / 0,9771` | **`0,14 pp`** (`0,06`) | **`-97,0%`** |
| **`strict_macro_f1`** | `0,8763 / 0,8648 / 0,8684` | `1,15 pp` (`0,48`) | `0,9526 / 0,9531 / 0,9528` | **`0,05 pp`** (`0,02`) | **`-95,9%`** |
| **`PR-AUC Macro`** | `0,9284 / 0,9178 / 0,9282` | `1,06 pp` (`0,49`) | `0,9881 / 0,9881 / 0,9890` | **`0,09 pp`** (`0,04`) | **`-91,6%`** |
| **`f1_macro_raros`** | `0,8326 / 0,8040 / 0,8081` | `2,86 pp` (`1,26`) | `0,9575 / 0,9587 / 0,9549` | **`0,37 pp`** (`0,16`) | **`-86,9%`** |
| **`TERCEIRO` F1** | `0,8087 / 0,7840 / 0,7783` | `3,03 pp` (`1,32`) | `0,9360 / 0,9298 / 0,9305` | **`0,62 pp`** (`0,28`) | **`-79,5%`** |
| **`VALOR_CAUSA` F1** | `0,7333 / 0,7055 / 0,6995` | `3,38 pp` (`1,47`) | `0,9293 / 0,9389 / 0,9275` | **`1,14 pp`** (`0,50`) | **`-66,3%`** |
| **`strict_micro_f1`** | `0,8908 / 0,8866 / 0,8909` | `0,43 pp` (`0,20`) | `0,9499 / 0,9497 / 0,9514` | **`0,17 pp`** (`0,08`) | **`-60,8%`** |
| **`f1_cauda`** *(primária)* | `0,8951 / 0,8931 / 0,8979` | `0,48 pp` (`0,20`) | `0,9486 / 0,9480 / 0,9506` | **`0,25 pp`** (`0,11`) | **`-47,0%`** |
| **Violações `argmax` cru** | `20.649 / 25.112 / 22.246` | `4.463` (`1.846`) | **`5.099`** `/ 5.517 / 5.895` | **`796`** (`325`) | **`-82,2%`** |

### Leitura Científica da Dispersão × Escala
1. **No regime *Smoke* (*low-resource*, `1.407–1.547` passos):** a qualidade do DAPT balanceado e do vocabulário jurídico expandido (`67.212` tokens) do **`STJ-IRIS`** produz uma separação nítida nas entidades estruturais raras (`f1_macro_raros +2,45 pp` sobre `desot` e `+2,86 pp` sobre `bertimbau`; `ORGAO_JULGADOR +2,50` a `+4,78 pp`; `VALOR_CAUSA +2,78` a `+3,38 pp`).
2. **No regime *Full* (`31.194–34.296` passos, `22,2×` mais tokens):** a abundância de supervisão em janela deslizante sem *spillover loss* faz a dispersão entre as arquiteturas **encolher entre `47%` e `97%`**, levando todos os três encoders ao mesmo teto de qualidade (`f1_cauda ≈ 0,948–0,951`, `strict_macro ≈ 0,953`).
3. **O que NÃO contrai ao escalar:** a **eficiência computacional e estrutural do `STJ-IRIS 67,2k`** mantém exatamente a mesma magnitude relativa do Smoke para o Full: **`-9,6%` menos tempo de parede (`312,3m` vs. `345,6m`)**, **`-9,1%` menos janelas**, **`-13,5%` menos violações cruas pré-Viterbi** e **`+7,5%` mais documentos/s na inferência**.

---

## 5. O que o *Smoke* Antecipou por Entidade e Fatias (`smoke_stjiris` → `ner_stjiris`)

| Dimensão / Classe | `smoke_stjiris` (`15k × 1`) | `ner_stjiris` (`109k × 3`) | Ganho (`Δ`) | Diagnóstico Confirmado |
| --- | ---: | ---: | ---: | --- |
| `MAGISTRADO` / `NUMERO_PROCESSO` | `0,9999` / `0,9998` | **`1,0000` / `1,0000`** | `+0,01` / `+0,02 pp` | Já saturavam no Smoke (`boundary_error = 0,0`) |
| `ORGAO_JULGADOR` (`F1` / `BE`) | `0,8488` / `9,96%` BE | **`0,9778`** / **`0,43%` BE** | **`+12,90 pp`** (`-95,7%` BE) | Smoke apontou erro de borda resolvido no Full |
| `VALOR_CAUSA` (`F1` / `BE`) | `0,7333` / `12,70%` BE | **`0,9293`** / **`0,15%` BE** | **`+19,60 pp`** (`-98,8%` BE) | Principal salto do protocolo (`12,7% → 0,15%`) |
| `TERCEIRO` (`F1` / `BE`) | `0,8087` / `1,99%` BE | **`0,9360`** / **`0,06%` BE** | **`+12,73 pp`** (`-97,0%` BE) | Confusão residual com partes resolvida |
| `POLO_ATIVO` / `ADVOGADO` (`F1`) | `0,8407` / `0,8447` | **`0,9189` / `0,9270`** | **`+7,82` / `+8,23 pp`** | Precisão saltou de `~74%` para `~86%–87%` |
| Fatia `nao_deduplicado` (`f1_cauda`) | `0,8064` | **`0,8941`** | **`+8,77 pp`** | Generalização em peças inéditas escalou forte |
| Fatia `longos_gt_510` / `gt_512_tokens` | `0,9394` / `0,9024` | **`0,9701` / `0,9556`** | **`+3,07` / `+5,32 pp`** | `stride=64` validado sem perda no corte de `512` |
