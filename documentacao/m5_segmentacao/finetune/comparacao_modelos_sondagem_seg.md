# Comparação de Modelos em Sondagem (*Smoke*), Prova de Extrapolação e Dispersão — Segmentação Estrutural (`3-Estados Denso` / `CNJ-20`)

Análise técnica dedicada aos **testes de viabilidade (*smoke*)** do fine-tuning de segmentação estrutural (**Rotulagem Densa em 3 Estados Contíguos (`CABECALHO` / `CORPO` / `ASSINATURA`) com Decodificação Viterbi Monotônica ($0 \to 1 \to 2$)**; forma curta: **`3-Estados Denso`**) na `NVIDIA L40 (48 GB)` ([`seg_smoke_stjiris`](../../../transf_estatisticas/m5_segmentacao/finetune/modelos_treinados/seg_smoke_stjiris), [`seg_smoke_bert`](../../../transf_estatisticas/m5_segmentacao/finetune/modelos_treinados/seg_smoke_bert) e [`seg_smoke_stjiris_desotimizado`](../../../transf_estatisticas/m5_segmentacao/finetune/modelos_treinados/seg_smoke_stjiris_desotimizado)), contrastando a cronologia `Smoke v1 (old/) → Smoke v2 → Full (3 épocas)` e comprovando a extrapolação linear para o treino completo sobre exatamente os mesmos **`25.002` documentos do teste cego (`9.041` processos `CNJ-20` inéditos)**.

![Extrapolação linear Smoke para Full, invariância de VRAM, colapso da dispersão e distribuição de buckets](../../../transf_estatisticas/m5_segmentacao/finetune/modelos_treinados/extrapolacao_smoke_vs_full_seg.png)

*(Cópia espelhada em [`resumo_experimentos/segmentacao/finetune/modelos_treinados/extrapolacao_smoke_vs_full_seg.png`](../../../transf_estatisticas/m5_segmentacao/finetune/modelos_treinados/extrapolacao_smoke_vs_full_seg.png).)*

---

## 1. Cronologia das Sondagens (`01/12/2026`: `Smoke v1 old/` → `Buckets v2` → `Smoke v2`)

Antes de executar os `3` treinos completos de ~`5,7–6,2` horas cada na L40 (`~17,7 h` totais), a etapa *smoke* evitou um desperdício crítico de computação e validou a escala final:

1. **Sondagem `v1` (registro histórico `old/`, `01/12 13:34 UTC`, `328–371 s` por modelo):** executada sobre a primeira geração dos *buckets* (`11:54Z`), detectou instantaneamente que o teste acumulava apenas `10,45M` tokens (`4,91M` em `CORPO` e `1,25M` em `ASSINATURA`), derrubando `taxa_fronteira_assinatura (±80)` para **`57,16%–60,99%`** (`erro_caracteres_assinatura p99 = 286 chars`, `IoU Macro = 0,8375–0,8568`). O achado revelou **truncamento silencioso nas janelas de cauda** antes de qualquer treino longo.
2. **Regeneração dos *Buckets* `v2` (`01/12 14:45–14:57 UTC`):** implementou-se a trava `--min-cobertura-assinatura 0.98` em [`02_gerar_buckets_segmentacao.py`](../../../transf_experimentos/m5_segmentacao/dataset_cnj20/workspace/novos_experimentos/segmentacao/dataset_segmentacao_cnj20/02_gerar_buckets_segmentacao.py), restaurando a cobertura integral das peças (`33,24M–36,99M` tokens avaliados no teste).
3. **Bateria `Smoke v2` Oficial na L40 (`01/12 16:12–17:03 UTC`, `15.000` treino / `3.000` val × `1` época avaliados em `25.002` teste cego):**
   - `seg_smoke_stjiris` (`16:12:48Z`): **`11,00 min`** (`660,15 s`, `1.052` passos, `14,05M` tokens vistos)
   - `seg_smoke_bert` (`16:38:02Z`): `12,83 min` (`769,65 s`, `1.079` passos, `14,54M` tokens vistos)
   - `seg_smoke_stjiris_desotimizado` (`17:03:33Z`): `12,30 min` (`738,22 s`, `1.138` passos, `15,62M` tokens vistos)
   - Resultado imediato: `ASSINATURA ±80` saltou de `~60%` para **`100,00%`** nos três modelos e `IoU Macro` subiu para `0,9968–0,9972`, liberando o início imediato dos treinos completos às `23:05 UTC`.

---

## 2. Placar Comparativo dos 3 *Smokes v2* na L40 (`n = 25.002` Teste Cego)

| Eixo / Métrica (`n = 25.002` docs) | `seg_smoke_stjiris` (`67,2k`) | `seg_smoke_bert` (`67,0k`) | `seg_smoke_stjiris_desotimizado` (`29,8k`) | Líder no Smoke v2 |
| --- | ---: | ---: | ---: | --- |
| **Vocabulário / Parâmetros** | `67.212` · `371,67M` | `67.030` · `371,48M` | **`29.794`** · **`333,35M`** | `desot` (`-38,3M` params) |
| **Janelas / Passos (`15k × 1 ép.`)** | **`33.572` / `1.052`** | `34.419` / `1.079` | `36.312` / `1.138` | **`seg_smoke_stjiris`** (`-7,5%` janelas) |
| **Tokens Vistos / Vazão Mediana (`tok/s`)** | **`14,05M`** / **`29.094`** | `14,54M` / `28.821` | `15,62M` / `28.433` | **`seg_smoke_stjiris`** |
| **`CORPO ±80 chars` / `±20 chars`** | `0,99076` / `0,98240` | `0,98956` / `0,98088` | **`0,99148` / `0,98396`** | Empate (`Δ = 0,07 pp` em `±80`) |
| **`ASSINATURA ±80 chars`** | **`1,00000`** | **`1,00000`** | **`1,00000`** | **100% nos 3** (`±20`: `99,99%` `stj`, `100%` `bert`) |
| **`Span Exato F1` / `IoU Macro`** | `0,97600` / `0,99696` | `0,97614` / `0,99683` | **`0,97672` / `0,99720`** | Empate na 3ª casa (`Δ = 0,07 pp`) |
| **Erro `CORPO`: Médio / `p99` (chars)** | `5,52` / `62,99` | `6,10` / `95,00` | **`5,18` / `53,00`** | `p99` ainda elevado vs. `0–1 ch` no Full |
| **`Macro F1 Token` / `Token Acc`** | `0,99782` / `0,99854` | `0,99756` / `0,99833` | **`0,99803` / `0,99860`** | Todos `> 0,9975` |
| **`ROC-AUC Macro` / `PR-AUC Macro`** | **`0,999869` / `0,999668`** | `0,999795` / `0,999564` | `0,999785` / `0,999609` | **`seg_smoke_stjiris`** |
| **`ECE` / `NLL` / `Brier Score`** | **`0,000348`** / `0,00734` / `0,00280` | `0,000432` / `0,00744` / `0,00291` | `0,000526` / **`0,00719`** / **`0,00276`** | **`seg_smoke_stjiris`** (`ECE` `34%` menor) |
| **Violações `argmax` cru → Viterbi** | **`1.350 → 0`** | `1.846 → 0` | `1.552 → 0` | **`seg_smoke_stjiris`** (`-13,0%` vs `desot`) |
| **Duração Total Smoke (L40) / VRAM** | **`11,00m`** / `21,25 GiB` | `12,83m` / `21,25 GiB` | `12,30m` / **`20,83 GiB`** | **`seg_smoke_stjiris`** (`-10,6%` tempo) |
| **Inferência Teste (`docs/s` / `win/s`)** | **`39,24 docs/s`** / `129,3` | `38,31 docs/s` / `129,5` | `35,96 docs/s` / `129,7` | **`seg_smoke_stjiris`** (`+9,1% docs/s`) |

---

## 3. Prova Matemática de Extrapolação Correta (`Smoke v2` → `Full`, Fator `35×` Tokens)

Escalar de `15.000 × 1 ép.` para `199.996 × 3 ép.` multiplicou o volume de treinamento por **`34,90×` a `35,08×`** em tokens processados (fator maior que o do NER porque a segmentação usa todos os `199.996` docs em `3` épocas com janela completa de `512`). Separando o tempo de computação de gradiente (`tokens_vistos / tokens_per_sec_mediano`) do tempo total com validações periódicas, a extrapolação mostra precisão cirúrgica:

| Grandeza de Escala (`Smoke v2 → Full`) | `stjiris` (`67,2k`) | `bert` (`67,0k`) | `desotimizado` (`29,8k`) | Interpretação de Engenharia |
| --- | ---: | ---: | ---: | --- |
| **Razão de Tokens Vistos (`r_tok = Full / Smoke`)** | `492,86M / 14,05M` = **`35,08×`** | `509,74M / 14,54M` = **`35,05×`** | `545,11M / 15,62M` = **`34,90×`** | Salto uniforme de ~`35×` nas 3 famílias |
| **Razão de Passos / Janelas (`r_stp` / `r_win`)** | `35,72×` / `35,80×` | `35,61×` / `35,71×` | `35,53×` / `35,62×` | Consistente com razão de `13,33×` docs × `3` ép. |
| **Vazão Mediana de Passos (`Smoke → Full`)** | `29.094 → 28.741 tok/s` | `28.821 → 28.672 tok/s` | `28.433 → 29.003 tok/s` | Estabilidade de kernel SDPA/BF16 (`±2%`) |
| **Tempo Líquido Gradiente Smoke (`tok / tps_med`)** | `8,05 min` | `8,41 min` | `9,16 min` | Isola só o laço de treino na GPU |
| **Tempo Líquido Projetado (`t_líq × r_tok`)** | `282,34 min` | `294,77 min` | `319,53 min` | Extrapolação linear pura de `35×` |
| **Tempo Líquido Observado no Full** | **`285,80 min`** | **`296,30 min`** | **`313,26 min`** | — |
| **Erro de Extrapolação do Tempo Líquido** | **`-1,21%`** | **`-0,52%`** | **`+2,00%`** | **Desvio ≤ `2%` sobre uma escala de `35×`** |
| **Duração Total (`r_dur_total`, inclui validações)** | `11,00m → 339,94m` (**`30,90×`**) | `12,83m → 351,57m` (`27,41×`) | `12,30m → 372,61m` (`30,28×`) | Sub-linear (`< 35×`) pois eval val dilui-se |
| **VRAM Alocada Pico (`Smoke → Full`)** | `21.764,7 → 21.764,7 MB` (**`0,0 MB`**) | `21.763,6 → 21.763,0 MB` (`-0,6 MB`) | `21.326,5 → 21.329,4 MB` (`+2,9 MB`) | **Invariância exata de memória (`< 0,01%`)** |
| **Vazão Inferência Teste (`Smoke → Full`)** | **`39,24 → 39,24 docs/s`** | `38,31 → 38,55 docs/s` | `35,96 → 35,81 docs/s` | **Previsão exata ao centésimo (`+9,6%` `stj` vs `desot`)** |

---

## 4. Análise da Dispersão de Magnitude (*Spread* entre Modelos: `Smoke v2` vs. `Full`)

Comparando a dispersão ($\text{Spread} = \max - \min$ e $\sigma$) entre os três modelos no *Smoke v2* versus o *Full*:

| Métrica no Teste Cego (`n = 25.002`) | Smoke v2 (`stj / bert / desot`) | Spread Smoke (`σ`) | Full (`stj / bert / desot`) | Spread Full (`σ`) | Variação da Dispersão |
| --- | :---: | ---: | :---: | ---: | ---: |
| **`_acordao ±80`** (`n=1.756`) | `0,9584 / 0,9425 / 0,9681` | `2,56 pp` (`1,06`) | `0,9943 / 0,9880 / 0,9943` | **`0,63 pp`** (`0,30`) | **`-75,6%`** |
| **`_termodeaudiencia ±80`** (`n=387`) | `0,8966 / 0,9044 / 0,9121` | `1,55 pp` (`0,63`) | `0,9432 / 0,9509 / 0,9509` | **`0,78 pp`** (`0,37`) | **`-50,0%`** |
| **`CORPO ±20 chars`** | `0,9824 / 0,9809 / 0,9840` | `0,31 pp` (`0,13`) | `0,9946 / 0,9939 / 0,9950` | **`0,11 pp`** (`0,05`) | **`-63,6%`** |
| **`CORPO ±80 chars`** | `0,9908 / 0,9896 / 0,9915` | `0,19 pp` (`0,08`) | `0,9966 / 0,9961 / 0,9969` | **`0,08 pp`** (`0,03`) | **`-58,3%`** |
| **`Erro Médio CORPO` (chars)** | `5,52 / 6,10 / 5,18` | `0,92 ch` (`0,38`) | `2,61 / 2,74 / 2,40` | **`0,34 ch`** (`0,14`) | **`-63,0%`** |
| **`Erro p99 CORPO` (chars)** | `63,0 / 95,0 / 53,0` | `42,0 ch` (`17,9`) | `0,0 / 1,0 / 0,0` | **`1,0 ch`** (`0,47`) | **`-97,6%`** |
| **`Macro F1 Token`** | `0,9978 / 0,9976 / 0,9980` | `0,05 pp` (`0,02`) | `0,9990 / 0,9990 / 0,9991` | **`0,01 pp`** (`0,00`) | **`-81,6%`** |
| **Violações `argmax` cru** | `1.350 / 1.846 / 1.552` | `496` (`204`) | **`287`** `/ 327 / 308` | **`40`** (`16,3`) | **`-91,9%`** |
| **`ECE Token`** | `0,00035 / 0,00043 / 0,00053` | `0,018 pp` | **`0,00044`** `/ 0,00044 / 0,00045` | **`0,002 pp`** | **`-89,3%`** |
| **`NLL` (Cross-Entropy Teste)** *(exceção)* | `0,00734 / 0,00744 / 0,00719` | `0,00025` | `0,00349 / 0,00329 / 0,00424` | `0,00096` | *Amplia `+3,8×` (sobre-confiança do `desot` na ép. 3)* |

### Síntese: O que a Sondagem Provou para a Decisão Final
1. **A qualidade converge ao teto comum com `35×` dados, eliminando o ruído residual de fronteira (`p99: 53–95 ch → 0–1 ch`) e contraindo o *spread* entre arquiteturas em `-58%` a `-98%`.**
2. **A vantagem de `NLL`/calibração se inverte a favor dos vocabulários `67k` no treino completo:** enquanto o *Smoke v2* teve `NLL` menor no desotimizado (`0,00719` vs. `0,00734`), ao fim das `3` épocas `seg_stjiris` e `seg_bert` continuam calibrando até o fim (`0,00349` e `0,00329`), enquanto `seg_stjiris_desotimizado` estagna em calibração (`0,00424`).
3. **A vantagem operacional de `seg_stjiris` medida já no Smoke (`-10,6%` tempo, `-7,5%` janelas, `+9,1% docs/s`) confirmou-se fielmente no Full (`-8,77%` tempo total, `-7,56%` janelas totais e `+9,58% docs/s`).**
