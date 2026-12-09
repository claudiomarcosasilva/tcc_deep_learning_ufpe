# Comparação de Modelos em Sondagem — Classificação de Tipo Fino (`taxonomia_v1`, 60 classes)

Síntese técnica e comparativa das duas rodadas de sondagem (*smoke*) dos **4 modelos candidatos** na RTX 5060 Ti (`15,48 GiB`, Neuron):

1. **Sondagem 1 (`smoke_5060` — baseline conservador):** `15.000` documentos de treino × `1` época (`235` passos, `lote=8×8=64`, `grad_ckpt=True`), validação `3.000` e teste `3.000`, schedule `curriculo_ppl_suave`.
2. **Sondagem XL (`smoke_xl_duelo_5060` — escala `5,33×` maior com perfil turbo + folga VRAM):** `40.000` documentos de treino × `2` épocas (`1.250` passos, `lote=16×4=64`, `grad_ckpt=False`, `torch.compile=0`, `vram_folga=1.25 GiB`), validação `6.000` e teste `6.000`, mesmo schedule `curriculo_ppl_suave`.

Artefatos-fonte: `resumo_experimentos/classificacao/tipo_fino/smoke_5060/` e `resumo_experimentos/classificacao/tipo_fino/smoke_xl_duelo_5060/`.

---

## 1. Protocolo e Eficiência de Hardware (RTX 5060 Ti)

| Configuração de Execução | Batch × Accum | Grad Ckpt | Docs/s (`stjiris_tapt`) | VRAM Alocada Pico | ETA 3 Épocas (5060 Ti) | ETA 3 Épocas (L40 ref.) | Avisos Alocador CUDA |
| --- | :---: | :---: | ---: | ---: | ---: | ---: | --- |
| Sondagem 1 (`rodar_bateria_smoke_5060.sh`) | `8 × 8 = 64` | Ligado | `37,69` | `6,66 / 15,48 GiB` | `271,2 min` (`4,52 h`) | `113,0 min` | Zero |
| Sondagem XL (`rodar_smoke_xl_duelo_5060.sh`) | `16 × 4 = 64` | Desligado | **`52,40`** (`+39,0%`) | `14,44 / 15,48 GiB` | **`196,9 min` (`3,28 h`)** | **`82,0 min`** | **Zero** |

> A remoção de `gradient_checkpointing` + `prefetch_factor=4` + `--auto-batch-vram` sem `torch.compile` acelerou o treino em **`+39%`** sem qualquer aviso do `CUDACachingAllocator`, tornando o treino completo (`198.755` docs × 3 épocas) viável na própria RTX 5060 Ti em **~3,3 h/modelo** com `~1,04 a 1,61 GiB` de folga de VRAM.

---

## 2. Tabela Comparativa Principal — Sondagem XL (`40.000 × 2 épocas`, `val=6.000`, `teste=6.000`)

*(Em **negrito**, o melhor resultado em cada linha; nas métricas de erro/custo — `OOV`, `ECE`, `NLL`, `Brier`, `Gap`, `Classes F1=0`, `VRAM`, `Latência`, `ETA` — menor é melhor.)*

| Eixo / Métrica | `stjiris_desotimizado` (`29,8k`) | `stjiris_dapt` (`67,2k`) | `stjiris_tapt` (`67,2k`) | `bertimbau_dapt` (`67,0k`) | Melhor no eixo |
| --- | ---: | ---: | ---: | ---: | --- |
| **Vocabulário (tokens)** | `29.794` | `67.212` | `67.212` | `67.030` | — |
| **Parâmetros totais** | **`334.457.916`** | `372.773.948` | `372.773.948` | `372.587.580` | `stjiris_desotimizado` (`-10,3%`) |
| **Tamanho do checkpoint (MB)** | **`1.276,49`** | `1.429,96` | `1.429,38` | `1.429,23` | `stjiris_desotimizado` |
| **Taxa OOV `[UNK]` (teste)** | **`0,125%`** | `0,293%` | `0,293%` | `0,420%` | `stjiris_desotimizado` *(subtokens menores)* |
| **Val (`n=6.000`) — F1-Macro** | `0,7242` | `0,7316` | **`0,7334`** | `0,7273` | **`stjiris_tapt`** |
| **Val (`n=6.000`) — F1-Weighted** | `0,7665` | `0,7705` | **`0,7725`** | `0,7696` | **`stjiris_tapt`** |
| **Val (`n=6.000`) — Accuracy** | `0,7702` | `0,7742` | **`0,7762`** | `0,7735` | **`stjiris_tapt`** |
| **Val (`n=6.000`) — Top-3 Acc** | `0,9267` | **`0,9313`** | `0,9292` | `0,9285` | **`stjiris_dapt`** |
| **Val (`n=6.000`) — ROC-AUC / PR-AUC** | `0,9811 / 0,7767` | `0,9825 / 0,7790` | **`0,9836 / 0,7799`** | `0,9829 / 0,7704` | **`stjiris_tapt`** |
| **Val (`n=6.000`) — ECE / NLL** | `0,0260 / 0,8103` | `0,0254 / 0,7981` | **`0,0252 / 0,7946`** | `0,0279 / 0,8227` | **`stjiris_tapt`** |
| **Val — Vitórias por classe (60)** | `16` | `18` | **`27`** | `20` | **`stjiris_tapt`** |
| **Teste (`n=6.000`) — F1-Macro** | **`0,7206`** | `0,7163` | `0,7137` | `0,7114` | **`stjiris_desotimizado`** |
| **Teste — F1-Macro (+Logit Adj.)** | `0,7189` *(τ=0,5)* | **`0,7198`** *(τ=0,25)* | `0,7154` *(τ=0,25)* | `0,7055` *(τ=0,5)* | **`stjiris_dapt`** |
| **Teste — F1-Weighted** | **`0,7672`** | `0,7626` | `0,7595` | `0,7595` | **`stjiris_desotimizado`** |
| **Teste — Accuracy** | **`0,7705`** | `0,7663` | `0,7628` | `0,7632` | **`stjiris_desotimizado`** |
| **Teste — Top-3 Accuracy** | `0,9247` | `0,9257` | **`0,9258`** | `0,9248` | **`stjiris_tapt`** *(empate técnico)* |
| **Teste — ROC-AUC macro** | `0,9816` | `0,9818` | **`0,9823`** | `0,9803` | **`stjiris_tapt`** |
| **Teste — PR-AUC macro** | **`0,7662`** | `0,7630` | `0,7635` | `0,7577` | **`stjiris_desotimizado`** |
| **Teste — ECE (calibração, 15 bins)** | `0,0305` | `0,0276` | `0,0251` | **`0,0241`** | **`bertimbau_dapt`** |
| **Teste — NLL / Brier Score** | **`0,8121 / 0,3308`** | `0,8160 / 0,3333` | `0,8144 / 0,3334` | `0,8378 / 0,3372` | **`stjiris_desotimizado`** |
| **Teste — Classes `F1 = 0` / `F1 ≥ 0,80`** | `2 / 27` | **`1`** / `26` | **`1`** / `26` | **`1`** / `25` | `67k` (`1` zero) vs `desot` (**`27 ≥ 0,8`**) |
| **Teste — Vitórias por classe (60)** | **`30`** | `14` | `16` | `13` | **`stjiris_desotimizado`** |
| **Média Val+Teste (`12k`) — F1-Macro** | `0,7224` | **`0,7240`** | `0,7236` | `0,7194` | **`stjiris_dapt`** *(empate `Δ ≤ 0,46 pp`)* |
| **Média Val+Teste (`12k`) — Accuracy** | **`0,7703`** | **`0,7703`** | `0,7695` | `0,7683` | **`stjiris_desotimizado` / `stjiris_dapt`** |
| **Estabilidade — Gap F1 `(Val − Teste)`** | **`+0,36 pp`** | `+1,53 pp` | `+1,98 pp` | `+1,60 pp` | **`stjiris_desotimizado`** |
| **Throughput treino (`docs/s` / `tok/s`)** | `50,79 / 14.069,1` | **`52,41`** / `13.920,8` | `52,40 / 13.917,1` | `51,76 / 13.940,2` | **`stjiris_dapt` / `stjiris_tapt`** |
| **VRAM pico alocado (GiB)** | **`13,87`** | `14,44` | `14,44` | `14,44` | **`stjiris_desotimizado`** (`-0,57 GiB`) |
| **Latência inferência `bs=1` (`p50 / p95` ms)** | **`13,08 / 13,10`** | `13,18 / 13,20` | `13,18 / 13,20` | `13,10 / 13,12` | **`stjiris_desotimizado`** *(empate ~13 ms)* |
| **ETA 3 épocas — 5060 Ti / L40 (min)** | `203,2 / 84,7` | **`196,9 / 82,0`** | **`196,9 / 82,0`** | `199,3 / 83,0` | **`stjiris_dapt` / `stjiris_tapt`** |

---

## 3. Comparação por Fatias de Generalização e Estrutura (`Teste XL`, `n=6.000`)

| Fatia (F1-Macro) | `stjiris_desotimizado` | `stjiris_dapt` | `stjiris_tapt` | `bertimbau_dapt` | Melhor na fatia |
| --- | ---: | ---: | ---: | ---: | --- |
| `md5_visto` | **`0,7292`** | `0,7225` | `0,7219` | `0,7172` | `stjiris_desotimizado` |
| `md5_inedito` | **`0,6744`** | `0,6599` | `0,6547` | `0,6679` | `stjiris_desotimizado` |
| `md5_inedito (+Logit Adj.)` | **`0,6858`** | `0,6807` | `0,6752` | `0,6633` | `stjiris_desotimizado` |
| Gap `md5_visto − md5_inedito` | `0,0547` | `0,0626` | `0,0672` | **`0,0493`** | `bertimbau_dapt` |
| PPL `Q1_facil` | **`0,7335`** | `0,7210` | `0,7194` | `0,7115` | `stjiris_desotimizado` |
| PPL `Q2_medio_baixo` | **`0,7013`** | `0,7010` | `0,6998` | `0,6916` | `stjiris_desotimizado` |
| PPL `Q3_medio_alto` | `0,7059` | **`0,7226`** | `0,7175` | `0,7103` | `stjiris_dapt` |
| PPL `Q4_complexo` | **`0,6975`** | `0,6872` | `0,6855` | `0,6905` | `stjiris_desotimizado` |
| Origem `cabeca` | **`0,7703`** | `0,7611` | `0,7590` | `0,7542` | `stjiris_desotimizado` |
| Origem `cauda_reconvergida` | **`0,5837`** | `0,5434` | `0,5414` | `0,5806` | `stjiris_desotimizado` |
| `completo_ate_512` | **`0,6992`** | `0,6865` | `0,6835` | `0,6871` | `stjiris_desotimizado` |
| `truncado_cabeca_cauda` | `0,5522` | `0,5743` | `0,5725` | **`0,5772`** | `bertimbau_dapt` |
| Comprimento `001_128` | **`0,6389`** | `0,6101` | `0,6034` | `0,6286` | `stjiris_desotimizado` |
| Comprimento `129_256` | `0,6307` | **`0,6380`** | `0,6311` | `0,6145` | `stjiris_dapt` |
| Comprimento `257_384` | **`0,6572`** | `0,6157` | `0,6063` | `0,5877` | `stjiris_desotimizado` |
| Comprimento `385_512` | `0,5928` | `0,5764` | `0,5752` | **`0,5932`** | `bertimbau_dapt` |
| Arquétipo `tipica_padronizada` | `0,9402` | **`0,9471`** | `0,9458` | `0,9452` | `stjiris_dapt` |
| Arquétipo `rara_tipica` | **`0,9942`** | `0,9873` | `0,9873` | **`0,9942`** | `stjiris_desotimizado` / `bertimbau_dapt` |
| Arquétipo `heterogenea_redacional` | `0,7443` | **`0,7464`** | `0,7429` | `0,7321` | `stjiris_dapt` |
| Arquétipo `dispersa_polimorfica` | `0,8565` | `0,8547` | `0,8488` | **`0,8590`** | `bertimbau_dapt` |
| Arquétipo `intermediaria` | **`0,7386`** | `0,7284` | `0,7245` | `0,7251` | `stjiris_desotimizado` |
| Arquétipo `atipica_residual` | `0,7213` | `0,7133` | **`0,7233`** | `0,7012` | `stjiris_tapt` |

---

## 4. Onde cada modelo foi melhor e suas vantagens

### 1) `stjiris_desotimizado` (29,8k) — Líder no teste cego XL, mais leve e menor variância
- **Onde foi melhor:** `F1-Macro` (`0,7206`), `Accuracy` (`0,7705`), `F1-Weighted` (`0,7672`), `PR-AUC` (`0,7662`), `NLL` (`0,8121`), `Brier` (`0,3308`), `md5_inedito` (`0,6744` / `0,6858` c/ LA), `Q1/Q2/Q4 PPL`, `cauda_reconvergida` (`0,5837`), documentos curtos/médios até 384 tokens e **30 vitórias por classe no teste**.
- **Vantagens:**
  - Embeddings originais intactos (`-38,3M` parâmetros e `-0,57 GiB` VRAM vs. modelos `67k`), atuando como regularizador implícito: menor oscilação entre validação e teste (**`+0,36 pp`** contra `+1,53 pp` a `+1,98 pp` nos `67k`).
  - Menor `[UNK]` (`0,125%`), por segmentar termos raros em subpalavras conhecidas.
- **Limitações:** arranque mais lento em regimes muito curtos (`0,3479` na Sondagem 1 vs. `0,3983` do TAPT), `~3,2%` menos docs/s (`50,79` vs. `52,41`) pelo aumento de subtokens por documento, pior calibração no teste (`ECE = 0,0305`) e perda nos textos **truncados (`>512` subtokens)** (`0,5522` vs. `0,5725–0,5772`), onde a fragmentação de subtokens reduz o conteúdo que cabe na janela de `512`.

### 2) `stjiris_dapt` (67,2k) — Melhor média Val+Teste e melhor resposta ao Logit Adjustment
- **Onde foi melhor:** **maior média F1 Val+Teste (`0,7240`)**, empate no topo em média Accuracy (`0,7703`), **líder no teste com Logit Adjustment (`0,7198`)**, **Top-3 Acc na validação (`0,9313`)**, PPL `Q3` (`0,7226`), arquétipos `tipica_padronizada` (`0,9471`) e `heterogenea_redacional` (`0,7464`), e **maior throughput (`52,41 docs/s`, ETA `196,9 min`)**.
- **Vantagens:** une a compressão de sequência do vocabulário de `67k` (menos tokens por documento e melhor aproveitamento da janela `512` em textos truncados) com menos tendência de sobreajuste à validação do que o TAPT no recorte de `40k` docs.
- **Limitações:** precisa de `0,57 GiB` extras de VRAM para a matriz de embeddings expandida (`14,44 GiB`).

### 3) `stjiris_tapt` (67,2k) — Líder em arranque rápido, validação XL, ranking probabilístico e documentos atípicos
- **Onde foi melhor:** **líder absoluto da Sondagem 1 curta (`0,3983` / `0,5139` c/ LA)** e **líder absoluto na Validação XL** (`F1-Macro 0,7334`, `Accuracy 0,7762`, `ROC-AUC 0,9836`, `PR-AUC 0,7799`, `NLL 0,7946`, **27 vitórias por classe**); no teste manteve **melhor `ROC-AUC` (`0,9823`)**, **melhor `Top-3` (`0,9258`)**, **melhor `atipica_residual` (`0,7233`)** e empate no melhor throughput (`52,40 docs/s`).
- **Vantagens:** melhor ranqueamento probabilístico global (ideal se houver corte por confiança/top-3), melhor desempenho nas classes residuais heterogêneas (`*_outros`) e máxima eficiência em poucos passos (*sample efficiency*).
- **Limitações:** apresentou o maior gap `Val − Teste` (`+1,98 pp`, com o `melhor_checkpoint` da validação ajustando ligeiramente mais às nuances daquela amostra de `6.000` docs).

### 4) `bertimbau_dapt` (67,0k) — Melhor calibração no teste e maior robustez em `truncado` e `md5`
- **Onde foi melhor:** **melhor calibração (`ECE = 0,0241` no teste)**, **menor queda entre `md5_visto` e `md5_inedito` (`0,0493`)**, líder em **`truncado_cabeca_cauda` (`0,5772`)**, `385_512` (`0,5932`) e `dispersa_polimorfica` (`0,8590`), empatando em `rara_tipica` (`0,9942`).
- **Vantagens:** excelente baseline externo fora da família STJ IRIS, com probabilidades mais conservadoras/bem calibradas sem precisar de reescalonamento agressivo.
- **Limitações:** ficou em 4º lugar em `F1-Macro` no teste (`0,7114`), maior OOV (`0,420%`) e `NLL` mais alto (`0,8378`).

---

## 5. Evolução Sondagem 1 (`15k × 1 ép`) → Sondagem XL (`40k × 2 ép`)

| Modelo | Sondagem 1 — F1 Teste (`+LA`) | Sondagem XL — F1 Val | Sondagem XL — F1 Teste (`+LA`) | Média XL (Val+Teste) | Ganho S1 → XL (Teste) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `stjiris_tapt` | **0,3983** (**0,5139**) | **0,7334** | 0,7137 (0,7154) | 0,7236 | `+31,54 pp` |
| `stjiris_dapt` | 0,3920 (0,5066) | 0,7316 | 0,7163 (**0,7198**) | **0,7240** | `+32,43 pp` |
| `bertimbau_dapt` | 0,3778 (0,5022) | 0,7273 | 0,7114 (0,7055) | 0,7194 | `+33,36 pp` |
| `stjiris_desotimizado` | 0,3479 (0,4782) | 0,7242 | **0,7206** (0,7189) | 0,7224 | **`+37,27 pp`** |

### Interpretação científica unificada com NER e Segmentação
1. **A diferença de `-5,04 pp` na Sondagem 1 era regime de sub-convergência (`235` passos):** com poucos passos, `stjiris_tapt` (e `stjiris_dapt`) dominaram por já carregarem representação lexical/contextual mais próxima das peças processuais.
2. **A partir de ~`300–1.250` passos, os 4 modelos convergiram para um empate técnico (`0,7194 – 0,7240` na média de `12.000` docs, `Δ = 0,46 pp`):** exatamente o mesmo padrão observado em **Segmentação** (empate no teto em ~`0,998`) e **NER completo** (`f1_cauda`: `0,9480–0,9506`).
3. **Troca clara de trade-off:**
   - Os modelos **`67k` (`stjiris_dapt` / `stjiris_tapt`)** oferecem **arranque mais rápido**, **melhor velocidade de treino/inferência em docs/s (`+3,2%`)**, **menos perda em documentos truncados `>512`** (`+2,0` a `+2,5 pp`) e **melhor calibração (`ECE 0,025`)**.
   - O **`stjiris_desotimizado` (`29,8k`)** compensa em eficiência paramétrica (`-38M` parâmetros, `-0,57 GiB` VRAM) e forte estabilidade `Val → Teste`, provando que em regime supervisionado abundante o fine-tuning compensa a ausência de expansão de vocabulário na tarefa de 60 classes.

---

## 6. Recomendações para o Treino Completo (`198.755` docs × `3` épocas, teste `24.851` docs)

- **Ordem sugerida de execução com `rodar_treino_completo_5060.sh`** (um modelo por vez, ~`3,3 h` na 5060 Ti ou ~`1,4 h` na L40):
  1. **`stjiris_dapt` ou `stjiris_tapt`** *(candidato principal de produção/TCC — melhor média XL e maior throughput)*.
  2. **`stjiris_desotimizado`** *(ablação obrigatória `29,8k vs. 67,2k` sobre o conjunto completo de teste `24.851` docs para eliminar a variância amostral de `6.000` docs que inverteu Val vs. Teste na Sondagem XL)*.
  3. **`bertimbau_dapt`** *(opcional como comparação externa de backbone e calibração)*.
- **Cuidado operacional:** verificar disco livre antes de iniciar (`~2,1 GiB` por modelo com `--sem-salvar-ultimo-checkpoint`, padrão do script).
