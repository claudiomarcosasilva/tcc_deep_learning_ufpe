# M5.3 — Análise Profunda de Fine-Tuning NER (40 Tags BIOES): Zero-Shot como Decalque Ontológico, Ablações Arquiteturais e Salto Pareado Smoke → Full

Este documento aprofunda a frente **NER (Named Entity Recognition)** do módulo **M5 (`Fine-Tuning e Testes`)**, consolidando em um único estudo quantitativo todos os artefactos experimentais de `resumo_experimentos/ner/finetune/modelos_treinados/`, dos sondagens zero-shot em `resumo_experimentos/ner/ner10_zeroshot_legal_resultado/`, `resumo_experimentos/ner/ner11_zeroshot_lener_base/` e `novos_experimentos/ner/zeroshot/`, além da especificação e trilha de código em `docs/experimentos/ner/finetune/` e `novos_experimentos/ner/finetune/`.

Para reprodução interativa, ordenação das tabelas e re-renderização dinâmica de todos os box plots, curvas sobrepostas e extrapolações no Google Colab, abra o notebook autocontido [`analise_ner_finetune_colab.ipynb`](analise_ner_finetune_colab.ipynb).

---

## 1. Taxonomia Experimental: O que Mede o Quê

```mermaid
flowchart LR
    ZS["Baselines Zero-Shot (Decalque LeNER-Br)\nNER-10: legal-BERT-NER\nNER-11: LeNER-base\nNER-01: LeNER-large"]
    SM["Corridas Smoke SFT (15.000 docs | 20M–22M tok)\nsmoke_stjiris | smoke_bertimbau | smoke_stjiris_desotimizado"]
    FT["Corridas Full SFT (109.007 docs | 446M–499M tok)\nner_stjiris | ner_bert | ner_stjiris_desotimizado"]
    TE["Teste Cego Unificado (n = 28.012 docs | 40 tags BIOES)\nAvaliação estrita + pós-Viterbi + ECE + 8 fatias"]

    ZS -->|"Ablação ontológica\n(F1 Papel PJe = 0.0)"| TE
    SM -->|"Diagnóstico rápido de convergência\ne entidades raras"| TE
    FT -->|"Confronto real de vocabulário,\npré-treino (DAPT) e escala"| TE
```

1. **Baselines Zero-Shot (Apenas Ablação / Decalque Ontológico do LeNER-Br):** Modelos pré-treinados genéricos ou jurídicos no esquema **LeNER-Br** (`PESSOA`, `ORGANIZACAO`, `TEMPO`, `LOCAL`, `LEGISLACAO`, `JURISPRUDENCIA`) desconhecem a taxonomia processual de **11 entidades / 40 tags BIOES** do PJe (`POLO_ATIVO`, `POLO_PASSIVO`, `ADVOGADO`, `OAB`, `MAGISTRADO`, `TERCEIRO`, `NUMERO_PROCESSO`, `VALOR_CAUSA`, `PRAZO`, `ORGAO_JULGADOR`, `DATA_HORA`). Portanto, entram exclusivamente para provar o limite da transferência zero-shot (**`F1 Papel PJe = 0,0`** e alta super-geração de falsos positivos fora do esquema).
2. **Corridas Smoke SFT (`15.000` documentos de treino):** Execuções rápidas (~24–27 min) sob **mesmo protocolo de hardware e hiperparâmetros** de perda/decaimento que os modelos Full, permitindo calibrar vocabulário, validar estabilidade e medir com precisão a inclinação do ganho em classes raras antes do treino completo.
3. **Corridas Full SFT (`109.007` documentos de treino / `157.887` sequências `chunk_512`):** Os três modelos reais de produção e ablação final:
   - **`ner_stjiris` (Principal Otimizado):** Base `stjiris/bert-large-portuguese-cased-legal-mlm` + **vocabulário expandido/adaptado PJe (`67.212` tokens)**.
   - **`ner_bert` (Ablação de Base Pré-Treinada):** Base `neuralmind/bert-large-portuguese-cased` (BERTimbau Large, sem DAPT jurídico prévio do STJ-IRIS) + **vocabulário expandido (`67.030` tokens)**. Isola o efeito exclusivo do DAPT jurídico quando o tokenizador expandido é mantido.
   - **`ner_stjiris_desotimizado` (Ablação de Tokenizador/Vocabulário):** Mesma base jurídica `STJ-IRIS`, porém **sem expansão vocabular (`29.794` tokens)** — o vocabulário original fragmenta siglas, termos forenses e códigos em subpalavras extras, inflando o volume de treinamento de **`446,31M`** para **`498,89M` tokens (`+11,8%`)**.

---

## 2. Desempenho Global: Zero-Shot (Decalque) vs. Smoke vs. Full

### 2.1 Limite Zero-Shot nos Conjuntos de Teste e Consolidado

| Experimento | Modelo Base | Universo Avaliado | `F1 Papel PJe` | `Recall (Overlap)` | `Precisão (Overlap)` | `F1 Menção (Overlap)` | `F1 Menção (Exact)` | `F1 LeNER` | Predições Totais | Fonte Primária |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **`NER-10`** | `legal-BERT-NER` | `27.932` docs (`BIOES test`) | **`0,0000`** | `0,6663` | `0,2933` | `0,4073` | `0,1258` | `0,0363` | `2.234.983` | [`ner10_zeroshot_legal_resultado/sonda.json`](../../../resumo_experimentos/ner/ner10_zeroshot_legal_resultado/sonda.json) |
| **`NER-11`** | `LeNER-base` | `27.932` docs (`BIOES test`) | **`0,0000`** | `0,7997` | `0,3661` | `0,5023` | `0,1243` | `0,0348` | `2.707.797` | [`ner11_zeroshot_lener_base/sonda.json`](../../../resumo_experimentos/ner/ner11_zeroshot_lener_base/sonda.json) |
| **`NER-01`** | `LeNER-large` (Full) | `198.048` docs (`consolidado`) | **`0,0000`** | `0,8398` | `0,2959` | `0,4376` | `0,2124` | `0,3677` | `4.898.740` | [`RELATORIO_PERFORMANCE_NER.md`](../../../experimentos/experimento_ner/descoberta_zero_shot/RELATORIO_PERFORMANCE_NER.md) |

Os números demonstram por que nenhum modelo zero-shot do ecossistema LeNER substitui o SFT: mesmo atingindo `83,98%` de recall textual parcial (`LeNER-large`), a precisão despenca para `29,59%–36,61%` e **a distinção funcional processual (`POLO_ATIVO` vs. `POLO_PASSIVO` vs. `ADVOGADO` vs. `TERCEIRO` vs. `MAGISTRADO`) é estritamente nula (`0,0`)**.

### 2.2 Confronto Consolidado dos 6 Modelos SFT no Teste Cego (`n = 28.012` documentos)

| Modelo SFT | Escopo | Vocab (`tokens`) | Docs Treino | Tokens Treino (`M`) | `F1 Cauda` (Pós-Viterbi) | `Strict Micro F1` | `Strict Macro F1` | `F1 Raros` | `ECE` ↓ | `ROC-AUC Ent.` | `PR-AUC Macro` | Violações BIOES Cru | Wall Time (`min`) | Vazão (`docs/s`) | Pico VRAM (`GB`) | Melhor Época / Step |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **`ner_stjiris`** | **Full** | `67.212` | `109.007` | `446,31` | `0,948639` | `0,949888` | `0,952644` | `0,957507` | `0,002788` | **`0,999942`** | `0,9881` | **`5.099`** (`0` pós-Viterbi) | **`312,31`** (`18.738,8 s`) | **`52,13`** | `21,26` | `ep 2.5` (`25.995`) |
| **`ner_bert`** | Full (Abl. base) | `67.030` | `109.007` | `461,56` | `0,948010` | `0,949721` | **`0,953117`** | **`0,958664`** | `0,002679` | `0,999931` | `0,9881` | `5.517` (`0` pós-Viterbi) | `321,59` (`19.295,1 s`) | `51,76` | `21,26` | `ep 2.5` (`25.995`) |
| **`ner_stjiris_desotimizado`** | Full (Abl. vocab) | `29.794` | `109.007` | `498,89` | **`0,950555`** | **`0,951424`** | `0,952788` | `0,954923` | **`0,001959`** | `0,999939` | **`0,9890`** | `5.895` (`0` pós-Viterbi) | `345,59` (`20.735,6 s`) | `48,49` | **`20,83`** | `ep 2.0` (`21.660`) |
| **`smoke_stjiris`** | Smoke | `67.212` | `15.000` | `20,07` | `0,895084` | `0,890812` | **`0,876297`** | **`0,832620`** | `0,006522` | **`0,999452`** | **`0,9284`** | **`20.649`** (`0` pós-Viterbi) | **`24,27`** | **`53,36`** | `21,26` | — |
| **`smoke_bertimbau`** | Smoke | `67.030` | `15.000` | `20,76` | `0,893077` | `0,886588` | `0,864832` | `0,804027` | `0,006586` | `0,999167` | `0,9178` | `25.112` (`0` pós-Viterbi) | `25,02` | `51,69` | `21,26` | — |
| **`smoke_stjiris_desotimizado`** | Smoke | `29.794` | `15.000` | `22,45` | **`0,897879`** | **`0,890929`** | `0,868422` | `0,808140` | **`0,005526`** | `0,999304` | `0,9282` | `22.246` (`0` pós-Viterbi) | `26,57` | `49,36` | **`20,83`** | — |

![Comparativo Zero-Shot vs Smoke vs Full NER](figuras_ner/01_zeroshot_vs_smoke_vs_full_ner.png)

### Leituras Principais do Painel Global
- **Salto de Regime (Zero-Shot → Smoke → Full):** O regime zero-shot para em `0,0000` no papel PJe (`0,3677` apenas no esquema LeNER original). Com apenas `15k` documentos (`Smoke`), `smoke_stjiris` já alcança **`0,8763` de Macro F1** e **`0,8951` de F1 Cauda** (`+2,86 pp` em `F1 Raros` sobre `smoke_bertimbau`). Ao escalar para `109.007` documentos (`Full`), os ganhos consolidam em **`0,9486–0,9506` (`F1 Cauda`)**, **`0,9526–0,9531` (`Strict Macro F1`)** e **`0,9549–0,9587` (`F1 Raros`)**.
- **Empate Estatístico no Topo com Trade-off de Eficiência:** No Full (`109k` docs), a diferença em `Strict Macro F1` entre `ner_stjiris` (`0,9526`), `ner_bert` (`0,9531`) e `ner_stjiris_desotimizado` (`0,9528`) é inferior a `0,05 pp`, enquanto a variante desotimizada atinge `0,9514` (`Strict Micro F1`, `+0,15 pp` à frente) e `ECE = 0,001959` em razão da segmentação mais fina em subpalavras para fronteiras de strings curtas, pagando o preço de **`+52,58M` tokens extras (`+11,8%`)** e **`+33,28 min` de parede (`+10,7%` de tempo total)**.
- **Consistência Estrutural BIOES:** `ner_stjiris` apresenta o menor número absoluto de violações cruas de transição antes do decodificador Viterbi nos dois regimes (**`20.649`** no Smoke vs. `25.112` no BERTimbau; **`5.099`** no Full vs. `5.517` no BERTimbau e `5.895` no Desotimizado), reduzindo a dependência da camada de pós-processamento (`0` violações após Viterbi em todos os modelos).

---

## 3. Box Plots de Dispersão e Estabilidade (11 Entidades, 8 Fatias e Vazão)

![Box Plots de Dispersão NER](figuras_ner/02_boxplots_distribuicao_entidades_e_fatias_ner.png)

| Modelo SFT | Entidades (`n=11`) Mediana | Entidades `Q1` | Entidades `Q3` | Entidades `IQR` ↓ | Entidades `Min / Max` | Fatias (`n=8`) Mediana | Fatias `Q1` | Fatias `Q3` | Fatias `IQR` ↓ | Fatias `Min / Max` | Vazão Steady-State (`tok/s` Mediana) |
| :--- | ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: | :---: | ---: |
| **`ner_stjiris`** | `0,9360` | `0,9256` | `0,9824` | `0,0567` | `0,9189` / `1,0000` | `0,9511` | `0,9379` | `0,9675` | `0,0296` | `0,8941` / `0,9788` | `30.315,8` |
| **`ner_bert`** | **`0,9389`** | `0,9251` | `0,9830` | `0,0579` | `0,9185` / `1,0000` | `0,9481` | `0,9369` | `0,9690` | `0,0321` | `0,8934` / `0,9784` | **`30.413,8`** |
| **`ner_stjiris_desotimizado`** | `0,9305` | `0,9276` | `0,9809` | **`0,0533`** | **`0,9239`** / `1,0000` | **`0,9525`** | **`0,9405`** | `0,9688` | **`0,0283`** | **`0,9013`** / `0,9776` | `30.348,4` |
| **`smoke_stjiris`** | `0,8488` | `0,8427` | `0,9332` | **`0,0906`** | **`0,7333`** / `0,9999` | `0,8984` | `0,8705` | `0,9331` | `0,0626` | `0,8064` / `0,9520` | **`29.703,8`** |
| **`smoke_bertimbau`** | `0,8450` | `0,8177` | `0,9239` | `0,1062` | `0,7055` / `0,9999` | `0,8969` | `0,8687` | `0,9289` | `0,0602` | `0,8033` / `0,9512` | `29.591,6` |
| **`smoke_stjiris_desotimizado`** | **`0,8520`** | `0,8327` | `0,9267` | `0,0940` | `0,6995` / `0,9999` | **`0,8991`** | `0,8751` | `0,9349` | **`0,0598`** | **`0,8115`** / `0,9524` | `29.282,2` |

### Interpretação dos Box Plots
1. **Compressão Drástica da Cauda Inferior (`Smoke → Full`):** No Smoke, a distância interquartil (`IQR`) entre entidades varia de **`0,0906` a `0,1062`**, com pisos em `0,6995–0,7333` (`VALOR_CAUSA`). No Full, o `IQR` cai quase pela metade (**`0,0533–0,0579`**) e **nenhuma das 11 entidades fica abaixo de `0,9185`**.
2. **Estabilidade em Fatias Heterogêneas (Painel B):** Entre os 8 recortes de documento (`comprimento`, `densidade de entidades`, `presença de truncamento` e `subtipos`), todos os modelos Full comprimem o `IQR` para **`0,0283–0,0321`**, elevando o piso (pior fatia: documentos truncados/densos) de `~0,80–0,81` no Smoke para **`0,8934–0,9013`** no Full.
3. **Vazão por Passo vs. Vazão Documental (Painel C):** Em tokens/segundo de GPU (`30.316–30.414 tok/s` no Full e `29.282–29.704 tok/s` no Smoke), o hardware satura no mesmo patamar em regime permanente (`showfliers=False`, pois passos finais parciais de época chegam a `~650k–810k tok/s` por artefato de fim de lote). Contudo, como o tokenizador otimizado precisa de menos tokens por peça processual, `ner_stjiris` processa **`52,13 docs/s` contra `48,49 docs/s`** do desotimizado (**`+7,5%` de ganho efetivo de documentos por segundo**).

---

## 4. Dinâmica de Treino Sobreposta e Desempenho nas 11 Entidades

![Sobreposição de Curvas de Treino e Validação](figuras_ner/03_sobreposicao_curvas_treino_e_validacao_ner.png)

- **Convergência e Sobreajuste:** No painel A/B de validação (`curvas_treino.jsonl`), `ner_stjiris` e `ner_bert` continuam melhorando até a **época `2,5` (`step 25.995`)**, enquanto `ner_stjiris_desotimizado` atinge seu melhor ponto já na **época `2,0` (`step 21.660`)**, com leve deterioração de `val_loss` após a metade da época `2`.
- **Vantagem no Regime de Dados Escassos (Painel C):** Nos Smokes (`15.000` docs), `smoke_stjiris` abre vantagem consistente em `F1 Cauda` e sobretudo em `F1 Macro` (`0,8763` vs. `0,8648` do `smoke_bertimbau` e `0,8684` do `smoke_desotimizado`) ao longo de todas as épocas `0,5 → 3,0`, demonstrando maior eficiência amostral combinada (**DAPT STJ-IRIS + tokenizador expandido**).

![Comparativo nas 11 Entidades PJe Smoke vs Full](figuras_ner/04_comparativo_11_entidades_smoke_vs_full_ner.png)

| Entidade PJe | Suporte (`Teste Cego`) | `smoke_stjiris` | `ner_stjiris` | Salto STJ (`pp`) | `smoke_bertimbau` | `ner_bert` | Salto BERT (`pp`) | `smoke_desot` | `ner_stjiris_desotimizado` | Salto Desot (`pp`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `MAGISTRADO` | `27.555` | `0,9999` | **`1,0000`** | `+0,01` | `0,9999` | **`1,0000`** | `+0,01` | `0,9999` | **`1,0000`** | `+0,01` |
| `NUMERO_PROCESSO` | `28.012` | `0,9998` | **`1,0000`** | `+0,02` | `0,9995` | **`1,0000`** | `+0,05` | `0,9997` | **`1,0000`** | `+0,03` |
| `PRAZO` | `8.247` | `0,9397` | `0,9869` | `+4,72` | `0,9256` | **`0,9874`** | `+6,18` | `0,9309` | `0,9846` | `+5,37` |
| `ORGAO_JULGADOR` | `5.111` | `0,8488` | `0,9778` | `+12,90` | `0,8010` | **`0,9786`** | `+17,76` | `0,8238` | `0,9771` | `+15,33` |
| `DATA_HORA` | `18.768` | `0,9267` | `0,9549` | `+2,82` | `0,9221` | **`0,9595`** | `+3,74` | `0,9225` | `0,9538` | `+3,13` |
| `TERCEIRO` | `5.081` | `0,8087` | **`0,9360`** | `+12,73` | `0,7840` | `0,9298` | `+14,58` | `0,7783` | `0,9305` | `+15,22` |
| `VALOR_CAUSA` | `2.583` | `0,7333` | `0,9293` | `+19,60` | `0,7055` | **`0,9389`** | **`+23,34`** | `0,6995` | `0,9275` | `+22,80` |
| `ADVOGADO` | `30.546` | `0,8447` | `0,9270` | `+8,23` | `0,8450` | `0,9256` | `+8,06` | `0,8520` | **`0,9277`** | `+7,57` |
| `OAB` | `29.619` | `0,8466` | `0,9240` | `+7,74` | `0,8447` | `0,9247` | `+8,00` | `0,8540` | **`0,9274`** | `+7,34` |
| `POLO_PASSIVO` | `25.555` | `0,8504` | `0,9243` | `+7,39` | `0,8515` | `0,9214` | `+6,99` | `0,8503` | **`0,9281`** | `+7,78` |
| `POLO_ATIVO` | `28.755` | `0,8407` | `0,9189` | `+7,82` | `0,8343` | `0,9185` | `+8,42` | `0,8417` | **`0,9239`** | `+8,22` |

### Destaques por Classe
- **Entidades Estruturadas de Cabeçalho (`MAGISTRADO`, `NUMERO_PROCESSO`):** Já saturam no Smoke (`0,9995–0,9999`) e atingem **`1,0000`** nos três modelos Full.
- **Onde o Smoke Mais Diferencia (Classes Raras):** Em `VALOR_CAUSA` (`2.583` ocorrências), `ORGAO_JULGADOR` (`5.111`) e `TERCEIRO` (`5.081`), o `smoke_stjiris` lidera com clareza sobre `smoke_bertimbau` (`+2,78 pp`, `+4,78 pp` e `+2,47 pp`, respectivamente). Com `109.007` documentos no Full, a diferença entre os três backbones fecha (ex.: `ORGAO_JULGADOR` reduz sua amplitude entre modelos de **`4,78 pp` para apenas `0,15 pp`**, entre `0,9771` e `0,9786`).
- **Teto Semântico nos Papéis Humanos (`ADVOGADO`, `OAB`, `POLO_PASSIVO`, `POLO_ATIVO`):** Mesmo no Full, essas quatro classes permanecem entre `0,9185` e `0,9281` devido à ambiguidade contextual inerente a litígios com múltiplos procuradores, litisconsórcio e inversão/substituição de papéis no texto jurídico corrido. Nota-se ainda leve superioridade (`+0,34` a `+0,50 pp`) do tokenizador sem expansão vocabular nos papéis humanos, possivelmente porque a decomposição em subpalavras conhecidas evita sobreajuste de embeddings novos para nomes próprios raros.

---

## 5. Calibração, Curvas ROC/PR, Eficiência e Extrapolações

![Sobreposição ROC PR Calibração e Confusão NER](figuras_ner/05_sobreposicao_roc_pr_calibracao_e_confusao_ner.png)

![Extrapolação Eficiência VRAM e Comprimento NER](figuras_ner/06_extrapolacao_eficiencia_vram_e_comprimento_ner.png)

1. **Discriminação e Calibração (Figura 05):**
   - **PR-AUC Macro** salta de `0,9178–0,9284` (Smokes) para **`0,9881–0,9890`** (Fulls), com sobreposição quase perfeita das curvas no canto superior direito e **ROC-AUC Entidade de `0,999942`** em `ner_stjiris`.
   - O **diagrama de calibração (`ECE`)** revela que os modelos Full permanecem aderentes à diagonal ideal ao longo de todo o intervalo `[0,1]`, com erro esperado de calibração inferior a `0,0028` (`0,001959` no Desotimizado, `0,002679` no BERTimbau e `0,002788` no STJ-IRIS).
   - O **confronto de confusões pós-Viterbi (Painel D)** confirma que o erro residual concentra-se na perda de fronteira `Ent → O` (`falsos negativos` entre tokens do texto) e não em trocas de papel entre entidades processuais distintas.
2. **Trade-off Computacional de Tokenização e Comprimento (Figura 06):**
   - **Economia de Tokens vs. Consumo de VRAM:** Expandir o vocabulário de `29.794` para `67.212` tokens adiciona apenas **`+0,43 GB` de pico de VRAM (`20,83 → 21,26 GB`, `+2,06%`)**, mas encolhe a carga total de treinamento em **`-52,58M` tokens (`-10,54%`)**, reduz o wall time em **`-33,28 min` (`-9,63%`)** e acelera a inferência/treino efetivo em **`+7,5%` docs/s (`52,13` vs. `48,49 docs/s`)**.
   - **Estabilidade por Comprimento e Presença de Truncamento:** Na degradação por faixas de comprimento/truncamento (Painel C), `ner_stjiris` e `ner_stjiris_desotimizado` exibem a menor perda relativa ao cruzar para textos longos/truncados (`0,8941` e `0,9013`), enquanto a **curva de extrapolação log-linear em regime de dados (`15k → 109k`)** mostra o fechamento natural da lacuna em direção ao teto assintótico de `F1 Macro ~0,953`.

---

## 6. Síntese para Decisão Técnica

- **Para o pipeline de produção (`ner_stjiris`):** Recomendado como modelo principal por combinar a **maior velocidade (`52,13 docs/s`)**, o **menor custo em tokens (`446,31M`)**, o **menor índice de violações BIOES cruas (`5.099`)**, a **melhor convergência em baixo volume (`smoke_stjiris`: `0,8763` Macro F1)** e empate estatístico no topo do teste cego (`0,9526` Macro F1, `0,999942` ROC-AUC).
- **Para cenários com prioridade exclusiva de `Micro F1` / `ECE` sem restrição de latência (`ner_stjiris_desotimizado`):** Alternativa válida quando `+10,7%` de tempo de processamento por documento e `+11,8%` de tokenização forem aceitáveis para ganhar `+0,15 pp` em `Strict Micro F1` (`0,9514` vs. `0,9499`) e reduzir o `ECE` de `0,0028` para `0,0020`.
- **Sobre `ner_bert` (BERTimbau + Vocab PJe):** Confirma que, com **`109.007` documentos rotulados no domínio**, o SFT denso compensa a ausência de DAPT prévio no topo global (`0,9531` Macro F1), mas no regime intermediário/escasso (`15k` docs, `smoke`) o DAPT jurídico do `STJ-IRIS` preserva vantagem clara em entidades raras (`+2,86 pp` em `F1 Raros`).
- **Sobre os Zero-Shots (`NER-10`, `NER-11`, `NER-01`):** Permanecem documentados estritamente como referência de incompatibilidade ontológica (`F1 Papel PJe = 0,0`) e super-disparo lexical, justificando empiricamente toda a engenharia de pseudo-rotulação e o fine-tuning BIOES de 40 tags do projeto.
