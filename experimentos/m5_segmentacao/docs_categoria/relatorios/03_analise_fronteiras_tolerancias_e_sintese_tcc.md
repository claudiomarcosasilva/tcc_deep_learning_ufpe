# 03. Análise de Fronteiras, Tolerâncias, Cortes Estruturais e Síntese Transversal do TCC

Este documento aprofunda o comportamento granular da segmentação no teste cego (`25.002` documentos), examinando a anatomia das bordas (`ASSINATURA` vs. `CORPO`), o comportamento em nível de token (`33,2M–37,0M` tokens), o desempenho por extensão, currículo e tipo de peça processual, os `56` erros consensuais irredutíveis e, por fim, a **síntese transversal definitiva conectando Segmentação, NER e Classificação**.

![Curvas de tolerância, fatias por comprimento e tipos documentais desafiadores](figuras/comparativo_fronteiras_tolerancias_seg.png)

*(Cópia espelhada em [`resumo_experimentos/segmentacao/finetune/modelos_treinados/comparativo_fronteiras_tolerancias_seg.png`](../../../../resumo_experimentos/segmentacao/finetune/modelos_treinados/comparativo_fronteiras_tolerancias_seg.png).)*

---

## 1. Anatomia das Fronteiras: Assinatura (`100%`) vs. Corpo (`99,0%` Exato → `99,7%` a `±160` Chars)

| Faixa de Tolerância / Estatística (`n = 25.002`) | `seg_stjiris` (`SEG-05`) | `seg_bert` (`SEG-06`) | `seg_stjiris_desotimizado` (`SEG-07`) |
| --- | ---: | ---: | ---: |
| **`CORPO` — Exato `0 chars`** | **`99,0441%`** (`24.763`) | `98,9441%` (`24.738`) | `99,0081%` (`24.754`) |
| **`CORPO` — `≤ 5 chars`** | **`99,2281%`** | `99,1361%` | `99,1961%` |
| **`CORPO` — `≤ 10 chars`** | **`99,2881%`** | `99,2041%` | **`99,2881%`** |
| **`CORPO` — `≤ 20 chars`** | `99,4560%` | `99,3880%` | **`99,5000%`** |
| **`CORPO` — `≤ 40 chars`** | `99,5640%` | `99,5040%` | **`99,6160%`** |
| **`CORPO` — `≤ 80 chars` (Meta)** | `99,6560%` (`86` erros) | `99,6080%` (`98` erros) | **`99,6880%`** (`78` erros) |
| **`CORPO` — `≤ 160 chars`** | `99,7280%` | `99,6880%` | **`99,7440%`** |
| **`CORPO` — Percentis (`p50 / p90 / p95 / p99`)** | `0 / 0 / 0 /` **`0`** chars | `0 / 0 / 0 /` `1` char | `0 / 0 / 0 /` **`0`** chars |
| **`CORPO` — Cauda extrema (`p99.5 / p99.8 / p99.9 / max`)** | `32 / 313 / 589 / 14.577` | `39 / 319 / 600 / 14.577` | **`20 / 290`** `/ 589 / 14.577` |
| **`ASSINATURA` — Exato `0 chars` até `≤ 160 chars`** | **`100,0000%` (`25.002/25.002`)** | **`100,0000%` (`25.002/25.002`)** | **`100,0000%` (`25.002/25.002`)** |
| **Viés direcional `CORPO` (`não-nulos`: pred `< ouro` / `> ouro`)** | `127` antecip. / `112` atraso | `139` antecip. / `125` atraso | `123` antecip. / `125` atraso |
| **Viés direcional erros graves (`>80 ch`: `< -80` / `> +80`)** | `42` antecip. / `44` atraso | `54` antecip. / `44` atraso | `41` antecip. / `37` atraso |

**Principais achados geométricos:**
1. **`ASSINATURA` perfeitamente resolvida (`0` erros em `25.002` documentos):** uma vez corrigido o truncamento de cauda dos *buckets*, todos os três modelos acertam a transição `CORPO → ASSINATURA` no caractere exato em `100,0000%` dos documentos (`p99 = 0`, `máximo = 0`).
2. **`99,04%` de acerto no caractere exato para `CORPO` (`seg_stjiris`):** mais de `99` em cada `100` documentos não têm sequer `1` caractere de deslocamento na transição `CABECALHO → CORPO`. O erro médio (`2,40–2,74` chars) é puxado por menos de `0,35%` de casos raros com anexos/tabelas no início da peça (pior outlier comum nos `3` modelos = `14.577` chars).
3. **Ausência de viés sistemático:** nos erros `>80 chars`, `seg_stjiris` distribui-se em **`42` antecipações vs. `44` atrasos** (simetria estatística perfeita), confirmando que o modelo não "puxa" sistematicamente a fronteira para o cabeçalho nem para o miolo.

---

## 2. Matriz de Confusão e Métricas por Estado em Nível de Token

| Estado (`Label`) | `seg_stjiris` (`33,24M` tok) `P / R / F1 / IoU` | `seg_bert` (`34,32M` tok) `P / R / F1 / IoU` | `seg_stjiris_desot.` (`36,99M` tok) `P / R / F1 / IoU` | Suporte (`stjiris` / `desot`) |
| --- | --- | --- | --- | --- |
| **`0 — CABECALHO`** | `0,9970 / 0,9980 / 0,9975 / 0,9979` | `0,9971 / 0,9978 / 0,9974 / 0,9978` | **`0,9972 / 0,9981 / 0,9976 / 0,9981`** | `4,34M` / `5,14M` |
| **`1 — CORPO`** | **`0,9997 / 0,9995 / 0,9996`** / `0,9986` | `0,9996 / 0,9995 / 0,9996` / `0,9986` | **`0,9997 / 0,9995 / 0,9996 / 0,9987`** | `26,77M` / `29,23M` |
| **`2 — ASSINATURA`** | **`1,0000 / 1,0000 / 1,0000 / 1,0000`** | **`1,0000 / 1,0000 / 1,0000 / 1,0000`** | **`1,0000 / 1,0000 / 1,0000 / 1,0000`** | `2,13M` / `2,62M` |

**Matriz de Confusão Normalizada por Linha Verdadeira (`seg_stjiris`):**
- `CABECALHO` verdadeiro (`4.339.342` tokens): `99,795%` (`4.330.450`) como `CABECALHO`, `0,205%` (`8.892`) como `CORPO`, **`0` (`0,0%`) como `ASSINATURA`**.
- `CORPO` verdadeiro (`26.770.092` tokens): `0,048%` (`12.959`) como `CABECALHO`, `99,952%` (`26.757.133`) como `CORPO`, **`0` (`0,0%`) como `ASSINATURA`**.
- `ASSINATURA` verdadeira (`2.125.664` tokens): **`0`** como `CABECALHO`, **`0`** como `CORPO`, **`100,000%` (`2.125.664`) como `ASSINATURA`**.

*(Nos três modelos completos, a confusão total envolvendo `ASSINATURA` — tanto falsos positivos quanto falsos negativos em mais de `33–37 milhões` de tokens — foi **exatamente zero (`0`)**.)*

---

## 3. Cortes Estruturais: Currículo, Comprimento, Top-15 Tipos e os `56` Erros Consensuais

### 3.1 Fatias por `faixa_curriculum` e Comprimento em Caracteres (`CORPO ±80 chars`)

| Fatia Estrutural | Documentos | `seg_stjiris` | `seg_bert` | `seg_stjiris_desotimizado` | Achado |
| --- | ---: | ---: | ---: | ---: | --- |
| **Currículo `facil`** (`0–900` ch) | `6.303` | `0,999683` (`2` err) | **`0,999841`** (`1` err) | `0,999524` (`3` err) | Praticamente `100%` em todos |
| **Currículo `intermediario`** (`901–2400` ch) | `9.979` | `0,996392` | `0,996192` | **`0,996893`** | Acima de `99,6%` |
| **Currículo `dificil`** (`>2400` ch) | `8.720` | `0,994495` | `0,993234` | **`0,994954`** | Única faixa com `<99,5%` |
| **Comprimento `2401–6000` chars** | `3.639` | **`0,992855`** | `0,991481` | **`0,992855`** | **Pico de dificuldade** (`empate stjiris = desot`) |
| **Comprimento `>6000` chars** | `5.081` | `0,995670` | `0,994489` | **`0,996457`** | `>6k` supera `2.4k–6k` pela nitidez de `EMENTA/RELATÓRIO` |

Nota explicativa relevante: o gargalo relativo ocorre na faixa **`2.401–6.000` caracteres (`99,29%`)** e **não** nas peças extensas **`>6.000` caracteres (`99,57%–99,65%`)**. Peças de médio-grande porte concentram decisões interlocutórias e termos de audiência com preâmbulos heterogêneos, ao passo que acórdãos e sentenças longas tendem a exibir seções canônicas bem demarcadas.

### 3.2 Desempenho por Tipo Documental (`por_tipo_top15` no Teste Cego)

| Tipo Documental (`tipo_documento`) | Docs Teste | `seg_stjiris` | `seg_bert` | `seg_stjiris_desot.` | Status |
| --- | ---: | ---: | ---: | ---: | --- |
| `_despacho` | `5.959` | `0,998322` | `0,998154` | **`0,998657`** | Quase perfeito |
| `_decisao` | `4.502` | `0,996890` | `0,996446` | **`0,997335`** | `~12–16` erros |
| `_sentenca` | `3.760` | `0,997340` | `0,997340` | **`0,998138`** | `7–10` erros |
| `_atoordinatorio` | `3.645` | `0,998354` | **`0,998628`** | `0,998354` | `5–6` erros |
| `_certidao` | `3.269` | **`0,996023`** | `0,995411` | `0,995106` | **`stjiris`** lidera |
| `_acordao` | `1.756` | **`0,994305`** | `0,988041` | **`0,994305`** | `stjiris = desot` (`+0,63 pp` vs. `bert`) |
| `_termodeaudiencia` | `387` | `0,943152` | **`0,950904`** | **`0,950904`** | **Principal gargalo (`~19–22` erros)** |
| `_intimacaodepauta` | `122` | `0,991803` | `0,991803` | **`1,000000`** | `1` erro no `stjiris/bert` |
| **Outros `7` tipos do Top-15** *(`_certidaotransitoemjulgado` 387, `_despachodeinspecao` 300, `_sentencatipoa` 247, `_despachodeprevencao` 129, `_decisaomonocraticaterminativacomresolucaodemerito` 107, `_sentencatipob` 74, `_certidaodemovimentacaoprocessualsobrestamento` 58)* | `1.302` | **`1,000000`** | **`1,000000`** | **`1,000000`** | **`100,00%` nos `3` modelos** |

### 3.3 Os `56` Erros Consensuais (`>80 chars` nos `3` Modelos Simultaneamente)

Cruzando os erros individuais em [`predicoes_test.jsonl`](../../../../resumo_experimentos/segmentacao/finetune/modelos_treinados/seg_stjiris/predicoes_test.jsonl):
- A união dos erros (`>80 chars`) em pelo menos um dos três modelos soma apenas **`124` documentos em `25.002` (`0,50%`)**.
- Desse conjunto, **`56` documentos (`45,2%` da união, apenas `0,22%` do teste)** falham simultaneamente no `seg_stjiris`, no `seg_bert` e no `seg_stjiris_desotimizado` (`30` em `dificil`, `25` em `intermediario`, `1` em `facil`), concentrados em `_termodeaudiencia` (`13`), `_certidao` (`10`), `_decisao` (`10`), `_despacho` (`8`), `_sentenca` (`6`), `_atoordinatorio` (`5`) e `_acordao` (`4`).
- Esse núcleo consensual de `0,22%` reflete fronteiras estruturalmente ambíguas na anotação original (e.g., atas de audiência onde dados qualificativos misturam-se à narração inicial), explicando por que aumentar épocas ou adicionar *Label Shift* não alteraria o teto prático.

---

## 4. Síntese Transversal Definitiva do TCC (`Segmentação × NER × Classificação`)

Com a conclusão das três frentes experimentais completas do TCC, consolida-se o quadro comparativo unificado da tese sobre o efeito do **vocabulário jurídico expandido (`67,2k`) + DAPT/TAPT** frente ao modelo sem expansão/ordenação (`stjiris_desotimizado`, `29,8k`):

| Trilha do TCC | Arquitetura & Escopo | Métrica Primária (`Teste Cego`) | Modelo Otimizado (`stjiris 67,2k`) | Controle (`desotimizado 29,8k`) | Ganho em Qualidade | Ganho em Eficiência / Infra |
| --- | --- | --- | ---: | ---: | --- | --- |
| **1. Segmentação Estrutural** | **`3-Estados Denso`** *(Rotulagem Densa em 3 Estados Contíguos + **Viterbi Monotônico $0 \to 1 \to 2$**)*, `stride=64` (`250k` docs · `L40`) | `CORPO ±80` / `ASSIN ±80` / `Span F1` | `0,99656` / `1,000` / **`0,99363`** | **`0,99688`** / `1,000` / `0,99339` | **Empate estatístico** (`p = 0,2912`, `Δ = 0,032 pp`) | **`-8,77%` tempo treino (`-32,7m`)** · **`+9,58% docs/s`** · `-7,56%` janelas |
| **2. NER Jurídico** *(ver [relatório NER](../../../m5_ner/docs_categoria/relatorios/00_indice_relatorio_ner.md))* | `BIOES` (`11` ent. / `40` tags) + **`ViterbiBIOES`**, `stride=64` (`280k` docs · `L40`) | `f1_cauda` / `strict_micro` / `strict_macro` | `0,9486` / `0,9499` / `0,9526` | **`0,9506`** / **`0,9514`** / **`0,9528`** | **Empate técnico** (`Δ = 0,20 pp < 0,50 pp`) | **`-9,63%` tempo treino (`-33,3m`)** · **`+7,51% docs/s`** · `-9,43%` janelas |
| **3. Classificação de Tipo Fino** *(ver [relatório Cls](../../../m5_classificacao/tipo_fino/workspace/docs/experimentos/classificacao/tipo_fino/relatorio_final_classificacao_tipo_fino.md))* | `taxonomia_v1` (`60` classes) sobre `secoes.corpo`, corte **`512`** (`250k` docs · `RTX 5060 Ti`) | `F1-Macro` / `Truncado (>512)` | **`0,8115`** / **`0,7004`** | `0,8051` / `0,6489` | **Vitória clara (`+0,64 pp` > `0,50 pp`; `45×14` classes; `+5,15 pp` em `>512`)** | **`+3,08% docs/s`** · `-6,1 min` p/ 3 ép. *(mesmo passo `ep3`: `+0,89 pp`)* |

### Tese Unificadora para a Defesa Acadêmica e Arquitetura de Produção

Os três experimentos convergem para uma explicação mecanística coerente e reprodutível:
1. **Em tarefas com janela deslizante sem perda de informação (Segmentação e NER):** como todo subtoken fora do limite de `512` é preservado na janela seguinte (`stride = 64`), o modelo de vocabulário menor (`29,8k`) compensa sua fragmentação gerando **`+7,6%` a `+9,4%` mais janelas e ~`+10%` mais tokens**, equalizando o teto de F1 (`99,66–99,69%` na Segmentação; `94,9–95,1%` no NER) ao custo direto de **`~9%` a `10%` mais horas de GPU e menor vazão em produção**.
2. **Em tarefas sob orçamento rígido de contexto (`512` tokens na Classificação Funcional):** quando a peça processual excede `512` tokens e sofre truncamento cabeça–cauda, a compressão vocabular de `~10%` do **`STJ-IRIS (67,2k)`** retém significativamente mais cláusulas substantivas dentro da janela, traduzindo-se em **`+5,15 pp` nos documentos truncados (`>512`)** e **`+0,64 pp` no F1-Macro global** — além de TAPT + currículo por PPL manterem vantagem contínua mesmo com tempo menor por época.
3. **Pilha recomendada em produção para o PJe/TRF3:** a arquitetura unificada baseada na linhagem **`STJ-IRIS (67,2k)`** — **`seg_stjiris` (Segmentação) → `ner_stjiris` (NER) → `stjiris_tapt` (Classificação de Tipo Fino)** — maximiza conjuntamente velocidade operacional (`+3%` a `+10%` de vazão nos 3 estágios), economia de treinamento (`~1,1 h` economizada só nos treinos L40 de Seg + NER) e acurácia nos textos jurídicos reais longos, entregando um pipeline coeso com **calibração exemplar (`ECE = 0,0004` em Seg, `0,0022` em NER, `0,0283` em Cls) e zero violações estruturais**.
