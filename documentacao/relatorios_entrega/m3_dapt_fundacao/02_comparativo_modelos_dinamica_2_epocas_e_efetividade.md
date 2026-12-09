# M3 — Desdobramento 2: Comparativo dos Modelos DAPT, Dinâmica das 2 Épocas e Análise de Efetividade

Este documento consolida a telemetria comparativa dos três checkpoints gravados em [`resumo_experimentos/base_comum/dapt_bert/`](../../../estatisticas/m3_dapt/dapt_bert/modelo_stj/relatorio_treino.md) (`modelo_stj`, `modelo_bert` e o controle `modelo_stj_desotimizado` / `BC-05`), analisando a aceleração de tempo de treino por época (`40,7 h` → `~10,1–10,5 h`), a compatibilização de escalas entre `train_loss` e `eval_loss`, a dinâmica quartil a quartil da 1ª para a 2ª época e a efetividade matemática do pré-treino antes dos estágios M4 e M5.

---

## 1. Matriz Comparativa Completa dos Três Modelos DAPT

Todos os números abaixo foram reconstruídos e validados por `python3 -m telemetria validar` (relatorio.md (a fonte ficou no repositório de laboratório)) a partir de `experiment_report.json`, `trainer_state.json`, `receita_treino.json` e `relatorio_treino.json`:

| Dimensão Auditada | `modelo_stj` (`dapt_bert_modelo_stj`) | `modelo_bert` (`dapt_bert_modelo_bert`) | `modelo_stj_desotimizado` (`BC-05`) |
|---|---|---|---|
| **Modelo Base / Origem** | `STJ-IRIS large` estendido (`BertModel` + cabeça MLM nova) | `BERTimbau large` estendido (`BertModel` + cabeça MLM nova) | `stjiris/...-legal-mlm` do hub (cabeça MLM pré-existente) |
| **Vocabulário (`vocab_size`)** | **`67.212`** (`+37.418` peças *cased*) | **`67.030`** (`+37.236` peças *cased*) | `29.794` (original) |
| **Parâmetros (`100%` treináveis)** | `372.781.708` (`1.422,09 MB`) | `372.595.158` (`1.421,38 MB`) | `334.428.258` (`1.275,79 MB`) |
| **Massa e Empacotamento** | Corpus deduplicado (`455.953`) em **8 buckets** + `.spans` 4D | Corpus deduplicado (`455.953`) em **8 buckets** + `.spans` 4D | `amostra_estratificada` (`888.301` docs pré-dedup), sem buckets |
| **Janelas (Treino / Validação)** | **`1.407.677`** / `75.184` | `1.454.774` / `77.999` | `1.938.635` / `102.033` |
| **Épocas / Passos Totais** | **`2,0`** épocas / **`43.990`** passos | **`2,0`** épocas / **`45.462`** passos | `1,0` época / `121.165` passos |
| **Lote (`batch × accum = efetivo`)** | `32 × 2 = 64` | `32 × 2 = 64` | `1 × 16 = 16` |
| **Taxa de Pico / Scheduler** | `2,5e-5` / `cosine` (`warmup=1.000`, `wd=0,01`) | `2,5e-5` / `cosine` (`warmup=1.000`, `wd=0,01`) | `5,0e-5` / `linear` (`warmup=7.269`, `wd=0,0`) |
| **Tempo Total (`wall time`)** | **`72.804,46 s` (`20,22 h`)** | **`75.420,58 s` (`20,95 h`)** | **`146.510,45 s` (`40,70 h`)** |
| **Tempo Médio por Época** | **`~10,11 h / época`** | **`~10,48 h / época`** | **`40,70 h / época`** |
| **Vazão e Hardware** | `18.747,54 tok/s` (`19,774 GiB` VRAM) | `18.702,45 tok/s` (`19,730 GiB` VRAM) | `13,232 samples/s` (VRAM `null`) |
| **Tokens Úteis Processados** | `1.364.973.226` (2 ép.; `≤0,721B/ép.`) | `1.410.620.510` (2 ép.; `≤0,745B/ép.`) | `null` (`total_flos = 1,807×10¹⁸`) |
| **FLOs Totais (`trainer_state`)** | `2,624 × 10¹⁸` | `2,712 × 10¹⁸` | `1,807 × 10¹⁸` |
| **Época 1 (`eval_loss` / `PPL`, `trainer_state`)** | `0,5579` / `1,7470` (passo `21.995`) | `0,5361` / `1,7093` (passo `22.731`) | `0,2531` / `null` (passo `121.165`) |
| **Época 2 (`eval_loss` / `PPL`, `relatorio_treino`)** | **`0,5133` / `1,6708`** (passo `43.990`; `472,24 s`) | **`0,4940` / `1,6389`** (passo `45.462`; `487,24 s`) | *(não executada)* |
| **Loss Final de Treino (logada)** | `1,1391` (`~0,5696` / micro-batch) | `1,1102` (`~0,5551` / micro-batch) | `4,3585` (`~0,2724` / micro-batch) |

*(Diferença de `~38,3M` parâmetros nos dois balanceados decorre exatamente das `+37.418` e `+37.236` linhas na matriz de embeddings de dimensão `1.024` amarrada à cabeça MLM).*

---

## 2. Ganho de Tempo de Parede por Época Entre Regimes Distintos (`40,7 h` → `~10,1–10,5 h/época`)

Na prática operacional do laboratório (referida coloquialmente como *"~48 h no DAPT total contra ~12 h por época no deduplicado"*), os cronômetros exatos registrados em `experiment_report.json` revelam uma **razão de tempo de parede de `3,9×` a `4,0×` por época** entre dois regimes experimentais distintos (portanto, não se trata de ablação isolada de uma única técnica, nem de equivalência direta de perda):

- **`modelo_stj_desotimizado` (`BC-05`):** consumiu **`40,70 h` (`146.510,45 s`)** em host dedicado distinto para percorrer apenas **`1` época** de `888.301` documentos não deduplicados (`1.938.635` pacotes, `batch=1`, `accum=16`, `121.165` passos de gradiente, vocabulário `29.794` e cabeça MLM pré-existente).
- **`modelo_stj` e `modelo_bert`:** percorreram **`2` épocas inteiras** em **`20,22 h`** (`10,11 h/época`) e **`20,95 h`** (`10,48 h/época`) — ou seja, **duas passagens completas em metade do tempo de parede de uma única passagem do controle**, combinando quatro fatores empilhados de M2 + M3 (sem ablação isolada entre si):
  1. **Deduplicação `Drain + TF-IDF`:** eliminou `~56%` de redundância antes da GPU, elevando o `IEOT` para `0,7242`.
  2. **Expansão *cased* do vocabulário:** reduziu em mais `47.097` janelas (`modelo_stj` vs `modelo_bert`) e liberou espaço real por janela (`249 → 280` palavras).
  3. **Shards `np.memmap` + máscara 4D booleana + `adamw_torch_fused`:** zerou o overhead de *parsing*/tokenização em CPU mantendo `18,7k tokens úteis/s` constantes dentro de `~19,8 GiB` de VRAM.
  4. **Lote efetivo `64` (`32 × 2`):** reduziu os passos por época de `121.165` para `21.995`–`22.731`.

---

## 3. Esclarecimento Metodológico: Escala de `train_loss`, `eval_loss` e Por Que `0,253` Não Se Compara Diretamente

Ao inspecionar as curvas do HuggingFace `Trainer`, dois cuidados evitam conclusões equivocadas:

1. **Multiplicador de `gradient_accumulation_steps` na `train_loss`:** no logging do `Trainer`, a perda acumulada ao longo da janela é somada pelos micro-lotes antes de reportar. Normalizando pelo `accum` respectivo:
   - `modelo_stj` (`accum = 2`): `1,1391 / 2 = 0,5696` (muito próxima de `eval_loss = 0,5133`).
   - `modelo_bert` (`accum = 2`): `1,1102 / 2 = 0,5551` (muito próxima de `eval_loss = 0,4940`).
   - `modelo_stj_desotimizado` (`accum = 16`): `4,3585 / 16 = 0,2724` (coerente com `eval_loss = 0,2531`).
2. **Incomparabilidade intrínseca de `0,253` vs `0,494`/`0,513`:** como registrado em [relatorio.md](relatorio.md) e relatorio.md (dapt_bert) (a fonte ficou no repositório de laboratório), a `eval_loss` de MLM mede entropia cruzada em condições distintas entre si:
   - O desotimizado parte de cabeça MLM já treinada no STJ, prediz sobre **apenas `29.794` classes** de vocabulário (`2,25×` menor) e avalia validação extraída de **`888.301` textos sem deduplicação** (repleta de minutas cartorárias idênticas e fáceis de prever).
   - Os balanceados avaliam cabeça MLM recém-criada (`checkpoint_tem_cabeca_mlm = false`) sobre **mais de `67.000` classes**, em textos **deduplicados (`Guiraud = 9,74`)** com densidade informacional muito mais alta e validação também deduplicada. A efetividade real entre eles só pode ser julgada *downstream* em M5: no teste cego de **NER** (`n = 28.012`) e **Segmentação** (`n = 25.002`), `ner_stjiris` e `seg_stjiris` **empatam estatisticamente no teto de qualidade** com os controles `29,8k` (`ner_stjiris`: `Strict Macro = 0,9526` vs. `0,9528` desotimizado e `f1_cauda = 0,9486` vs. `0,9506`, superando na fatia deduplicada `0,9788` vs. `0,9776`; `seg_stjiris`: McNemar `p = 0,2912`), reduzindo o tempo de treino em **`-8,77%` a `-9,63%`** ([comparativo NER](../comparativos/comparacao_sondagem_zero_shot_finetuning.md)); na **Classificação** sob orçamento fixo de `512` tokens, `stjiris_tapt` converte a adaptação em ganho qualitativo real (`+0,64 pp` global e `+5,15 pp` em peças `>512` tokens).

---

## 4. Dinâmica de Convergência nas 2 Épocas (Análise por Quartil de Passos e `grad_norm`)

A evolução de `relatorio_treino.json` por quartis pós-*warmup* (`step >= 1.000`) permite auditar diretamente se a **2ª época trouxe ganho real ou risco de *overfitting***:

| Fase / Quartil | `modelo_stj` (Passos) | `modelo_stj` Loss Média (`grad_norm`) | `modelo_bert` (Passos) | `modelo_bert` Loss Média (`grad_norm`) |
|---|---|---|---|---|
| **Passo 1 (Cabeça nova)** | `1` | `22,0156` (`33,78`) | `1` | `22,6962` (`43,17`) |
| **Fim do *Warmup*** | `1.000` | `3,4644` | `1.000` | `3,4340` |
| **Época 1 — Q1** | `1.000..6.200` | `2,1216` (`3,38`) | `1.000..6.350` | `2,0581` (`4,87`) |
| **Época 1 — Q2** | `6.250..11.450` | `1,5621` (`11,75` — pico local transiente) | `6.400..11.750` | `1,5071` (`3,12`) |
| **Época 1 — Q3** | `11.500..16.700` | `1,3597` (`2,82`) | `11.800..17.150` | `1,3123` (`2,80`) |
| **Época 1 — Q4** | `16.750..21.950` | **`1,2568`** (`2,68`) | `17.200..22.700` | **`1,2144`** (`2,66`) |
| **Validação Fim Época 1 (`trainer_state.json`)** | `21.995` | **`eval_loss = 0,5579` \| `PPL = 1,7470`** | `22.731` | **`eval_loss = 0,5361` \| `PPL = 1,7093`** |
| **Época 2 — Q1** *(início mistura)* | `22.000..27.450` | `1,1804` (`2,61`) | `22.750..28.350` | `1,1418` (`2,67`) |
| **Época 2 — Q2** | `27.500..32.950` | `1,1437` (`2,64`) | `28.400..34.000` | `1,1016` (`2,56`) |
| **Época 2 — Q3** | `33.000..38.450` | `1,1200` (`2,65`) | `34.050..39.650` | `1,0794` (`2,62`) |
| **Época 2 — Q4** | `38.500..43.950` | **`1,1128`** (`2,61` — mínimo `1,0775`) | `39.700..45.450` | **`1,0741`** (`2,70` — mínimo `1,0376`) |
| **Validação Fim Época 2 (`relatorio_treino.json`)** | `43.990` | **`eval_loss = 0,5133` (`-8,00%`) \| `PPL = 1,6708` (`-4,36%`)** | `45.462` | **`eval_loss = 0,4940` (`-7,85%`) \| `PPL = 1,6389` (`-4,12%`)** |

### Diagnóstico de Efetividade das 2 Épocas

Os dados confirmam **efetividade completa e ponto ótimo de parada em `2` épocas**:

1. **Absorção imediata dos `~37,4k` tokens novos:** a queda de `22,02 → 3,46` durante os primeiros `1.000` passos (com `grad_norm` assentando em `~2,6–2,8` logo após o Q2 da Época 1) comprova que a **inicialização pela média dos subtokens** eliminou o choque prolongado de gradiente mesmo com uma cabeça MLM inteiramente nova.
2. **A 2ª época com embaralhamento global foi produtiva e sem *overfitting*:**
   - Entre o fim da Época 1 (`trainer_state.json`) e o fim da Época 2 (`relatorio_treino.json`), a `eval_loss` em validação **caiu `-8,00%` no `modelo_stj`** (`0,5579 → 0,5133`, `PPL 1,7470 → 1,6708`) e **`-7,85%` no `modelo_bert`** (`0,5361 → 0,4940`, `PPL 1,7093 → 1,6389`).
   - A perda média trimestral de treino continuou caindo monotonicamente ao longo de todos os 4 quartis da Época 2, com **`grad_norm` virtualmente invariante (`2,61–2,65` e `2,56–2,70`)** — sinal clássico de estabilização limpa no decaimento cosseno.
3. **Justificativa empírica para parar em 2 épocas:** a taxa marginal de melhoria da **perda média de treino (`train_loss`)** desacelerou exatamente em `Q3 → Q4` da Época 2 para **`-0,64%` (`1,1200 → 1,1128`, `modelo_stj`)** e **`-0,49%` (`1,0794 → 1,0741`, `modelo_bert`)** (não há avaliações intermediárias de validação por quartil no log) com a *learning rate* tendendo a zero (`5,6×10⁻¹¹` e `5,3×10⁻¹²`), alinhando-se ao regime recomendado por **Muennighoff et al. (NeurIPS 2023)** (máximo retorno com 1–4 passagens em corpus adaptado antes da saturação). Rodar 1 época teria perdido a segunda passagem embaralhada; rodar 3 ou 4 épocas teria ganho marginal desprezível com risco de memorização.

---

## 5. Registro do DAPT Causal (`S5-nano` / `dapt_s5_clm/`)

O plano de pré-treino causal para o modelo de estado seletivo `maritaca-ai/S5-nano` está implementado em [`novos_experimentos/base_comum/dapt_s5_clm/treinar_dapt_s5_clm.py`](../../../experimentos/m3_dapt/dapt_s5_clm/workspace/novos_experimentos/base_comum/dapt_s5_clm/treinar_dapt_s5_clm.py) e [`nucleo.py`](../../../experimentos/m3_dapt/dapt_s5_clm/workspace/novos_experimentos/base_comum/dapt_s5_clm/nucleo.py) (`LoRA bf16` com merges periódicos de ReLoRA e `qlora_4bit: false`, exigindo `doc_sentences` porque o módulo DeltaNet não reseta estado oculto com máscara de atenção). Contudo, os ensaios registraram que:
- ReLoRA (mesmo consumindo `~40 GB` de VRAM) não convergiu para perda útil e degradou o modelo base;
- QLoRA mostrou igual ineficiência para pré-treino contínuo; e
- Alterar a distribuição de pré-treino por subamostragem desalinhava a curadoria prévia da Maritaca AI no `S5-nano`.

Por decisão documentada em [relatorio.md](relatorio.md) e [status.md](status.md), não existem pesos nem curvas em `resumo_experimentos/base_comum/dapt_s5_clm/`, e o `S5-nano` seguiu diretamente para os testes de TAPT e *fine-tuning* sem estágio DAPT intermediário.
