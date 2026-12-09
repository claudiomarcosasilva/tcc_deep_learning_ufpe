# Estatísticas Consolidadas e Telemetria Geral de Treinamento — TCC PJe-TRF3

Este documento unifica, em fonte única e auditável, toda a **telemetria computacional, cronograma de execução, consumo de VRAM, vazão de tokens/documentos, FLOs, hiperparâmetros, curvas de aprendizado e pegada de artefatos** de todas as campanhas experimentais do TCC PJe-TRF3 — cobrindo da fundação de encoders (`DAPT` e `TAPT`) aos quatro micro-modelos especializados (`NER`, `Segmentação Estrutural`, `Classificação Tipo Fino` e `Resumo Abstrativo com Qwen3.5-4B / S5-nano`).

- **Notebook Colab interativo autossuficiente (com dados embarcados):** [`telemetria_geral.ipynb`](notebooks/telemetria_geral.ipynb)
- **Diretório das figuras de síntese (300 DPI):** [`figuras_telemetria/`](figuras_telemetria/01_orcamento_gpu_e_linha_do_tempo.png)
- **Janela cronológica completa observada:** **2026-11-25 21:39 UTC** a **2026-12-06 01:04 UTC** (`~10 dias` de campanha contínua em multi-GPU)
- **Total de execuções computadas:** **31 corridas concluídas** + **1 incidente OOM documentado** (`147,97 horas` líquidas de GPU em treino, sem contar inferências de validação avulsa e pontuação de perplexidade)

---

## Sumário Global de Compute e Cronograma

### 1. Mapa de Fluxo e Dependência Computacional (M3 → M4 → M5 → M6)

```mermaid
flowchart LR
    M3A["DAPT STJ-IRIS Large (67,2k | 20,22 h | 2 ep.)"] -->|"Pesos + Vocab 67,2k"| NER["M5 NER (L40 | 5,21 h Full)"]
    M3A -->|"Pesos + Vocab 67,2k"| SEG["M5 Segmentacao (L40 | 5,67 h Full)"]
    M3A -->|"Base para TAPT"| M4["M4 TAPT Classificacao (5060 Ti | 1,39 h)"]
    M4 -->|"Vocab 67,2k + PPL 1,97"| CLS["M5 Classificacao 60cl (5060 Ti | 4,19 h Full)"]
    M3B["DAPT BERTimbau Large (67,0k | 20,95 h)"] -->|"Ablacao"| NER
    M3B -->|"Ablacao"| SEG
    M3C["DAPT Desotimizado (29,8k | 40,70 h | 1 ep.)"] -->|"Controle"| CLS
    QWEN["Qwen3.5-4B / S5-nano (4,21B Hibrido)"] -->|"LoRA r=32 BF16 (L40S | 16,29 h)"| FUS["Fusao BF16 (7,83 GiB) -> GGUF Q4_K_M (2,55 GiB)"]
```

<br>

### 2. Orçamento Consolidado por Fase e Infraestrutura de GPU

| Fase / Trilha | Regime | GPU / Hardware | Corridas | Tempo Total (`s`) | Tempo Total (`h`) | Fração do Total |
| :--- | :--- | :--- | :---: | ---: | ---: | ---: |
| **1. DAPT Otimizado** (`STJ` + `BERTimbau`) | `Full` (`2` ép.) | GPU dedicada `40–48 GB` (ext.) | `2` | `148.225,04` | **`41,17 h`** | `27,82%` |
| **1b. DAPT Desotimizado** (Controle `BC-05`) | `Full` (`1` ép.) | Host dedicado de treino (GPU local) | `1` | `146.510,45` | **`40,70 h`** | `27,50%` |
| **2. TAPT Classificação** (`modelo_tapt_stj`) | `Full` (`2` ép.) | `RTX 5060 Ti` (`15,48 GiB`) | `1` | `5.002,58` | **`1,39 h`** | `0,94%` |
| **2. TAPT Classificação** (`smoke_5060`) | `Smoke` (`128` jan.) | `RTX 5060 Ti` (`15,48 GiB`) | `1` | `45,67` | **`0,01 h`** | `0,01%` |
| **3. NER** (`3` Full) | `Full` (`3` ép.) | `NVIDIA L40` (`44,39 GiB`) | `3` | `58.769,50` | **`16,32 h`** | `11,03%` |
| **3. NER** (`3` Smokes) | `Smoke` (`1` ép.) | `NVIDIA L40` (`44,39 GiB`) | `3` | `4.551,37` | **`1,26 h`** | `0,85%` |
| **4. Segmentação** (`3` Full) | `Full` (`3` ép.) | `NVIDIA L40` (`44,39 GiB`) | `3` | `63.847,49` | **`17,74 h`** | `11,99%` |
| **4. Segmentação** (`3` Smokes) | `Smoke` (`1` ép.) | `NVIDIA L40` (`44,39 GiB`) | `3` | `2.168,02` | **`0,60 h`** | `0,41%` |
| **5. Classificação Tipo Fino** (`2` Full) | `Full` (`3–4` ép.) | `RTX 5060 Ti` (`15,48 GiB`) | `2` | `26.760,10` | **`7,43 h`** | `5,02%` |
| **5. Classificação Tipo Fino** (`9` Smokes) | `Smoke` (`1–2` ép.) | `RTX 5060 Ti` (`15,48 GiB`) | `9` | `8.579,48` | **`2,38 h`** | `1,61%` |
| **6. Resumo Qwen3.5-4B / S5-nano** (`30k`) | `Full` (`1` ép.) | `NVIDIA L40S` (`44,39 GiB`) | `1` | `58.631,83` | **`16,29 h`** | `11,01%` |
| **6. Resumo Qwen3.5-4B / S5-nano** (`b=2`, `b=4+GC`) | `Smoke` (`1` ép.) | `NVIDIA L40S` (`44,39 GiB`) | `2` | `9.617,13` | **`2,67 h`** | `1,81%` |
| **TOTAL GERAL VERIFICADO** | **Full + Smoke** | **4 ambientes distintos** | **`31`** | **`532.708,66 s`** | **`147,97 h`** | **`100,00%`** |

> [!NOTE]
> Somando-se aos treinos acima as etapas complementares de **inferência de teste em lote e preparação** — como a pontuação de perplexidade dos `121.735` templates MD5 (`~53,0 min` a `38,1 tpls/s`), as avaliações finais do comparativo de resumo em `2.500` documentos (`45,1 min` no zero-shot + `66,5 min` no `S5-nano LoRA 30k`) e as avaliações completas do test set de Segmentação (`~33,1 min` nas `3` corridas Full) e NER — o pipeline integral ultrapassa **`152 horas` de uso efetivo de GPU**.

![Linha do Tempo e Orçamento Global de GPU](figuras_telemetria/01_orcamento_gpu_e_linha_do_tempo.png)

---

## 1. DAPT (M3) — STJ-IRIS Large, BERTimbau Large e Controle Desotimizado

Os treinos de *Domain-Adaptive Pretraining* (MLM `15%`, precisão `bf16`, *gradient checkpointing* ativado) ocorreram entre **25 e 29 de novembro de 2026** sobre o corpus previdenciário/cível do PJe-TRF3. Os dois modelos balanceados (`modelo_stj` e `modelo_bert`) receberam **expansão vocabular para ~67k subwords** e empacotamento por *buckets* (`np.memmap`) com máscara atencional `4D` booleana sobre massa deduplicada por `Drain + TF-IDF`; em contraste, `modelo_stj_desotimizado` rodou como controle com vocabulário original (`29.794`), *packing* tradicional e micro-batch `1` (`accum=16`).

### 1.1 Períodos, Escala e Telemetria de Hardware (DAPT)

| Modelo (`base_comum/dapt_bert/`) | Início (UTC) | Término (UTC) | Duração Total | Tempo / Época | GPU / Ambiente | Vocab | Parâmetros Totais | Disco (`safetensors`) |
| :--- | :--- | :--- | ---: | ---: | :--- | :---: | ---: | ---: |
| **[`modelo_stj`](../../resumo_experimentos/base_comum/dapt_bert/modelo_stj/experiment_report.json)** | `2026-11-25 21:39:05` | `2026-11-26 17:52:30` | `72.804,46 s` (**`20,22 h`**) | **`10,11 h`** | GPU dedicada `40–48 GB` (ext.) | `67.212` | `372.781.708` | `1.422,09 MB` |
| **[`modelo_bert`](../../resumo_experimentos/base_comum/dapt_bert/modelo_bert/experiment_report.json)** | `2026-11-26 18:02:28` | `2026-11-27 14:59:29` | `75.420,58 s` (**`20,95 h`**) | **`10,48 h`** | GPU dedicada `40–48 GB` (ext.) | `67.030` | `372.595.158` | `1.421,38 MB` |
| **[`modelo_stj_desotimizado`](../../resumo_experimentos/base_comum/dapt_bert/modelo_stj_desotimizado/experiment_report.json)** | `2026-11-28 06:11:05` | `2026-11-29 22:52:55` | `146.510,45 s` (**`40,70 h`**) | **`40,70 h`** | Host dedicado de treino (GPU local) | `29.794` | `334.428.258` | `1.275,79 MB` |

<br>

### 1.2 Hiperparâmetros, Vazão, FLOs e Convergência MLM (DAPT)

| Modelo | Batch Efetivo | `lr` / Scheduler | Warmup | Passos (`Ep.`) | Janelas / Textos | Tokens Úteis (Total / por Época) | Vazão Média | VRAM Pico Aloc. | Total FLOs | `eval_loss` Ep. 1 → Ep. 2* | Perplexidade Final |
| :--- | :---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| **`modelo_stj`** | `32 × 2 = 64` | `2,5e-5` (`cosine`) | `1.000` | `43.990` (`2` ép.) | `1.407.677` jan. | `1.364.973.226` (2 ép.; `≤0,721B/ép.`) | **`18.747,54 tok/s`** | `19,774 GiB` | `2,624 × 10^18` | `0,5579 → 0,5133` | **`1,6708`** |
| **`modelo_bert`** | `32 × 2 = 64` | `2,5e-5` (`cosine`) | `1.000` | `45.462` (`2` ép.) | `1.454.774` jan. | `1.410.620.510` (2 ép.; `≤0,745B/ép.`) | **`18.702,45 tok/s`** | `19,730 GiB` | `2,712 × 10^18` | `0,5361 → 0,4940` | **`1,6389`** |
| **`modelo_stj_desotimizado`** | `1 × 16 = 16` | `5,0e-5` (`linear`) | `7.269` | `121.165` (`1` ép.) | `888.301` txt / `1.938.635` pct | `n/d` (não logado) | `13,232 samples/s` | `null` | `1,807 × 10^18` | `0,2531` *(1 ép.)* | `null` |

> [!IMPORTANT]
> **Notas de auditoria do DAPT:**
> 1. **Razão `~4×` de tempo de parede por época (`40,70 h` → `10,11–10,48 h/época`) entre regimes distintos:** a redução de tempo por época reflete o efeito combinado de operar em **regimes experimentais diferentes** (corpus deduplicado `455.953` vs. `888.301` textos brutos, lote efetivo `64` [`32×2`] vs. `16` [`1×16`], vocabulário `67,2k` vs. `29,8k` reduzindo `47.097` janelas frente ao `BERTimbau`, shards `np.memmap` com máscara 4D, host dedicado e cabeça MLM nova vs. hub) — **não constitui ablação isolada da máscara 4D nem equivalência de perda**.
> 2. **Proveniência exata de `eval_loss` nas Épocas 1 e 2 (\*):** o `trainer_state.json` (gravado antes da avaliação final) registra apenas a Época `1,0` (`eval_loss = 0,5579` / `PPL = 1,7470` em `modelo_stj`; `0,5361` / `1,7093` em `modelo_bert`), enquanto a avaliação final ao término da Época `2,0` (`0,5133` / `PPL = 1,6708`, `472,24 s` no passo `43.990`; `0,4940` / `PPL = 1,6389`, `487,24 s` no passo `45.462`) foi registrada separadamente em `relatorio_treino.json` (e propagada a `receita_treino.json` e `experiment_report.json`).
> 3. **Incomparabilidade direta de `eval_loss` do controle:** o `eval_loss = 0,2531` de `modelo_stj_desotimizado` foi medido em `102.033` pacotes tradicionais com *tokenizer* `29,8k`, e `peak_vram_allocated_mb` / `peak_vram_reserved_mb` não foram gravados no arquivo histórico desse controle (`null`).

---

## 2. TAPT (M4) — Classificação Tipo Fino (`modelo_tapt_stj`)

O *Task-Adaptive Pretraining* (MLM `15%`, `adamw_torch_fused`, `bf16`, `doc_sentences`, estratégia cabeça-cauda, `max_len=512`, `grad_ckpt=True`) adaptou `modelo_stj` (`vocab = 67.212`) especificamente ao corpo estruturado (`secoes.corpo`) das peças jurídicas da taxonomia de classificação, utilizando amostragem balanceada *long-tail* (`50.000` documentos sem sobreposição com validação/teste). Antes da corrida completa na **RTX 5060 Ti (`15,478 GiB`)**, um *smoke* calibrou memória e latência.

### 2.1 Telemetria TAPT (`workspace_tapt_l40/saida/`)

| Corrida | Início Estimado (UTC) | Término (UTC / mtime) | Duração | GPU | Batch (`accum`) | `lr` (`warmup`) | Janelas | Tokens Úteis | Vazão | VRAM Pico Aloc. | PPL Inicial → Final | `eval_loss` Inicial → Final |
| :--- | :--- | :--- | ---: | :--- | :---: | :--- | ---: | ---: | ---: | ---: | :---: | :---: |
| **[`smoke_5060`](../../resumo_experimentos/classificacao/workspace_tapt_l40/saida/smoke_5060/smoke_5060_relatorio.json)** | `2026-12-03 13:13:27` | `2026-12-03 13:14:13` | `45,67 s` | `RTX 5060 Ti` | `8 (×8 = 64)` | `2,5e-5` | `128` (`1` pass) | `~99k` (estim.) | `2.173,9 tok/s` (`1,647 s/step`) | `7,372 GiB` (`47,6%`) | `2,4687` | `—` (ETA proj.: `214,02 min`) |
| **[`modelo_tapt_stj`](../../resumo_experimentos/classificacao/workspace_tapt_l40/saida/modelo_tapt_stj/relatorio_treino.json)** | `2026-12-03 13:21:11` | `2026-12-03 14:44:33` | **`5.002,58 s`** (`83,38 min` / `1,39 h`) | `RTX 5060 Ti` | `8 (×8 = 64)` | `1,0e-5` (`148` `cosine`) | `47.538` tr / `2.327` val | `27.950.494` (`13,96M/ép.`) | **`5.587,21 tok/s`** (`3,366 s/step`) | **`9,274 GiB`** (`59,9%`) | **`2,1831 → 1,8857 (ep.1) → 1,9735`** | `0,7808 → 0,6343 (ep.1) → 0,6798` |

<br>

### 2.2 Dinâmica Auxiliar do TAPT e Pontuação PPL para Currículo

- **Fator real vs. projeção do Smoke:** o smoke projetava `214,02 min` para 2 épocas; na corrida real com *buckets* em sequência contínua, a `RTX 5060 Ti` sustentou **`5.587,21 tok/s`** (`2,57×` acima dos `2.173,9 tok/s` iniciais com sobrecarga de compilação), encerrando as `2` épocas (`1.486` passos) em **`83,38 min`** (`1,39 h`).
- **Artefato final gravado:** `1.422,09 MB` (`model.safetensors`, `372.781.708` parâmetros, `vocab = 67.212`). Nota de telemetria: o `train_loss` agregado reportado pelo `Trainer` (`5,864`) reflete a convenção de soma pré-normalização do acúmulo `8×` do script local, enquanto o **`eval_loss = 0,6798`** (`PPL = 1,9735`) registra a queda real de `-9,60%` na perplexidade de validação em relação ao início (`2,1831`).
- **Pontuação de perplexidade pós-TAPT ([`ppl_run.log`](../../resumo_experimentos/classificacao/tipo_fino/perfil_etiquetas/ppl_run.log)):** concluída em **`2026-12-03 21:04:45 -03:00`**, pontuou `121.235` templates MD5 inéditos (completando `121.735` totais) a **`38,1 tpls/s`** (`~53,0 min`) para construir o currículo suave da Classificação.

![Adaptação MLM DAPT e TAPT](figuras_telemetria/02_dapt_e_tapt_dinamica_mlm.png)

---

## 3. NER (M5) — STJ-IRIS, BERTimbau, Desotimizado e Smokes (`NVIDIA L40`)

Todos os 6 experimentos de NER (`40` rótulos `BIO` + decodificação `Viterbi` em inferência) rodaram em sequência na mesma **`NVIDIA L40` (`44,39 GiB` úteis)** entre **30 de novembro e 1º de dezembro de 2026**, sob idêntico conjunto de treino (`109.007` documentos no Full; `15.000` documentos nos Smokes) e idêntica matriz de hiperparâmetros (`lr_encoder`, `lr_head` `5×`, `bf16`).

### 3.1 Treinos Completos (`Full`, `3` épocas, `109.007` docs)

| Experimento (`ner/finetune/modelos_treinados/`) | Período (UTC) | Wall Total | Treino Líq. / Eval Val | Passos (`Best Ép.`) | Janelas | Tokens Reais | Vazão Treino | VRAM Aloc. / Res. | Disco (`MB`) | Strict Micro / Macro F1 | F1 Cauda (`Teste`) | Inferência (`ms/doc` / `docs/s`) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: | ---: |
| **[`ner_stjiris`](../../resumo_experimentos/ner/finetune/modelos_treinados/ner_stjiris/resumo_treino_ner.json)** | `11-30 16:50` → `22:02` | **`18.738,78 s`** (`5,21 h`) | `14.749,9 s` / `3.421,4 s` | `31.194` (`2,5`) | `332.550` | `446.314.206` | `30.258,8 tok/s` (`67,64 s/s`) | `21,258` / `43,586 GiB` | `1.425,23` | `0,9499` / `0,9526` | `0,9486` | **`19,18 ms`** (`52,13`) |
| **[`ner_bert`](../../resumo_experimentos/ner/finetune/modelos_treinados/ner_bert/resumo_treino_ner.json)** | `11-30 22:02` → `12-01 03:24` | `19.295,13 s` (`5,36 h`) | `15.236,2 s` / `3.488,3 s` | `32.040` (`2,5`) | `341.589` | `461.559.852` | `30.293,7 tok/s` (`67,26 s/s`) | `21,256` / `43,428 GiB` | `1.424,49` | `0,9497` / **`0,9531`** | `0,9480` | `19,32 ms` (`51,76`) |
| **[`ner_stjiris_desotimizado`](../../resumo_experimentos/ner/finetune/modelos_treinados/ner_stjiris_desotimizado/resumo_treino_ner.json)** | `12-01 03:23` → `09:09` | `20.735,59 s` (`5,76 h`) | `16.440,7 s` / `3.689,2 s` | `34.296` (`2,0`) | `365.700` | `498.888.636` | `30.344,8 tok/s` (`66,73 s/s`) | `20,829` / `43,484 GiB` | `1.272,47` | **`0,9514`** / `0,9528` | **`0,9506`** | `20,62 ms` (`48,49`) |

<br>

### 3.2 Corridas Smoke (`1` época, `15.000` docs, calibração pré-Full)

| Experimento Smoke | Período (UTC, `2026-11-30`) | Wall Total | Treino Líq. / Eval Val | Passos (`Best`) | Janelas | Tokens Reais | Vazão Treino | VRAM Aloc. / Res. | Strict Micro / Macro F1 | F1 Cauda | Inferência (`ms/doc` / `docs/s`) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: | ---: |
| **[`smoke_stjiris`](../../resumo_experimentos/ner/finetune/modelos_treinados/smoke_stjiris/resumo_treino_ner.json)** | `15:30:36` → `15:54:52` | **`1.456,44 s`** (`24,27 min`) | `687,96 s` / `203,75 s` | `1.407` (`1,0`) | `44.961` | `20.067.625` | `29.169,8 tok/s` | `21,256` / `35,447 GiB` | **`0,8908`** / **`0,8763`** | `0,8951` | **`18,74 ms`** (`53,36`) |
| **[`smoke_bertimbau`](../../resumo_experimentos/ner/finetune/modelos_treinados/smoke_bertimbau/resumo_treino_ner.json)** | `15:54:41` → `16:19:42` | `1.500,92 s` (`25,02 min`) | `712,71 s` / `206,58 s` | `1.447` (`1,0`) | `46.222` | `20.762.767` | `29.132,1 tok/s` | `21,256` / `36,922 GiB` | `0,8866` / `0,8648` | `0,8931` | `19,34 ms` (`51,69`) |
| **[`smoke_stjiris_desotimizado`](../../resumo_experimentos/ner/finetune/modelos_treinados/smoke_stjiris_desotimizado/resumo_treino_ner.json)** | `16:19:22` → `16:45:56` | `1.594,01 s` (`26,57 min`) | `774,30 s` / `215,54 s` | `1.547` (`1,0`) | `49.447` | `22.453.464` | `28.998,4 tok/s` | `20,829` / `36,916 GiB` | `0,8909` / `0,8684` | `0,8979` | `20,26 ms` (`49,36`) |

- **Vantagem do vocabulário `67,2k` no NER:** `ner_stjiris` produziu **`10,54%` menos subwords** que `ner_stjiris_desotimizado` (`446,31M` vs. `498,89M`), reduzindo o tempo total em **`-9,63%`** (`-33,3 min`) e a latência de inferência em **`-6,98%`** (`19,18 ms` vs. `20,62 ms/doc`).

---

## 4. Segmentação Estrutural (M5) — 3 Estados + Viterbi Monotônico (`NVIDIA L40`)

A trilha de segmentação (`CABECALHO` → `CORPO` → `ASSINATURA`, perda *Transition-Weighted* + decodificação `Viterbi` monotônica de 3 estados) treinou sobre **`199.996` documentos** no regime Full (`3` épocas, `batch=32`, `lr=2e-5`, `bf16` autocast, `SDPA`) e **`15.000` documentos** nos Smokes (`1` época), entre **1º e 2 de dezembro de 2026**.

### 4.1 Treinos Completos (`Full`, `3` épocas, `199.996` docs)

| Experimento (`segmentacao/finetune/modelos_treinados/`) | Período (UTC) | Duração Total | Passos | Janelas | Tokens Vistos | Vazão Média | VRAM Aloc. / Res. | Disco (`MB`) | Fronteira Corpo / Ass. (`±80 ch`) | IoU Macro / Span F1 | Violações Argmax → Viterbi | Inferência (`docs/s` / `ms/doc`) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: | :---: | ---: |
| **[`seg_stjiris`](../../resumo_experimentos/segmentacao/finetune/modelos_treinados/seg_stjiris/telemetria_completa_treino.json)** | `12-01 17:25` → `23:05` | **`20.396,36 s`** (`5,67 h`) | `37.575` | `400.645` | `492.855.453` | `24.163,9 tok/s` (`29,42 d/s`) | `21,255` / `26,600 GiB` | `1.417,84` | `0,99656` / `1,0000` | `0,99882` / **`0,99363`** | `287` → **`0`** | **`39,24 d/s`** (**`25,48 ms`**) |
| **[`seg_bert`](../../resumo_experimentos/segmentacao/finetune/modelos_treinados/seg_bert/telemetria_completa_treino.json)** | `12-01 23:27` → `12-02 05:19` | `21.094,37 s` (`5,86 h`) | `38.424` | `409.689` | `509.736.534` | `24.164,6 tok/s` (`28,44 d/s`) | `21,253` / `27,039 GiB` | `1.417,13` | `0,99608` / `1,0000` | `0,99880` / `0,99296` | `327` → **`0`** | `38,55 d/s` (`25,94 ms`) |
| **[`seg_stjiris_desotimizado`](../../resumo_experimentos/segmentacao/finetune/modelos_treinados/seg_stjiris_desotimizado/telemetria_completa_treino.json)** | `12-02 05:42` → `11:55` | `22.356,76 s` (`6,21 h`) | `40.437` | `431.111` | `545.113.974` | `24.382,5 tok/s` (`26,84 d/s`) | `20,830` / `29,279 GiB` | `1.271,67` | **`0,99688`** / `1,0000` | **`0,99893`** / `0,99339` | `308` → **`0`** | `35,81 d/s` (`27,93 ms`) |

<br>

### 4.2 Corridas Smoke (`1` época, `15.000` docs)

| Experimento Smoke | Período (UTC, `2026-12-01`) | Duração Total | Passos | Janelas | Tokens Vistos | Vazão | VRAM Aloc. / Res. | Fronteira Corpo (`±80`) | IoU Macro / Span F1 | Violações Argmax → Viterbi | Inferência (`docs/s` / `ms/doc`) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: | :---: | ---: |
| **[`seg_smoke_stjiris`](../../resumo_experimentos/segmentacao/finetune/modelos_treinados/seg_smoke_stjiris/telemetria_completa_treino.json)** | `16:01:48` → `16:12:48` | **`660,15 s`** (`11,00 min`) | `1.052` | `33.572` | `14.051.014` | `21.284,6 tok/s` | `21,255` / `28,418 GiB` | `0,99076` | `0,99696` / `0,97600` | `1.350` → **`0`** | **`39,24 d/s`** (`25,48 ms`) |
| **[`seg_smoke_bert`](../../resumo_experimentos/segmentacao/finetune/modelos_treinados/seg_smoke_bert/telemetria_completa_treino.json)** | `16:25:13` → `16:38:02` | `769,65 s` (`12,83 min`) | `1.079` | `34.419` | `14.543.944` | `18.896,8 tok/s` | `21,254` / `27,803 GiB` | `0,98956` | `0,99683` / `0,97614` | `1.846` → **`0`** | `38,31 d/s` (`26,10 ms`) |
| **[`seg_smoke_stjiris_desotimizado`](../../resumo_experimentos/segmentacao/finetune/modelos_treinados/seg_smoke_stjiris_desotimizado/telemetria_completa_treino.json)** | `16:51:15` → `17:03:33` | `738,22 s` (`12,30 min`) | `1.138` | `36.312` | `15.619.170` | `21.157,9 tok/s` | `20,827` / `26,748 GiB` | **`0,99148`** | **`0,99720`** / `0,97672` | `1.552` → **`0`** | `35,96 d/s` (`27,81 ms`) |

- **Ganho de eficiência do vocabulário `67,2k` na Segmentação:** `-9,59%` tokens vistos (`492,86M` vs. `545,11M`), `-8,77%` tempo de parede (`5,67 h` vs. `6,21 h`) e `+9,58%` mais velocidade na inferência final (`39,24` vs. `35,81 docs/s`), mantendo **`0` violações monotônicas** via Viterbi (eliminando `287–327` saltos inválidos do `argmax` no Full).

---

## 5. Classificação Tipo Fino — 60 Classes (M5, `RTX 5060 Ti 16 GB`)

Toda a bateria de Classificação Tipo Fino rodou em **4 de dezembro de 2026** na estação local com **`NVIDIA GeForce RTX 5060 Ti` (`15,478 GiB`)**, combinando **auto-sonda dinâmica de VRAM**, **Length-Grouped Batching** (`97,46%–97,61%` de economia de padding) e **currículo suave guiado pela perplexidade (`PPL`)**. Foram `9` corridas Smoke (`smoke_5060`, `smoke_5060_turbo`, `smoke_xl_duelo_5060`) e `2` corridas Full (`treino_completo_5060`).

### 5.1 Resumo das Baterias Smoke (`15k` a `80k` docs-passagem)

| Grupo / Modelo | Período (UTC, `2026-12-04`) | Ép. / `b×accum` / `GC` | Docs Proc. | Treino / Wall | Vazão Treino | VRAM Aloc. / Res. | F1-Macro | Acurácia | F1 MD5 Inédito | F1 `>512` |
| :--- | :--- | :---: | ---: | ---: | ---: | ---: | :---: | :---: | :---: | :---: |
| `smoke_5060` — `stjiris_tapt` | `10:05:42` → `10:12:38` | `1` / `8×8` / `Sim` | `15.000` | `397,96 s` / `415,87 s` | `37,69 d/s` | `6,663` / `7,055 GiB` | **`0,3983`** | **`0,6023`** | **`0,3453`** | **`0,4102`** |
| `smoke_5060` — `stjiris_dapt` | `10:12:43` → `10:19:40` | `1` / `8×8` / `Sim` | `15.000` | `398,29 s` / `416,22 s` | `37,66 d/s` | `6,663` / `7,055 GiB` | `0,3920` | `0,5943` | `0,3427` | `0,3788` |
| `smoke_5060` — `stjiris_desotimizado` | `10:19:45` → `10:27:09` | `1` / `8×8` / `Sim` | `15.000` | `406,28 s` / `444,03 s` | `36,92 d/s` | `6,092` / `6,352 GiB` | `0,3479` | `0,5783` | `0,2912` | `0,3310` |
| `smoke_5060` — `bertimbau_dapt` | `10:27:14` → `10:34:39` | `1` / `8×8` / `Sim` | `15.000` | `408,26 s` / `445,58 s` | `36,74 d/s` | `6,660` / `7,055 GiB` | `0,3778` | `0,5863` | `0,3224` | `0,3651` |
| `smoke_5060_turbo` — `stjiris_tapt` | `10:37:37` → `10:46:11` | `1` / `16×4` / `Não` | `15.000` | `465,09 s` / `513,49 s` | `32,25 d/s` | `13,420` / `15,268 GiB` | `0,3711` | `0,5913` | `0,3298` | `0,3689` |
| `smoke_xl_duelo` — `stjiris_tapt` | `10:55:54` → `11:22:03` | `2` / `16×4` / `Não` | `80.000` | `1.526,77 s` / `1.569,03 s` | `52,40 d/s` | `14,441` / `14,793 GiB` | `0,7137` | `0,7628` | `0,6547` | `0,5725` |
| `smoke_xl_duelo` — `stjiris_desotimizado` | `11:22:08` → `11:49:06` | `2` / `16×4` / `Não` | `80.000` | `1.575,09 s` / `1.618,36 s` | `50,79 d/s` | `13,870` / `14,213 GiB` | **`0,7206`** | **`0,7705`** | **`0,6744`** | `0,5522` |
| `smoke_xl_duelo` — `stjiris_dapt` | `11:58:10` → `12:24:18` | `2` / `16×4` / `Não` | `80.000` | `1.526,36 s` / `1.568,70 s` | **`52,41 d/s`** | `14,441` / `14,793 GiB` | `0,7163` | `0,7663` | `0,6599` | `0,5743` |
| `smoke_xl_duelo` — `bertimbau_dapt` | `12:24:24` → `12:50:52` | `2` / `16×4` / `Não` | `80.000` | `1.545,54 s` / `1.588,20 s` | `51,76 d/s` | `14,439` / `14,818 GiB` | `0,7114` | `0,7632` | `0,6679` | **`0,5772`** |

<br>

### 5.2 Treino Completo (`treino_completo_5060`, `198.755` docs únicos/época, teste `n = 24.851`)

| Modelo Final | Período (UTC, `2026-12-04`) | Ép. | `b×accum` / `GC` | Docs Proc. | Tokens Úteis | Treino / Wall | Vazão Treino | VRAM Aloc. / Res. | F1-Macro | Acurácia / Weighted | F1 MD5 Inédito | F1 `>512` (Tr.) | ECE | Latência `p50` (`Eval docs/s`) |
| :--- | :--- | :---: | :---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: | :---: | :---: | :---: | ---: |
| **[`stjiris_tapt`](../../resumo_experimentos/classificacao/tipo_fino/treino_completo_5060/stjiris_tapt/relatorio_experimento.json)** | `13:09:19` → `17:20:30` | **`4`** | `16×4` / `Não` | `795.020` | `211.128.908` | `14.932,2 s` / **`15.071,5 s`** (`4,19 h`) | **`53,24 d/s`** (`14,14k tok/s`) | `14,441` / `14,814 GiB` (`93,3%`) | **`0,8115`** | **`0,8409`** / **`0,8396`** | **`0,7213`** | **`0,7004`** | `0,0327` | `13,08 ms` (**`196,50 d/s`**) |
| **[`stjiris_desotimizado`](../../resumo_experimentos/classificacao/tipo_fino/treino_completo_5060/stjiris_desotimizado/relatorio_experimento.json)** | `20:06:52` → `23:21:40` | `3` | `16×4` / `Não` | `596.265` | `165.171.804` | `11.543,7 s` / `11.688,6 s` (`3,25 h`) | `51,65 d/s` (`14,31k tok/s`) | `13,870` / `14,229 GiB` (`89,6%`) | `0,8051` | `0,8350` / `0,8337` | `0,7171` | `0,6489` | **`0,0294`** | `13,07 ms` (`188,52 d/s`) |

- **Sonda VRAM & Curvas:** sem precisar de *gradient checkpointing*, a `RTX 5060 Ti` (`15,478 GiB`) operou a **`93,3%`** da VRAM física com `batch=16` (`14,441 GiB` alocados, economizando `97,59%` de padding). O modelo campeão `stjiris_tapt` abriu **`+5,15 pp`** de vantagem (`0,7004` vs. `0,6489`) justamente nos documentos longos truncados (`>512` tokens), onde a menor fragmentação em subwords por termo jurídico (mantendo taxa de `[UNK]` em `0,298%` no teste) preserva muito mais contexto útil antes do corte.

![Hardware VRAM Encoders vs Qwen3.5](figuras_telemetria/03_mapa_hardware_vram_bert_vs_qwen.png)

![Convergencia dos 4 Micro-Modelos](figuras_telemetria/04_curvas_convergencia_4_micro_modelos.png)

![Eficiencia Vocabular e Calibracao Smoke-Full](figuras_telemetria/05_eficiencia_vocabular_e_escala_smoke_full.png)

---

## 6. Resumo Abstrativo (`M5`) — Arquitetura Distinta: `Qwen3.5-4B` / `maritaca-ai/S5-nano`

> [!IMPORTANT]
> **Por que o Resumo se destaca de todos os demais experimentos do TCC:**
> Enquanto `DAPT`, `TAPT`, `NER`, `Segmentação` e `Classificação` utilizam **encoders BERT-large puramente bidirecionais (`333M–373M` parâmetros)** treinados em **Full Fine-Tuning**, a trilha de Resumo Abstrativo emprega um **Decoder Causal Híbrido `Qwen3.5ForCausalLM` (`maritaca-ai/S5-nano`, `4.205.751.296` parâmetros)** composto por **`24` camadas lineares `Gated DeltaNet` + `8` camadas `Full Attention`** (`full_attention_interval = 4`, vocabulário `248.320`, janela `4.096` tokens usada em treino sobre contexto máximo de `262k`). Para viabilizar destilação *black-box* (`DeepSeek → S5-nano`) em GPU única **`NVIDIA L40S` (`44,39 GiB`)**, o treino operou em **PEFT LoRA BF16 (`r=32`, `alpha=64`, `dropout=0,05`)** em **`248` projeções lineares (`64.929.792` parâmetros treináveis = `1,54%`)**, mantendo parâmetros de visão em CPU (`0` usados) e `tie_word_embeddings=true`.

### 6.1 Corridas de Treinamento (`NVIDIA L40S`, host `pje-s5nano`)

| Corrida (`resumo/finetune/`) | `n_train` / `n_val` | `batch × accum` | `GC` | Passos | Duração | Vazão (`samples/s`) | VRAM Aloc. / Reservada (`%` L40S) | Total FLOs | `eval_loss` Final | `ROUGE-1 / 2 / L` (Val) | Score / Disp. Acc | Status |
| :--- | :---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: | :---: | :--- |
| **[`res_03_smoke_s5_lora`](../../resumo_experimentos/resumo/finetune/res_03_smoke_s5_lora/relatorio_treino.json)** | `1.000` / `200` | `2 × 16 = 32` | `Não` | `32` | `7.200,79 s` (`120,01 min`) | `0,139` | `23,710` / `36,385 GiB` (`53,4%`) | `6,634 × 10^16` | `0,2898` | `0,7398 / 0,5777 / 0,6495` | `0,7435` / `89,47%` | Concluído |
| **`res_03_smoke_fast_b4`** | `1.000` / `200` | `4 × 8 = 32` | `Não` | `0` | `—` | `—` | `> 44,39 GiB` (OOM) | `—` | `—` | `—` | `—` | **OOM pré-step 1** |
| **[`res_03_smoke_fast_b4_gc`](../../resumo_experimentos/resumo/finetune/res_03_smoke_fast_b4_gc/relatorio_treino.json)** | `1.000` / `200` | `4 × 8 = 32` | **`Sim`** | `32` | `2.416,34 s` (**`40,27 min`**) | `0,414` (**`2,98×`**) | `38,216` / `42,318 GiB` (`86,1%`) | `8,376 × 10^16` | `0,2866` | `0,7512 / 0,5899 / 0,6633` | `0,7532` / `89,47%` | Concluído |
| **[`res_03_s5_lora_bf16_30k`](../../resumo_experimentos/resumo/finetune/res_03_s5_lora_bf16_30k/relatorio_treino.json)** | **`30.000`** / `1.000` | `4 × 8 = 32` | **`Sim`** | **`938`** (`1` ép.) | **`58.631,83 s`** (**`16,29 h`**) | **`0,512`** | **`38,316` / `43,854 GiB`** (`86,3%`) | **`2,501 × 10^18`** | **`0,2134`** | **`0,7609 / 0,6141 / 0,6818`** | **`0,7696`** / `90,07%` | **Campeão 30k** |

- **Economia empírica via calibração de smoke:** sem a troca para `batch=4 + Gradient Checkpointing` validada no smoke `b4_gc`, o mesmo treino `30k` escalado do regime `b=2` teria exigido **`~60,01 h`** (`7.200,8 s × 30`). O ajuste economizou **`~43,7 horas` de `L40S`** mantendo **idêntico lote efetivo (`32`)**.
- **Cronologia de sincronização e pós-processamento (05–06/12/2026):** os diretórios de treino remoto no `pje-s5nano` foram sincronizados ao repositório local até `2026-12-05 21:16 UTC` (`18:16` local), seguidos na mesma noite pela **fusão do adaptador** (`2026-12-05 23:23 UTC`), conversão para **`GGUF BF16`** (`2026-12-06 00:50 UTC`) e quantização final **`GGUF Q4_K_M`** (`2026-12-06 01:04 UTC`).

<br>

### 6.2 Pipeline Pós-Treino (Fusão + Quantização GGUF) e Telemetria de Inferência (`n = 2.500`)

| Artefato / Avaliação Pós-Treino | Formato / Regime | Timestamp (`UTC`) | Tamanho Exato (`Bytes` / `GiB`) | Duração Eval (`n=2.500`) | Vazão / Latência (`p50` / `p90`) | VRAM Pico Eval | Qualidade (`ROUGE-L` / `Disp. Acc`) |
| :--- | :--- | :---: | ---: | ---: | ---: | ---: | :---: |
| **`melhor_adaptador`** (`r=32`) | LoRA `safetensors` (`1,54%`) | `2026-12-05 21:16` | `259.787.008 B` (`0,242 GiB`) | `—` | `—` | `—` | `—` |
| **[`res_03_s5_fundido_bf16`](../../resumo_experimentos/resumo/finetune/res_03_s5_fundido_bf16/relatorio_fusao.json)** | Modelo fundido `BF16` (`4,21B`) | `2026-12-05 23:23` | `8.411.558.400 B` (**`7,834 GiB`**) | `—` | `—` | `—` | Idêntica ao adaptador (`tie_emb=true`) |
| **[`s5-nano-pje-resumo-bf16.gguf`](../../resumo_experimentos/resumo/finetune/s5-nano-pje-resumo-bf16.gguf)** | `GGUF` `BF16` (`llama.cpp`) | `2026-12-06 00:50` | `8.424.390.656 B` (`7,846 GiB`) | `—` | `—` | `—` | `—` |
| **[`s5-nano-pje-resumo-Q4_K_M.gguf`](../../resumo_experimentos/resumo/finetune/s5-nano-pje-resumo-Q4_K_M.gguf)** | `GGUF` `4-bit` (`Q4_K_M`) | `2026-12-06 01:04` | `2.741.241.856 B` (**`2,553 GiB`**) | `—` | Compressão **`3,073×`** (`32,54%` do BF16) | `—` | Benchmark `N=2.500` medido em BF16; `Q4_K_M` validado em produção M6 (`44.298` docs, `0` vazios, `0,86%` sem pontuação terminal) |
| **Eval `s5_zeroshot`** ([`comparativo.json`](../../resumo_experimentos/resumo/finetune/comparativo_final/comparativo.json)) | Baseline zero-shot `BF16` | `2026-12-05` | `~7,83 GiB` | `2.703,04 s` (`45,1 min`) | `120,68 tok/s` / `0,92 d/s` (`p50=1.070,9 ms`) | `16,49 GiB` (`18,78 res.`) | `0,4410` / `42,31%` |
| **Eval `s5_lora_30k`** ([`comparativo.json`](../../resumo_experimentos/resumo/finetune/comparativo_final/comparativo.json)) | Fine-tuned LoRA `30k` `BF16` | `2026-12-05` | `7,83 + 0,24 GiB` | `3.989,83 s` (`66,5 min`) | `62,94 tok/s` / `0,63 d/s` (`p50=1.656,3 ms`) | `22,48 GiB` (`43,85 res.`) | **`0,6866`** / **`89,54%`** |

---

## 7. Quadro Consolidado dos 4 Campeões para Orquestração e Deploy (`M6`)

A síntese abaixo compara lado a lado os **4 micro-modelos selecionados para o pipeline integrado `M6`**, demonstrando que a pegada consolidada **em disco** do stack (`3` Encoders `STJ-IRIS` carregados em GPU local `< 3 GB` FP16 + `1` Decoder `Qwen3.5-4B` quantizado em `GGUF Q4_K_M` servido via HTTP) totaliza apenas **`6,72 GiB`** (não representando VRAM unificada de treino):

| Estágio do Pipeline M6 | Artefato Campeão | Arquitetura / Vocabulário | Parâmetros Totais (`Treináveis`) | Tamanho Final em Disco | Tempo de Treino Full | VRAM Pico no Treino | Métrica-Chave (Teste) | Latência / Vazão em Produção |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | :--- | ---: |
| **1. Segmentação** | `seg_stjiris` | `BERT-large` + Cabeça 3-Estados + `Viterbi` (`67,2k`) | `~371,7M` (`100%`) | `1.417,84 MB` (`1,38 GiB`) | `5,67 h` (`L40`) | `21,26 GiB` | IoU `0,9988` \| Span F1 `0,9936` \| **`0` viol.** | `25,48 ms/doc` (`39,24 d/s`) |
| **2. NER** | `ner_stjiris` | `BERT-large` + `Linear(40)` + `Viterbi` (`67,2k`) | `371.703.848` (`100%`) | `1.425,23 MB` (`1,39 GiB`) | `5,21 h` (`L40`) | `21,26 GiB` | Strict Micro-F1 `0,9499` \| F1 Cauda `0,9486` | `19,18 ms/doc` (`52,13 d/s`) |
| **3. Classificação** | `cls_stjiris_tapt` | `BERT-large` (`TAPT 2 ép.`) + Cabeça `60` cl. (`67,2k`) | `372.773.948` (`100%`) | `1.422,06 MB` (`1,39 GiB`) | `4,19 h` (`5060 Ti`) | `14,44 GiB` | F1-Macro `0,8115` \| Acc `0,8409` \| `>512`: `0,7004` | `13,08 ms/doc` (`196,50 d/s`) |
| **4. Resumo Abstrativo** | `s5-nano-pje-resumo-Q4_K_M.gguf` | `Qwen3.5-4B` (`24 DeltaNet + 8 Attn`, `248,3k`) | `4.205.751.296` (`LoRA 1,54%`) | **`2.614,25 MB` (`2,55 GiB`)** | `16,29 h` (`L40S`) | `38,32 GiB` | ROUGE-L **`0,6866`** \| Disp. Acc **`89,54%`** \| Anc. `98,41%` (`98,97%` global)* | `1.656,33 ms/doc` (`0,63 d/s` BF16)* |
| **TOTAL STACK M6** | **4 Modelos Especializados** | **3 Encoders + 1 Decoder Híbrido** | **`~5,32B` totais** | **`6,72 GiB`** | **`31,36 h`** *(corridas campeãs)* | `—` | **Pipeline Completo PJe-TRF3** | `~58 ms` encoders + `1,66 s` resumo |

> [!NOTE]
> \*Tanto a avaliação pareada de qualidade (`N = 2.500`: `ROUGE-L = 0,6866`, `Disp. Acc = 89,54%`, ancoragem numérica `98,41%` nos documentos com números / `98,97%` global) quanto a latência `p50 = 1.656,33 ms/doc` foram medidas no modelo fundido em precisão **`BF16`** na `L40S` (`HF Transformers`), enquanto o artefato `GGUF Q4_K_M` (`2,55 GiB`) é servido via servidor HTTP (`llama.cpp`/Ollama). No lote operacional M6 (`44.298` docs), `Q4_K_M` produziu `0` resumos vazios, `0` vazamentos `<think>` e `383` (`0,86%`) resumos sem pontuação final, restando a reavaliação pareada `N = 2.500` em `Q4_K_M` como verificação complementar.

![Pegada em Disco e Latencia de Producao M6](figuras_telemetria/06_pegada_artefatos_latencia_deploy_m6.png)

---

### Fontes Primárias Auditadas

- **DAPT (`M3`):** [`modelo_stj/experiment_report.json`](../../resumo_experimentos/base_comum/dapt_bert/modelo_stj/experiment_report.json) · [`modelo_bert/experiment_report.json`](../../resumo_experimentos/base_comum/dapt_bert/modelo_bert/experiment_report.json) · [`modelo_stj_desotimizado/experiment_report.json`](../../resumo_experimentos/base_comum/dapt_bert/modelo_stj_desotimizado/experiment_report.json)
- **TAPT (`M4`):** [`modelo_tapt_stj/relatorio_treino.json`](../../resumo_experimentos/classificacao/workspace_tapt_l40/saida/modelo_tapt_stj/relatorio_treino.json) · [`smoke_5060_relatorio.json`](../../resumo_experimentos/classificacao/workspace_tapt_l40/saida/smoke_5060/smoke_5060_relatorio.json) · [`ppl_run.log`](../../resumo_experimentos/classificacao/tipo_fino/perfil_etiquetas/ppl_run.log)
- **NER (`M5`):** [`ner_stjiris/resumo_treino_ner.json`](../../resumo_experimentos/ner/finetune/modelos_treinados/ner_stjiris/resumo_treino_ner.json) · [`ner_bert/resumo_treino_ner.json`](../../resumo_experimentos/ner/finetune/modelos_treinados/ner_bert/resumo_treino_ner.json) · [`ner_stjiris_desotimizado/resumo_treino_ner.json`](../../resumo_experimentos/ner/finetune/modelos_treinados/ner_stjiris_desotimizado/resumo_treino_ner.json)
- **Segmentação (`M5`):** [`seg_stjiris/telemetria_completa_treino.json`](../../resumo_experimentos/segmentacao/finetune/modelos_treinados/seg_stjiris/telemetria_completa_treino.json) · [`seg_bert/telemetria_completa_treino.json`](../../resumo_experimentos/segmentacao/finetune/modelos_treinados/seg_bert/telemetria_completa_treino.json) · [`seg_stjiris_desotimizado/telemetria_completa_treino.json`](../../resumo_experimentos/segmentacao/finetune/modelos_treinados/seg_stjiris_desotimizado/telemetria_completa_treino.json)
- **Classificação (`M5`):** [`stjiris_tapt/relatorio_experimento.json`](../../resumo_experimentos/classificacao/tipo_fino/treino_completo_5060/stjiris_tapt/relatorio_experimento.json) · [`stjiris_desotimizado/relatorio_experimento.json`](../../resumo_experimentos/classificacao/tipo_fino/treino_completo_5060/stjiris_desotimizado/relatorio_experimento.json) · [`comparativo_modelos.json`](../../resumo_experimentos/classificacao/tipo_fino/treino_completo_5060/comparativo_modelos.json)
- **Resumo Qwen3.5 / S5-nano (`M5`):** [`res_03_s5_lora_bf16_30k/relatorio_treino.json`](../../resumo_experimentos/resumo/finetune/res_03_s5_lora_bf16_30k/relatorio_treino.json) · [`res_03_smoke_fast_b4_gc/relatorio_treino.json`](../../resumo_experimentos/resumo/finetune/res_03_smoke_fast_b4_gc/relatorio_treino.json) · [`res_03_smoke_s5_lora/relatorio_treino.json`](../../resumo_experimentos/resumo/finetune/res_03_smoke_s5_lora/relatorio_treino.json) · [`comparativo_final/comparativo.json`](../../resumo_experimentos/resumo/finetune/comparativo_final/comparativo.json) · [`relatorio_fusao.json`](../../resumo_experimentos/resumo/finetune/res_03_s5_fundido_bf16/relatorio_fusao.json)
- **Notebook Colab:** [`telemetria_geral.ipynb`](notebooks/telemetria_geral.ipynb)
