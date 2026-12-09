# M3 — Relatório Consolidado de DAPT e Modelos Fundação

**Estado do Marco:** **Satisfeito e Fechado** (concluído em GPU em `2026-11-26`..`2026-11-29`; telemetria validada em `dapt_bert/relatorio.md`; consolidação documental integral em `2026-12-07`).

Este relatório consolida o **Milestone 3** — a transformação dos vocabulários *cased* estendidos e dos *buckets* deduplicados do [M2](../m2_retokenizacao_dataset/relatorio.md) em **modelos fundação jurídicos pré-treinados via Masked Language Modeling (`MLM 15%`)** (`modelo_stj` e `modelo_bert`), em confronto com o controle pré-deduplicação (`modelo_stj_desotimizado` / `BC-05`). Os pesos completos (`model.safetensors`), tokenizadores, receitas e curvas residem em [`resumo_experimentos/base_comum/dapt_bert/`](../../../estatisticas/m3_dapt/dapt_bert/modelo_stj/relatorio_treino.md).

---

## Mapa da Documentação do M3

| Documento | Papel e Conteúdo |
|---|---|
| **[relatorio.md](relatorio.md)** *(este arquivo)* | Síntese executiva, comparativo dos 3 modelos (`~20,2–21,0 h` em 2 épocas vs `40,7 h` em 1 época), efetividade, modelos fundação, `S5-nano` e síntese IEEE |
| **[01_arquitetura_dapt_mlm_e_inicializacao_embeddings.md](01_arquitetura_dapt_mlm_e_inicializacao_embeddings.md)** | Efeito da fertilidade no DAPT (`-47.097` janelas), inicialização dos subtokens de origem + `tie_weights`, MLM dinâmico `15%` WWM, máscara de bloco 4D e híbrido curricular |
| **[02_comparativo_modelos_dinamica_2_epocas_e_efetividade.md](02_comparativo_modelos_dinamica_2_epocas_e_efetividade.md)** | Matriz completa dos 3 modelos, aceleração `~4×` por época, esclarecimento `accum = 2` vs `16`, análise quartil a quartil da 1ª para a 2ª época e abandono do `S5-nano` |
| **[03_artefatos_fundacao_e_reuso_em_cascata.md](03_artefatos_fundacao_e_reuso_em_cascata.md)** | Salvamento por fase (`model.safetensors`), inventário completo dos arquivos, reuso em cascata (`M3 → M4/M5`) em 11/6 scripts e lacunas `null` |
| **[objetivo.md](objetivo.md)** · **[evidencias.md](evidencias.md)** · **[gate.md](gate.md)** · **[status.md](status.md)** · **[destaques.md](destaques.md)** | Governança, matriz de evidências verificadas, gate satisfeito, destaques e histórico |

---

## Fluxo Ponta a Ponta do Milestone 3

```mermaid
flowchart LR
    M2V["M2 Vocab Cased: 67.212 STJ-IRIS e 67.030 BERTimbau-L"] --> INIT["_aplicar_expansao: Media dos Subtokens + tie_weights"]
    M2B["M2 8 Buckets Deduplicados (455.953 docs / .spans)"] --> TRAIN["treinar_dapt_bert.py (MLM 15% WWM Dinamico + Mascara 4D, 2 Epocas)"]
    INIT --> TRAIN
    TRAIN --> STJ["modelo_stj (372,78M | 20,22h | PPL 1,6708)"]
    TRAIN --> BERT["modelo_bert (372,60M | 20,95h | PPL 1,6389)"]
    CTRL["Controle BC-05: 888.301 docs pre-dedup (29.794 vocab)"] --> DESOT["modelo_stj_desotimizado (334,43M | 1 epoca / 40,70h)"]
    STJ --> NEXT["Modelos Fundacao para M4 (TAPT) e M5 (NER, CLS, Seg, Resumo)"]
    BERT --> NEXT
    DESOT -. "Baseline de ablacao" .-> NEXT
```

---

## 1. Inicialização dos Subtokens, MLM 15% WWM e Atenção em Bloco 4D

Conforme detalhado em [01_arquitetura_dapt_mlm_e_inicializacao_embeddings.md](01_arquitetura_dapt_mlm_e_inicializacao_embeddings.md), [`treinar_dapt_bert.py`](../../../experimentos/m3_dapt/dapt_bert/workspace/novos_experimentos/base_comum/dapt_bert/treinar_dapt_bert.py) evitou qualquer choque destrutivo ao expandir os dois `BERT-large` de `29.794` para `67.212` e `67.030` peças:

- **Inicialização pela média dos subtokens de origem (`vetor_token_novo`):** preservando os `29.794` IDs base intactos (`prefixo_de_ids_estavel: true`), **`37.402`** linhas novas do `modelo_stj` (`+16` pela média global com $\sigma = 0,01$) e **`37.220`** do `modelo_bert` (`+16` com $\sigma = 0,01$) nasceram da média das subpalavras do tokenizador original, com viés de saída zerado, `tie_weights()` ativo e `mult_embeddings = 1,0`.
- **Empacotamento `hibrido_equilibrado` + Máscara 4D (`[B, 1, L, L]`) inspirada no *MosaicBERT*:** ao contrário do `full_sentences` contínuo do controle `BC-05`, os dois modelos balanceados usaram **`packing = "hibrido_equilibrado"`** (`tolerancia_sobra = 0,15`, `stride = 64`, `tolerancia_spillover = 0,03`), que agrupa documentos curtos **inteiros em ordem FIFO** (fechando com `[PAD]` se não couberem, sem furar fila nem cortar atos ao meio) e fatia apenas peças `> 512` tokens. No treino, [`CollatorMlBlocos`](../../../experimentos/m3_dapt/dapt_bert/workspace/novos_experimentos/base_comum/dapt_bert/treinar_dapt_bert.py#L120-L239) combina **MLM dinâmico 15% WWM** com a **máscara de atenção em bloco diagonal 4D booleana (`[B, 1, L, L]`)** herdada do **MosaicBERT (Portes et al., NeurIPS 2023)** e de **Krell et al. (2021)**, isolando documentos empacotados sem contaminação cruzada entre processos.
- **Ordenação estrita por bucket sem *shuffle* na Época 1 (`AmostradorEpocas`):** o `_get_train_sampler` foi sobrescrito para **desligar o *shuffle* na Época 1**, percorrendo sequencialmente `bucket_000 → ... → bucket_007` conforme o currículo de M2, e ativar embaralhamento global reprodutível apenas na **Época 2** (`mistura_apos_primeira_epoca: true`; Gururangan et al., ACL 2020), sob `bf16`, `batch = 32 × accum = 2 = 64`, `lr = 2,5e-5` (`warmup = 1.000`, `cosine → 0`, `weight_decay = 0,01`).

---

## 2. Comparativo dos Três Modelos e Ganho de Tempo Entre Regimes Distintos (`40,7 h` → `~10,1–10,5 h/época`)

Os três `experiment_report.json` validados por `python3 -m telemetria validar` (relatorio.md (dapt_bert) (a fonte ficou no repositório de laboratório)) resumem a execução integral:

| Métrica | `modelo_stj` (Dedup + Buckets) | `modelo_bert` (Dedup + Buckets) | `modelo_stj_desotimizado` (`BC-05`, Pré-Dedup) |
|---|---:|---:|---:|
| **Vocabulário / Parâmetros** | `67.212` / `372.781.708` (`1.422,09 MB`) | `67.030` / `372.595.158` (`1.421,38 MB`) | `29.794` / `334.428.258` (`1.275,79 MB`) |
| **Janelas (Treino / Validação)** | **`1.407.677`** (`-47.097` vs BERT) / `75.184` | `1.454.774` / `77.999` | `1.938.635` (`888.301` textos) / `102.033` |
| **Épocas / Passos** | **`2,0`** / **`43.990`** | **`2,0`** / **`45.462`** | `1,0` / `121.165` |
| **Lote (`batch × accum`) / LR** | `32 × 2 = 64` / `2,5e-5` (`cosine`) | `32 × 2 = 64` / `2,5e-5` (`cosine`) | `1 × 16 = 16` / `5,0e-5` (`linear`) |
| **Tempo Total / Por Época** | **`20,22 h`** (`~10,11 h/época`) | **`20,95 h`** (`~10,48 h/época`) | **`40,70 h`** (`40,70 h/época`) |
| **Vazão / Pico VRAM** | `18.747,54 tok/s` / `19,774 GiB` | `18.702,45 tok/s` / `19,730 GiB` | `13,232 samples/s` / `null` |
| **`eval_loss` (Ép. 1 `trainer_state` → Ép. 2 `relatorio_treino`)** | `0,5579 →` **`0,5133`** (`-8,00%`) | `0,5361 →` **`0,4940`** (`-7,85%`) | `0,2531` *(escala distinta; cabeça e vocab originais)* |
| **Perplexidade Validação** | `1,7470 →` **`1,6708`** (`-4,36%`) | `1,7093 →` **`1,6389`** (`-4,12%`) | `null` |
| **Loss Final Treino (`accum`)** | `1,1391` (`~0,5696` / micro-batch) | `1,1102` (`~0,5551` / micro-batch) | `4,3585` (`~0,2724` / micro-batch) |

- **Proveniência exata das avaliações em validação:** o `trainer_state.json` (gravado antes da última avaliação) registra apenas a Época `1,0` (`0,5579` / `PPL 1,7470` em `modelo_stj`; `0,5361` / `1,7093` em `modelo_bert`), ao passo que a avaliação ao término da Época `2,0` (`0,5133` / `1,6708`, `472,24 s` no passo `43.990`; `0,4940` / `1,6389`, `487,24 s` no passo `45.462`) foi gravada em `relatorio_treino.json` (e propagada para `receita_treino.json` e `experiment_report.json`).
- **Razão de tempo de parede por época (`~4×`) entre regimes distintos:** a redução *Drain + TF-IDF* (`455.953` únicos vs. `888.301` brutos), a economia de `47.097` janelas pela menor fertilidade do `STJ-IRIS` (`-10,99%`), os *shards* `np.memmap` com máscara `4D`, o host dedicado distinto e o lote efetivo `64` (`32×2` vs. `1×16`) permitiram **completar `2` épocas inteiras em metade do tempo de parede de `1` única época do controle `BC-05`** (`20,2–21,0 h` vs `40,7 h`). Por envolverem variáveis conjuntas de massa, lote, vocabulário e hardware, essa razão representa eficiência comparada de infraestrutura/pipeline, não ablação isolada de um único mecanismo.
- **Esclarecimento `0,253` vs `0,513` / `0,494`:** o `0,2531` de `BC-05` avalia cabeça MLM pré-existente do hub sobre `29.794` tokens num conjunto não deduplicado (`888.301` docs com forte repetição cartorária), não sendo comparável diretamente na mesma régua de perda; a efetividade comparativa é aferida *downstream* (M5).

---

## 3. Consistência e Efetividade das 2 Épocas

A inspeção por quartis pós-*warmup* em [02_comparativo_modelos_dinamica_2_epocas_e_efetividade.md](02_comparativo_modelos_dinamica_2_epocas_e_efetividade.md) comprova que **as 2 épocas atingiram efetividade plena sem *overfitting***:

- **`modelo_stj`:** colapso rápido no *warmup* (`22,02 → 3,46` no passo `1.000`), evolução na Época 1 (`Q1: 2,1216 → Q4: 1,2568`; `eval_loss = 0,5579` em `trainer_state.json`), seguida de queda monotônica na Época 2 embaralhada (`Q1: 1,1804 → Q2: 1,1437 → Q3: 1,1200 → Q4: 1,1128`, mínimo `1,0775`) com `grad_norm` estabilizado entre `2,61` e `2,65` e **`eval_loss` final de `0,5133` (`-8,00%`, `PPL = 1,6708` em `relatorio_treino.json`)**.
- **`modelo_bert`:** comportamento paralelo e limpo (`22,70 → 3,43` no *warmup*; Época 1 `Q1: 2,0581 → Q4: 1,2144`, `eval_loss = 0,5361` em `trainer_state.json`), Época 2 (`Q1: 1,1418 → Q2: 1,1016 → Q3: 1,0794 → Q4: 1,0741`, mínimo `1,0376`, `grad_norm` em `2,56–2,70`) e **`eval_loss` final de `0,4940` (`-7,85%`, `PPL = 1,6389` em `relatorio_treino.json`)**.
- **Ponto ótimo de parada:** como o ganho marginal da perda média de treino (`train_loss`) entre `Q3` e `Q4` da Época 2 converge assintoticamente para `-0,64%` (`1,1200 → 1,1128`, `modelo_stj`) e `-0,49%` (`1,0794 → 1,0741`, `modelo_bert`) — sem avaliações intermediárias por quartil em validação — com LR tendendo a zero (`~5×10⁻¹¹`), encerrar em `2` épocas captura a segunda passagem embaralhada sem desperdiçar computação nem memorizar o corpus (Muennighoff et al., NeurIPS 2023).

---

## 4. Salvamento por Fase, Modelos Fundação em Cascata e `S5-nano`

Conforme mapeado em [03_artefatos_fundacao_e_reuso_em_cascata.md](03_artefatos_fundacao_e_reuso_em_cascata.md):
- **Modelos fundação auto-contidos:** os pesos completos das 24 camadas + embeddings expandidos foram gravados em `model.safetensors` junto a `config.json`, `tokenizer.json`, `receita_treino.json` (`concluido: true`) e `experiment_report.json`. Hoje, **`modelo_stj` alimenta `11` scripts downstream** (TAPT em M4, geradores `dataset_creator_bert_{ner,cls}`, segmentação tripartite, NER BIOES, classificação `60` classes e destilação de resumo) e **`modelo_bert` / `modelo_stj_desotimizado` alimentam `6` scripts**, permitindo ablações limpas em três colunas sem repetir o pré-treino de ~20 horas.
- **Abandono do DAPT causal (`S5-nano`):** [`dapt_s5_clm/treinar_dapt_s5_clm.py`](../../../experimentos/m3_dapt/dapt_s5_clm/workspace/novos_experimentos/base_comum/dapt_s5_clm/treinar_dapt_s5_clm.py) (`LoRA bf16` + ReLoRA) foi abortado após ReLoRA (`~40 GB`) degradar o modelo base e QLoRA não trazer ganho, redirecionando o `S5-nano` para TAPT e *fine-tuning*.
- **Telemetria ausente:** `stage_2_finetuning`, latência de inferência, TFLOPs e kWh ficam `null` no M3 (sendo aferidos no M5); `seed` e hash SHA-256 do dataset ficam fora de `receita_treino.json`, com linhagem assegurada pelo caminho do dataset e contagem de janelas.

---

## 5. Síntese para Redação IEEE / Monografia (Seção de Pré-Treino Adaptativo — DAPT)

> "Sobre o corpus deduplicado e estruturado em oito buckets de currículo (455.953 documentos), executou-se o pré-treino adaptativo de domínio (DAPT) integral de duas arquiteturas BERT-large (`modelo_stj` com 67.212 tokens e 372,78M parâmetros; `modelo_bert` com 67.030 tokens e 372,60M parâmetros) via *Masked Language Modeling* dinâmico com taxa de mascaramento de 15%, *Whole-Word Masking* e máscara de atenção em bloco 4D sem contaminação cruzada entre peças empacotadas. Para estabilizar a expansão lexical *cased*, 37.402 e 37.220 novos embeddings foram inicializados pela média dos subtokens originais (e 16 pela média global com ruído $\sigma = 0,01$), preservando o prefixo de IDs e amarrando os pesos de saída. Em virtude da deduplicação, da redução de fertilidade do vocabulário (`STJ-IRIS` exigiu 47.097 janelas a menos que `BERTimbau-large`), dos *shards* binários `np.memmap`, do lote efetivo 64 e do host dedicado, os modelos completaram 2 épocas completas em 20,22 h (~10,11 h/época) e 20,95 h (~10,48 h/época) — razão de tempo de parede de ~4× por época frente ao regime não deduplicado `BC-05` (40,70 h para 1 época em 888.301 textos, lote 16, vocabulário 29.794). A adoção do regime híbrido (ordem curricular na Época 1 e embaralhamento global na Época 2) reduziu a perda de validação registrada entre a Época 1 (`trainer_state.json`) e o término da Época 2 (`relatorio_treino.json`) em ~8% (`0,5579 → 0,5133`, PPL `1,7470 → 1,6708` no `modelo_stj`; `0,5361 → 0,4940`, PPL `1,7093 → 1,6389` no `modelo_bert`), entregando modelos fundação auto-contidos reutilizados em cascata nos ramos TAPT e de ajuste fino supervisionado."

---

## 6. Referências Bibliográficas Consolidadas do Milestone 3

- **Gururangan, S., Marasović, A., Swayamdipta, S., Lo, K., Beltagy, I., Downey, D., & Smith, N. A. (2020).** *Don't Stop Pretraining: Adapt Language Models to Domains and Tasks*. ACL, 8342–8360.
- **Hewitt, J. (2021).** *Initializing New Word Embeddings for Pretrained Language Models*. Stanford NLP Technical Notes.
- **Krell, M. M., Kosec, M., Perez, S. P., & Fitzgibbon, A. (2021).** *Efficient Sequence Packing without Cross-Contamination*. arXiv:2107.02027.
- **Liu, Y., et al. (2019).** *RoBERTa: A Robustly Optimized BERT Pretraining Approach* (Dynamic Masking). arXiv:1907.11692.
- **Minixhofer, B., Paischer, F., & Rekabsaz, N. (2022).** *WECHSEL: Effective initialization of subword embeddings for cross-lingual transfer*. NAACL, 3992–4006.
- **Muennighoff, N., et al. (2023).** *Scaling Data-Constrained Language Models*. NeurIPS.
- **Portes, J., et al. (2023).** *MosaicBERT: A Bidirectional Encoder Optimized for Fast Pretraining*. NeurIPS, vol. 36.
- **Tai, W., et al. (2020).** *exBERT: Extending Pre-trained Models with Domain-Specific Vocabulary Under Constrained Training Resources*. Findings of EMNLP, 1433–1439.
