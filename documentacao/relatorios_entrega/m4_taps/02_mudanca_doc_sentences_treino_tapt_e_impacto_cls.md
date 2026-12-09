# Desdobramento 2 — Transição para `doc_sentences`, Treino do TAPT e Impacto na Classificação

Este desdobramento detalha a **mudança de empacotamento entre o DAPT (M3) e o TAPT (M4)** — abandonando `hibrido_equilibrado` em favor de **`doc_sentences` estrito + recorte `cabeca_cauda`** —, apresenta a telemetria completa dos *shards* binários (`tapt_stj_mlm/`) e do treinamento MLM (`modelo_tapt_stj`), e documenta o ganho efetivo medido na cascata downstream até o classificador completo (`stjiris_tapt`, `F1-Macro = 0,8115`).

---

## 1. Mudança Arquitetural: `hibrido_equilibrado` (M3) → `doc_sentences` + `cabeca_cauda` (M4)

No M3 (`modelo_stj`), o objetivo era maximizar a densidade de tokens por janela (`~89,87%` de preenchimento sobre texto completo) via `packing = "hibrido_equilibrado"` com máscara em bloco diagonal 4D (`[B, 1, L, L]` booleana). Já no TAPT do classificador ([`dataset_creator_mlm.py`](../../../experimentos/m4_tapt/tapt_classificacao/workspace/novos_experimentos/classificacao/tapt/dataset_creator_mlm.py#L147-L294)), o projeto **alterou deliberadamente o contrato de empacotamento e truncamento** para alinhar o MLM 1:1 com a geometria do classificador de 60 classes:

| Dimensão Arquitetural | M3 — DAPT (`buckets_stj_mlm_adaptativo`) | M4 — TAPT Classificação (`tapt_stj_mlm`) | Justificativa Técnica da Mudança |
| --- | --- | --- | --- |
| **Seção de entrada** | Texto completo (`cabeçalho + corpo + assinatura`) | **Exclusivamente `secoes.corpo`** *(sem tags)* | Classificador lê só `secoes.corpo`; remove ruído de cabeçalhos de vara e assinaturas |
| **Modo de empacotamento (`packing`)** | **`hibrido_equilibrado`** *(FIFO multi-doc + `stride=64`)* | **`doc_sentences` estrito** *(`1` doc por janela)* | **`janelas_multidoc_total = 0`**: elimina atenção próxima a outros documentos na janela |
| **Tratamento de peças `> 512` tokens** | Janelas deslizantes (`stride = 64`) cobrindo todo o texto | **`cabeca_cauda`** (`50%` início + `50%` fim: `255 + 255` tok) | Elimina *format shift*: simula exatamente o truncamento Head+Tail de treino e inferência |
| **Preenchimento médio (treino)** | **`89,87%`** (`1.407.677` janelas) | **`57,35%`** (`47.538` janelas) | Reflexo natural de 1 peça/janela sem concatenação; `[PAD]` ignorado por rótulo `-100` e máscara |
| **Máscara 4D (`CollatorMlBlocos`)** | `[B, 1, L, L]` `bool` multi-span (*MosaicBERT*) | `[B, 1, L, L]` `bool` com **`spans = [[0, comp]]`** | Preserva exatamente o mesmo *collator* MLM 15% WWM e protege contra vazamento para `[PAD]` |
| **Ordem das épocas (`treinar_tapt_bert.py`)** | Época 1 ordenada nos `8` buckets → Época 2 *shuffle* | Época 1 ordenada nos `4` buckets → Época 2 *shuffle* | Mantém `AmostradorEpocas` (`mistura_apos_primeira_epoca = true`) herdado do `nucleo.py` |
| **Tokens de `[CLS]` e `[SEP]`** | Presentes por span no pacote | **`[CLS] + fatia(<=510) + [SEP]`** por janela | Prepara a representação `[CLS]` de topo de janela exatamente como no `BertForSequenceClassification` |

### Por que essa mudança é decisiva para peças longas (`cabeca_cauda`)

Sem `doc_sentences` + `cabeca_cauda`, um acórdão ou sentença longa de `2.000` tokens apareceria ao BERT no pré-treino em fatias contínuas (`stride=64`), onde `[CLS]` raramente vê a junção artificial entre o **exórdio (argumentação inicial)** e o **dispositivo conclusivo**. Quando [`_fatiar_tapt_doc_longo`](../../../experimentos/m4_tapt/tapt_classificacao/workspace/novos_experimentos/classificacao/tapt/dataset_creator_mlm.py#L147-L170) aplica `cabeca_cauda` (`proporcao_cabeca = 0,50`, `max_length = 512`, `capacidade_miolo = 510`) sobre os **`17.012` documentos longos do treino** (`831` na validação), o encoder aprende **durante o próprio MLM** a construir dependências semânticas através do ponto de junção `[cabeça_255 | cauda_255]`, preparando o `[CLS]` para a mesma janela consumida tanto em [`02_treinar_avaliar_cls_tipo_fino.py`](../../../experimentos/m5_classificacao/tipo_fino/workspace/novos_experimentos/classificacao/tipo_fino/02_treinar_avaliar_cls_tipo_fino.py) quanto no notebook [`testa_classificador_stjiris_colab.ipynb`](../../../experimentos/m5_classificacao/tipo_fino/workspace/novos_experimentos/classificacao/testa_classificador_stjiris_colab.ipynb).

Adicionalmente, embora `hibrido_equilibrado` não tenha sido usado, o script preserva `CollatorMlBlocos` e a **máscara booleana 4D `[B, 1, L, L]`** (com `spans = [[0, comp]]` e `dynamic padding` até `max(length)` do lote), assegurando compatibilidade binária integral com `CorpusBuckets` de M3 e bloqueando qualquer atenção sobre tokens `[PAD]`.

---

## 2. Materialização Binária e Portões *Zero Leakage* (`tapt_stj_mlm`)

Executado em `2026-12-03T12:21:33Z` em `109,7 s` sobre `vocab_stjiris` (`67.212` tokens, `dtype = int32`, `pad = 0`, `cls = 101`, `sep = 102`), o pacote [`tapt_stj_mlm/receita_manifesto.json`](../../../estatisticas/m4_tapt/tapt_classificacao/receita_manifesto.json) fechou todos os portões de integridade sem nenhuma perda de leitura:

- **Split interno TAPT (`val_ratio = 0,05`) com dupla trava de vazamento:**
  1. Separação por `processo_id` (`dividir_treino_validacao_por_processo`): **`31.239` processos** no treino vs. **`1.577` processos** na validação (`0` processos em comum, `0` arquivos em comum);
  2. Remoção ativa de **`135` documentos da validação** cujo `tapt_md5` já aparecia no treino do TAPT (`val_removidos_por_md5 = 135`), zerando qualquer repetição de template (`md5_em_comum = 0`).
- **Contagem por shard (`agrupamento_buckets = "estratificados"`, `organizacao = "mista_adaptativa"`):**

| Split / Shard (`tapt_stj_mlm`) | `docs_lidos` | Faltantes / Sem corpo | Docs longos fatiados | Janelas (`n_janelas`) | Janelas multi-doc | Preenchimento médio | Tokens úteis totais |
| --- | ---: | :---: | ---: | ---: | ---: | ---: | ---: |
| `buckets_treino / bucket_000` | `11.891` | `0 / 0` | `4.285` | `11.891` | `0` | `57,47%` | `3.498.667` |
| `buckets_treino / bucket_001` | `11.885` | `0 / 0` | `4.251` | `11.885` | `0` | `57,35%` | `3.489.831` |
| `buckets_treino / bucket_002` | `11.878` | `0 / 0` | `4.250` | `11.878` | `0` | `57,32%` | `3.486.002` |
| `buckets_treino / bucket_003` | `11.884` | `0 / 0` | `4.226` | `11.884` | `0` | `57,25%` | `3.483.501` |
| **Total Treino (`4` shards)** | **`47.538`** | `0 / 0` | **`17.012`** | **`47.538`** | **`0`** | **`57,35%`** | **`13.958.001`** |
| `buckets_validacao / bucket_val_000` | `1.161` | `0 / 0` | `406` | `1.161` | `0` | `57,54%` | `342.054` |
| `buckets_validacao / bucket_val_001` | `1.166` | `0 / 0` | `425` | `1.166` | `0` | `57,66%` | `344.252` |
| **Total Validação (`2` shards)** | **`2.327`** | `0 / 0` | **`831`** | **`2.327`** | **`0`** | `57,60%` | **`686.306`** |
| **Total Materializado TAPT** | **`49.865`** | **`0 / 0`** | **`17.843`** | **`49.865`** | **`0`** | — | **`14.644.307`** |

*(Nota: os `135` documentos retirados da validação por colisão de `md5` somados aos `49.865` materializados fecham exatamente os `50.000` documentos de `profiling_tapt.jsonl`, com `integridade_bytes_ok = true` e `spans_round_trip_ok = true`.)*

---

## 3. Execução do Treino TAPT (`modelo_tapt_stj`) e Dinâmica de Convergência

O treino foi empacotado via [`montar_workspace_tapt.py`](../../../experimentos/m4_tapt/tapt_classificacao/workspace/novos_experimentos/classificacao/tapt/montar_workspace_tapt.py) em `workspace_tapt_l40/`, herdando o checkpoint congelado **`modelo_stj`** (`BertForMaskedLM`, `vocab = 67.212`, cabeça `cls.predictions.*` preservada, `vocab_estendido = false`, sem reinicialização de embeddings).

- **Sonda de hardware vs. execução efetiva:** o relatório preliminar [`smoke_5060_relatorio.md`](../../../estatisticas/m4_tapt/tapt_classificacao/workspace_tapt/saida/smoke_5060/smoke_5060_relatorio.md) (`128` janelas com `b8_a8_adamw`, `7,37 GiB` VRAM, `2.174 tok/s`, ETA projetado `214,0 min`) havia recomendado `USAR_L40`; entretanto, o treino completo de **2 épocas (`1.486` passos)** foi executado integralmente na própria **`NVIDIA GeForce RTX 5060 Ti` (`15,478 GiB`)** a **`5.587,2 tok/s`** (mais de `2,5×` mais rápida que a sonda curta), encerrando em **`5.002,58 s` (`83,38 min`)** com pico de **`9,274 GiB` VRAM** ([`receita_treino.json`](../../../estatisticas/m4_tapt/tapt_classificacao/workspace_tapt/saida/modelo_tapt_stj/receita_treino.json)).
- **Hiperparâmetros reais:** `epocas = 2`, `batch = 8 × accum = 8 = 64` (`743` passos/época), `optim = adamw_torch_fused`, `lr = 1e-5` (pico; `embeddings = 1e-5`), `warmup = 148` passos, scheduler `cosine → 0,0`, `weight_decay = 0,01`, `prob_mascara = 0,15` (WWM dinâmico), `bf16 = true`, `gradient_checkpointing = true`, `mistura_apos_primeira_epoca = true`, checkpoints salvos a cada `250` passos (`checkpoint-1250`, `checkpoint-1486`) e modelo final em `saida/modelo_tapt_stj/`.

### Evolução de Perplexidade e Perda (`curvas_treino.jsonl`)

| Ponto de Avaliação (`validacao`, `2.327` janelas) | Passo (`epoch`) | `eval_loss` | Perplexidade (`PPL`) | Variação vs. Início (`step 0`) |
| --- | ---: | ---: | ---: | ---: |
| **Antes do TAPT** *(pós-DAPT `modelo_stj` direto)* | `0` (`0,0`) | `0,78076` | **`2,1831`** | — |
| **Fim da Época 1** *(ordem dos 4 buckets)* | `743` (`1,0`) | **`0,63432`** | **`1,8857`** | **`-13,62%`** *(`-0,2974` PPL)* |
| **Fim da Época 2** *(após shuffle global)* | `1.486` (`2,0`) | `0,67981` | **`1,9735`** | **`-9,60%`** *(`-0,2096` PPL)* |

- **Esclarecimento sobre `loss` de treino em [`relatorio_treino.md`](../../../estatisticas/m4_tapt/tapt_classificacao/workspace_tapt/saida/modelo_tapt_stj/relatorio_treino.md):** conforme o padrão do `Trainer` com `gradient_accumulation_steps = 8`, a série `loss` registrada nos logs está somada ao longo dos `8` micro-lotes (`AUC = 8.659,78`, média bruta `5,8750`). Dividindo por `accum = 8`, a perda média por token cai monotonicamente nos `4` quartis da série (`Q1 [1..350]: 0,7633` → `Q2 [375..725]: 0,7345` → `Q3 [750..1100]: 0,7255` → `Q4 [1125..1475]: 0,7185`), partindo de `0,8910` no passo `1` até `0,6951` no passo `1.475`.
- **Leitura técnica do leve repique `1,8857 → 1,9735`:** como `tapt_stj_mlm` possui `13,96M` tokens úteis e `100%` dos templates da validação são disjuntos por `md5` dos do treino, uma 2ª passada completa sobre as mesmas `47.538` peças produz leve especialização às idiossincrasias do subconjunto de treino sem degradar a representação base (`PPL` final permanece **`0,2096` abaixo do pós-DAPT**). Isso confirma empiricamente o contrato de `receita_manifesto.json` (`epocas_recomendadas = "1-2"`, com a Época 1 já capturando o máximo de generalização em perplexidade).

---

## 4. Prova de Impacto Downstream na Classificação (M5) e Inferência Interativa

O impacto do `modelo_tapt_stj` foi auditado ao longo de toda a escada experimental de `relatorio_final_classificacao_tipo_fino.md` (a fonte ficou no repositório de laboratório) e `comparacao_modelos_sondagem.md` (a fonte ficou no repositório de laboratório), sobre os splits congelados de `60` classes com *zero leakage* (`198.755` treino / `24.845` val / `24.851` teste cego):

1. **Sondagem 1 (`smoke_5060`, `15k × 1` ép., `235` passos):** em regime de baixo orçamento amostral, **`stjiris_tapt`** liderou com folga (**`F1-Macro = 0,3983` / `0,5139` com Logit Adjustment**), superando `stjiris_dapt` (`0,3920`), `bertimbau_dapt` (`0,3778`) e `stjiris_desotimizado` (`0,3479`, **`+5,04 pp`**).
2. **Sondagem XL (`smoke_xl_duelo_5060`, `40k × 2` ép., `val = 6k`, `test = 6k`):** `stjiris_tapt` manteve a liderança na validação (**`F1-Macro = 0,7334`**, `ROC-AUC = 0,9836`, `PR-AUC = 0,7799`, `27` vitórias por classe) e no `ROC-AUC` / `Top-3` do teste (`0,9823` / `0,9258`), em empate técnico (`0,7194–0,7240` na média Val+Teste) com `stjiris_dapt` (`0,7240`).
3. **Treino Integral (`treino_completo_5060`, `198.755` treino, `n = 24.851` teste cego):** no duelo completo controlado, **`stjiris_tapt`** entregou vitória prática acima do limiar $\Delta > 0{,}005$:
   - **`F1-Macro` global:** **`0,8115`** vs. `0,8051` (`stjiris_desotimizado`) → **`+0,64 pp`** (`+0,89 pp` no ponto pareado da época `3.0`: `0,8223` vs. `0,8134`, `45 × 14` classes);
   - **`Accuracy` / `Top-3 Accuracy` / `NLL`:** **`84,09%` / `95,75%` / `0,5757`** vs. `83,50%` / `95,56%` / `0,5811`;
   - **Fatias críticas de generalização:** **`md5_visto = 0,8618`** (`+1,36 pp`), **`md5_inedito = 0,7213`** (`+0,42 pp`), **`cauda_reconvergida = 0,6905`** (`+1,52 pp`) e **`truncado_cabeca_cauda (> 512) = 0,7004`** (`+5,15 pp`).
4. **Validação interativa em notebook:** [`testa_classificador_stjiris_colab.ipynb`](../../../experimentos/m5_classificacao/tipo_fino/workspace/novos_experimentos/classificacao/testa_classificador_stjiris_colab.ipynb) reproduz fielmente em Colab/Gradio o contrato criado neste M4 (`BertForSequenceClassification`, `secoes.corpo`, truncamento 50%/50% Head+Tail em `512` tokens) sobre `750` peças divididas em *Enormes* (`0..249`), *Diversos* (`250..499`) e *Aleatórios* (`500..749`).

*(Nota metodológica registrada no protocolo: no treino completo final `198.755` docs, o comparativo pareado foi executado entre `stjiris_tapt` [pipeline otimizado completo: vocab `67,2k` + DAPT + TAPT + currículo PPL] e `stjiris_desotimizado` [controle `29,8k` sem expansão/ordenação]; a ablação isolada `stjiris_dapt` vs. `stjiris_tapt` em `198.755` docs não chegou a rodar em full após os smokes, tendo sido medida diretamente até a escala `40k × 2` épocas.)*
