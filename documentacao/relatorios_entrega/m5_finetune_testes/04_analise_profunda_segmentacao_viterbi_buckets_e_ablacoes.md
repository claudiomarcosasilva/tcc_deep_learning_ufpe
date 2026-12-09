# M5.4 — Análise Profunda de Segmentação Estrutural (`3-Estados Denso`): Formato `np.memmap`, Reacerto de *Buckets* (`v1 → v2`), Viterbi Monotônico ($0 \to 1 \to 2$) e Confronto de Ablações

Este documento consolida e aprofunda a frente de **Segmentação Estrutural de Peças Processuais** no módulo **M5 (`Fine-Tuning e Testes`)**, reunindo as especificações de `docs/experimentos/segmentacao/finetune/` (a fonte ficou no repositório de laboratório), os metadados físicos dos *shards* em [`resumo_experimentos/segmentacao/buckets_cnj20/`](../../../estatisticas/m5_segmentacao/dataset_cnj20/buckets_cnj20/) e toda a telemetria e predições de teste cego (`n = 25.002` documentos) de [`resumo_experimentos/segmentacao/finetune/modelos_treinados/`](../../../estatisticas/m5_segmentacao/finetune/modelos_treinados/).

Para execução interativa no Google Colab com geração dinâmica de tabelas `pandas`, box plots, curvas de tolerância, testes exatos de McNemar e todas as figuras, abra o notebook autocontido [`analise_segmentacao_finetune_colab.ipynb`](../notebooks/analise_segmentacao_finetune_colab.ipynb).

---

## 1. Arquitetura do Fluxo de Dados e Formato de Treinamento (`SEG-D01` → `SEG-D02`)

```mermaid
flowchart LR
    D01["SEG-D01: dataset_cnj20\n250.000 docs | 90.401 CNJ-20\n0 colisoes | TV <= 0,0011"] --> V1["Buckets v1 (old/)\ntruncation=True transformers 5.x\nASS +-80 = 57,2%-61,0%"]
    V1 -->|"Diagnostico Smoke v1 (5,5 min)\nTruncamento silencioso de cauda"| V2["Buckets v2 (SEG-D02)\nFatiamento explicito 512/stride=64\n--min-cobertura-assinatura 0.98"]
    V2 -->|"8 arrays binarios np.memmap\n0=CAB / 1=CORPO / 2=ASS / -100"| TR["Treino CrossEntropy (L40 BF16)\nseg_stjiris | seg_bert | seg_desot."]
    TR --> VIT["Inferencia: Reconciliacao Triangular\n+ Viterbi Monotonico (0->1->2) O(T)\n0 violacoes | ASS = 100,000%"]
```

### 1.1 Contrato do Dataset `dataset_cnj20` (`SEG-D01`)
Conforme registrado em [`manifesto_segmentacao_cnj20.json`](../../../estatisticas/m5_segmentacao/dataset_cnj20/manifesto_segmentacao_cnj20.json):
- **Particionamento disjunto estrito por `CNJ-20`:** `250.000` documentos válidos provenientes de `90.401` processos únicos (`199.996` treino / `72.319` CNJ-20; `25.002` validação / `9.041` CNJ-20; `25.002` teste / `9.041` CNJ-20), com **`0` colisões de processo** entre splits e Distância de Variação Total ($TV$) `0,001065` em `tipo_documento` (`train` vs `test`).
- **Texto plano limpo (`sem_marcas_no_texto: true`):** nenhuma tag artificial (`[CABECALHO]`, `[CORPO]`, `[ASSINATURA_RODAPE]`) é inserida no texto; o modelo aprende exclusivamente a partir de fronteiras contínuas em caracteres (`fronteiras_char = {"corpo": c1, "assinatura": c2}`) alinhadas com `0` desalinhamentos e `0` lacunas residuais.

### 1.2 Formato Binário `np.memmap` por Shard (`02_gerar_buckets_segmentacao.py`)
Para evitar gargalo de CPU/RAM durante 3 épocas sobre centenas de milhões de tokens, [`02_gerar_buckets_segmentacao.py`](../../../experimentos/m5_segmentacao/dataset_cnj20/workspace/novos_experimentos/segmentacao/dataset_segmentacao_cnj20/02_gerar_buckets_segmentacao.py) converte o texto e as fronteiras em **8 vetores binários mapeados em disco (`np.memmap`)** sincronizados por índice de janela dentro de cada shard `bucket_NNN`:

| Arquivo no Shard (`bucket_NNN.*`) | `dtype` / Shape | Conteúdo e Função Operacional |
| :--- | :---: | :--- |
| **`bucket_NNN.bin`** | `int32` `(N_jan, 512)` | `input_ids` alinhados (`[CLS]` + subtokens úteis + `[SEP]` + `[PAD]`). |
| **`bucket_NNN.labels`** | `int16` `(N_jan, 512)` | Rótulo por subtoken derivado diretamente dos offsets: **`0`** (`CABECALHO`, se `char_start < corpo_ini`), **`1`** (`CORPO`, se `corpo_ini <= char_start < ass_ini`), **`2`** (`ASSINATURA`, se `char_start >= ass_ini`) e **`-100`** (`[CLS]`, `[SEP]`, `[PAD]`, ignorados na `CrossEntropyLoss`). |
| **`bucket_NNN.char_starts`** / **`.char_ends`** | `int32` `(N_jan, 512)` | Offsets exatos em caracteres no documento original (`-1` nos especiais/padding); permitem reconciliar múltiplas janelas sobrepostas na mesma posição textual e devolver offsets exatos sem re-tokenizar na pós-edição. |
| **`bucket_NNN.len`** | `int32` `(N_jan,)` | Comprimento útil real de cada janela (`67..512`), usado para agrupamento **`por_comprimento`** e geração da `attention_mask`. |
| **`bucket_NNN.doc_idx`** / **`.win_idx`** | `int32` / `int16` `(N_jan,)` | Chave `(doc_idx, win_idx)` para reagrupar todas as janelas de um mesmo documento na avaliação (`stride = 64`) ligando com `docs_meta.jsonl`. |
| **`bucket_NNN.tem_fronteira`** | `uint8` `(N_jan,)` | Indicador binário (`1` se a janela cruza transição ou toca `CABECALHO`/`ASSINATURA`; `0` se é janela interna pura de `CORPO`). |

---

## 2. Reacerto dos *Buckets* (`v1 old/ → v2`): O Problema e as Correções Estruturais

O papel preventivo dos *smokes* foi decisivo antes de submeter `~18 horas` de treino na `NVIDIA L40`.

![Formato np.memmap, Reacerto de Buckets v1 para v2 e Economia Vocabular](figuras_seg/02_reacerto_buckets_e_formato_dados_seg.png)

### 2.1 Diagnóstico do Bug `v1` (`old/`)
Na primeira materialização dos *buckets* (`v1`, `01/12 11:54 UTC`), a corrida *smoke v1* (`5,5 min`) revelou imediatamente que o conjunto de teste acumulava apenas **`10,45M` tokens** (`4,91M` em `CORPO` e `1,25M` em `ASSINATURA`), com **`taxa_fronteira_assinatura (±80)` entre `57,16%` e `60,99%`** (`p99 = 286 chars`, `IoU Macro = 0,8375–0,8568`). O pipeline sofria **truncamento silencioso de cauda**: em `transformers 5.x`, combinar `truncation=True` com `return_overflowing_tokens=True` descartava a porção final de documentos muito longos, amputando a região de `ASSINATURA`.

### 2.2 Quatro Correções Implementadas nos *Buckets* `v2` (`14:45–14:57 UTC`)
1. **Tokenização integral + Fatiamento explícito (`truncation=False`, `usable=510`, `stride=64`, `step=446`):** o script passou a chamar `tokenizer(..., truncation=False, padding=False, return_offsets_mapping=True)` e executar o fatiamento manual em janelas deslizantes até o último caractere do documento (`max_janelas_doc = 1.148` no `stjiris`, `1.284` no `bertimbau_large` e `1.495` no `desotimizado`).
2. **Trava de integridade `--min-cobertura-assinatura 0.98`:** cada split verifica que ao menos `98%` dos documentos que possuem `assinatura < tamanho_chars` tenham janelas contendo o estado `2`. Na `v2`, **`cobertura_cabecalho = 1,0000` e `cobertura_assinatura = 1,0000` em todos os splits (`100%`)**, elevando os tokens avaliados no teste de `10,45M` para **`33,24M–36,99M`**.
3. **Contenção seletiva de miolo no treino (`_limitar_janelas_miolo`, `max_janelas_miolo=2`) vs. avaliação integral:** documentos gigantescos podem gerar dezenas ou centenas de janelas puramente internas de `CORPO` (`tem_fronteira = 0`) que não carregam nenhuma transição. No **treino**, mantém-se **`100%` das janelas com fronteira ou toque em `CABECALHO`/`ASSINATURA`** e amostram-se uniformemente no máximo `2` janelas de miolo puro por documento — reduzindo o treino do `stjiris` para `400.645` janelas sem perder nenhuma transição; já em **validação e teste**, `max_janelas_miolo = 0` (**preservação de 100% de todas as janelas sem subamostragem**).
4. **Ordenação por comprimento em 8 shards (`bucket_000..bucket_007`, `agrupamento = por_comprimento`):** minimiza drasticamente *padding* dentro dos batches (`BucketBatchSampler`), concentrando janelas curtas (`67..388` tokens) nos 3 primeiros buckets (`100%` com fronteira) e blocos densos (`512..512`, `100%` úteis sem `[PAD]`) nos buckets `004..007`:

| Shard Treino (`stjiris 67,2k`) | Docs Únicos | Janelas Totais | c/ Fronteira (`%`) | Faixa `len` (tok) | Preenchimento Útil | Tokens Úteis |
| :--- | ---: | ---: | ---: | :---: | ---: | ---: |
| `bucket_000` | `50.081` | `50.081` | `50.081` (`100,0%`) | `67 .. 242` | `30,70%` | `7.872.261` |
| `bucket_001` | `50.081` | `50.081` | `50.080` (`100,0%`) | `242 .. 315` | `54,86%` | `14.066.987` |
| `bucket_002` | `50.081` | `50.081` | `50.081` (`100,0%`) | `315 .. 388` | `68,25%` | `17.499.113` |
| `bucket_003` | `49.693` | `50.081` | `49.822` (`99,5%`) | `388 .. 512` | `86,90%` | `22.282.438` |
| `bucket_004` (`512` cheio) | `22.296` | `50.081` | `28.305` (`56,5%`) | `512 .. 512` | `100,00%` | `25.641.472` |
| `bucket_005` (`512` cheio) | `22.388` | `50.080` | `26.288` (`52,5%`) | `512 .. 512` | `100,00%` | `25.640.960` |
| `bucket_006` (`512` cheio) | `21.368` | `50.080` | `25.285` (`50,5%`) | `512 .. 512` | `100,00%` | `25.640.960` |
| `bucket_007` (`512` cheio) | `23.110` | `50.080` | `26.245` (`52,4%`) | `512 .. 512` | `100,00%` | `25.640.960` |
| **Total `stjiris` (`3` splits)** | `250.000` | **`566.308`** | `381.964` | `67 .. 512` | — | **`238.923.807`** |
| **Comp. `bertimbau_large` (`67,0k`)** | `250.000` | `579.657` | `391.372` | cortes `b3` até `404` | — | `247.023.285` |
| **Comp. `desotimizado` (`29,8k`)** | `250.000` | `612.645` | `412.430` | cortes `b3` até `431` | — | `264.955.730` |

O vocabulário estendido do **`STJ-IRIS (67.212)`** reduz a carga total em **`-26,03M` tokens úteis (`-9,83%`)** e **`-46.337` janelas (`-7,56%`)** frente ao tokenizador padrão sem expansão (`29.794`), mantendo **`100%` de cobertura de cabeçalho e assinatura**.

---

## 3. Importância do *Sequence Labeling* Monotônico de 3 Estados e Decodificação Viterbi ($0 \to 1 \to 2$)

Em uma peça judicial válida, as macro-seções formam obrigatoriamente uma partição contígua não regressiva: `CABECALHO (0)` antecede `CORPO (1)`, que antecede `ASSINATURA (2)`. Ao formular o problema como **Rotulagem Densa em 3 Estados Contíguos** (`AutoModelForTokenClassification`, `num_labels = 3`, `CrossEntropyLoss(ignore_index=-100)` no treino) acoplada na inferência à função [`reconciliar_janelas_segmentacao`](../../../experimentos/m5_segmentacao/finetune/workspace/novos_experimentos/segmentacao/finetune/telemetria_segmentacao.py#L139) + [`viterbi_monotonico_3estados`](../../../experimentos/m5_segmentacao/finetune/workspace/novos_experimentos/segmentacao/finetune/telemetria_segmentacao.py#L34), obtêm-se três garantias decisivas:

1. **Reconciliação triangular de janelas sobrepostas (`stride = 64`):** um token próximo à borda direita de uma janela sofre truncamento de contexto futuro; por isso, `reconciliar_janelas_segmentacao` pondera cada log-probabilidade pelo peso triangular $w_k = \max(1, \min(d_{\text{esq}}, d_{\text{dir}}))$ indexado pela chave exata `(char_start, char_end)` (mantendo peso pleno nas extremidades absolutas do documento `j_idx == 0` e `j_idx == n_janelas - 1`).
2. **Programação Dinâmica Monotônica em $O(T)$ sem parâmetros extras:** sobre o vetor de log-emissões $E_{t,s}$ do documento inteiro, `viterbi_monotonico_3estados` restringe as transições permitidas a $\{0\to 0,\; 0\to 1,\; 1\to 1,\; 1\to 2,\; 2\to 2\}$:
   $$dp[t,0] = dp[t-1,0] + E_{t,0}$$
   $$dp[t,1] = \max\bigl(dp[t-1,1],\; dp[t-1,0] + \beta_t\bigr) + E_{t,1}$$
   $$dp[t,2] = \max\bigl(dp[t-1,2],\; dp[t-1,1] + \beta_t\bigr) + E_{t,2}$$
   Os índices ótimos de troca `b1_tok` (primeiro estado $\ge 1$) e `b2_tok` (primeiro estado $2$) mapeiam diretamente via `char_starts[b1_tok]` e `char_starts[b2_tok]` aos **offsets exatos em caracteres** sem precisar reconstruir texto.
3. **Eliminação empírica de `100%` das violações estruturais e dispensa de `SEG-08` (*Label Shift*):** mesmo modelos com `99,93%` de acurácia por token em `argmax` cru cometem regressões isoladas (`1→0`, `2→1`, `2→0`) ou saltos ilegais (`0→2`): **`1.350–1.846`** violações nos *Smokes v2* e **`287–327`** nos modelos *Full* — todas zeradas para **`0` absoluto** pelo Viterbi (`seg_stjiris` já tem `-13,5%` menos ruído cru antes do Viterbi: `287` vs. `327` do `seg_bert`). Como `ASSINATURA` saturou em `100,000%` e `56` dos `78–98` erros de `CORPO` são ambiguidades consensuais da base, a ablação auxiliar `SEG-08` (*Label Shift*, Malik et al. 2022, termo $\beta_t$) manteve-se implementada porém desnecessária neste ciclo.

---

## 4. Confronto Global: Piso `SEG-01` vs. Bug `v1` vs. `Smoke v2` vs. `Full` na L40

![Salto Piso SEG-01 para Bug v1, Smoke v2 e Full L40](figuras_seg/01_piso_ancoras_v1_smoke_v2_vs_full_seg.png)

| Estágio / Modelo | Regime (`Docs Treino`) | Vocab (`Params`) | `CORPO ±80` | `CORPO 0 ch` (Exato) | `ASSINATURA ±80` (`0 ch`) | `Span Exato F1` | `IoU Macro` | `ECE` ↓ | `NLL` ↓ | Violações Cru → Viterbi | Wall (`min`) | Vazão (`docs/s`) | Pico VRAM (`GB`) |
| :--- | :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: |
| **`SEG-01` Âncoras** | Heurística (`64,7%` fallback) | — | `0,3220` | — | — | `0,1490` | — | — | — | — | — | — | — |
| **Smoke `v1 old/`** | Pré-reacerto (`10,45M` test) | `67k / 29,8k` | *n/a* | *n/a* | `0,5716–0,6099` (`p99=286`) | *n/a* | `0,8375–0,8568` | — | — | — | `~5,5` | — | — |
| **`seg_stjiris`** *(Campeão)* | **Full (`200k × 3`)** | `67.212` (`371,7M`) | `0,996560` | **`0,990441`** | **`1,000000`** (`1,0000`) | **`0,993627`** | `0,998824` | **`0,000435`** | `0,003494` | **`287 → 0`** | **`339,94`** | **`39,24`** | `21,25` |
| **`seg_bert`** | Full Abl. base (`200k × 3`) | `67.030` (`371,5M`) | `0,996080` | `0,989441` | **`1,000000`** (`1,0000`) | `0,992961` | `0,998801` | `0,000437` | **`0,003288`** | `327 → 0` | `351,57` | `38,55` | `21,25` |
| **`seg_stjiris_desotimizado`** | Full Abl. vocab (`200k × 3`) | `29.794` (`333,4M`) | **`0,996880`** | `0,990081` | **`1,000000`** (`1,0000`) | `0,993387` | **`0,998929`** | `0,000454` | `0,004243` | `308 → 0` | `372,61` | `35,81` | **`20,83`** |
| **`seg_smoke_stjiris`** | Smoke v2 (`15k × 1`) | `67.212` (`371,7M`) | `0,990761` | `0,964323` | **`1,000000`** (`0,99968`) | `0,976002` | `0,996957` | **`0,000348`** | `0,007337` | **`1.350 → 0`** | **`11,00`** | **`39,24`** | `21,25` |
| **`seg_smoke_bert`** | Smoke v2 (`15k × 1`) | `67.030` (`371,5M`) | `0,989561` | `0,964203` | **`1,000000`** (`1,00000`) | `0,976135` | `0,996829` | `0,000432` | `0,007440` | `1.846 → 0` | `12,83` | `38,31` | `21,25` |
| **`seg_smoke_stjiris_desotimizado`** | Smoke v2 (`15k × 1`) | `29.794` (`333,4M`) | **`0,991481`** | **`0,965363`** | **`1,000000`** (`0,99972`) | **`0,976722`** | **`0,997198`** | `0,000526` | **`0,007192`** | `1.552 → 0` | `12,30` | `35,96` | **`20,83`** |

> **Confronto com `expectativas.md`:** todas as 6 metas formais foram largamente batidas nos 3 modelos completos: `CORPO ±80 >= 0,90` (`0,9961–0,9969`), `ASSINATURA ±80 >= 0,95` (`1,00000`), `Ambas ±80 >= 0,88` (`0,9961–0,9969`), `Violações <= 0` (`0`), `IoU Macro >= 0,92` (`0,9988–0,9989`) e `ECE <= 0,03` (`0,000435–0,000454`).

---

## 5. Box Plots, Dinâmica de Treino, Tolerâncias Espaciais, McNemar e Extrapolação `35×`

### 5.1 Box Plots de Dispersão (`Top-15` Tipos, `7` Fatias e Vazão Steady-State)

![Box Plots de Dispersão nos Top-15 Tipos, 7 Fatias e Throughput GPU](figuras_seg/03_boxplots_tipos_fatias_e_vazao_seg.png)

| Modelo SFT | `Top-15 Tipos` Mediana | `Top-15` `Q1 / Q3` | `Top-15` `IQR` ↓ | `Top-15` `Min / Max` | `7 Fatias` Mediana | `7 Fatias` `Q1 / Q3` | `7 Fatias` `IQR` ↓ | `7 Fatias` `Min / Max` | Vazão GPU Steady-State (`tok/s` Mediana) |
| :--- | ---: | :---: | ---: | :---: | ---: | :---: | ---: | :---: | ---: |
| **`seg_stjiris`** | `0,9984` | `0,9965 / 1,0000` | `0,0035` | `0,9432 / 1,0000` | `0,9964` | `0,9951 / 0,9980` | `0,0030` | `0,9929 / 0,9997` | `28.741,3` |
| **`seg_bert`** | `0,9986` | `0,9959 / 1,0000` | `0,0041` | **`0,9509`** `/ 1,0000` | `0,9962` | `0,9939 / 0,9980` | `0,0042` | `0,9915 / 0,9998` | `28.671,9` |
| **`seg_stjiris_desotimizado`** | **`1,0000`** | `0,9977 / 1,0000` | **`0,0023`** | **`0,9509`** `/ 1,0000` | **`0,9969`** | `0,9957 / 0,9982` | **`0,0025`** | **`0,9929`** `/ 0,9995` | **`29.002,5`** |
| **`seg_smoke_stjiris`** | `0,9965` | `0,9824 / 1,0000` | `0,0176` | `0,8966 / 1,0000` | `0,9923` | `0,9840 / 0,9957` | `0,0116` | `0,9802 / 0,9990` | `29.093,8` |
| **`seg_smoke_bert`** | `0,9968` | `0,9828 / 1,0000` | `0,0172` | `0,9044 / 1,0000` | `0,9923` | `0,9804 / 0,9957` | `0,0152` | `0,9772 / 0,9990` | `28.821,4` |
| **`seg_smoke_stjiris_desotimizado`** | `0,9971` | `0,9827 / 1,0000` | `0,0173` | `0,9121 / 1,0000` | `0,9918` | `0,9868 / 0,9953` | `0,0085` | `0,9830 / 0,9989` | `28.433,3` |

- Ao escalar de *Smoke* para *Full*, o **`IQR` nos 15 tipos documentais encolhe `~4,3×–7,5×`** (`0,0172–0,0176 → 0,0023–0,0041`) e o **`IQR` entre as 7 fatias de comprimento e currículo contrai `~3,4×–3,9×`** (`0,0085–0,0152 → 0,0025–0,0042`), elevando o piso nas peças mais longas/difíceis (`2.401–6.000` chars) acima de `0,9915–0,9929`.

### 5.2 Convergência, Perfil de Tolerância (`0..±160`), McNemar e `56` Erros Consensuais

![Curvas de Treino, Validação e Violações Viterbi](figuras_seg/04_curvas_treino_validacao_e_viterbi_seg.png)

![Tolerâncias em Caracteres, Top-15 Tipos, Erros Consensuais e McNemar](figuras_seg/05_tolerancias_fronteira_top15_e_mcnemar_seg.png)

- **Convergência de validação (`curvas_treino.jsonl`, épocas `1 → 2 → 3`):** `seg_stjiris` reduz `eval_loss_nll` continuamente (`0,003437 → 0,002801 → 0,002575`) com `CORPO ±80` subindo (`0,99384 → 0,99596 → 0,99644`), tal como `seg_bert` (`0,005763 → 0,003002 → 0,002550`); em contraste, `seg_stjiris_desotimizado` atinge um platô e sobe discretamente o `NLL` na 3ª época (`0,002770 → 0,002775`, refletido em `NLL = 0,004243` no teste).
- **Testes pareados exatos de McNemar (`n = 25.002`):**
  - Em **`±80 chars`**: `seg_stjiris` vs. `seg_stjiris_desotimizado` marca `18` vs. `26` discordâncias (**`p = 0,291215`**, empate estatístico completo); `seg_stjiris` vs. `seg_bert` marca `29` vs. `17` (`p = 0,103805`); e `desot.` vs. `seg_bert` `33` vs. `13` (`p = 0,004534`).
  - Na **borda exata literal (`0 chars`)**: **`seg_stjiris` vence estatisticamente `seg_bert`** (`75` vs. `50` discordâncias, **`p = 0,031409`**) com **`99,0441%` (`24.763 / 25.002`) de coincidência literal exata ao caractere**, empatando numericamente à frente do `desot.` (`71` vs. `62`, `p = 0,488022`).
- **Teto estrutural de `56` erros consensuais:** dos `86` erros `>80 chars` de `seg_stjiris` (`42` antecipações / `44` atrasos — viés simétrico), `98` de `seg_bert` (`54` / `44`) e `78` de `desot.` (`41` / `37`), exatamente **`56` documentos falham simultaneamente nos 3 backbones**, concentrados em `_termodeaudiencia` e `_acordao`, evidenciando ruído/ambiguidade intrínseca de rotulagem na base original.

### 5.3 ROC/PR, Calibração (`ECE`), Matriz de Confusão e Extrapolação `35×`

![Curvas ROC PR Calibração e Extrapolação 35x](figuras_seg/06_roc_pr_calibracao_e_extrapolacao_35x_seg.png)

- **Confusão em tokens (`seg_stjiris`, `33.235.098` tokens):** **`0` erros nos `2.125.664` tokens de `ASSINATURA` (`100,000%` precisão e recall)** e **`0` confusões entre `CABECALHO ↔ ASSINATURA`**; os únicos desvios ocorrem na transição adjacente `CABECALHO ↔ CORPO` (`8.892` e `12.959` tokens).
- **Previsibilidade da escala `35×` (`Smoke v2 → Full`):** escalando de `14,05M–15,62M` para `492,86M–545,11M` tokens vistos (`34,90×–35,08×`), o **tempo líquido de gradiente** foi previsto com erro entre **`-1,20%` e `+2,05%`** (`stjiris`: `282,4m` proj. vs. `285,8m` real), o **pico de VRAM permaneceu invariante (`21.764,66 → 21.764,66 MB`, $\Delta = 0,0\text{ MB}$)** e a **vazão de inferência repetiu-se ao centésimo (`39,24 → 39,24 docs/s`)**.

---

## 6. Síntese de Decisão Técnica

O modelo **`seg_stjiris`** (`STJ-IRIS Large 24 camadas + DAPT + vocabulário 67.212` com **`3-Estados Denso` + Viterbi Monotônico $0 \to 1 \to 2$** sobre *buckets* `v2`) é o **campeão operacional e técnico para M6**: empata estatisticamente em `±80 chars`, lidera em **borda exata `0 chars` (`99,0441%`, McNemar `p = 0,0314` vs. BERTimbau)**, **`Span Exato F1` (`0,993627`)**, **`ECE` (`0,000435`)** e **`ROC-AUC` (`0,999951`)**, gera menos ruído pré-Viterbi (`287` vs. `308–327`) e entrega **`-8,77%` de tempo de treino (`339,94` vs. `372,61 min`)** com **`+9,58%` maior vazão de inferência (`39,24` vs. `35,81 docs/s`)**.
