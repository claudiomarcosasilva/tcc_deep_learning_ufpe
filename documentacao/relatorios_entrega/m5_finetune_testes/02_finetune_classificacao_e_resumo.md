# Desdobramento 2 — Fine-Tuning de Classificação (`60` Classes) e Resumo Abstrativo (`S5-nano`)

Este desdobramento consolida os **resultados completos de M5** nas duas tarefas de contexto inteiro/compressão documental: a **Classificação de Tipo Fino Funcional** (sobre o checkpoint TAPT de M4 com currículo por pseudo-perplexidade na **RTX 5060 Ti**) e a **Destilação de Resumo Abstrativo Jurídico** com `maritaca-ai/S5-nano` (**LoRA BF16** na **L40**, fusão e quantização GGUF).

---

## 1. Classificação de Tipo Fino Funcional (`taxonomia_v1`, `60` Classes, `secoes.corpo`)

Fontes primárias: [`02_treinar_avaliar_cls_tipo_fino.py`](../../../experimentos/m5_classificacao/tipo_fino/workspace/novos_experimentos/classificacao/tipo_fino/02_treinar_avaliar_cls_tipo_fino.py), [`ordenador_buckets_cls.py`](../../../experimentos/m5_classificacao/tipo_fino/workspace/novos_experimentos/classificacao/tipo_fino/ordenador_buckets_cls.py), [`telemetria_cls.py`](../../../experimentos/m5_classificacao/tipo_fino/workspace/novos_experimentos/classificacao/tipo_fino/telemetria_cls.py) e `relatorio_final_classificacao_tipo_fino.md` (a fonte ficou no repositório de laboratório).

### 1.1 Engenharia de Treino e Desvios Explicados (`DataJud`, `MCR` e `Soup`)
- **Entrada única (`512` tokens, `cabeca_cauda` 50%/50%):** diferente de Segmentação e NER, a classificação toma decisão global sobre `secoes.corpo` com `[CLS]` único. Sob esse teto rígido, a compressão vocabular de `67.212` tokens (`STJ-IRIS` + TAPT) retém mais cláusulas substantivas antes do corte.
- **Rebalanceamento Macro × Micro (`cls_buckets` + `curriculo_ppl_suave`):**
  - *Macro:* `8` shards estratificados (`52,78M` tok treino no `stjiris`, `-4,14%` vs. `desotimizado`); Época 1 ordena *easy → hard* por `rank_ppl_intraclasse` garantindo `60/60` classes já no 1º decil (`ppl_med 1,5132 → 6,3828`); Épocas `2..4` dispersam `240` estratos (`60 classes × 4 quartis de PPL`) uniformemente.
  - *Micro:* *Mega-Batch Length Bucketing* (`BatchSamplerOrdenadoPorEpoca`, janela `64 × batch`, *dynamic padding* múltiplo de `8`) entrega **`97,59%` de economia de `[PAD]`**; otimizador com **LLRD (`0,95`)** e pós-calibração via **Logit Adjustment ($\tau^* = 0,25$)**.
- **Decisões de protocolo vs. esboço de `25/11`:**
  1. A antiga classificação de objetivo via DataJud foi formalmente abortada por não atingir o piso de `150.000` docs, dando lugar à `taxonomia_v1` funcional de `60` classes (`248.641` docs / `90.338` processos).
  2. A camada **MCR** separada não foi instanciada como módulo independente; a separação de fronteiras finas foi resolvida no espaço latente pela cadeia `DAPT + TAPT (secoes.corpo) + currículo PPL + LLRD`.
  3. **Model Soup** não foi aplicado após a bateria: `stjiris_tapt` em `seed = 42` superou diretamente o limiar prático ($\Delta > 0,50\text{ pp}$).

### 1.2 Escada de Sondagens e Placar do Duelo Completo (`198.755` treino / `24.851` teste cego, RTX 5060 Ti)
- **Sondagem 1 (`smoke_5060`, `15k × 1` ép., `235` passos):** `stjiris_tapt` liderou com **`F1-Macro = 0,3983`** (`0,5139` c/ LA) contra `stjiris_dapt` (`0,3920`), `bertimbau_dapt` (`0,3778`) e `stjiris_desotimizado` (`0,3479`, **`+5,04 pp`**).
- **Sondagem XL (`smoke_xl_duelo_5060`, `40k × 2` ép.):** desligar `gradient_checkpointing` com `--auto-batch-vram` acelerou o throughput em **`+39,0%`** (`37,69 → 52,40 docs/s`, `14,44 GiB` VRAM), com empate técnico na média Val+Teste (`0,7194–0,7240`, `stjiris_tapt` líder em Val `0,7334`).

| Dimensão / Métrica (`Teste Cego n = 24.851`) | `stjiris_tapt` (`67,2k`, `4` ép.) | `stjiris_desotimizado` (`29,8k`, `3` ép.) | Diferença (`tapt − desot`) |
| --- | ---: | ---: | --- |
| **Vocabulário / Parâmetros** | `67.212` · `372,8M` (`1.429 MB`) | **`29.794`** · **`334,5M`** (`1.276 MB`) | `-38,3M` params no `desot` |
| **OOV `[UNK]` no teste** | `0,298%` | **`0,130%`** | Subtokens menores reduzem `[UNK]` |
| **Validação (`n=24.845`) — `F1-Macro` (melhor / ep 3.0)** | **`0,8227`** *(`0,8223`)* | `0,8134` | **`+0,93 pp`** *(`+0,89 pp` pareado na ép. 3)* |
| **Teste (`n=24.851`) — `F1-Macro`** ★ | **`0,8115`** | `0,8051` | **`+0,64 pp`** *($\Delta > 0,005$)* |
| **Teste — `F1-Macro` (+Logit Adj. `τ*=0,25`)** | **`0,8104`** | `0,8056` | **`+0,48 pp`** |
| **Teste — `F1-Weighted` / `Accuracy` / `Top-3`** | **`0,8396` / `0,8409` / `0,9575`** | `0,8337` / `0,8350` / `0,9556` | **`+0,59` / `+0,59` / `+0,19 pp`** |
| **Teste — `PR-AUC` / `ROC-AUC` macro** | **`0,8617`** / `0,9851` | `0,8574` / **`0,9857`** | `+0,43 pp` / `-0,06 pp` |
| **Teste — `ECE` (sem LA / com LA) / `NLL`** | `0,0327` / `0,0283` / **`0,5757`** | **`0,0294` / `0,0238`** / `0,5811` | Melhor NLL no `tapt` (`-0,0054`) |
| **Teste — `md5_visto` / `md5_inedito` F1** | **`0,8618` / `0,7213`** | `0,8482` / `0,7171` | **`+1,36 pp` / `+0,42 pp`** |
| **Teste — Origem `cabeca` / `cauda_reconvergida`** | **`0,8594` / `0,6905`** | `0,8538` / `0,6753` | **`+0,56 pp` / `+1,52 pp`** |
| **Teste — `completo_ate_512` / `truncado_cabeca_cauda`** | **`0,7862` / `0,7004`** | `0,7819` / `0,6489` | **`+0,43 pp` / `+5,15 pp`** *(decisivo)* |
| **Teste — Vitórias por classe (`60`) / Classes `F1 = 0`** | **`45`** / **`0`** | `14` *(1 emp.)* / **`0`** | **`+31` vitórias**, zero classes mortas |
| **Throughput / VRAM / Latência `bs=1 p50`** | **`53,24 docs/s`** · `14,44 GiB` · `13,08 ms` | `51,65 docs/s` · **`13,87 GiB`** · `13,07 ms` | **`+3,08%` mais rápido**, `~13,1 ms/peça` |

O campeão **[`stjiris_tapt`](../../../estatisticas/m5_classificacao/tipo_fino/treino_completo_5060/stjiris_tapt/)** comprova empiricamente a hipótese central sob orçamento rígido de `512` tokens: a expansão vocabular + DAPT + TAPT (`secoes.corpo` + `cabeca_cauda`) entrega **`+5,15 pp`** nas peças longas truncadas, **`+1,52 pp`** na cauda reconvergida e **`+0,64 pp` global** no teste cego completo.

> **Aprofundamento e Notebook Colab Classificação:** Para detalhamento da Pseudo-Perplexidade (`k=4`, `121.735` MD5s), rampa decil-a-decil do `curriculo_ppl_suave` (`D01 → D10`), economia de `97,59%` no *Mega-Batch Length Bucketing*, duelo `45 × 14` nas 60 classes, box plots e figuras 300 DPI em `figuras_cls/`, consulte **[06_analise_profunda_classificacao_ppl_tapt_e_60_classes.md](06_analise_profunda_classificacao_ppl_tapt_e_60_classes.md)** e execute **[analise_classificacao_finetune_colab.ipynb](../notebooks/analise_classificacao_finetune_colab.ipynb)**.

---

## 2. Resumo Abstrativo Jurídico (`RES-01`..`RES-05`, Destilação `S5-nano` LoRA BF16)

Fontes primárias: [`02_pisos_resumo.py`](../../../experimentos/m5_resumo/destilacao/workspace/novos_experimentos/resumo/destilacao/02_pisos_resumo.py), [`03_treinar_avaliar_s5_nano.py`](../../../experimentos/m5_resumo/destilacao/workspace/novos_experimentos/resumo/destilacao/03_treinar_avaliar_s5_nano.py), [`05_comparar_resumos.py`](../../../experimentos/m5_resumo/destilacao/workspace/novos_experimentos/resumo/destilacao/05_comparar_resumos.py), [`telemetria_resumo.py`](../../../experimentos/m5_resumo/destilacao/workspace/novos_experimentos/resumo/destilacao/telemetria_resumo.py) e [`comparativo.json`](../../../estatisticas/m5_resumo/destilacao/finetune/comparativo_final/comparativo.json).

### 2.1 Evolução Arquitetural (`Qwen2.5-1.5B` QLoRA → `maritaca-ai/S5-nano` LoRA BF16)
- O memorial inicial previa QLoRA 4-bit sobre `Qwen2.5-1.5B-Instruct` (`02_finetune_qwen_1_5b.py`) e também cogitou `S5-nano` no ramo causal M3 (`RES-04` permanece como ablação comparativa opcional não executada no pacote final). Na execução efetiva de M5, o aluno consolidado foi o **`maritaca-ai/S5-nano`** (base `Qwen3.5-4B` híbrida Attention + Gated DeltaNet pré-treinada para português/direito), treinado em **BF16 puro (`sem QLoRA 4-bit`)**:
  - **LoRA seletivo text-only (`res_03_s5_lora_bf16_30k`):** `r = 32`, `lora_alpha = 64`, `lora_dropout = 0,05` (`use_dora = false`), aplicado em **`248` camadas** das **12 projeções textuais** (`q/k/v/o_proj`, `gate/up/down_proj`, `in_proj_qkv/z/a/b`, `out_proj`), com **torre de visão congelada na CPU**, **`embed_tokens` e `lm_head` congelados** e fora do LoRA;
  - **Contrato anti-vazamento e anti-OOM:** `ZERO packing` multi-documento (`1` peça/sequência com *bucketing* por tamanho e truncamento *Head+Tail* até `4.096` tokens), perda mascarada (`-100`) sobre prompt, corpo e bloco `<think>\n\n</think>\n\n`, e cálculo de perda fatiado em blocos para evitar pico `fp32` nos `248.320` logits.
- **Execução (`RES-03`, [`relatorio_treino.json`](../../../estatisticas/m5_resumo/destilacao/finetune/res_03_s5_lora_bf16_30k/relatorio_treino.json)):** `30.000` documentos de treino (`1.000` val), `1` época (`938` passos), **`58.631,83 s` (`16,29 h`)**, pico **`38,32 GiB` (`39.235,55 MB`) VRAM** alocada (`43,85 GiB` reservada na L40S), `eval_loss = 0,2134`, `score_selecao = 0,7696`, seguido por **fusão BF16** ([`res_03_s5_fundido_bf16/`](../../../estatisticas/m5_resumo/destilacao/finetune/res_03_s5_fundido_bf16/relatorio_fusao.json), `tie_word_embeddings_pos_fusao = true`) e exportação em **GGUF** (`s5-nano-pje-resumo-bf16.gguf` `7,85 GiB` e **`s5-nano-pje-resumo-Q4_K_M.gguf` `2,55 GiB`**).

### 2.2 Comparativo Pareado Oficial `RES-05` (`N = 2.500` documentos comuns do teste cego, em `BF16`)

| Sistema (`RES-05`, `N = 2.500`) | `ROUGE-1` | `ROUGE-2` | `ROUGE-L` | `Cosseno TF-IDF` | `Ancoragem Num.` | `Alucinação Num.` | `Dispositivo Acc` (`F1`) | `Parágrafo Único` | `Vazamento <think>` | `Corte Abrupto` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`RES-01` Piso Extrativo (`Head+Tail`)** | `0,3801` | `0,1753` | `0,2674` | `0,2100` | **`1,0000`** | **`0,0000`** | `0,2300` (`0,3004`) | `1,0000` | `0,0000` | `0,3956` |
| **`RES-02` `S5-nano` Zero-Shot** | `0,5880` | `0,3763` | `0,4410` | `0,4032` | `0,9743` | `0,0257` | `0,4231` (`0,4955`) | `1,0000` | `0,0000` | `0,2928` |
| **`RES-03` `s5_lora_30k` (Destilado)** | **`0,7607`** | **`0,6127`** | **`0,6866`** | **`0,6073`** | `0,9841` | `0,0159` | **`0,8954`** (**`0,9042`**) | **`1,0000`** | **`0,0000`** | **`0,0592`** |

- **Significância estatística (*Bootstrap* pareado, `1.000` reamostragens vs. `extrativo`):**
  - `s5_lora_30k` vs. `extrativo`: **$\Delta\text{ROUGE-L} = +0{,}4192$** (`IC 95% [+0,4123, +0,4261]`, **`p = 0,0000`**); $\Delta\text{ROUGE-L}$ sobre `s5_zeroshot` = **`+0,2456`**; `Dispositivo Acc` salta de `23,00% → 89,54%` (preservando corretamente se o pedido foi procedente, improcedente, deferido ou indeferido), `corte_abrupto` despenca de `39,56% → 5,92%`, e `alucinação_numérica` cai de `2,57%` (zero-shot) para **`1,59%`** com `98,41%` de ancoragem.
- **Eficiência operacional (`s5_lora_30k` em `RES-03` eval `n = 2.500`):** `len_chars_pred = 323,7` (vs. `339,4` ref.), `0,0%` *markdown*, `0,0%` repetição de trigrama, `62,94 tok/s` (`0,63 docs/s`, latência `p50 = 1.656,3 ms` em BF16 sem quantização), pronto para inferência acelerada em `vLLM FP8` ou `llama.cpp` com o artefato **`s5-nano-pje-resumo-Q4_K_M.gguf` (`2,55 GiB`)**.

> **Aprofundamento e Notebook Colab Resumo:** Para detalhamento da destilação *black-box Teacher–Student* em LoRA BF16 (`1,54%` treinável em `30k` docs), otimização de *smokes* (`b2 → b4 OOM → b4+GC` `2,98×` mais rápido), fusão `W' = W₀ + (α/r)BA`, quantização `GGUF Q4_K_M` (`32,54%` = `~1/3` do BF16), box plots por tipo documental e figuras 300 DPI em `figuras_resumo/`, consulte **[05_analise_profunda_resumo_destilacao_lora_fusao_e_gguf.md](05_analise_profunda_resumo_destilacao_lora_fusao_e_gguf.md)** e execute **[analise_resumo_finetune_colab.ipynb](../notebooks/analise_resumo_finetune_colab.ipynb)**.
