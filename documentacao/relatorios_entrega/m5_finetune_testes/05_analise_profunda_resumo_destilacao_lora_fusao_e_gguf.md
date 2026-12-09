# M5.5 — Análise Profunda de Resumo Abstrativo (`RES-01`..`RES-05`): Destilação *Black-Box Teacher–Student*, LoRA BF16 (`30k`), Fusão e Quantização `GGUF Q4_K_M`

Este documento aprofunda a frente **Resumo Abstrativo Jurídico** do módulo **M5 (`Fine-Tuning e Testes`)**, consolidando a curadoria `CNJ-20` ([`dataset_cnj20/relatorio_curadoria.json`](../../../resumo_experimentos/resumo/dataset_cnj20/relatorio_curadoria.json)), a otimização de *smokes* (`res_03_smoke_s5_lora`, `res_03_smoke_fast_b4`, `res_03_smoke_fast_b4_gc`), o treino completo de `30.000` documentos ([`res_03_s5_lora_bf16_30k/`](../../../resumo_experimentos/resumo/finetune/res_03_s5_lora_bf16_30k/)), a fusão definitiva dos pesos ([`res_03_s5_fundido_bf16/`](../../../resumo_experimentos/resumo/finetune/res_03_s5_fundido_bf16/)), os artefatos `GGUF` (`BF16` e `Q4_K_M`) e a avaliação cega pareada [`RES-05` (`N = 2.500`)](../../../resumo_experimentos/resumo/finetune/comparativo_final/comparativo.json).

Para execução interativa no Google Colab com tabelas `pandas`, curvas de treino, análise de box plots por tipo documental e reprodução de todos os gráficos, utilize o notebook autocontido [`analise_resumo_finetune_colab.ipynb`](analise_resumo_finetune_colab.ipynb).

---

## 1. Destilação *Black-Box Teacher–Student* em Regime Fechado com *Low-Rank Adaptation* (`LoRA`)

```mermaid
flowchart LR
    T["Professor Black-Box\nDeepSeek-V4-Flash-0731\n107.183 resumos (no reasoning)"] -->|"Curadoria CNJ-20 (SHA-1)\n93.120 pares | 61.605 CNJ-20"| D["Split 80/10/10 Disjunto\nTreino 30.000 amostrados\nVal 1.000 | Teste 2.500"]
    D -->|"LoRA BF16 Text-Only (r=32)\n248 projecoes = 1,54% (64,9M)\nVisao CPU + Tie Emb. congelado"| S["Aluno Hibrido S5-nano (4,21B)\n24 Gated DeltaNet + 8 Full Attn\nL40S 16,29h | 938 passos"]
    S -->|"Fusao W' = W0 + (alpha/r)BA\nmerge_and_unload(safe_merge)"| F["res_03_s5_fundido_bf16\n7,83 GiB (BF16 Safetensors)\ntie_word_embeddings = true"]
    F -->|"llama.cpp GGUF v3 (378 tens.)\nQuantizacao mista 4-bit"| Q["s5-nano-pje-resumo-Q4_K_M.gguf\n2,55 GiB (32,54% = ~1/3)\nFator 3,073x menor em disco"]
```

### 1.1 Fundamento da Destilação *Black-Box Teacher–Student* (Sequence-Level KD)
Ao contrário de técnicas *white-box* baseadas em divergência KL de distribuições *softmax* internas (impossíveis quando o professor é proprietário ou acessado por API externa, além do descasamento de vocabulários), o pipeline implementa **Destilação em Nível de Sequência (*Sequence-Level Knowledge Distillation*, Kim & Rush, 2016)** em regime **black-box fechado**:
- **Professor *Black-Box*:** `deepseek-ai/DeepSeek-V4-Flash-0731` via API Runcrate (`--reasoning-effort none`, conforme [`00_proemio_obtencao_rotulos_4_trilhas.md`](00_proemio_obtencao_rotulos_4_trilhas.md)), gerando `107.183` rascunhos de ementas de parágrafo único.
- **Curadoria Estrita (`relatorio_curadoria.json`):** filtragem determinística descartando corpos `< 200` chars (`11.108`), duplicatas exatas (`2.834`), resumos $\ge$ corpo (`119`) e `< 40` chars (`2`), retendo **`93.120` pares (`86,88%`)** de `61.605` processos únicos **`CNJ-20`** (`74.438` treino / `9.359` validação / `9.323` teste, com `0` interseções entre splits e média de `12.306–12.418` caracteres de corpo vs. `338–340` caracteres de resumo alvo).

### 1.2 Contrato Arquitetural do Aluno `maritaca-ai/S5-nano` e LoRA Seletivo BF16
Em vez de usar `QLoRA 4-bit` durante o ajuste fino (que introduz ruído de quantização nos gradientes e latência extra de dequantização em cada passo), [`03_treinar_avaliar_s5_nano.py`](../../../novos_experimentos/resumo/destilacao/03_treinar_avaliar_s5_nano.py) adota **LoRA em `bfloat16` nativo sobre a arquitetura híbrida `S5-nano` (`Qwen3.5-4B`)**:
- **Espaço de hipóteses de baixo posto (`LoRA r=32, α=64`):** de **`4.205.751.296` parâmetros totais (`4,21B`)**, apenas **`64.929.792` parâmetros (`1,54%`)** em `496` tensores (`247,75 MiB` em `FP32`) são atualizados — exclusivamente nas **`248` camadas lineares das `12` projeções textuais** (`q/k/v/o_proj`, `gate/up/down_proj`, `in_proj_qkv/z/a/b`, `out_proj` distribuídas nas `24` camadas `Gated DeltaNet` + `8` camadas `Full Attention`).
- **Regime fechado e preservação do conhecimento pré-treino:**
  1. **`embed_tokens` e `lm_head` congelados e amarrados (`tie_word_embeddings = true`):** protege integralmente o vocabulário jurídico/português de `248.320` tokens contra *catastrophic forgetting*.
  2. **Torre de visão congelada na CPU (`visao_params_cpu = 0` na GPU):** evita desperdício de VRAM em tarefa puramente textual.
  3. **`ZERO packing` multi-documento + *Head+Tail* (`35%` início / `65%` final até `4.096` tokens):** cada exemplo ocupa sua própria sequência sem contaminação cruzada de contexto (`1` peça/sequência) e preserva simultaneamente a petição/relatório inicial (`35%`) e o dispositivo final (`65%`).
  4. **Mascaramento `-100` e perda em blocos (`bloco = 256`):** a `CrossEntropyLoss` ignora prompt, corpo e `<think>\n\n</think>\n\n`, fatiando a projeção sobre `248.320` logits para evitar pico de memória `FP32`.
  5. **Critério composto de seleção de checkpoint:** `_score_selecao = 0,7 · ROUGE-L + 0,3 · ancoragem_precisao_com_nums`, impedindo que maior fluência textual sacrifique fidelidade a valores, datas e processos.

---

## 2. Engenharia de *Smokes* (`b=2` → `b=4` [OOM] → `b=4+GC`) e Treino Final `30k`

Antes de comprometer `16+ horas` da `NVIDIA L40S (45.457,6 MB VRAM)`, três sondagens rápidas de `1.000` documentos calibraram o uso de memória e vazão:

![Engenharia de Smokes b2 para b4+GC e Previsibilidade 30x](figuras_resumo/04_engenharia_smokes_b2_b4_gc_e_escala_30x_resumo.png)

| Corrida (`RES-03`, `maritaca-ai/S5-nano`) | `n_train` / `n_val` | `batch` × `accum` (Efetivo) | Gradient Ckpt (`GC`) | Passos | Duração (`s` / `min–h`) | VRAM Pico (`MB` / `GiB`) | `eval_loss` ↓ | `score_selecao` ↑ | `ROUGE-L` (Val / Teste) | Status / Achado |
| :--- | :---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: | :---: | :--- |
| **`res_03_smoke_s5_lora`** | `1.000` / `200` | `2 × 16` (`32`) | Sim | `32` | `7.200,79 s` (`120,0 min`) | `24.278,95` (`23,71`) | `0,2898` | `0,7435` | `0,6495` / `0,6490` *(n=100)* | Estável, porém sub-utilizou VRAM (`53%`) |
| **`res_03_smoke_fast_b4`** | `1.000` / `200` | `4 × 8` (`32`) | **Não** | — | *Abortado* | `> 45.457,6` (**OOM**) | — | — | — | Falhou sem salvar checkpoints (`44,39 GiB` estourados) |
| **`res_03_smoke_fast_b4_gc`** | `1.000` / `200` | `4 × 8` (`32`) | **Sim** | `32` | **`2.416,34 s` (`40,27 min`)** | `39.133,30` (`38,22`) | `0,2866` | `0,7532` | `0,6633` / — | **`2,98×` mais rápido** mantido idêntico `accum*bs=32` |
| **`res_03_s5_lora_bf16_30k`** *(Final)* | **`30.000` / `1.000`** | `4 × 8` (`32`) | **Sim** | **`938`** | **`58.631,83 s` (`16,29 h`)** | **`39.235,55` (`38,32`)** | **`0,2134`** | **`0,7696`** | **`0,6818`** / **`0,6866`** *(N=2.500)* | **Invariância de VRAM (`+0,10 GiB` em `30×` dados)** |

![Curvas de Treinamento LoRA BF16 em 30.000 Documentos](figuras_resumo/03_destilacao_lora_curvas_treino_30k_resumo.png)

- **Convergência limpa no `30k` (`938` passos, `2,50 × 10^18` FLOs):** o *train loss* cai de `0,2917` (passo `50`) para `0,2078` (passo `900`), o *eval loss* cai continuamente entre a metade e o fim da época (`0,2226` no passo `469` → **`0,2134`** no passo `938`), com norma L2 de gradiente estável (`0,435–0,594`) sob decaimento cosseno do *learning rate* (`5e-5 → 2,1e-7`).
- **Ganho claro sobre os *Smokes*:** ao escalar de `1.000` para `30.000` documentos, o `eval_loss` cai **`-25,5%`** (`0,2866 → 0,2134`), `score_selecao` sobe de `0,7532` para **`0,7696`** e a validação generativa (`n = 300`) atinge `ROUGE-L = 0,6818`, `Ancoragem = 97,45%` e `Dispositivo = 90,07%`.

---

## 3. Fusão Algébrica (`res_03_s5_fundido_bf16`) e Quantização 4-Bit `GGUF Q4_K_M` (`1/3` do Tamanho)

![Fusão Algébrica BF16 e Quantização GGUF Q4_K_M](figuras_resumo/05_fusao_bf16_e_quantizacao_gguf_q4km_resumo.png)

### 3.1 Fusão Permanente do Adaptador (`_fundir_modelo` → `res_03_s5_fundido_bf16`)
Terminado o ajuste fino, o adaptador `melhor_adaptador` (`checkpoint-938`) deixa de depender de multiplicação extra em tempo de inferência ao ser reabsorvido nos pesos originais da base (`peft_mod.merge_and_unload(safe_merge=True)`):
$$W' = W_0 + \frac{\alpha}{r} B A = W_0 + 2 \cdot B A$$
Conforme [`relatorio_fusao.json`](../../../resumo_experimentos/resumo/finetune/res_03_s5_fundido_bf16/relatorio_fusao.json) e a auditoria binária direta dos cabeçalhos `safetensors`:
- **`tie_word_embeddings_pos_fusao: true`** — garante que nenhuma cópia espúria desamarrou a matriz de embeddings e a cabeça de saída (`4.205.751.296` parâmetros únicos em `426` tensores `BF16`, zero *overhead* paramétrico pós-fusão).
- O modelo fundido [`model.safetensors`](../../../resumo_experimentos/resumo/finetune/res_03_s5_fundido_bf16/model.safetensors) ocupa **`8.411.558.400 B` (`7,8339 GiB`)** em disco, pronto para exportação `llama.cpp` sem dependência do pacote `peft`.

### 3.2 Exportação GGUF v3 e Quantização Mista 4-Bit (`s5-nano-pje-resumo-Q4_K_M.gguf`)
A partir de `res_03_s5_fundido_bf16/`, o modelo foi convertido para `GGUF` versão `3` (`378` tensores, `42` entradas KV) e comprimido via quantização em blocos **`Q4_K_M` (`4-bit K-Quant Medium`)**:

| Estágio / Artefato Auditado no Disco | Formato / Precisão | Tensores | Parâmetros Totais (`Treináveis`) | Tamanho Exato (Bytes) | Tamanho (`GiB`) | Razão vs. `GGUF BF16` |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: |
| [`melhor_adaptador/adapter_model.safetensors`](../../../resumo_experimentos/resumo/finetune/res_03_s5_lora_bf16_30k/melhor_adaptador/adapter_model.safetensors) | Safetensors `FP32` | `496` | `64.929.792` (`1,54%`) | `259.787.008` | `0,2419` (`247,7 MiB`) | `3,08%` |
| [`res_03_s5_fundido_bf16/model.safetensors`](../../../resumo_experimentos/resumo/finetune/res_03_s5_fundido_bf16/model.safetensors) | Safetensors `BF16` | `426` | `4.205.751.296` (`100%`) | `8.411.558.400` | `7,8339` | `99,85%` |
| [`s5-nano-pje-resumo-bf16.gguf`](../../../resumo_experimentos/resumo/finetune/s5-nano-pje-resumo-bf16.gguf) | `GGUF v3` `BF16` | `378` | `4.205.751.296` (`100%`) | `8.424.390.656` | `7,8458` | `100,00%` |
| **[`s5-nano-pje-resumo-Q4_K_M.gguf`](../../../resumo_experimentos/resumo/finetune/s5-nano-pje-resumo-Q4_K_M.gguf)** | **`GGUF v3` `Q4_K_M` (4-bit)** | **`378`** | **`4.205.751.296`** | **`2.741.241.856`** | **`2,5530`** | **`32,54%` (`-67,46%`, fator `3,073×` ≈ `1/3`)** |

**Base arquitetural da compressão mista `Q4_K_M` (`1/3` do tamanho) e limitação de avaliação:**
- O método `Q4_K_M` não aplica quantização uniforme bruta em `4 bits` sobre toda a rede: ele preserva tensores de normalização (`RMSNorm`), vieses e projeções críticas (`attention.wv` / `feed_forward.w2` em camadas selecionadas) em **`6 bits` (`Q6_K`) / `FP16`/`FP32`** enquanto comprime blocos densos em super-blocos de 256 pesos com escalas sub-bloco de `4 bits`, reduzindo a pegada em disco de `7,85 GiB` para **`2,55 GiB` (`1/3,07` do tamanho)**.
- Em infraestrutura real (ex.: **RTX 5060 Ti 16 GiB**, onde o modelo em `BF16` exigia `16,65 GiB` só para alocar pesos + `22,48 GiB` de pico no eval HF — inviabilizando rodar junto aos classificadores/encoders), o artefato `Q4_K_M` de **`2,55 GiB`** viabiliza co-alocação confortável na mesma GPU com o pipeline completo de M6 (`seg_stjiris` + `ner_stjiris` + `stjiris_tapt` + `s5-nano Q4_K_M`).
- **Contrato de paridade e limitação pendente:** [`06_inferencia_resumo_s5.py`](../../../novos_experimentos/resumo/destilacao/06_inferencia_resumo_s5.py) implementa o modo `--backend openai --comparar-predicoes predicoes.jsonl` para verificar *exact match* e `ROUGE-1/L` de qualquer servidor `llama-server`/`vLLM` contra o gabarito `BF16`. Contudo, o comparativo pareado `RES-05` (`N = 2.500`) em `comparativo.json` foi aferido exclusivamente sobre o modelo **`30k` em `BF16`**. Em produção M6 (`44.298` docs), o servidor `Q4_K_M` produziu `0` resumos vazios e `0` vazamentos `<think>`, porém registrou **`383` resumos (`0,86%`) sem pontuação terminal (`.!?`)** (incluindo truncamento pontual de datas); a reavaliação pareada `N = 2.500` comparando diretamente `Q4_K_M` contra `BF16` permanece como verificação complementar pendente.

---

## 4. Comparativo Oficial `RES-05` (`N = 2.500`), Box Plots, Bootstrap e Top-8 Tipos

![Piso Extrativo vs Zero-Shot vs Smoke vs 30k](figuras_resumo/01_piso_zeroshot_smoke_vs_30k_resumo.png)

### 4.1 Placar Consolidado e Teste de Significância por *Bootstrap* Pareado

| Sistema | Universo (`Docs`) | `ROUGE-1` | `ROUGE-2` | `ROUGE-L` ★ | `Cosseno TF-IDF` | `Ancoragem Num.` | `Alucinação Num.` ↓ | `Recall Num. Ref.` | `Dispositivo Acc` (`F1`) ★ | `Corte Abrupto` ↓ | Chars Médios (`Ref = 339,4`) |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`RES-01` Piso Extrativo (`Head+Tail`)** | `2.500` comuns | `0,3801` | `0,1753` | `0,2674` | `0,2100` | **`1,0000`** | **`0,0000`** | `37,83%` | `0,2300` (`0,3004`) | `39,56%` | `577,8` |
| **`RES-02` `S5-nano` Zero-Shot** | `2.500` comuns | `0,5880` | `0,3763` | `0,4410` | `0,4032` | `0,9743` | `0,0257` | `80,42%` | `0,4231` (`0,4955`) | `29,28%` | `446,2` |
| **`RES-03` Smoke LoRA (`1k × 1`)** | `100` amostra | `0,7339` | `0,5699` | `0,6490` | `0,5884` | `0,9536` | `0,0464` | `84,98%` | `0,8621` (`0,8449`) | **`2,00%`** | `323,8` |
| **`RES-03` `s5_lora_30k` (Campeão)** | `2.500` comuns | **`0,7607`** | **`0,6127`** | **`0,6866`** | **`0,6073`** | `0,9841` | `0,0159` | **`85,37%`** | **`0,8954` (`0,9042`)** | `5,92%` | **`323,7`** |

- **Bootstrap pareado (`1.000` reamostragens, `N = 2.500`):**
  - `s5_lora_30k` vs. `extrativo`: **$\Delta\text{ROUGE-L} = +0,4192$** (`IC 95% [+0,4123, +0,4261]`, **`p = 0,0000`**), $\Delta\text{ROUGE-1} = +0,3806$, $\Delta\text{Cosseno TF-IDF} = +0,3973$, **$\Delta\text{Dispositivo Acc} = +0,6654$** (`+66,54 pp`, `p = 0,0000`).
  - `s5_lora_30k` vs. `s5_zeroshot`: **$\Delta\text{ROUGE-L} = +0,2456$**, com **`Dispositivo Acc` mais que dobrando (`42,31% → 89,54%`)**, `alucinação numérica` caindo **`-38%` (`2,57% → 1,59%`)** e `corte abrupto` caindo **`-80%` (`29,28% → 5,92%`)**.
  - **Vitórias documento a documento (`N = 2.500`):** `s5_lora_30k` supera `extrativo` em **`2.477 / 2.500` (`99,08%`)** dos documentos e supera `s5_zeroshot` em **`2.334 / 2.500` (`93,36%`)** dos documentos (`1` empate, `165` perdas). Higiene perfeita: **`100%` parágrafo único**, **`0%` vazamento `<think>`**, **`0%` markdown** e **`0%` repetição de trigrama**.

### 4.2 Box Plots Globais e por Top-8 Tipos Documentais (`N = 2.500`)

![Box Plots de ROUGE-L Global, Top-8 Tipos e Concisão](figuras_resumo/02_boxplots_rouge_e_tipos_documentais_resumo.png)

![Comparativo Pareado, Bootstrap e Risco Residual](figuras_resumo/06_comparativo_pareado_bootstrap_e_dispositivo_resumo.png)

| Sistema / Tipo Processual (`N = 2.500` comuns) | `Mediana` (`ROUGE-L`) | `Q1` | `Q3` | `IQR` | `Min / Max` | `Mediana Extrativo` → `Zero-Shot` → `LoRA 30k` |
| :--- | ---: | ---: | ---: | ---: | :---: | :--- |
| **Global — `extrativo` (`N = 2.500`)** | `0,2341` | `0,1745` | `0,3404` | `0,1659` | `0,0465 / 0,7343` | Base *Head+Tail* |
| **Global — `s5_zeroshot` (`N = 2.500`)** | `0,4348` | `0,3502` | `0,5217` | `0,1715` | `0,0870 / 0,8600` | Sem ajuste fino |
| **Global — `smoke_lora` (`n = 100`)** | `0,6697` | `0,5648` | `0,7510` | `0,1863` | `0,2373 / 0,9323` | `1.000` docs treino |
| **Global — `s5_lora_30k` (`N = 2.500`)** | **`0,6923`** | **`0,5786`** | **`0,8030`** | `0,2244` | **`0,1653 / 1,0000`** | **`+0,4582` mediana vs. extrativo** |
| **Tipo: `Sentença` (`n = 582`)** | **`0,6854`** | — | — | `0,2356` | — | `0,1983` → `0,4023` → **`0,6854`** |
| **Tipo: `Decisão` (`n = 435`)** | **`0,6667`** | — | — | `0,2252` | — | `0,2400` → `0,4444` → **`0,6667`** |
| **Tipo: `Acórdão` (`n = 382`)** | **`0,6972`** | — | — | `0,2080` | — | `0,1944` → `0,3650` → **`0,6972`** |
| **Tipo: `Despacho` (`n = 347`)** | **`0,7089`** | — | — | `0,2508` | — | `0,3625` → `0,5152` → **`0,7089`** |
| **Tipo: `Ato Ordinatório` (`n = 201`)** | **`0,7573`** | — | — | `0,2257` | — | `0,3568` → `0,5042` → **`0,7573`** |
| **Tipo: `Certidão` (`n = 129`)** | **`0,7368`** | — | — | `0,2194` | — | `0,3774` → `0,4675` → **`0,7368`** |
| **Tipo: `Sentença tipo A` (`n = 120`)** | **`0,6716`** | — | — | `0,1713` | — | `0,2056` → `0,3947` → **`0,6716`** |
| **Tipo: `Termo de Audiência` (`n = 67`)** | **`0,6916`** | — | — | `0,2214` | — | `0,2222` → `0,4959` → **`0,6916`** |

---

## 5. Síntese Técnica para o TCC

A trilha de sumarização comprova que a **destilação *black-box Teacher–Student* em regime fechado (`DeepSeek-V4-Flash-0731 → S5-nano`) via LoRA BF16 (`r=32`, apenas `1,54%` dos pesos em `30.000` peças `CNJ-20`)**, seguida pela **fusão algébrica `tie_word_embeddings = true` (`7,83 GiB`)** e **quantização `GGUF Q4_K_M` (`2,55 GiB`, `32,54%` = `~1/3`)**, entrega um modelo compacto pronto para produção local capaz de preservar o dispositivo jurídico com **`89,54%` de acurácia (`+66,54 pp` sobre o extrativo)**, **`98,41%` de ancoragem numérica** e **`ROUGE-L = 0,6866` (`p = 0,0000`)**, vencendo em **`99,08%` (`2.477 / 2.500`)** das peças avaliadas no teste cego.
