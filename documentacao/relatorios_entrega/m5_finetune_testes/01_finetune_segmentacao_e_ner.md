# Desdobramento 1 — Fine-Tuning de Segmentação Estrutural (`3-Estados Denso`) e NER Jurídico (`BIOES`)

Este desdobramento consolida os **resultados experimentais completos de M5** para os dois micro-modelos baseados em classificação densa de sequência sobre o **DAPT congelado de M3 (`modelo_stj` e `modelo_bert`)** com *sliding window* (`512` tokens, `stride = 64`), confrontados contra o controle pré-expansão (`modelo_stj_desotimizado` `29,8k`), os pisos determinísticos/zero-shot e os estudos de extrapolação `Smoke → Full` na **NVIDIA L40 (`48 GB`)**.

---

## 1. Segmentação Estrutural (`3-Estados Denso` + Viterbi Monotônico $0 \to 1 \to 2$)

Fontes primárias: [`05_treinar_avaliar_segmentacao.py`](../../../experimentos/m5_segmentacao/finetune/workspace/novos_experimentos/segmentacao/finetune/05_treinar_avaliar_segmentacao.py), [`telemetria_segmentacao.py`](../../../experimentos/m5_segmentacao/finetune/workspace/novos_experimentos/segmentacao/finetune/telemetria_segmentacao.py), [`01_baseline_ancoras.py`](../../../experimentos/m5_segmentacao/fronteira/workspace/novos_experimentos/segmentacao/fronteira/01_baseline_ancoras.py) e `relatorio_final_segmentacao_finetune.md` (a fonte ficou no repositório de laboratório).

### 1.1 Formulação, Piso `SEG-01` e Salto Diagnóstico `Smoke v1 → v2`
- **Formulação vencedora:** classificação densa subtoken a subtoken nos 3 estados contíguos `0: CABECALHO`, `1: CORPO`, `2: ASSINATURA`, com reconciliação triangular das janelas (`stride = 64`) e **programação dinâmica Viterbi Monotônica ($0 \to 1 \to 2$)** em tempo $O(T)$, proibindo saltos (`0→2`) e regressões (`1→0`, `2→1`, `2→0`).
- **Superação do piso heurístico `SEG-01` (`n = 25.002` teste):** `01_baseline_ancoras.py` cobriu apenas **`35,30%`** do teste (`8.825 / 25.002`; `16.177` caíram em `fallback`), rendendo **`0,3220`** incondicional em `CORPO ±80` e **`0,1490`** de *match* exato de spans.
- **Extrapolação `Smoke v2 → Full` (`35×` tokens vistos):** os *smokes* (`15k × 1` ép.) previram o tempo líquido da L40 com desvio de **`-1,21%` a `+2,00%`** (`seg_stjiris`: `282,34m` proj. vs. `285,80m` real), invariância de VRAM (`0,0 MB` de variação no `stjiris`) e contração de `92%–98%` no erro p99 e violações pré-Viterbi.

### 1.2 Placar Completo no Teste Cego Integral (`n = 25.002` documentos, `199.996 × 3` ép., L40)

| Dimensão / Métrica | `seg_stjiris` (`SEG-05`) | `seg_bert` (`SEG-06`) | `seg_stjiris_desotimizado` (`SEG-07`) | Leitura / Veredito |
| --- | ---: | ---: | ---: | --- |
| **Vocabulário / Parâmetros** | `67.212` · `371,67M` (`1,43 GB`) | `67.030` · `371,48M` (`1,42 GB`) | **`29.794`** · **`333,35M`** (`1,27 GB`) | `-7,56%` janelas (`-9,83%` tok) no `stjiris` |
| **Tokens Avaliados / `OOV [UNK]`** | **`33,24M`** · `0,1857%` | `34,32M` · `0,2925%` | `36,99M` · **`0,0341%`** | `-3,75M` tokens no `stjiris` vs. `desot` |
| **`CORPO ±80 chars` (Val / Teste)** | `0,99644` / `0,99656` | `0,99648` / `0,99608` | `0,99652` / **`0,99688`** | **Empate McNemar (`p = 0,2912`)** |
| **`ASSINATURA ±80 chars` (`0 chars` = `100%`)** | **`1,00000`** | **`1,00000`** | **`1,00000`** | **`25.002 / 25.002` exatos nos 3** |
| **`CORPO` Exato `0 chars` / `Span Exato F1`** | **`99,0441%` / `0,993627`** | `98,9441%` / `0,992961` | `99,0081%` / `0,993387` | **`seg_stjiris` líder absoluto** *(McNemar `p=0,0314` vs `bert`)* |
| **`IoU Macro` / `Macro F1 Token`** | `0,998824` / `0,999025` | `0,998801` / `0,998993` | **`0,998929` / `0,999078`** | Empate na 4ª casa |
| **`NLL` / `ECE` / `Brier Score` (Teste)** | `0,00349` / **`0,000435` / `0,001192`** | **`0,00329`** / `0,000437` / `0,001197` | `0,00424` / `0,000454` / `0,001282` | `seg_stjiris` melhor ECE; `desot` degrada NLL na ép. 3 |
| **`ROC-AUC Macro OvR` / `PR-AUC Macro`** | **`0,999951`** / `0,999901` | `0,999933` / **`0,999912`** | `0,999919` / `0,999874` | **`seg_stjiris` lidera ROC** |
| **Violações `argmax` cru → pós-Viterbi** | **`287 → 0`** | `327 → 0` | `308 → 0` | Menor ruído estrutural cru no `stjiris` |
| **Tempo Total L40 / Vazão Inferência** | **`339,94 min`** / **`39,24 docs/s`** | `351,57 min` / `38,55 docs/s` | `372,61 min` / `35,81 docs/s` | **`-8,77%` tempo (`-32,7m`) e `+9,58% docs/s`** |

- **Anatomia residual e seleção (`seg_stjiris`):** `0` erros em `2.125.664` tokens de `ASSINATURA`; dos `78–98` erros `> 80 chars` em `CORPO`, **`56` falham simultaneamente nos três backbones** (teto de ambiguidade em `_termodeaudiencia` e `_certidao`), dispensando a ablação `SEG-08` (*Label Shift*). O modelo selecionado para M6 é **[`seg_stjiris`](../../../estatisticas/m5_segmentacao/finetune/modelos_treinados/seg_stjiris/)**.

> **Aprofundamento e Notebook Colab Segmentação:** Para detalhamento do formato binário `np.memmap`, correção do truncamento nos *buckets* (`v1 old/ → v2`), recorrência do **Viterbi Monotônico ($0 \to 1 \to 2$)**, box plots e figuras 300 DPI em `figuras_seg/`, consulte **[04_analise_profunda_segmentacao_viterbi_buckets_e_ablacoes.md](04_analise_profunda_segmentacao_viterbi_buckets_e_ablacoes.md)** e execute **[analise_segmentacao_finetune_colab.ipynb](../notebooks/analise_segmentacao_finetune_colab.ipynb)**.

---

## 2. NER Jurídico (`BIOES`, `11` Classes, `40` Tags + `ViterbiBIOES`)

Fontes primárias: [`06_treinar_avaliar_ner_bioes.py`](../../../experimentos/m5_ner/finetune/workspace/novos_experimentos/ner/finetune/06_treinar_avaliar_ner_bioes.py), [`telemetria_ner.py`](../../../experimentos/m5_ner/finetune/workspace/novos_experimentos/ner/finetune/telemetria_ner.py) e `relatorio_final_ner_finetune.md` (a fonte ficou no repositório de laboratório).

### 2.1 Superação do Zero-Shot (`0,0000` → `~0,95`), Diagnóstico `fp32+bf16` e Extrapolação (`22,2×`)
- **Zero de papel superado:** contra o **`F1-pje = 0,0000`** das cabeças públicas (`LeNER-large` `recall menção = 0,8398`), o ajuste fino em `BIOES` + matriz de transição **`40 × 40` (`ViterbiBIOES`)** eliminou `100%` das transições inválidas (`5.099–5.895` nos fulls → `0`).
- **Correção numérica de *smoke* (`NER-14`):** o *smoke* inicial em `bf16` puro sofreu *underflow* nos gradientes da cabeça CRF/linear (`f1 = 0,7883`), destravado ao manter **pesos mestres e momentos do AdamW em `fp32` com `autocast bf16`** (`0,8804`).
- **Extrapolação `Smoke → Full` (`22,2×` tokens):** tempo líquido previsto com erro conservador de `+3,73%` a `+4,64%` (`ner_stjiris`: `255,01m` proj. vs. `245,83m` real), VRAM invariante (`21.766,6 → 21.767,9 MB`, $\Delta \le 1,3\text{ MB}$) e contração do *spread* entre backbones de `47%` a `97%`.

### 2.2 Placar Completo no Teste Cego Integral (`n = 28.012` documentos, `109.007 × 3` ép., L40)

| Dimensão / Métrica | `ner_stjiris` (`NER-16`) | `ner_bert` (`NER-15`) | `ner_stjiris_desotimizado` (`NER-17`) | Melhor / Veredito |
| --- | ---: | ---: | ---: | --- |
| **Vocabulário / Parâmetros** | `67.212` · `371,70M` | `67.030` · `371,52M` | **`29.794`** · **`333,39M`** | `-9,07%` janelas (`-10,82%` tok) no `stjiris` |
| **OOV `[UNK]` no teste** | `0,1719%` | `0,2637%` | **`0,0145%`** | Subtokens menores reduzem `[UNK]` |
| **`f1_cauda`** *(métrica primária PJe)* | `0,9486` | `0,9480` | **`0,9506`** | **Empate técnico** ($\Delta = 0,25\text{ pp} < 0,5$) |
| **`strict_micro_f1`** (`P / R`) | `0,9499` (`0,9194 / 0,9825`) | `0,9497` (`0,9175 /` **`0,9843`**) | **`0,9514`** (**`0,9230`** `/ 0,9817`) | **Empate técnico** ($\Delta = 0,17\text{ pp}$) |
| **`strict_macro_f1`** (`11` classes) | `0,9526` | **`0,9531`** | `0,9528` | **Empate técnico** ($\Delta = 0,05\text{ pp}$) |
| **`f1_macro_raros`** (`4` raras) | `0,9575` | **`0,9587`** | `0,9549` | `ner_bert` / `ner_stjiris` (`+0,38 pp` vs `desot`) |
| **Fatia `deduplicado` (`f1_cauda`)** | **`0,9788`** | `0,9784` | `0,9776` | **`ner_stjiris` líder** |
| **`ROC-AUC Macro Ent.` / `ECE`** | **`0,999942`** / `0,00279` | `0,999931` / `0,00268` | `0,999939` / **`0,00196`** | **`ner_stjiris` lidera ROC**; todos `ECE < 0,003` |
| **Violações `argmax` cru → pós-Viterbi** | **`5.099 → 0`** | `5.517 → 0` | `5.895 → 0` | **`ner_stjiris` (`-13,5%` vs `desot`)** |
| **Melhor Checkpoint (`época`)** | `2,5` (`step 25.995`) | `2,5` (`step 26.700`) | `2,0` (*early stop*) | `desot` satura mais cedo |
| **Wall Time L40 / Inferência** | **`312,31 min`** / **`52,13 docs/s`** | `321,59 min` / `51,76 docs/s` | `345,59 min` / `48,49 docs/s` | **`-9,63%` tempo (`-33,3m`) e `+7,51% docs/s`** |

### 2.3 Desempenho por Entidade no Campeão `ner_stjiris` (`n = 28.012` teste cego)

| Entidade (`11` classes) | Suporte Spans | `F1` (`ner_stjiris`) | `PR-AUC` | `Boundary Error` |
| --- | ---: | ---: | ---: | ---: |
| `MAGISTRADO` ★ *(cauda primária)* | `27.555` | **`1,0000`** | `1,0000` | `0,00%` |
| `NUMERO_PROCESSO` | `28.012` | **`1,0000`** | `1,0000` | `0,00%` |
| `PRAZO` *(rara)* | `8.247` | `0,9869` | `0,9964` | `0,01%` |
| `ORGAO_JULGADOR` *(rara)* | `5.111` | `0,9778` | `0,9954` | `0,43%` |
| `DATA_HORA` | `18.768` | `0,9549` | `0,9955` | `0,00%` |
| `TERCEIRO` *(rara)* | `5.081` | **`0,9360`** | `0,9737` | `0,06%` |
| `VALOR_CAUSA` *(rara)* | `2.583` | `0,9293` | **`0,9877`** | `0,15%` |
| `ADVOGADO` ★ *(cauda primária)* | `30.546` | `0,9270` | `0,9820` | `0,01%` |
| `POLO_PASSIVO` | `25.555` | `0,9243` | `0,9793` | `0,05%` |
| `OAB` | `29.619` | `0,9240` | `0,9798` | `0,00%` |
| `POLO_ATIVO` ★ *(cauda primária)* | `28.755` | `0,9189` | `0,9791` | `0,04%` |

Assim como na Segmentação, o *sliding window* `stride = 64` anulou qualquer penalidade em peças longas (`> 512` tokens: `0,9556`), levando à seleção inequívoca de **[`ner_stjiris`](../../../estatisticas/m5_ner/finetune/modelos_treinados/ner_stjiris/)** pela liderança em eficiência (`-9,63%` tempo L40, `+7,51% docs/s`), menor ruído sintático (`-13,5%`) e melhor generalização em peças deduplicadas (`0,9788`).

> **Aprofundamento e Notebook Colab NER:** Para análise granular completa incluindo os baselines zero-shot (`NER-10` `legal-BERT-NER`, `NER-11` `LeNER-base`, `NER-01` `LeNER-large`), pares `Smoke ↔ Full`, box plots em `11` entidades / `8` fatias / vazão e figuras 300 DPI em `figuras_ner/`, consulte **[03_analise_profunda_ner_finetune_ablacoes_e_smokes.md](03_analise_profunda_ner_finetune_ablacoes_e_smokes.md)** e execute **[analise_ner_finetune_colab.ipynb](../notebooks/analise_ner_finetune_colab.ipynb)**.
