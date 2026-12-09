# Cruzamento Comparativo: Sondagem Zero-Shot (M1) × Modelos Treinados de NER (`ner_stjiris` e Ablação)

Este relatório cruza os resultados da **sondagem zero-shot de NER** produzida no Milestone 1 — corrida completa `E1` sobre `198.048` documentos (`RELATORIO_PERFORMANCE_NER.md`) e proêmio `BIOES` (`NER-10`/`NER-11`) sobre `27.932` documentos (`01_zeroshot_e_arquitetura_treino.md`) — contra os modelos supervisionados treinados em [`resumo_experimentos/ner/finetune/modelos_treinados/`](../../../resumo_experimentos/ner/finetune/modelos_treinados/ner_stjiris/resumo_treino_ner.json) (`relatorio_avaliacao_test.json`, `relatorio_avaliacao_test.md`, `relatorio_avaliacao_validation.md` e `resumo_treino_ner.json`), com destaque para o modelo selecionado **`ner_stjiris`** (`STJ-IRIS + DAPT + vocabulário 67.212`).

> **Nota de Protocolo e Separação de Universos (`00_protocolo.md`):** os três estágios comparados abaixo operam em **universos e partições distintos** e não devem ser misturados como se fossem o mesmo conjunto de avaliação *(nota: todos os rótulos de referência são pseudo-rótulos `silver` determinísticos Base64 + regex sem anotação humana em escala)*:
> 1. **Sondagem Zero-Shot `E1` Full (M1):** `198.048` documentos e `1.725.971` entidades *silver* em `DIR_VALIDA_CONSOLIDADO` (sem `OAB`, `MAGISTRADO` separado ou `VALOR_CAUSA`).
> 2. **Proêmio Zero-Shot `BIOES` (`NER-10` / `NER-11`):** `27.932` documentos e `211.141` *spans* *silver* em `base_test`/recorte `BIOES` (`11` classes PJe).
> 3. **Fine-Tuning Supervisionado `bioes_cnj20` (Smokes & Full L40 — M5):** teste cego disjunto por processo (`CNJ-20`, *zero leakage*) de **`28.012` documentos** e **`209.832` *spans*** nas `11` classes PJe (`40` tags `BIOES` + decodificação `ViterbiBIOES`), após treino em `109.007` documentos (`15.000` nos *smokes*).

```mermaid
flowchart LR
    ZS1["Sondagem E1 Full (198.048 docs): LeNER-large R_mencao=0,8398, F1-PJe=0,0000"] --> IND["Indícios da Sondagem: Encoder Large (24 cam.) + Vocab Jurídico + DAPT + SFT BIOES"]
    ZS2["Proêmio BIOES NER-10/11 (27.932 docs): F1_papel=0,0000, 41,55% spans invisíveis"] --> IND
    IND --> SMK["Smoke L40 (15k x 1 ep -> teste 28.012): smoke_stjiris f1_cauda=0,8951"]
    SMK --> FULL["Full L40 (109.007 x 3 ep -> teste 28.012): ner_stjiris f1_cauda=0,9486, strict_macro=0,9526"]
```

---

## 1. Quadro Mestre: Sondagem Zero-Shot × Bateria Smoke × Fine-Tuning Full

| Estágio / Experimento | Modelo / Backbone | Camadas / Vocab | Universo Avaliado | Modo / Métrica Principal | `F1` Menção / Cauda | `Precision` (Strict / Menção) | `Recall` (Strict / Menção) | `F1-PJe` / `Strict Macro` | `ECE` | Velocidade / Custo |
|---|---|---|---|---|---:|---:|---:|---:|---:|---|
| **Sondagem E1 (M1)** | `LeNER-base` | 12 / `29.794` | `198.048` (`1.725.971` silver) | Overlap / Exact (LeNER) | `0,4171` / `0,2026` | `0,2765` / `0,1343` | `0,8487` / `0,4123` | **`0,0000`** (`PJe`) | — | `5.297.230` preds |
| **Sondagem E1 (M1, baseline)** | **`LeNER-large`** | **24 / `29.794`** | `198.048` (`1.725.971` silver) | Overlap / Exact (LeNER) | `0,4376` / `0,2124` | `0,2959` / `0,1436` | **`0,8398`** / `0,4077` | **`0,0000`** (`PJe`) | — | `4.898.740` preds |
| **Sondagem E1 (M1)** | `legal-BERT-NER` | 12 / `29.794` | `198.048` (`1.725.971` silver) | Overlap / Exact (LeNER) | `0,4498` / `0,2393` | `0,3162` / `0,1682` | `0,7786` / `0,4142` | **`0,0000`** (`PJe`) | — | `4.249.505` preds (`-22,14%` *silver*) |
| **Proêmio `NER-10`** | `legal-bert-ner-base` | 12 / `29.794` | `27.932` (`211.141` spans) | Overlap / Exact (`BIOES`) | `0,4073` / `0,1258` | `0,2933` (ov.) | `0,6663` (ov.) | **`0,0000`** (`papel`) | — | `2,23M` preds |
| **Proêmio `NER-11`** | `ner-bert-base-lener` | 12 / `29.794` | `27.932` (`211.141` spans) | Overlap / Exact (`BIOES`) | `0,5023` / `0,1243` | `0,3661` (ov.) | `0,7997` (ov.) | **`0,0000`** (`papel`) | — | `2,71M` preds |
| **Smoke L40 (`15k × 1 ép.`)** | `smoke_stjiris` | 24 / `67.212` | `28.012` (`209.832` spans) | `BIOES + Viterbi` (estrito) | **`0,8951`** (`f1_cauda`) | `0,8214` (micro) | `0,9730` (micro) | **`0,8763`** (`macro`) | `0,00652` | `53,36 docs/s` (`24,27 min`) |
| **Smoke L40 (`15k × 1 ép.`)** | `smoke_bertimbau` | 24 / `67.030` | `28.012` (`209.832` spans) | `BIOES + Viterbi` (estrito) | `0,8931` (`f1_cauda`) | `0,8137` (micro) | `0,9738` (micro) | `0,8648` (`macro`) | `0,00659` | `51,69 docs/s` (`25,02 min`) |
| **Smoke L40 (`15k × 1 ép.`)** | `smoke_stjiris_desotimizado` | 24 / `29.794` | `28.012` (`209.832` spans) | `BIOES + Viterbi` (estrito) | `0,8979` (`f1_cauda`) | `0,8229` (micro) | `0,9712` (micro) | `0,8684` (`macro`) | `0,00553` | `49,36 docs/s` (`26,57 min`) |
| **Full L40 (`109k × 3 ép.`, eleito)** | **`ner_stjiris`** | **24 / `67.212`** | **`28.012` (`209.832` spans)** | **`BIOES + Viterbi` (estrito)** | **`0,9486`** (`f1_cauda`) | **`0,9194`** (`micro`) | **`0,9825`** (`micro`) | **`0,9526`** (`macro`) | `0,00279` | **`52,13 docs/s` (`312,31 min`)** |
| **Full L40 (`109k × 3 ép.`)** | `ner_bert` | 24 / `67.030` | `28.012` (`209.832` spans) | `BIOES + Viterbi` (estrito) | `0,9480` (`f1_cauda`) | `0,9175` (`micro`) | `0,9843` (`micro`) | `0,9531` (`macro`) | `0,00268` | `51,76 docs/s` (`321,59 min`) |
| **Full L40 (`109k × 3 ép.`)** | `ner_stjiris_desotimizado` | 24 / `29.794` | `28.012` (`209.832` spans) | `BIOES + Viterbi` (estrito) | `0,9506` (`f1_cauda`) | `0,9230` (`micro`) | `0,9817` (`micro`) | `0,9528` (`macro`) | `0,00196` | `48,49 docs/s` (`345,59 min`) |

---

## 2. Cinco Contrastes Científicos Centrais (`Zero-Shot` → `ner_stjiris`)

1. **Quebra do Teto Ontológico (`F1-PJe: 0,0000 → 0,9486`):**
   Na sondagem zero-shot (`E1` e `NER-10`/`NER-11`), nenhuma cabeça pública foi capaz de distinguir os papéis processuais do PJe (`F1-PJe = 0,0000` em todas as variantes). Com o ajuste fino supervisionado em `BIOES`, **`ner_stjiris`** atingiu **`f1_cauda = 0,9486`** (`POLO_ATIVO = 0,9189`, `ADVOGADO = 0,9270`, `MAGISTRADO = 1,0000`), **`strict_micro_f1 = 0,9499`** e **`strict_macro_f1 = 0,9526`**.

2. **Colapso da Lacuna de Fronteira (`Exact` vs. `Overlap`):**
   Na sondagem `LeNER-large` (`E1`), `51,46%` das detecções corretas por *overlap* falhavam no limite exato (`F1 menção overlap = 0,4376` contra `F1 menção exact = 0,2124` — uma queda de **`22,52 pp`** entre fronteira relaxada e exata; em `NER-10`/`NER-11` no `BIOES`, a queda foi de `0,4073 → 0,1258` e `0,5023 → 0,1243`). No **`ner_stjiris`** com esquema `BIOES` + decodificador `ViterbiBIOES` (`40 × 40`), **`strict_micro_f1 = 0,9499`** fica a apenas **`0,02 pp`** de `partial_match_f1 = 0,9501` e `type_match_ignoring_boundaries_f1 = 0,9501`, com **`0` violações sintáticas** (reduzidas de `5.099` no *argmax* cru) e `boundary_error_rate` próximo de zero (`0,0000` a `0,0043`).

3. **Resolução da Armadilha `Precision × Recall` e da Superpredição:**
   No zero-shot `E1`, `LeNER-large` gerou `4.898.740` predições contra `1.725.971` entidades *silver* (`2,84×`, `Precision menção = 0,2959` e `Recall = 0,8398`), enquanto o `legal-BERT-NER` atingiu `F1` ligeiramente maior (`0,4498`) às custas de omitir **`22,14%`** (`382.130` *spans*) do conjunto *silver*. O **`ner_stjiris`** resolve ambos os extremos simultaneamente no teste cego: **`micro_precision = 0,9194`** e **`micro_recall = 0,9825`** (`macro_precision = 0,9278` e `macro_recall = 0,9805`).

4. **Recuperação das Quatro Classes Invisíveis ao LeNER-Br (`41,55%` do conjunto *silver*):**
   Conforme o proêmio `NER-10`/`NER-11` (`01_zeroshot_e_arquitetura_treino.md`), `87.727` *spans* (`41,55%` do conjunto) correspondiam a `MAGISTRADO`, `NUMERO_PROCESSO`, `OAB` e `VALOR_CAUSA`, classes inexistentes no tagset LeNER. No **`ner_stjiris`**, essas quatro classes alcançaram F1 estrito entre **`0,9240` e `1,0000`** (`MAGISTRADO = 1,0000`, `NUMERO_PROCESSO = 1,0000`, `VALOR_CAUSA = 0,9293`, `OAB = 0,9240`).

5. **Confirmação do Indício Arquitetural da Sondagem (`BERT Large` + `STJ-IRIS 67,2k`):**
   A sondagem M1 apontou que encoders *Large* de `24` camadas (`LeNER-large`, `R = 0,8398`) superavam os *Base* de `12` camadas (`NER-10` `0,6663`, `NER-11` `0,7997`) na captura de sintaxe jurídica extensa. No fine-tuning full, os três modelos *Large* atingiram empate técnico de qualidade (`f1_cauda` entre `0,9480` e `0,9506`, diferença máxima de `0,26 pp < 0,50 pp`), mas **`ner_stjiris` (`67,2k + DAPT`)** consolidou a escolha do projeto pelos ganhos operacionais e estruturais: **`-9,08%` de janelas de teste** (`64.865` vs `71.345`), **`-9,63%` de tempo de treino** (`312,31` vs `345,59 min`), **`+7,51%` de vazão na inferência** (`52,13` vs `48,49 docs/s`) e **`-13,50%` de violações sintáticas pré-Viterbi** (`5.099` vs `5.895`).

---

## 3. Raio-X Completo do Modelo Eleito (`ner_stjiris`) vs. Sondagem Zero-Shot

Dados extraídos diretamente de `resumo_experimentos/ner/finetune/modelos_treinados/ner_stjiris/relatorio_avaliacao_test.{json,md}`, `relatorio_avaliacao_validation.md` e `resumo_treino_ner.json`.

### 3.1. Desempenho por Classe (`28.012` documentos, `209.832` *spans* em Teste)

| Entidade PJe | Status na Sondagem Zero-Shot (LeNER-Br) | Suporte (Teste) | Precisão | Recall | F1 Estrito | *Boundary Error* | ROC-AUC | PR-AUC |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`MAGISTRADO`** | Sem classe própria (misturado a `PESSOA` / ausente em `f1_lener`) | `27.555` | `1,0000` | `1,0000` | **`1,0000`** | `0,0000` | `1,0000` | `1,0000` |
| **`NUMERO_PROCESSO`** | **Inexistente** no tagset LeNER | `28.012` | `1,0000` | `1,0000` | **`1,0000`** | `0,0000` | `1,0000` | `1,0000` |
| **`PRAZO`** | Mapeável parcialmente a `TEMPO` | `8.247` | `0,9791` | `0,9949` | **`0,9869`** | `0,0001` | `1,0000` | `0,9964` |
| **`ORGAO_JULGADOR`** | Mapeável parcialmente a `ORGANIZACAO` | `5.111` | `0,9691` | `0,9867` | **`0,9778`** | `0,0043` | `0,9999` | `0,9954` |
| **`DATA_HORA`** | Mapeável parcialmente a `TEMPO` | `18.768` | `0,9745` | `0,9360` | **`0,9549`** | `0,0000` | `1,0000` | `0,9955` |
| **`TERCEIRO`** | Mapeável a `PESSOA`/`ORGANIZACAO` (sem papel) | `5.081` | `0,8996` | `0,9754` | **`0,9360`** | `0,0006` | `1,0000` | `0,9737` |
| **`VALOR_CAUSA`** | **Inexistente** no tagset LeNER | `2.583` | `0,8924` | `0,9694` | **`0,9293`** | `0,0015` | `1,0000` | `0,9877` |
| **`ADVOGADO`** | Mapeável a `PESSOA` (colide com partes; `F1-PJe=0`) | `30.546` | `0,8766` | `0,9836` | **`0,9270`** | `0,0001` | `0,9999` | `0,9820` |
| **`POLO_PASSIVO`** | Mapeável a `ORGANIZACAO`/`PESSOA` (ambíguo; `F1-PJe=0`) | `25.555` | `0,8793` | `0,9741` | **`0,9243`** | `0,0005` | `0,9998` | `0,9793` |
| **`OAB`** | **Inexistente** no tagset LeNER | `29.619` | `0,8690` | `0,9865` | **`0,9240`** | `0,0000` | `1,0000` | `0,9798` |
| **`POLO_ATIVO`** | Mapeável a `PESSOA` (colide com advogado/terceiro; `F1-PJe=0`) | `28.755` | `0,8658` | `0,9790` | **`0,9189`** | `0,0004` | `0,9999` | `0,9791` |

### 3.2. Estabilidade Validação × Teste, Comprimento e Fatias (`ner_stjiris`)

- **Consistência Validação (`27.824` docs) → Teste (`28.012` docs):** `f1_cauda` **`0,9486 → 0,9486`**, `strict_micro_f1` **`0,9485 → 0,9499`**, `strict_macro_f1` **`0,9510 → 0,9526`**, `eval_loss_nll` **`0,0164 → 0,0158`**, `ECE` **`0,0027 → 0,0028`**, `token_accuracy` **`0,9953 → 0,9953`** — demonstrando ausência de *overfitting*.
- **Por faixa de comprimento (palavras):** `0–128` tokens (`0,9512`), `129–256` (`0,9469`), `257–512` (`0,9486`) e **`> 512` (`0,9556`)** — comprovando que a janela deslizante `512 / stride 64` + expansão vocabular `67.212` elimina a perda de precisão em documentos longos.
- **Por fatias de generalização e currículo (Teste):**
  - `deduplicado` (`13.752` docs): `f1_cauda = 0,9788`, `strict_micro = 0,9719`, `strict_macro = 0,9631`.
  - `nao_deduplicado` (`14.260` docs): `f1_cauda = 0,8941`, `strict_micro = 0,9198`, `strict_macro = 0,9294`.
  - `longos_gt_510` (`6.652` docs): `f1_cauda = 0,9701`, `strict_micro = 0,9557`.
  - `curtos_ate_510` (`21.360` docs): `f1_cauda = 0,9396`, `strict_micro = 0,9476`.
  - Currículo: `curriculum_facil` (`9.095` docs, `f1_cauda = 0,9536`), `curriculum_intermediario` (`10.944` docs, `0,9327`), `curriculum_dificil` (`7.973` docs, **`0,9666`**).
- **Telemetria de Treino e Inferência (`resumo_treino_ner.json` + `relatorio_avaliacao_test.json`):**
  - Treino: `109.007` documentos (`332.550` janelas), `446.314.206` tokens reais, `31.194` steps totais (melhor checkpoint na **época `2,5`**, step `25.995`, `1.425,23 MB` em disco), duração total `312,31 min` (`18.738,78 s` wall), pico VRAM treino `21.767,94 MB` (`44.632 MB` reservado na L40).
  - Inferência (teste): `64.865` janelas em `537,36 s` (**`52,13 docs/s`**, **`19,18 ms/doc`**), pico VRAM **`4.103,4 MB`**, latência de pós-processamento (`p50 = 3,79 ms`, `p95 = 31,76 ms`, `p99 = 101,52 ms`), taxa `[UNK] = 0,001719` (`0,17%`), `ROC-AUC macro OvR = 0,9999`, `PR-AUC macro = 0,9881`, `Brier = 0,0075`.

---

## 4. Comparativo Ablativo dos Três Modelos Full e Salto `Smoke → Full`

| Dimensão | `ner_stjiris` (`67,2k` + DAPT) | `ner_bert` (`67,0k` + DAPT) | `ner_stjiris_desotimizado` (`29,8k` s/ dedup) | Salto `smoke_stjiris` → `ner_stjiris` |
|---|---:|---:|---:|---:|
| **`f1_cauda`** | `0,9486` | `0,9480` | `0,9506` | **`+5,35 pp`** (`0,8951 → 0,9486`) |
| **`strict_micro_f1`** | `0,9499` | `0,9497` | `0,9514` | **`+5,91 pp`** (`0,8908 → 0,9499`) |
| **`strict_macro_f1`** | `0,9526` | `0,9531` | `0,9528` | **`+7,63 pp`** (`0,8763 → 0,9526`) |
| **`f1_macro_raros`** | `0,9575` | **`0,9587`** | `0,9549` | **`+12,49 pp`** (`0,8326 → 0,9575`) |
| **Calibração (`ECE` / `Brier`)** | `0,00279` / `0,0075` | `0,00268` / `0,0077` | **`0,00196`** / **`0,0071`** | `ECE` **`-57,2%`** (`0,00652 → 0,00279`) |
| **Violações pré-Viterbi** | **`5.099`** (`→ 0`) | `5.517` (`→ 0`) | `5.895` (`→ 0`) | **`-75,3%`** (`20.649 → 5.099`) |
| **Janelas (Treino / Teste)** | **`332.550` / `64.865`** | `341.589` / `66.599` | `365.700` / `71.345` | — |
| **Tempo de treino (wall)** | **`312,31 min`** | `321,59 min` | `345,59 min` | — |
| **Vazão teste (`docs/s`)** | **`52,13`** (`19,18 ms/doc`) | `51,76` (`19,32 ms/doc`) | `48,49` (`20,62 ms/doc`) | — |
| **Taxa `[UNK]` (OOV)** | `0,001719` | `0,002637` | `0,000145` | Invariante no tokenizador |

**Síntese do Cruzamento:** A sondagem zero-shot de M1 (`E1` e `NER-10`/`NER-11`) diagnosticou com precisão a barreira ontológica (`F1-PJe = 0,0000`), o erro de fronteira dos modelos sem esquema explícito de fechamento (`51,46%` de perda exact no `LeNER-large`) e a vantagem estrutural da família `BERT Large` (`24` camadas). Quando cruzada com o resultado final de **`ner_stjiris`** em `resumo_experimentos/ner/finetune/modelos_treinados/ner_stjiris/`, observa-se que o ciclo **M1 → M2 (vocab `67,2k`) → M3 (DAPT) → M5 (`BIOES + ViterbiBIOES`)** elevou a extração de papéis processuais de **`0,0000` para `0,9486` (`f1_cauda`) e `0,9526` (`strict_macro_f1`)**, mantendo latência de **`19,18 ms/doc`** em **`4,1 GB` de VRAM**.
