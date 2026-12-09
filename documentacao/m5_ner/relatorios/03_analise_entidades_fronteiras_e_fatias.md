# Setor 3 — Análise por Entidade, Pontos de Fronteira, Fatias e Síntese do TCC

Dissecação detalhada do desempenho dos 3 modelos completos (`ner_stjiris`, `ner_bert`, `ner_stjiris_desotimizado`) sobre os **`28.012` documentos do teste cego** por **entidade (11 classes)**, **erros de fronteira (*boundary error*)**, **duplicação**, **comprimento de sequência** e **dificuldade curricular**, encerrando com a **síntese transversal das 3 tarefas do TCC**.

![Comparativo por entidade e fatias críticas do teste cego NER](../../../transf_estatisticas/m5_ner/finetune/modelos_treinados/comparativo_entidades_fatias_ner.png)

---

## 1. Desempenho Detalhado por Entidade (11 Classes no Teste `28.012` docs)

*(Nos modelos Zero-Shot `NER-10` e `NER-11`, todas as classes de papel tiveram `F1 = 0,0000`. Em **negrito**, o maior `F1` em cada entidade.)*

| Entidade | Suporte | `ner_stjiris` (`F1` · P / R) | `ner_bert` (`F1` · P / R) | `ner_stjiris_desot.` (`F1` · P / R) | `BndErr` (stj / bert / desot) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `MAGISTRADO` | `27.555` | **`1,0000`** *(1,0000 / 1,0000)* | **`1,0000`** *(1,0000 / 1,0000)* | **`1,0000`** *(1,0000 / 1,0000)* | `0,00% / 0,00% / 0,00%` |
| `NUMERO_PROCESSO` | `28.012` | **`1,0000`** *(1,0000 / 1,0000)* | **`1,0000`** *(1,0000 / 1,0000)* | **`1,0000`** *(0,9999 / 1,0000)* | `0,00% / 0,00% / 0,00%` |
| `PRAZO` | `8.247` | `0,9869` *(0,9791 / 0,9949)* | **`0,9874`** *(0,9785 / **0,9966**)* | `0,9846` *(0,9726 / 0,9970)* | `0,01% / 0,00% / 0,00%` |
| `ORGAO_JULGADOR` | `5.111` | `0,9778` *(0,9691 / 0,9867)* | **`0,9786`** *(**0,9702 / 0,9871**)* | `0,9771` *(0,9683 / 0,9861)* | `0,43% / 0,39% / 0,51%` |
| `DATA_HORA` | `18.768` | `0,9549` *(**0,9745** / 0,9360)* | **`0,9595`** *(0,9711 / **0,9483**)* | `0,9538` *(0,9618 / 0,9459)* | `0,00% / 0,00% / 0,00%` |
| `TERCEIRO` | `5.081` | **`0,9360`** *(**0,8996** / 0,9754)* | `0,9298` *(0,8869 / 0,9770)* | `0,9305` *(0,8870 / **0,9784**)* | **`0,06%`** / `0,20%` / `0,20%` |
| `VALOR_CAUSA` | `2.583` | `0,9293` *(0,8924 / **0,9694**)* | **`0,9389`** *(**0,9182** / 0,9605)* | `0,9275` *(0,8943 / 0,9632)* | `0,15%` / **`0,12%`** / `0,50%` |
| `ADVOGADO` ★ | `30.546` | `0,9270` *(0,8766 / 0,9836)* | `0,9256` *(0,8719 / **0,9862**)* | **`0,9277`** *(**0,8774** / 0,9841)* | **`0,007%`** / `0,020%` / `0,016%` |
| `POLO_PASSIVO` | `25.555` | `0,9243` *(0,8793 / 0,9741)* | `0,9214` *(0,8731 / **0,9754**)* | **`0,9281`** *(**0,8915** / 0,9679)* | `0,047%` / **`0,043%`** / `0,055%` |
| `OAB` | `29.619` | `0,9240` *(0,8690 / 0,9865)* | `0,9247` *(0,8685 / **0,9886**)* | **`0,9274`** *(**0,8757** / 0,9857)* | **`0,00% / 0,00%`** / `0,014%` |
| `POLO_ATIVO` ★ | `28.755` | `0,9189` *(0,8658 / **0,9790**)* | `0,9185` *(0,8654 / 0,9785)* | **`0,9239`** *(**0,8802** / 0,9723)* | `0,038%` / **`0,028%`** / `0,049%` |

*(Nota: nenhuma das 11 classes ficou abaixo de `F1 = 0,918` em nenhum dos três modelos completos.)*

---

## 2. Análise dos Pontos Críticos de Fronteira

### 2.1 Extinção quase total dos erros de fronteira (*Boundary Error*)
Na prévia *smoke* (`15k × 1 ép`), as duas classes sintaticamente mais longas concentravam grande erro de borda: `ORGAO_JULGADOR` tinha `9,96% – 14,42%` e `VALOR_CAUSA` tinha `12,70% – 15,72%`. No treino completo de `3` épocas (`109.007` docs):
- **`ORGAO_JULGADOR`** despencou para **`0,39% – 0,51%`** (redução de ~**25×** no erro de fronteira), com `F1 = 0,977 – 0,979`.
- **`VALOR_CAUSA`** despencou para **`0,12% – 0,50%`** (redução de ~**30× a 100×**), com `F1 = 0,928 – 0,939` (`ner_bert` liderou com `0,9389`).
- Nos papéis principais (`POLO_ATIVO`, `POLO_PASSIVO`, `ADVOGADO`, `OAB`), os erros de fronteira são praticamente nulos (**`< 0,06%`**), mostrando que a combinação **`BIOES` + `ViterbiBIOES`** resolveu integralmente a segmentação de spans.

### 2.2 Assimetria *Recall vs. Precision* nos 4 papéis centrais (`POLO_*`, `ADVOGADO`, `OAB`)
- Em todas as 3 famílias, os papéis pessoais apresentam **Recall altíssimo (`96,8% – 98,9%`)** e **Precision moderadamente menor (`86,5% – 89,2%`)**, sendo esse o único motivo para o F1 desses quatro grupos ficar em `0,919 – 0,928` (e não `0,98+` como `MAGISTRADO` e `PRAZO`).
- **Interpretação:** após aprender o formato, o modelo praticamente não deixa escapar nenhuma parte/advogado rotulado no ouro, mas tende a **marcar menções adicionais legítimas no corpo do texto** (ou variações de citação) que não estavam anotadas como span no pseudo-label de referência — exatamente o mesmo fenômeno que explica a diferença entre a fatia `deduplicado` e `nao_deduplicado`.

### 2.3 Fronteira de Deduplicação (`deduplicado` vs. `nao_deduplicado`)

| Fatia do Teste (`n = 28.012`) | Docs | `ner_stjiris` (`f1_cauda` / `s_mic` / `raros`) | `ner_bert` (`f1_cauda` / `s_mic` / `raros`) | `ner_desotimizado` (`f1_cauda` / `s_mic` / `raros`) |
| --- | ---: | ---: | ---: | ---: |
| **Geral** | `28.012` | `0,9486 / 0,9499 / 0,9575` | `0,9480 / 0,9497 / 0,9587` | `0,9506 / 0,9514 / 0,9549` |
| **`deduplicado`** *(templates únicos)* | `13.752` | **`0,9788`** / `0,9719 / 0,9464` | `0,9784` / **`0,9720 / 0,9491`** | `0,9776 / 0,9701 / 0,9439` |
| **`nao_deduplicado`** *(alta repetição)* | `14.260` | `0,8941 / 0,9198` / **`0,9659`** | `0,8934 / 0,9194 / 0,9638` | **`0,9013 / 0,9256`** / `0,9632` |

- **Achado notável:** nos `13.752` documentos **`deduplicado`** (onde se mede generalização genuína sem repetição de templates), **`ner_stjiris` e `ner_bert` vencem** (`f1_cauda = 0,9788` e `0,9784` vs. `0,9776`, além de `f1_macro_raros = 0,9464–0,9491` vs. `0,9439`).
- Já nos `14.260` documentos **`nao_deduplicado`**, há um teto menor em `f1_cauda` (`~0,894 – 0,901`) onde `desot` fica `~0,7 pp` acima (`0,9013` vs. `0,8941`), o que elevou seu global de `0,9486 → 0,9506` por composição de amostra.

### 2.4 Fronteira de Comprimento e *Sliding Window* (`512 / 64`)

| Faixa de Comprimento (`teste = 28.012`) | `ner_stjiris` | `ner_bert` | `ner_stjiris_desotimizado` |
| --- | ---: | ---: | ---: |
| **`curtos_ate_510` (`21.360` docs) — `f1_cauda`** | `0,9396` | `0,9381` | **`0,9421`** |
| **`longos_gt_510` (`6.652` docs) — `f1_cauda`** | `0,9701` | **`0,9717`** | `0,9706` |
| Bucket `0_128_tokens_f1` | `0,9512` | `0,9512` | `0,9512` |
| Bucket `129_256_tokens_f1` | `0,9469` | `0,9442` | **`0,9505`** |
| Bucket `257_512_tokens_f1` | `0,9486` | **`0,9491`** | `0,9489` |
| Bucket `gt_512_tokens_f1` | `0,9556` | **`0,9586`** | `0,9553` |

- **Zero degradação em documentos longos (`>510` tokens):** ao contrário da classificação em janela única (onde truncar em 512 degrada até `~10 pp`), o *sliding window* `512/64` permite que documentos `>510` tokens superem os curtos (`f1_cauda = 0,970 – 0,972` vs. `0,938 – 0,942`), com `ner_bert` (`0,9717` / `0,9586`) e `ner_stjiris` (`0,9701` / `0,9556`) na dianteira dos textos extensos.

### 2.5 Fronteira de Dificuldade Curricular (`curriculum_*`)

| Fatia de Dificuldade (docs) | `ner_stjiris` (`cauda / s_macro / raros`) | `ner_bert` (`cauda / s_macro / raros`) | `ner_desotimizado` (`cauda / s_macro / raros`) |
| --- | ---: | ---: | ---: |
| **`curriculum_facil`** (`9.095`) | `0,9536 / 0,9644 / 0,9719` | `0,9481 / 0,9615` / **`0,9735`** | **`0,9544 / 0,9655`** / `0,9735` |
| **`curriculum_intermediario`** (`10.944`) | `0,9327 / 0,9543 / 0,9770` | `0,9333 / 0,9555` / **`0,9783`** | **`0,9355 / 0,9561`** / `0,9779` |
| **`curriculum_dificil`** (`7.973`) | `0,9666 / 0,9525 / 0,9503` | `0,9681` / **`0,9558 / 0,9534`** | **`0,9682`** / `0,9519 / 0,9458` |

---

## 3. Síntese Transversal no TCC (`Segmentação` × `NER` × `Classificação`)

Cruzando os resultados finais das **3 tarefas supervisionadas do projeto**, fecha-se uma leitura científica unificada e sem contradições:

| Tarefa do TCC | Regime de Decisão | Efeito em Qualidade (`67k` otimizado vs. `29,8k` desotimizado) | Efeito em Eficiência (Vocabulário estendido `67k`) |
| --- | --- | --- | --- |
| **Segmentação** *(3 blocos, L40)* | Fronteira estrutural local (*cabeçalho / corpo / assinatura*) | Empate no teto (`0,99828` vs. `0,99844`) | Menos janelas/tokens (`~-9%`) |
| **NER (`BIOES`, 11 classes)** | Contexto local por token + *sliding window* `512/64` | **Empate técnico global** (`0,9486` vs. `0,9506`), com `67k` liderando `deduplicado` (`0,9788`) e `raros` (`0,9575–0,9587`) | **`-9,6%` tempo total** (`312,3m` vs. `345,6m`), **`-9,1%` janelas**, **`+7,5%` inferência** e **`-13,5%` violações cruas** |
| **Classificação (60 tipos)** | **Semântica global do documento inteiro em janela única `512`** | **Vitória prática real do `stjiris_tapt`** (`+0,64 pp` global, `45 × 14` classes, `+1,52 pp` cauda, **`+5,15 pp` em truncados `>512`**) | **`+3,1%` docs/s** na RTX 5060 Ti (`53,24` vs. `51,65 docs/s`) |

**Tese empírica demonstrada:**
1. Quando o sinal é **local** e a arquitetura usa **janela deslizante sem descarte** (NER `512/64`), um volume supervisionado massivo (`109k × 3 ép`) permite que o backbone com vocabulário reduzido alcance o mesmo teto de F1, mas pagando um **imposto computacional de ~`+10%`** em janelas, tokens e tempo de treino/inferência.
2. Quando o sinal exige **síntese semântica global da peça inteira sob janela fixa (`512`)** (Classificação em 60 classes), a trilha otimizada (`DAPT organizado + vocabulário 67,2k + TAPT + currículo PPL`) converte sua compactação lexical em **ganho efetivo de F1** (`+0,64 pp` global e `+5,15 pp` em textos longos truncados), além de manter a vantagem de velocidade.
