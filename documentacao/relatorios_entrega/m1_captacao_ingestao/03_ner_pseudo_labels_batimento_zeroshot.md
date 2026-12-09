# M1 — Desdobramento 3: Pseudo-Labels Base64, Auditoria de Batimento, Evolução Multi-Formato e Descoberta Zero-Shot de NER

Este documento consolida toda a linhagem da primeira série de NER do projeto — desde a descoberta de metadados em Base64 no código-fonte HTML do PJe, passando pelas três fases de auditoria/revalidação dos casos de *Match Parcial* e pelo enriquecimento pós-zero-shot para **279.323 documentos em cinco formatos**, até a execução da suíte completa de **Descoberta Zero-Shot (`HW`, `E0`–`E6`)** e o benchmark em escala total sobre **198.048 documentos**.

---

## 1. Descoberta e Extração de Pseudo-Labels Nativos em Base64

Para superar o gargalo de anotação manual em escala de centenas de milhares de peças jurídicas (`SPEC-batimento-ner.md`), a inspeção do DOM do PJe revelou atributos JSON codificados em Base64 injetados pelo framework de renderização em tags `div`:

- **`data-polo`:** objeto JSON estruturado contendo as partes e representantes do processo (`polo_ativo`, `polo_passivo`, `representante_polo_ativo`, `representante_polo_passivo`, `terceiro_interessado`).
- **`data-mostrar`:** flags booleanas de visibilidade das partes e representações na folha do documento.

### Mecânica da Descoberta e Extração (`tratamento_de_dados/profiling/`)

1. **`checa_perfil.py` (`cacador_base64_json_avancado`):** percorre a árvore DOM via `selectolax.parser.HTMLParser`, descarta tags visuais/não-textuais (`img`, `svg`, `source`, `link`, `script`, `style`, `meta`), aplica a heurística de prefixo Base64 para JSON (`ey` indicando `{"` e `Wy` indicando `["`), normaliza Base64 URL-safe (`-`/`_` → `+`/`/`), corrige padding `=` e valida o `json.loads()`.
2. **`extrai_pseudo_ner.py` (`extrair_e_salvar_entidades`):** localiza `div[data-polo], div[data-mostrar]`, decodifica ambos os payloads e persiste o JSON de pseudo-label por documento em `DIR_PSEUDO_LABEL` (`dados/01_ner_pseudo_label/pseudo_labels/`).

```mermaid
flowchart LR
    HTML["HTML Bruto PJe (1.045.341 docs)"] --> DISC["Descoberta Base64 (checa_perfil.py)"]
    DISC -->|"279.326 com Base64 (2º IEEE)"| EXT["Extração data-polo / data-mostrar"]
    EXT --> BAT["Batimento Parser x Base64 (checa_label + checa_match)"]
    BAT -->|"Match Total: 191.924 / Parcial: 6.110 / Sem: 14"| CONS["DIR_VALIDA_CONSOLIDADO (198.048 docs, 1.725.971 spans)"]
    BAT -->|"Sem data-polo: 81.278 (99,8% só data-mostrar)"| FALHA["DIR_VALIDA_FALHA (81.278 docs c/ acessórias)"]
    CONS --> ZS["Benchmarking Zero-Shot (E0-E6: 198.048 docs, 14,45M preds)"]
    CONS --> DQ["Data Quality Pós-Zero-Shot (pipeline_ner_consolidado.py)"]
    FALHA --> DQ
    DQ --> NER279["Massa NER Final: 279.323 docs (BIO, BIOES, ChatML, Inline, Span)"]
```

---

## 2. Reconciliação Rigorosa dos Cinco Universos de NER

Ao longo do projeto, cinco universos distintos de auditoria e rotulagem foram publicados com fontes próprias. Conforme regra estrita de [00_protocolo.md](../00_protocolo.md), **esses números pertencem a etapas/recortes distintos e nunca devem ser somados entre si**:

| Universo | Total de Documentos | Composição Exata | Papel Metodológico | Fonte |
|---|---:|---|---|---|
| **1. Auditoria do 1º IEEE (Agosto/2026)** | **135.774** | `108.556` Match Total (`79,95%`) · `26.510` Match Parcial (`19,53%`) · `708` Sem Match (`0,52%`) | Primeira prova de viabilidade do batimento (sobre subconjunto inicial com `39,0%` de cobertura Base64 útil em `681.363` varridos / `135.066` válidos) | `docs/relatorio_incremental_ieee.tex` (Tabela II) e `SPEC-batimento-ner.md` |
| **2. Revalidação dos Hard Examples** | **26.510** | `21.150` promovidos a `MATCH_TOTAL` (`79,8%`) · `5.360` residuais (`20,2%`) | Auditoria e recuperação exclusiva dos `26.510` `MATCH_PARCIAL` de `batimento_label/` em 3 fases (`dict`, `ataque dict`, `ataque list`) | `docs/experimentos_anteriores/relatorio_final_batimento_ner.md` |
| **3. Varredura Base64 do 2º IEEE** | **279.326** | `191.924` Match Total (`68,71%`) · `6.110` Match Parcial (`2,19%`) · `14` Sem Match (`0,01%`) · `81.278` Ignorados sem `data-polo` (`29,10%`) | Varredura global de todos os `1.045.341` HTMLs pelo motor unificado de batimento | `docs/relatorio_incremental_2_ieee.tex` (Tabela I) |
| **4. Benchmarking Zero-Shot (E1 Full)** | **198.048** | `191.924 + 6.110 + 14` (`1.725.971` entidades silver `encontrados[]`) | Universo oficial do benchmark zero-shot (`DIR_VALIDA_CONSOLIDADO`) | `RELATORIO_PERFORMANCE_NER.md` e Draft 4 |
| **5. Dataset Multi-Formato Pós-*Data Quality*** | **279.323** | Exportado simultaneamente em `bio`, `bioes`, `chatml`, `inline` e `span` (+ recortes `_menor`) | Massa final consolidada de NER em `dados_experimentos/ner/` após filtros pós-zero-shot e enriquecimento estrutural | `01_consolidado.md` e Draft 4 |

---

## 3. Auditoria de Batimento e Revalidação em Três Fases dos `26.510` Casos Parciais

O conjunto de **`26.510`** registros originalmente classificados como `MATCH_PARCIAL` em `batimento_label/` (exatamente 1 ou 2 acertos entre `match_polo_ativo`, `match_polo_passivo` e `match_advogado`) foi submetido a um ciclo completo de diagnóstico e revalidação via `preparacao_datasets/tratamento_de_dados/validacao/` (`checa_label.py`, `checa_match.py`, `revalidador.py`).

### 3.1. Engenharia do Matcher Resiliente (`checa_match.py`)

O módulo `checa_match.py` resolveu falhas artificiais de comparação entre o parser regex (`PADRAO_POLO_ATIVO`, `PADRAO_POLO_PASSIVO`, `PADRAO_ADVOGADO` em `checa_label.py`) e os payloads Base64 heterogêneos:

- **Limpeza de papéis colados (`limpar_nome_parte` / `_ROLES_TRAILING`):** remove sufixos processuais anexados pelo PJe na mesma string (`SUCEDIDO`, `APELANTE`, `EXEQUENTE`, `LITISCONSORTE`, `PROCURADOR`, `CURADOR ESPECIAL`, etc.).
- **Normalização e guarda bidirecional (`normalizar_para_comparacao`, `_nome_casa`):** aplica normalização `NFKD` ASCII alfanumérica em minúsculas e aceita inclusão mútua (`label ⊆ parser` ou `parser ⊆ label` com comprimento mínimo `≥ 5` caracteres para evitar falsos positivos por iniciais).
- **Polimorfismo de schema (`extrair_partes_normalizadas`, `data_polo_tem_schema_dict`):** suporta `polo_ativo` / `polo_passivo` nos quatro formatos observados no PJe (`dict {tipo, partes}`, `list[dict]`, `list[str]` e `str`).
- **Prevenção de roubo de nome entre polos (`checa_label.py`):** restringiu papéis como `SUCESSOR`, `SUCEDIDO`, `CRIANÇA INTERESSADA` e `ESPÓLIO` ao padrão de polo ativo porque, quando presentes antes do réu no HTML, faziam o regex de passivo capturar o nome errado.

### 3.2. Progressão das Três Fases (`relatorio_final_batimento_ner.md`, `ataque_list_resultado.md`, `diagnostico_match_parcial_12661.md`)

| Fase | Escopo | `MATCH_TOTAL` Ganhos | Acumulado | Ainda Parcial |
|---|---|---:|---:|---:|
| **Batimento original** | `26.510` casos parciais (`batimento_label/`) | — | `0` | `26.510` |
| **1. Revalidação schema `dict`** (`batimento_label_revalidado`) | Casos com schema `dict` | `12.031` | `12.031` | — |
| **2. Ataque `dict` residual** (`…_ataque`) | Reparse HTML com regex ampliada em `dict` | `1.818` | `13.849` | `12.661` |
| **3. Ataque schema `list`** (`…_ataque_list`) | `8.388` (`FFT` + `FTT` + `TFT`) de `12.628` casos `list` | `7.301` | **`21.150` (`79,8%`)** | **`5.360` (`20,2%`)** |

*Achado diagnóstico intermediário (`diagnostico_match_parcial_12661.md`):* nos `12.661` residuais pós-ataque dict (`12.628` `list_of_dict` + `33` dict estruturais), rodar o matcher sem reparsear o HTML produzia **`0 / 12.628`** promoções; já o reparse em amostra estratificada (`n=267`, `seed=42`) previu `~56,9%` de recuperação real. Executado o ataque em todos os `8.388` casos recuperáveis (`FFT`, `FTT`, `TFT`), obtiveram-se **`0` erros de parse**, **`0` `SEM_MATCH`** e **`7.301` promoções**:

| Estrato Antes `(Ativo, Passivo, Adv)` | Volume Processado | Promovidos a `MATCH_TOTAL` | Taxa de Promoção | Residual |
|---|---:|---:|---:|---:|
| `(False, False, True)` — `FFT` | `5.041` | `4.730` | **`93,8%`** | `311` |
| `(False, True, True)` — `FTT` | `2.541` | `2.490` | **`98,0%`** | `51` |
| `(True, False, True)` — `TFT` | `806` | `81` | `10,0%` | `725` |
| **Total do Ataque List** | **`8.388`** | **`7.301`** | **`87,0%`** | **`1.087`** |

### 3.3. Anatomia dos `5.360` Residuais e Estratificação de Uso no Treino

| Cluster | Tupla `(A, P, Adv)` | Quantidade | % dos `5.360` | Natureza do Fenômeno | Política de Uso no Treino NER |
|---|---|---:|---:|---|---|
| **B — TTF** | `(T, T, F)` | **4.133** | `77,1%` | Polos corretos; advogado presente apenas no Base64 e ausente no texto da peça | ***Silver* de PARTES apenas.** **Nunca promover a rótulo positivo de advogado** nem incluir advogado no loss de span |
| **C — TFT** | `(T, F, T)` | **1.025** | `19,1%` | Passivo falha (regex captura advogado ou papéis atípicos como `RECORRENTE`/`APELANTE`) | **Hold-out / debug de parser** (`~1.087` somando `D`/`E` do list); não misturar no *silver* ratificado |
| **F — FTF / TFF** | `(F, T, F)` + `(T, F, F)` | **107** | `2,0%` | Capturas ruidosas (prazos/cláusulas) ou polo único (`86 + 21`) | **Quarentena / exclusão** do treino supervisionado estrito |
| **D/E — FFT / FTT** | `(F, F, T)` + `(F, T, T)` | **62** | `1,2%` | Resíduos de layout atípico pós-reparse (`39 + 23`) | Hold-out / auditoria pontual |
| **G — Estrutural dict** | — | **33** | `0,6%` | Papéis multi-parte (`LITISCONSORTE`, `ASSISTENTE`, `SUCEDIDO`) excluídos propositalmente | Canal multi-parte / quarentena |
| **Total Residual** | | **`5.360`** | **`100,0%`** | | Frente a **`21.150` (`79,8%`)** promovidos a *silver* ratificado (`MATCH_TOTAL`) |

---

## 4. Tratamento dos `81.278` Ignorados, Entidades Acessórias e Evolução para `279.323` Docs em 5 Formatos

### 4.1. Recuperação dos `81.278` Ignorados e Entidades Acessórias

Na varredura global do 2º IEEE (`279.326` documentos com Base64), **`81.278` (`29,10%`)** possuíam o atributo `data-mostrar` (`99,8%` dos casos), mas omitiam o objeto `data-polo` — tratando-se majoritariamente de certidões automatizadas, atos de mero expediente e despachos de inspeção. Para preservar esse volume sem corromper o conjunto supervisionado de polos (`DIR_VALIDA_CONSOLIDADO`), o runner aditivo `03.1_run_validacao_batimento` gravou essas peças em `DIR_VALIDA_FALHA` com texto limpo e **entidades acessórias** extraídas deterministicamente:

- `ASSINATURA` (magistrados/servidores signatários);
- `PRAZO` (termos temporais preclusivos);
- `ORGAO_JULGADOR` (varas, gabinetes, JEFs e turmas);
- `NUMERO_PROCESSO` (número CNJ canônico `7-2.4.1.2.4`).

### 4.2. Exportação Inicial e Refinamento Pós-Zero-Shot (`279.323` Documentos, 5 Formatos)

Inicialmente, `preparacao_datasets/tratamento_de_dados/dataset/exportador_ner.py` (`extrair_nomes_do_data_polo`, `alinhar_spans_no_texto`, `converter_para_bio`, `exportar_corpus_item_para_hf_json`) alinhava `POLO_ATIVO`, `POLO_PASSIVO`, `ADVOGADO` e `TERCEIRO` ao texto limpo gerando BIO/IOB2 e spans.

Após os diagnósticos das corridas zero-shot (Draft 3 → Draft 4), o pipeline foi evoluído em `processamento_dados/processamento/pipeline_ner_consolidado.py` e na trilha `dados_experimentos/ner/`. Combinando algoritmos legados de controle de petições com novos extratores e ciclos iterativos de *Data Quality*, removeram-se prefixos residuais (*"Assinado eletronicamente por:"*, *"no prazo de"*), isolaram-se inscrições de **`OAB`** (UF + número via `RE_REPRESENTANTE`), incorporaram-se `DATA_HORA` e `VALOR_CAUSA` e reconciliaram-se fronteiras exatas de caracteres.

O resultado elevou a base rotulada de alta qualidade para **`279.323` documentos**, exportados simultaneamente em **cinco esquemas de anotação** em `dados_experimentos/ner/` (com versões integrais e subamostras `_menor`):

1. **`bio/` (`bio_menor/`):** esquema IOB2 clássico para encoders bidirecionais (`BERTimbau-large` e `STJ-IRIS`).
2. **`bioes/` (`bioes_menor/` / `bioses`):** esquema BIOES distinguindo tokens unitários (`S-`) e de fechamento (`E-`) para reduzir quebras em nomes extensos de partes e órgãos julgadores.
3. **`chatml/` (`chatml_menor/`):** estrutura conversacional (`sistema`/`usuário`/`assistente`) para SFT de modelos generativos causais.
4. **`inline/` (`inline_labels/`, `target_inline_labels/`, `inline_menor/`):** delimitação de entidades diretamente embutida na sequência textual.
5. **`span/` (`spam_labels/`, `span_menor/`):** lista de índices exatos `(start, end, label)` para realinhamento agnóstico a qualquer tokenizador (`offset_mapping`).

*(Nota: em `docs/experimentos/ner/zeroshot/relatorio_ner.md`, uma inspeção do recorte `bioes_menor/base_test.jsonl` de `1.000` documentos / `7.483` spans confirmou `0` quebras BIOES, `0` tokens com espaço interno e as 11 classes de papéis do schema final: `POLO_ATIVO`, `ADVOGADO`, `OAB`, `NUMERO_PROCESSO`, `MAGISTRADO`, `POLO_PASSIVO`, `DATA_HORA`, `PRAZO`, `TERCEIRO`, `ORGAO_JULGADOR` e `VALOR_CAUSA`).*

---

## 5. Suíte de Descoberta Zero-Shot (`HW`, `E0`–`E6`) e Mismatch Ontológico

A suíte documentada em `docs/experimentos_anteriores/` (`teste_label_modelo/descobre_entidades/`) avaliou checkpoints públicos *off-the-shelf* **sem fine-tuning**, utilizando arquitetura desacoplada por *fan-out* (cada `E*` lê `repo_entrada` de forma independente e grava em `saida` sem encadear arquivos).

### 5.1. Matriz dos Experimentos (`HW`, `E0`–`E6`)

| Experimento | Módulo | Objetivo | Modelo / Ferramenta | Papel no Fluxo |
|---|---|---|---|---|
| **`HW`** | `e_hw.py` | Sonda GPU, CUDA, VRAM livre (`RTX 5060 Ti ~15,5 GB`), `bf16` e Flash SDP | `torch.cuda` + `nvidia-smi` | Gate de infraestrutura antes das inferências |
| **`E0`** | `e_0.py` | Valida schema JSON (`id`, `conteudo`, `encontrados[]`) e distribuição silver | I/O puro (*prefix scan* 500 ou full) | Gate de integridade do corpus |
| **`E1`** | `e_1.py` | Inferência token-classification com janela deslizante (`512` / `stride=128`) e fusão por maior score | `LeNER-base`, `LeNER-large`, `legal-BERT-NER` | **Benchmark oficial em 3 camadas** |
| **`E2`** | `e_2.py` | Inferência zero-shot guiada por descritores em dois labelsets (`lener` vs `pje`) | `urchade/gliner_multi-v2.1` | Contraste zero-shot com taxonomia PJe aberta |
| **`E3`** | `e_3.py` | Diagnóstico de vocabulário (`[UNK]`, truncamento em 512, quebra de nomes próprios) | `stjiris/bert-large-portuguese-cased-legal-mlm` | Insumo direto para expansão de vocabulário e DAPT (M2/M3) |
| **`E4`** | `e_4.py` | *Blinded-NER* sem taxonomia fixa (texto truncado em `3.500` chars) | Ollama (`llama3.1:8b`), OpenAI (`gpt-4o-mini`), Gemini (`gemini-1.5-flash`) | Contraste recall vs precisão aberta sem labels prévios |
| **`E5`** | `e_5.py` | Auditoria comparativa formal em 3 camadas × 2 modos (`exact` / `overlap`) | Reutiliza pipeline `E1` | Matriz formal de mismatch ontológico |
| **`E6`** | `e_6.py` | Exportação do contrato canônico `{id, texto, pred_spans, modelo, tokenizer}` | Reutiliza pipeline `E1` | Interface formal para a etapa de fine-tuning |

### 5.2. O Desafio do Mismatch Ontológico

Os checkpoints públicos foram treinados no dataset **LeNER-Br** (focado em acórdãos de STF/STJ e legislação estática, com rótulos `PESSOA`, `ORGANIZACAO`, `LOCAL`, `TEMPO`, `LEGISLACAO`, `JURISPRUDENCIA`), enquanto o silver PJe TRF3 rotula papéis processuais (`POLO_ATIVO`, `POLO_PASSIVO`, `ADVOGADO`, `TERCEIRO`, `ORGAO_JULGADOR`, `NUMERO_PROCESSO`, `PRAZO`, `ASSINATURA`, `DATA_HORA`).

Para medir o desempenho sem distorção, `infra/avaliacao.py` estruturou três camadas:
1. **`menção` (*untyped*):** avalia apenas se o intervalo de caracteres toca uma entidade real, ignorando o tipo.
2. **`lener` (mapeado):** traduz papéis PJe via `MAPA_PJE_PARA_LENER` (ex.: `POLO_ATIVO`/`ADVOGADO`/`ASSINATURA` → `PESSOA`; `POLO_PASSIVO`/`TERCEIRO`/`ORGAO_JULGADOR` → `ORGANIZACAO`; `PRAZO`/`DATA_HORA` → `TEMPO`).
3. **`pje` (papéis estritos):** compara diretamente o rótulo PJe cru.

---

## 6. Resultados do Benchmarking Zero-Shot em Escala Total (`198.048` Documentos)

Conforme `RELATORIO_PERFORMANCE_NER.md` e a Tabela III do Draft 4, executou-se a corrida **full** do `E1` sobre todos os **`198.048` documentos** de `DIR_VALIDA_CONSOLIDADO` (**`1.725.971` entidades silver**, `seed=42`), totalizando **`14.445.475` predições**:

| Modelo Avaliado | Modo | P (Menção) | R (Menção) | F1 (Menção) | P (LeNER) | R (LeNER) | F1 (LeNER) | F1 (PJe)* | Predições Totais |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`LeNER-base`** | Overlap | `0,2765` | **`0,8487`** | `0,4171` | `0,2294` | `0,7041` | `0,3461` | `0,0000` | `5.297.230` |
| **`LeNER-base`** | Exact | `0,1343` | `0,4123` | `0,2026` | `0,1301` | `0,3992` | `0,1962` | `0,0000` | `5.297.230` |
| **`LeNER-large`** | Overlap | `0,2959` | `0,8398` | `0,4376` | `0,2486` | **`0,7057`** | `0,3677` | `0,0000` | `4.898.740` |
| **`LeNER-large`** | Exact | `0,1436` | `0,4077` | `0,2124` | `0,1390` | `0,3946` | `0,2056` | `0,0000` | `4.898.740` |
| **`legal-BERT-NER`** | Overlap | **`0,3162`** | `0,7786` | **`0,4498`** | **`0,2810`** | `0,6918` | **`0,3997`** | `0,0000` | **`4.249.505`** |
| **`legal-BERT-NER`** | Exact | **`0,1682`** | **`0,4142`** | **`0,2393`** | **`0,1612`** | `0,3969` | **`0,2293`** | `0,0000` | **`4.249.505`** |

*\*Nota: `F1 (PJe) = 0,0000` em todas as cabeças e modos (TP = `0`), pois nenhum checkpoint público emite papéis processuais do PJe. Na camada `menção-overlap`, os TP foram `1.464.746` (`LeNER-base`), `1.449.388` (`LeNER-large`) e `1.343.841` (`legal-BERT-NER`).*

### Achados e Decisões Metodológicas Derivadas

1. **Viés da amostra `n=50`:** na corrida preliminar com `50` docs (`n_silver=429`), o `LeNER-large` registrou Recall de menção-overlap de `0,8904` contra `0,8398` no full (`Δ +0,0506`), provando que amostras pequenas superestimam a cobertura e justificando a execução em escala total.
2. **A armadilha do F1 em *silver* incompleto:** como `encontrados[]` não rotula todas as citações de pessoas/datas fora dos papéis de cabeçalho, modelos que predizem menos parecem ter F1 maior (`legal-BERT-NER` F1 `0,4498`), porém deixam de fora **`22,14%` das entidades reais (`382.130` spans *silver* omitidos)** — erro crítico no domínio processual.
3. **Eleição do baseline oficial (`LeNER-large`):** atingiu Recall de menção-overlap de **`0,8398`** (apenas `0,89 pp` abaixo do base), liderou o **Recall com tipo LeNER (`0,7057`)** e suprimiu **`398.490` predições excedentes (`-7,52%`)** em comparação ao `LeNER-base`.
4. **Confirmação posterior em `NER-10` e `NER-11` (`00_indice_relatorio_ner.md`):** em `27.932` docs (`211k` spans) no schema `BIOES`, `legal-bert-ner-base` e `ner-bert-base-lener` repetiram **`f1_cauda = 0,0000`** (`0` papéis processuais).
5. **Justificativa empírica para M2–M5 (DAPT + Fine-tuning + Hipótese das 3 Camadas):** o zero estrutural em papéis PJe e a distância entre acórdãos do LeNER-Br e peças operacionais do TRF3 motivaram o uso pareado de **`BERTimbau-large`** (Camada 1: PT-BR geral) e **`STJ-IRIS`** (Camada 2: jurídico superior) antes do DAPT/TAPT no PJe TRF3 (Camada 3) e do fine-tuning supervisionado sobre os `279.323` documentos rotulados.

> **Cruzamento com os resultados finais treinados (M5):** o confronto completo entre esta sondagem zero-shot de M1 e os modelos finais em `resumo_experimentos/ner/finetune/modelos_treinados/` (`ner_stjiris`, `ner_bert`, `ner_stjiris_desotimizado` e `smoke_*`) encontra-se em [../comparativos/comparacao_sondagem_zero_shot_finetuning.md](../comparativos/comparacao_sondagem_zero_shot_finetuning.md).
