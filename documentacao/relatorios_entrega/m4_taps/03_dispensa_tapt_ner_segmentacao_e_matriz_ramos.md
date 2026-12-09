# Desdobramento 3 — Dispensa de TAPT em NER e Segmentação e Matriz dos Ramos

Este desdobramento consolida a **justificativa técnica, empírica e teórica de por que o TAPT não foi executado em NER** (nem em Segmentação Estrutural) e reconcilia o desenho conceitual original do Milestone 4 (três ramos no memorial de `25/11`) com os artefatos realmente entregues e validados no repositório.

---

## 1. Por que NÃO Foi Feito TAPT em NER (e em Segmentação)?

No desenho experimental do TCC, os ramos funcionais de **NER (`BIOES`, 11 classes)** e de **Segmentação Estrutural (`3-Estados Denso`)** foram avaliados diretamente sobre o **DAPT congelado de M3** (`modelo_stj` e `modelo_bert`), dispensando um estágio intermediário de TAPT. A decisão baseia-se em **quatro fundamentos convergentes**:

### 1.1 Ausência de desvio geométrico (*No Format Shift*)
- **Classificação Funcional** precisou de TAPT porque mudou simultaneamente o **escopo textual** (`secoes.corpo` isolado) e o **enquadramento estrutural** (`doc_sentences` + truncamento `cabeca_cauda` em `512` tokens).
- **NER** ([`06_treinar_avaliar_ner_bioes.py`](../../../experimentos/m5_ner/finetune/workspace/novos_experimentos/ner/finetune/06_treinar_avaliar_ner_bioes.py)) e **Segmentação** ([`05_treinar_avaliar_segmentacao.py`](../../../experimentos/m5_segmentacao/finetune/workspace/novos_experimentos/segmentacao/finetune/05_treinar_avaliar_segmentacao.py)) consomem o **documento integral** (`cabeçalho + corpo + assinatura`) com **janela deslizante (`max_length = 512`, `stride = 64`, sem descarte de cauda)** — exatamente a mesma estrutura contínua já pré-treinada no DAPT `hibrido_equilibrado` de M3. Não há lacuna de formato a corrigir.

### 1.2 Densidade de sinal supervisionado (*Token-level* vs. *Sequence-level*)
- Na **Classificação (`60` classes)**, cada janela de até `512` tokens entrega **apenas 1 único rótulo escalar global** sobre `[CLS]` para ajustar `372,8M` de parâmetros — sinal esparso que se beneficia fortemente de um aquecimento MLM focado na subdistribuição (`secoes.corpo`).
- No **NER (`109.007` documentos / `332.550` janelas de treino; `205,12M` tokens)** e na **Segmentação (`199.996` documentos / `~566k` janelas totais; `238,92M` tokens)**, a perda `CrossEntropyLoss` atua **subtoken a subtoken** em dezenas de milhares de posições por lote, fornecendo gradiente denso e imediato suficiente para alinhar o encoder pós-DAPT sem precisar de pré-treino de tarefa adicional.

### 1.3 Regime *High-Resource*, teto estatístico e precedente `BC-06`
- A literatura de adaptação em estágios (Gururangan et al., *Don't Stop Pretraining*, ACL 2020) estabelece que o ganho marginal do TAPT sobre o DAPT reduz drasticamente quando há **alta disponibilidade de dados rotulados (*high-resource*)** no mesmo subdomínio já coberto pelo DAPT (`modelo_stj PPL = 1,6708`, `modelo_bert PPL = 1,6389`, treinados exatamente sobre o PJe/TRF3).
- Esse princípio já estava codificado como hipótese experimental no protocolo [`06_tapt_mlm.py` (`BC-06`)](../../../experimentos/m3_dapt/adaptacao/workspace/novos_experimentos/base_comum/adaptacao/06_tapt_mlm.py) *(ablação sobre vistas de NER inspirada no HAREM/UFPE)* e foi formalmente validado pela dispensa registrada em `docs/experimentos/ner/finetune/objetivo.md` (a fonte ficou no repositório de laboratório):
  - **NER completo (`n = 28.012` teste cego):** sem nenhum TAPT, `ner_stjiris` atingiu **`f1_cauda = 0,9486`**, `strict_micro_f1 = 0,9499`, `strict_macro_f1 = 0,9526`, `f1_macro_raros = 0,9575` e `f1_cauda = 0,9788` no subconjunto `deduplicado`, com **empate técnico** entre os três backbones ($\Delta f_{1,\text{cauda}} = 0,25\text{ pp} < 0,50\text{ pp}$), segundo `relatorio_final_ner_finetune.md` (a fonte ficou no repositório de laboratório). Além disso, o particionamento `bioes_cnj20` manteve `ids_cnj20_livres.jsonl` (`128.243` docs / `34.235` CNJ-20) intactos para eventual experimento futuro sem vazamento.
  - **Segmentação completa (`n = 25.002` teste cego):** sem nenhum TAPT, `seg_stjiris` atingiu **`CORPO ±80 = 0,99656`**, **`ASSINATURA ±80 = 1,00000` (`0` chars de erro)**, **`Span Exato F1 = 0,993627`**, `IoU Macro = 0,998824` e `ECE = 0,000435`, com `56` dos `78–98` erros residuais concentrados em documentos estruturalmente ambíguos compartilhados por todos os backbones (teto da base), conforme `relatorio_final_segmentacao_finetune.md` (a fonte ficou no repositório de laboratório).

### 1.4 Conflito ontológico com a curadoria por Template Agressivo
- Na Classificação, o `TemplateMaskerAgressivo` abstrai nomes próprios, datas, valores e códigos previdenciários para isolar a *estrutura funcional* do ato, e descarta `CABECALHO` e `ASSINATURA_RODAPE`.
- No **NER**, esses mesmos elementos removidos ou mascarados (`POLO_ATIVO`, `POLO_PASSIVO`, `ADVOGADO`, `OAB`, `MAGISTRADO`, `ORGAO_JULGADOR`, `DATA_HORA`, `VALOR_CAUSA`, `NUMERO_PROCESSO`) **são justamente as entidades-alvo**, muitas delas localizadas exatamente nas bordas de cabeçalho e assinatura. Aplicar a mesma receita de curadoria do TAPT de classificação ao NER seria metodologicamente incompatível; portanto, manter o NER ancorado diretamente no DAPT integral (M3) preservou tanto a integridade de contexto quanto os índices de ouro.

---

## 2. Comparativo Direto Entre as Três Trilhas Pós-DAPT

| Trilha M5 | Entrada & Contexto | Supervisão Disponível | Fez TAPT em M4? | Modelo Selecionado | Resultado Final no Teste Cego |
| --- | --- | --- | :---: | --- | --- |
| **Classificação (`60` classes)** | Só `secoes.corpo`, truncamento `cabeca_cauda` (`512` tok) | `1` rótulo global por doc (`198.755` docs treino) | **Sim (`modelo_tapt_stj`)** | **`stjiris_tapt`** | **`F1-Macro = 0,8115` (`+0,64 pp` global; `+5,15 pp` `>512`)** |
| **NER (`11` classes `BIOES`)** | Texto completo, *sliding window* `512 / stride=64` | Densa por token (`109.007` docs / `332.550` win) | **Dispensado** *(direto M3)* | **`ner_stjiris`** | **`f1_cauda = 0,9486` (`dedup 0,9788`, `-9,6%` tempo L40)** |
| **Segmentação (`3-Estados`)** | Texto completo, *sliding window* `512 / stride=64` | Densa por token (`199.996` docs / `~566k` win) | **Dispensado** *(direto M3)* | **`seg_stjiris`** | **`Span F1 = 0,99363` / `CORPO ±80 = 0,99656` / `ASSIN = 1,0000`** |

---

## 3. Matriz de Reconciliação dos Ramos do Milestone 4

A tabela abaixo reconcilia os ramos originalmente previstos em [objetivo.md](objetivo.md) e no memorial de `25/11` com o estado verificado no repositório em `2026-12-07`:

| Ramo / Sub-ramo M4 | Pai Congelado (M3) | Estado Real em `2026-12-07` | Artefato / Evidência no Repositório | Destino em M5 |
| --- | --- | --- | --- | --- |
| **Classificação Funcional (`secoes.corpo`)** | `modelo_stj` (`67.212` vocab) | **Concluído e Validado** (`47.538` treino / `2.327` val, `PPL 2,1831 → 1,9735`) | [`workspace_tapt_l40/saida/modelo_tapt_stj/`](../../../estatisticas/m4_tapt/tapt_classificacao/workspace_tapt/saida/modelo_tapt_stj/receita_treino.json) e [`tapt_stj_mlm/receita_manifesto.json`](../../../estatisticas/m4_tapt/tapt_classificacao/receita_manifesto.json) | Alimentou `stjiris_tapt` (`F1-Macro = 0,8115`) |
| **Funcional — NER (`BIOES`)** | `modelo_stj` / `modelo_bert` | **Dispensado Formalmente** *(high-resource + `sliding window` + empate no teto)* | `docs/experimentos/ner/finetune/objetivo.md` (a fonte ficou no repositório de laboratório); [`06_tapt_mlm.py`](../../../experimentos/m3_dapt/adaptacao/workspace/novos_experimentos/base_comum/adaptacao/06_tapt_mlm.py) | Seguiu direto do DAPT (`ner_stjiris`) |
| **Estrutural — Segmentação (`3-Estados`)** | `modelo_stj` / `modelo_bert` | **Dispensado Formalmente** *(teto estrutural já em `99,36%–100%` direto do DAPT)* | `relatorio_final_segmentacao_finetune.md` (a fonte ficou no repositório de laboratório) | Seguiu direto do DAPT (`seg_stjiris`) |
| **Funcional — Resumo Abstrativo** | Não aplicável *(encoder-only BERT)* | **Não aplicável a TAPT BERT** *(trilha generativa própria em M5 via QLoRA/LongT5)* | — | Tratado em modelos generativos em M5 |
| **Ramo Sequencial (`cadeias CNJ`, `10–15%`)** | `modelo_stj` / `modelo_bert` | **Escopo Futuro / Não Materializado** *(receitas `extrategia1..9` em `09_montar_corpus_tapt.py` sem execução)* | [`09_montar_corpus_tapt.py`](../../../experimentos/m3_dapt/adaptacao/workspace/novos_experimentos/base_comum/adaptacao/09_montar_corpus_tapt.py) | Permanece opcional para pesquisa posterior (transição temporal de fases) |
| **Ramo Contrastivo explícito (pares similares/distintos)** | `modelo_stj` | **Não Materializado isoladamente** *(substituído na prática por curadoria `agressivo`, `long_tail_equilibrada` e currículo por PPL + Logit Adjustment em M5)* | `relatorio_final_classificacao_tipo_fino.md` (a fonte ficou no repositório de laboratório) | Fronteiras finas cobertas por `stjiris_tapt` |
