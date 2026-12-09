# M4 — Objetivo

Derivar os pré-treinos adaptativos de tarefa (TAPT) a partir do checkpoint congelado de [M3 (`modelo_stj`)](../m3_dapt_fundacao/relatorio.md), sem reabrir o DAPT nem permitir vazamento de processos ou templates entre splits de avaliação. Tarefa em regime *high-resource* sem desvio estrutural dispensa TAPT por escrito e aponta o fine-tuning diretamente para o DAPT.

| Ramo | Massa / Estratégia Real | Pai M3 / Destino | Estado em `2026-12-07` |
| --- | --- | --- | --- |
| **Classificação Funcional (`secoes.corpo`)** | `50.000` docs selecionados de `dapt_mlm_250000` via Template Agressivo (`max_md5=10`, $\alpha=0{,}50$), treinados sobre **texto real** em `doc_sentences` + `cabeca_cauda`, excluindo `17.963` processos (`val+teste`) | Pai `modelo_stj` (`67.212` vocab) → `modelo_tapt_stj` → M5 `stjiris_tapt` | **Concluído e Validado** |
| **Funcional — NER (`BIOES`)** | Dispensa formal: texto completo em janela deslizante `512/64` + `109.007` docs com perda densa por token (precedente `BC-06`); `ids_cnj20_livres.jsonl` (`128.243` docs) preservados intactos | Direto no DAPT `modelo_stj` → M5 `ner_stjiris` | **Dispensado Formalmente** |
| **Estrutural — Segmentação (`3-Estados`)** | Dispensa formal: texto completo em janela deslizante `512/64` + `199.996` docs em teto estrutural (`Span F1 = 0,99363`) | Direto no DAPT `modelo_stj` → M5 `seg_stjiris` | **Dispensado Formalmente** |
| **Funcional — Resumo Abstrativo** | Sem TAPT BERT (*encoder-only*); trilha generativa dedicada em M5 | M5 (modelos generativos / QLoRA) | **Não aplicável em BERT** |
| **Sequencial (`cadeias CNJ`, `10–15%`)** | Cadeias temporais do mesmo processo no corpus deduplicado (receitas `extrategia1..9` em `09_montar_corpus_tapt.py`) | Opcional sobre `modelo_stj` / `modelo_bert` | **Escopo futuro** *(não executado)* |
| **Contrastivo explícito** | Pares formais/efeito; na entrega atual substituído por curadoria `agressivo`, `long_tail_equilibrada` e currículo PPL em M5 | Coberto via `stjiris_tapt` + currículo PPL | **Escopo futuro** *(não executado)* |

Detalhamento técnico nos desdobramentos [01_curadoria_template_agressivo_e_mistura_tapt.md](01_curadoria_template_agressivo_e_mistura_tapt.md), [02_mudanca_doc_sentences_treino_tapt_e_impacto_cls.md](02_mudanca_doc_sentences_treino_tapt_e_impacto_cls.md) e [03_dispensa_tapt_ner_segmentacao_e_matriz_ramos.md](03_dispensa_tapt_ner_segmentacao_e_matriz_ramos.md).
