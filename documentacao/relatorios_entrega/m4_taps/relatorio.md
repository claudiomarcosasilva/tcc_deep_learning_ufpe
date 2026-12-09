# M4 — Relatório Consolidado de TAPT (`Classificação Funcional`) e Dispensas (`NER` / `Segmentação`)

**Estado do Marco:** **Concluído no Ramo de Classificação Funcional (`modelo_tapt_stj`) com Dispensas Formais Documentadas para `NER` e `Segmentação`** (consolidação documental em `2026-12-07`; execução em GPU em `2026-12-03`).

Este relatório consolida o **Milestone 4** — a derivação controlada de pré-treino adaptativo de tarefa (**TAPT — Task-Adaptive Pretraining**) a partir do modelo fundação congelado de [M3 (`modelo_stj`)](../m3_dapt_fundacao/relatorio.md) — com foco na **classificação funcional em `60` classes (`secoes.corpo`)**, na explicação técnica de como os **templates agressivos (`md5`) governam a curadoria enquanto o treino lê texto real**, na mudança arquitetural de **`hibrido_equilibrado` → `doc_sentences` + `cabeca_cauda`** e nos fundamentos empíricos e teóricos da **dispensa formal de TAPT em NER e Segmentação**.

> **Resumo-chave:** **O TAPT não é treinado sobre textos mascarados com placeholders** (`<NOME_PROPRIO>`, `<NUM>`). Os templates agressivos (`122.087` MD5s) atuam apenas como camada de deduplicação, rotulagem econômica e controle de variedade para selecionar **`50.000` documentos** (`48.154` MD5s únicos = `96,31%`, *zero leakage* absoluto frente a validação e teste); a tokenização de `tapt_stj_mlm/` extrai e pré-treina diretamente sobre o texto jurídico original de **`secoes.corpo`**.

---

## Mapa da Documentação do M4

| Documento | Papel e Conteúdo |
| --- | --- |
| **[relatorio.md](relatorio.md)** *(este arquivo)* | Síntese executiva, fluxo ponta a ponta, esclarecimento template vs. texto real, resumo de métricas e texto-síntese para o TCC/IEEE |
| **[01_curadoria_template_agressivo_e_mistura_tapt.md](01_curadoria_template_agressivo_e_mistura_tapt.md)** | Prova no código/round-trip, anatomia do `TemplateMaskerAgressivo`, base teórica de generalização e métricas de `relatorio_mistura_tapt.json` |
| **[02_mudanca_doc_sentences_treino_tapt_e_impacto_cls.md](02_mudanca_doc_sentences_treino_tapt_e_impacto_cls.md)** | Migração `hibrido_equilibrado → doc_sentences + cabeca_cauda`, shards `tapt_stj_mlm`, treino RTX 5060 Ti (`PPL 2,18 → 1,97`) e impacto no `stjiris_tapt` (`F1 = 0,8115`) |
| **[03_dispensa_tapt_ner_segmentacao_e_matriz_ramos.md](03_dispensa_tapt_ner_segmentacao_e_matriz_ramos.md)** | Os 4 pilares da dispensa de TAPT em NER e Segmentação + matriz de reconciliação de todos os ramos do memorial (`25/11`) |
| **[objetivo.md](objetivo.md)** · **[evidencias.md](evidencias.md)** · **[gate.md](gate.md)** · **[status.md](status.md)** · **[destaques.md](destaques.md)** | Governança, matriz de evidências auditadas, gate satisfeito para o ramo entregue, destaques e histórico |

---

## Fluxo Ponta a Ponta do Milestone 4

```mermaid
flowchart LR
    M3["M3 Congelado: modelo_stj (67.212 vocab, DAPT hibrido_equilibrado)"] --> BIF{"Decisao de Ramo M4"}
    BIF -->|"Format shift (so corpo + 512 tok)"| TPL["prepara_template_classificador.py: Template Agressivo (122.087 MD5s)"]
    BIF -->|"Texto completo + sliding window 512/64"| DIR["Dispensa Formal TAPT: NER (f1_cauda 0,9486) e Seg (Span F1 0,9936)"]
    TPL --> ROT["prospecta_api + gerar_split_processo.py: 60 classes + processos_val_teste.txt"]
    ROT --> MIX["misturador_tapt.py: 50.000 docs (alpha=0,50, max_md5=10, 48.154 MD5s, zero leakage)"]
    MIX --> BIN["dataset_creator_mlm.py: texto REAL secoes.corpo (doc_sentences + cabeca_cauda)"]
    BIN --> TRE["treinar_tapt_bert.py: modelo_tapt_stj (2 ep., 83,4m, PPL 2,1831 -> 1,9735)"]
    TRE --> M5["M5 Classificador: stjiris_tapt (F1-Macro 0,8115, +5,15 pp em >512 tok)"]
```

---

## 1. Curadoria via Template Agressivo sobre Texto Real (`secoes.corpo`)

Conforme demonstrado em [01_curadoria_template_agressivo_e_mistura_tapt.md](01_curadoria_template_agressivo_e_mistura_tapt.md), o pipeline combinou [`prepara_template_classificador.py`](../../../experimentos/m5_classificacao/preparacao/workspace/novos_experimentos/classificacao/prepara_template_classificador.py), [`gerar_split_processo.py`](../../../experimentos/m5_classificacao/preparacao/workspace/novos_experimentos/classificacao/gerar_split_processo.py) e [`misturador_tapt.py`](../../../experimentos/m4_tapt/tapt_classificacao/workspace/novos_experimentos/classificacao/tapt/misturador_tapt.py):

- **Papel do Template Agressivo:** comprimiu `250.000` peças de `dapt_mlm_250000` em **`122.087` moldes únicos (`51,17%` de compressão)** mascarando dados pessoais/variáveis (`<COD_PREV>`, `<NOME_PROPRIO>`, `<NUM>` fora de citações normativas) com proteção de **36 expressões institucionais/previdenciárias**, viabilizando rotulagem integral em `DeepSeek-V4-Flash` (\$7,83) + reconvergência da cauda longa (`taxonomia_v1`, `60` classes).
- **Por que não treinar sobre strings mascaradas:** nos binários gravados por [`dataset_creator_mlm.py`](../../../experimentos/m4_tapt/tapt_classificacao/workspace/novos_experimentos/classificacao/tapt/dataset_creator_mlm.py), **o texto alimentado ao BERT é o `secoes.corpo` autêntico do documento**, preservando 100% da sintaxe e do vocabulário que o classificador encontrará no fine-tuning e em produção. O template (`md5`) serve para **cobertura e regularização**:
  1. **Duplo *zero leakage*:** descarta **`49.983` documentos** pertencentes aos `17.963` processos de validação/teste do classificador (`processos_val_teste.txt`), mais `854` textos com `< 10` palavras, restando `199.163` elegíveis; na validação interna do TAPT, remove ainda `135` docs com `md5` repetido (`md5_em_comum = 0`).
  2. **Teto anti-*boilerplate* (`max_docs_por_md5 = 10`):** poda `33.798` clones de cartório (`199.163 → 165.365`), garantindo **`48.154` MD5s distintos em `50.000` documentos (`96,31%`)**, priorizando internamente exemplares com maior riqueza lexical de Guiraud.
  3. **Cobertura de variantes e cauda longa (`long_tail_equilibrada`, $\alpha = 0{,}50$):** mantém **`76/76` classes ativas** (`63` etiquetas consolidadas + `13` fallbacks `tipo_documento_agrupado` para `template_invalido`), quase triplica o peso das `19` classes raras (`0,99% → 2,82%`), eleva peças extensas `> 512` tokens (`33,22% → 37,07%`) e aumenta a entropia normalizada (`0,8666 → 0,9298`).

---

## 2. Mudança para `doc_sentences`, Treino TAPT e Impacto no Classificador

Conforme detalhado em [02_mudanca_doc_sentences_treino_tapt_e_impacto_cls.md](02_mudanca_doc_sentences_treino_tapt_e_impacto_cls.md):

- **Mudança deliberada de empacotamento (`hibrido_equilibrado` → `doc_sentences` + `cabeca_cauda`):** enquanto o DAPT (M3) usou texto completo em janelas multi-documento `hibrido_equilibrado` (`89,87%` preenchimento, `stride=64`), o TAPT adotou **`doc_sentences` estrito (`1` doc/janela, `janelas_multidoc_total = 0`, `57,35%` preenchimento)** exclusivamente sobre `secoes.corpo`, aplicando truncamento **`cabeca_cauda` (`255 + 255` tokens úteis)** aos `17.843` documentos `> 512` tokens. Com isso, o MLM ensina o token `[CLS]` e a máscara 4D (`[B, 1, L, L]` `bool`) a integrar exórdio e dispositivo **sem *train–test shift*** frente ao classificador (`02_treinar_avaliar_cls_tipo_fino.py` e [`testa_classificador_stjiris_colab.ipynb`](../../../experimentos/m5_classificacao/tipo_fino/workspace/novos_experimentos/classificacao/testa_classificador_stjiris_colab.ipynb)).
- **Execução na RTX 5060 Ti (`15,48 GiB`) — [`modelo_tapt_stj`](../../../estatisticas/m4_tapt/tapt_classificacao/workspace_tapt/saida/modelo_tapt_stj/receita_treino.json):**
  - Materializados **`47.538` janelas de treino** (`4` shards estratificados, `13.958.001` tokens úteis/época) + **`2.327` janelas de validação** (`2` shards, `686.306` tokens).
  - Treinado por **`2` épocas (`1.486` passos)** em **`5.002,58 s` (`83,4 min`)**, `batch 8 × accum 8 = 64`, `lr = 1e-5` (cosine, `warmup = 148`), `prob_mascara = 0,15` WWM, `bf16`, pico de **`9,274 GiB` VRAM** (`5.587` tok/s), mantendo Época 1 ordenada nos buckets e *shuffle* na Época 2.
  - Perplexidade de validação caiu de **`2,1831` (`step 0`) → `1,8857` (`ép. 1.0`, `-13,62%`) → `1,9735` (`ép. 2.0`, `-9,60%`)**, com `train_loss/8` caindo monotonicamente nos 4 quartis (`0,7633 → 0,7185`).
- **Reflexo na Classificação (M5, teste cego `n = 24.851`):** `stjiris_tapt` liderou a Sondagem 1 curta (**`0,3983`**, `+5,04 pp` sobre o controle desotimizado), a Validação XL (`0,7334`, `27` vitórias por classe) e venceu o treino completo com **`F1-Macro = 0,8115`** (`+0,64 pp` global vs. `0,8051`; `45 × 14` classes), **`md5_inedito = 0,7213`**, **`cauda_reconvergida = 0,6905`** (`+1,52 pp`) e **`truncado_cabeca_cauda (> 512) = 0,7004`** (**`+5,15 pp`**).

---

## 3. Dispensa em NER e Segmentação e Status dos Demais Ramos

Conforme consolidado em [03_dispensa_tapt_ner_segmentacao_e_matriz_ramos.md](03_dispensa_tapt_ner_segmentacao_e_matriz_ramos.md):

- **Por que NÃO houve TAPT em NER (nem em Segmentação):** (1) **ausência de *format shift*** (ambas consomem texto completo com *sliding window* `512/64`, idêntico ao DAPT); (2) **supervisão densa por token** (`205,12M` tokens no NER e `238,92M` na Segmentação, contra `1` rótulo escalar global na classificação); (3) **regime *high-resource* no mesmo domínio já coberto pelo DAPT** (`ner_stjiris` `f1_cauda = 0,9486`, `dedup = 0,9788`; `seg_stjiris` `Span F1 = 0,99363`, ambos em empate estatístico no teto); e (4) **incompatibilidade do Template Agressivo**, pois NER extrai exatamente nomes, datas, valores e bordas de cabeçalho/assinatura removidos na classificação. A dispensa formal consta em `docs/experimentos/ner/finetune/objetivo.md` (a fonte ficou no repositório de laboratório), preservando intactos os `128.243` docs de `ids_cnj20_livres.jsonl`.
- **Demais ramos do memorial de 25/11:** o ramo **Sequencial (`cadeias CNJ`, `10–15%`)** e o ramo **Contrastivo explícito** permanecem não materializados como escopo futuro (com [`09_montar_corpus_tapt.py`](../../../experimentos/m3_dapt/adaptacao/workspace/novos_experimentos/base_comum/adaptacao/09_montar_corpus_tapt.py) e `06_tapt_mlm.py` registrados no protocolo).

---

## Síntese para o Relatório Final (TCC / IEEE)

> O Milestone 4 implementou uma arquitetura seletiva de Task-Adaptive Pretraining (TAPT): o pré-treino de tarefa foi concentrado na **Classificação Funcional (`60` classes sobre `secoes.corpo`)**, única trilha com mudança geométrica severa frente ao DAPT (`512` tokens sem janela deslizante e supressão de cabeçalho/assinatura), e **formalmente dispensado no NER e na Segmentação** por operarem diretamente sobre texto integral em regime *high-resource* com supervisão densa por token. Para maximizar a diversidade redacional sem memorização de modelos repetitivos de cartório, aplicou-se curadoria guiada por **Template Agressivo** (`TemplateMaskerAgressivo` + TF-IDF `0,60`, comprimindo `250.000` peças para `122.087` moldes `md5`), impondo teto `max_docs_por_md5 = 10`, reponderação sublinear de cauda longa ($\alpha = 0{,}50$) e exclusão rigorosa dos `17.963` processos de validação e teste (`49.983` docs descartados; *zero leakage*). Crucialmente, os templates orientaram apenas a seleção da amostra (`50.000` peças com `48.154` MD5s distintos = `96,31%`), enquanto o BERT MLM foi pré-treinado sobre o **texto natural original de `secoes.corpo`** em modo `doc_sentences` estrito com truncamento `cabeca_cauda` (`255 + 255` tokens), espelhando o formato exato da inferência. Partindo de `modelo_stj`, o TAPT (`47.538` janelas de treino, `2` épocas em `bf16` na RTX 5060 Ti, `83,4 min`) reduziu a perplexidade de validação de `2,1831` para `1,8857` (ép. 1) e `1,9735` (ép. 2), sustentando o desempenho do classificador final `stjiris_tapt` (`F1-Macro = 0,8115`, `cauda = 0,6905`, `> 512 tok = 0,7004`).
