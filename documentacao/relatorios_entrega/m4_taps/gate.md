# M4 — Gate

Estado: **Satisfeito no Ramo de Classificação Funcional e Fechado com Dispensas Formais para NER e Segmentação** (`2026-12-07`; ramos Sequencial/Contrastivo ficam registrados fora do escopo executado como pesquisa futura).

### Verificação dos 4 critérios de gate no ramo entregue (`Classificação Funcional`)

| Critério original do Gate | Entrega Verificada (`modelo_tapt_stj`) | Status |
| --- | --- | :---: |
| **Caminho do checkpoint distinto do DAPT** | [`resumo_experimentos/classificacao/workspace_tapt_l40/saida/modelo_tapt_stj/`](../../../resumo_experimentos/classificacao/workspace_tapt_l40/saida/modelo_tapt_stj/receita_treino.json) *(separado de `base_comum/dapt_bert/modelo_stj`)* | **OK** |
| **Identificador do artefato pai (M3 congelado)** | `modelo_stj` (`STJ-IRIS Large`, `vocab = 67.212`, `BertForMaskedLM`, sem reabertura do DAPT nem expansão adicional de vocab) | **OK** |
| **Identificador completo da fatia e critério anti-vazamento** | `50.000` docs misturados (`dapt_mlm_250000`, `long_tail_equilibrada`, $\alpha=0{,}50$, `max_md5=10`, `48.154` MD5s); exclusão de `17.963` processos de `processos_val_teste.txt` (`49.983` descartados) + `135` removidos por colisão de `md5` na val interna (`49.865` materializados, `zero_leakage = true` em processo/arquivo/md5); texto real `secoes.corpo` em `doc_sentences` + `cabeca_cauda` | **OK** |
| **Semente e reprodutibilidade** | `seed = 42`, SHA-256 gravado em [`receita_manifesto.json`](../../../resumo_experimentos/classificacao/tapt_stj_mlm/receita_manifesto.json), `integridade_bytes_ok = true`, `spans_round_trip_ok = true`, `concluido = true` | **OK** |

### Dispensas e ramos fora do escopo executado

- **NER (`BIOES`) e Segmentação (`3-Estados`):** formalmente **dispensados** de TAPT em M4 e direcionados ao DAPT congelado de M3 (`modelo_stj` / `modelo_bert`), conforme registrado em `docs/experimentos/ner/finetune/objetivo.md` (a fonte ficou no repositório de laboratório) e [03_dispensa_tapt_ner_segmentacao_e_matriz_ramos.md](03_dispensa_tapt_ner_segmentacao_e_matriz_ramos.md).
- **Ramo Sequencial (`cadeias CNJ`, `10–15%`) e Contrastivo explícito:** permanecem sem checkpoint materializado (`09_montar_corpus_tapt.py` apenas como receita de código), sem bloquear M5 ou M6.
