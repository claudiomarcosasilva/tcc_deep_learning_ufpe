# M4 — Status

## Atualização — `2026-12-07`

**Concluído no Ramo de Classificação Funcional e Fechado com Dispensas Formais (`NER` / `Segmentação`).** O marco M4 agora possui implementação, artefatos binários, checkpoint TAPT treinado e documentação técnica completa:

- **Relatório principal e desdobramentos criados:** [relatorio.md](relatorio.md), [01_curadoria_template_agressivo_e_mistura_tapt.md](01_curadoria_template_agressivo_e_mistura_tapt.md), [02_mudanca_doc_sentences_treino_tapt_e_impacto_cls.md](02_mudanca_doc_sentences_treino_tapt_e_impacto_cls.md) e [03_dispensa_tapt_ner_segmentacao_e_matriz_ramos.md](03_dispensa_tapt_ner_segmentacao_e_matriz_ramos.md).
- **Ramo entregue (`modelo_tapt_stj`):** curadoria via Template Agressivo (`122.087` MD5s → `50.000` docs / `48.154` MD5s únicos, excluindo `17.963` processos `val+teste`), tokenização sobre **texto real de `secoes.corpo`** em `doc_sentences` + `cabeca_cauda` (`47.538` janelas treino / `2.327` val, `zero_leakage = true`), treino `2` épocas em RTX 5060 Ti (`5.002,58 s`, `9,274 GiB`, `PPL 2,1831 → 1,8857 → 1,9735`), sustentando `stjiris_tapt` (`F1-Macro = 0,8115`, `+5,15 pp` em `>512` tokens).
- **Dispensas formais:** `NER` e `Segmentação` seguem diretamente do DAPT de M3 por ausência de *format shift*, supervisão densa por token e empate no teto estatístico em regime *high-resource*. Ramos Sequencial (`10–15%` cadeias CNJ) e Contrastivo explícito permanecem documentados como escopo futuro.
- **Governança atualizada:** [objetivo.md](objetivo.md), [evidencias.md](evidencias.md), [gate.md](gate.md) e [destaques.md](destaques.md).

---

> **Registro Histórico Arquivado (`2026-11-28`, superado pelo fechamento de `2026-12-07` acima):** antes da materialização de `modelo_tapt_stj` (`50k` em `secoes.corpo`) e da emissão das dispensas formais de `NER`/`Segmentação`, apenas o plano preliminar constava no repositório (com os ramos Sequencial e Contrastivo explícito permanecendo reservados para trabalho futuro pós-TCC).
