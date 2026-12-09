# M3 — Objetivo

Executar e validar o **Domain-Adaptive Pre-Training (DAPT)** via *Masked Language Modeling* (`MLM 15%` dinâmico com *Whole-Word Masking* e máscara de atenção em bloco 4D) sobre a massa deduplicada de M2 (`455.953` documentos em `8` buckets `np.memmap`), com vocabulário *cased* estendido e embeddings inicializados pela média dos subtokens originais, produzindo **modelos fundação auto-contidos** (`model.safetensors`) reutilizáveis em cascata para TAPT (M4) e ajuste fino supervisionado (M5).

## O que este marco entrega como fechado

- **Dois encoders `BERT-large` fundação adaptados integralmente em `2` épocas (`100%` dos pesos treináveis, `bf16`):**
  - `modelo_stj`: `STJ-IRIS` (`67.212` tokens, `372.781.708` parâmetros, `1.407.677` janelas/época, `20,22 h`, `eval_loss` Ép. 1 `0,5579` [`trainer_state.json`] → Ép. 2 `0,5133` / `PPL = 1,6708` [`relatorio_treino.json`]).
  - `modelo_bert`: `BERTimbau-large` (`67.030` tokens, `372.595.158` parâmetros, `1.454.774` janelas/época, `20,95 h`, `eval_loss` Ép. 1 `0,5361` [`trainer_state.json`] → Ép. 2 `0,4940` / `PPL = 1,6389` [`relatorio_treino.json`]).
- **Controle histórico `BC-05` (`modelo_stj_desotimizado`):** `888.301` textos pré-deduplicação, vocabulário `29.794`, `1` época em `40,70 h`, preservado apenas como linha de base de ablação.
- **Encerramento documentado do DAPT causal (`S5-nano`):** ReLoRA/QLoRA abortados por degradação e custo; `S5-nano` direcionado diretamente para TAPT/fine-tuning.

## Documentação Relacionada

- Relatório principal: [relatorio.md](relatorio.md)
- Desdobramento 1 (Arquitetura MLM e Embeddings): [01_arquitetura_dapt_mlm_e_inicializacao_embeddings.md](01_arquitetura_dapt_mlm_e_inicializacao_embeddings.md)
- Desdobramento 2 (Comparativo, 2 Épocas e Efetividade): [02_comparativo_modelos_dinamica_2_epocas_e_efetividade.md](02_comparativo_modelos_dinamica_2_epocas_e_efetividade.md)
- Desdobramento 3 (Modelos Fundação e Reuso em Cascata): [03_artefatos_fundacao_e_reuso_em_cascata.md](03_artefatos_fundacao_e_reuso_em_cascata.md)
