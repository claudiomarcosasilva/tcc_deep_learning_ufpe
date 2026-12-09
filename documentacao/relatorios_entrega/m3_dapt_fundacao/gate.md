# M3 — Gate

Estado: **satisfeito para abrir todos os ramos de TAPT (M4) e ajuste fino supervisionado (M5) sobre os dois encoders fundação balanceados.**

Cada um de `modelo_stj` e `modelo_bert` em `resumo_experimentos/base_comum/dapt_bert/` atende integralmente aos requisitos operacionais do marco:

1. **Pesos completos e auto-contidos:** **Atendido.** `model.safetensors` gravado com 100% dos parâmetros treináveis (`372.781.708` em `modelo_stj` e `372.595.158` em `modelo_bert`), pronto para reuso em cascata ([03_artefatos_fundacao_e_reuso_em_cascata.md](03_artefatos_fundacao_e_reuso_em_cascata.md)).
2. **Coerência vocabulário × inicialização × `config.json`:** **Atendido.** Vocabulários *cased* coincidentes (`67.212` e `67.030`), `prefixo_de_ids_estavel = true`, `37.402` / `37.220` linhas inicializadas pela média dos subtokens de origem (+ `16` por média global com $\sigma=0,01$) e `tie_weights()` aplicado.
3. **Treino integral de 2 épocas com telemetria validada:** **Atendido.** `receita_treino.json` marca `concluido: true` após `43.990` e `45.462` passos (`20,22 h` e `20,95 h`), queda consistente de `eval_loss` e perplexidade entre Época 1 e Época 2 (`1,747 → 1,671` e `1,709 → 1,639`) e `experiment_report.json` validado em `python3 -m telemetria validar` ([02_comparativo_modelos_dinamica_2_epocas_e_efetividade.md](02_comparativo_modelos_dinamica_2_epocas_e_efetividade.md)).
4. **Restrições e exceções registradas conforme [00_protocolo.md](../00_protocolo.md):**
   - `receita_treino.json` registra o caminho completo do dataset de buckets e as contagens de janelas (`1.407.677` e `1.454.774`), mas **não contém `seed` nem hash SHA-256 do corpus**; a rastreabilidade é mantida pelo diretório exato do manifesto de origem.
   - `modelo_stj_desotimizado` (`BC-05`, pré-deduplicação) **não abre ramo de derivação**, permanecendo exclusivamente como baseline de ablação em M5.
   - O `S5-nano` **não possui artefato DAPT** (passe causal abortado), seguindo diretamente para M4/M5.

**O que este gate libera:** alimenta o TAPT de classificação em [../m4_taps/relatorio.md](../m4_taps/relatorio.md) (`modelo_tapt_stj`) e os ajustes finos de NER BIOES, Classificação (60 classes), Segmentação Tripartite e Sumarização em [../m5_finetune_testes/relatorio.md](../m5_finetune_testes/relatorio.md).
