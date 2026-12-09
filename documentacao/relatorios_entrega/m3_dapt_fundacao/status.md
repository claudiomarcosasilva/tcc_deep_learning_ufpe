# M3 — Status

## Atualização — `2026-12-07` (Revisão 2 — Destaque `hibrido_equilibrado`, Máscara 4D *MosaicBERT* e Ordem sem *Shuffle* na Época 1)

- Detalhado em [01_arquitetura_dapt_mlm_e_inicializacao_embeddings.md](01_arquitetura_dapt_mlm_e_inicializacao_embeddings.md), [relatorio.md](relatorio.md) e [evidencias.md](evidencias.md) o uso efetivo do modo **`hibrido_equilibrado`** (`receita_manifesto.json`) em contraste com `full_sentences` (`BC-05`) e `doc_sentences`, a explicação matemática e prática da **máscara de atenção em bloco diagonal 4D (`[B, 1, L, L]` `bool`)** inspirada no **MosaicBERT (Portes et al., NeurIPS 2023)** e em **Krell et al. (2021)**, e o desligamento deliberado do *shuffle* na Época 1 via `AmostradorEpocas` (`bucket_000 → ... → bucket_007`) com embaralhamento apenas na Época 2.

---

## Atualização — `2026-12-07`

**Consolidado e auditado em profundidade.** A documentação do marco M3 foi expandida com os números completos de execução, dinâmica por quartis das duas épocas, detalhes de implementação e mapa de reuso downstream:

- Relatório principal reestruturado em [relatorio.md](relatorio.md), consolidando a comparação quantitativa entre `modelo_stj` (`20,22 h`, `PPL` Ép. 1 `1,7470` em `trainer_state.json` → Ép. 2 `1,6708` em `relatorio_treino.json`), `modelo_bert` (`20,95 h`, `PPL` `1,7093 → 1,6389`) e o controle em regime distinto pré-deduplicação `modelo_stj_desotimizado` (`40,70 h` em 1 época), além da síntese para o relatório IEEE/TCC.
- Desdobramentos criados: [01_arquitetura_dapt_mlm_e_inicializacao_embeddings.md](01_arquitetura_dapt_mlm_e_inicializacao_embeddings.md), [02_comparativo_modelos_dinamica_2_epocas_e_efetividade.md](02_comparativo_modelos_dinamica_2_epocas_e_efetividade.md) e [03_artefatos_fundacao_e_reuso_em_cascata.md](03_artefatos_fundacao_e_reuso_em_cascata.md).
- Governança atualizada em [objetivo.md](objetivo.md), [evidencias.md](evidencias.md), [gate.md](gate.md) e [destaques.md](destaques.md).

---

**Concluído nos dois encoders balanceados** em 2026-11-29. O artefato que o marco 4 herda são `modelo_bert` e `modelo_stj`, com `model.safetensors` e receita `concluido: true`.

`modelo_stj_desotimizado` também tem peso, e permanece o controle BC-05: vocabulário original, amostra de 888.301 do corpus antes da deduplicação, sem buckets. Não é o pai dos TAPTs.

O S5-nano não tem curva neste depósito. O passe foi abandonado (ReLoRA abortado, QLoRA sem ganho, subamostra causal desaconselhada). Segue para TAPT e fine-tuning.

Ainda fora da receita dos balanceados: semente e hash do corpus. A linhagem nomeia o caminho do dataset e a contagem de janelas, não um hash.
