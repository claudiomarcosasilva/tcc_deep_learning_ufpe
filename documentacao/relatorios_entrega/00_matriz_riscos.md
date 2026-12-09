# Matriz de riscos

A coluna de risco e a de controle vêm do memorial de 25 de novembro de 2026. A coluna de estado reflete o **fechamento auditado em 2026-12-09**. Fonte do estado: [00_estado.md](00_estado.md) e os `status.md` de cada marco.

| Etapa | Risco | Controle | Estado no repositório |
|---|---|---|---|
| Expansão de tokenizador | Fragmentação de sigla previdenciária e choque de gradiente nos embeddings novos | Média dos subtokens, limiar de frequência, porção antiga da matriz intacta no aquecimento | **Mitigado e medido em M2/M3.** Vocabulário *cased* `67.212` (`STJ-Iris`) e `67.030` (`BERTimbau-large`). Fertilidade `2,0566 → 1,8305` (`-10,99%`); inicialização pela média dos subtokens absorvida em `1.000` passos no DAPT (`22,02 → 3,46`). |
| Deduplicação abaixo de 500 mil | Memorização de despacho padrão e desperdício de passo | *Template Masking* (estilo *Drain*) e TF-IDF intra-classe em `06_deduplicacao_tfidf_template.py` | **Mitigado e medido em M2.** `corpus_deduplicado` (`455.953` docs, `139` tipos); `TV_tipo = 0,2324` vs. origem (`1.041.566`); `IEOT 0,6619 → 0,7242`. Subamostras fiéis `dapt_mlm_*` preservam `139/139` tipos (`TV_tipo = 0,000403` em `150k`). |
| DAPT e curriculum | Esquecimento catastrófico, mistura entre docs e reprodutibilidade | Warm-up, cosine decay, `8` buckets `np.memmap`, máscara 4D, artefato congelado e manifesto | **Concluído em M3 com ressalva.** `modelo_stj` (`20,22 h`) e `modelo_bert` (`20,95 h`) fechados em `2` épocas (`eval_loss` Ép. 1 em `trainer_state.json` + Ép. 2 em `relatorio_treino.json`). **Risco residual:** `receita_treino.json` não grava `seed` nem SHA-256 do dataset. |
| TAPTs isolados | Uma tarefa reescreve o peso das outras | Ramos leves isolados a partir do DAPT congelado | **Concluído no ramo funcional CLS + Dispensas.** `modelo_tapt_stj` (`50k` em `secoes.corpo`, `seed=42`, `zero_leakage=true`, `83,4 min`). NER e Segmentação dispensados de TAPT formalmente; ramos Sequencial e Contrastivo ficam para ciclo futuro. |
| Fine-tuning, quantização e rótulos *silver* | Fronteira ambígua, ausência de ouro humano em escala e perda em quantização 4-bit | Calibração/Viterbi nos encoders; LoRA BF16 (`S5-nano`) para resumo; validação `Q4_K_M` em produção | **Fechado em M5 com dois riscos residuais documentados:** (1) rótulos de treino/teste são *silver* (Base64+regex/LLM) sem auditoria humana estratificada em escala; (2) benchmark pareado `RES-05` (`N=2.500`, `ROUGE-L = 0,6866`) foi medido em `BF16`, enquanto `Q4_K_M` foi auditado operacionalmente em M6 (`44.298` docs, `0` vazios, `383` [`0,86%`] sem pontuação final). |
| Micro-RAG diferencial e gêmeo digital | Contexto longo perde o meio da história; o delta $t$ vs. $t-1$ exige histórico por CNJ | JSON canônico estruturado por peça entregue em M6; micro-RAG e gêmeo no ciclo seguinte | **Delimitado fora do TCC.** M6 entregou `44.298` processos (`1` peça/`CNJ-20` em `run_150k/resposta.jsonl`); comparação sequencial $t$ vs. $t-1$, micro-RAG e gêmeo permanecem para etapa futura. |

## Gates liberados e pendências pós-TCC

| Gate | Situação | Observação |
|---|---|---|
| M2 → M3 | **Liberado** | `455.953` docs deduplicados (`Drain + TF-IDF`), fertilidade, `IEOT`, Guiraud/Heaps e `8` buckets `np.memmap` medidos |
| M3 → M4/M5 | **Liberado (com ressalva)** | Diretórios auto-contidos `modelo_stj`/`modelo_bert` (`concluido: true`); incluir `seed` e SHA-256 em futuras receitas |
| M4 → M5 | **Liberado** | `modelo_tapt_stj` (`seed=42`) para Classificação e dispensas formais de TAPT para NER e Segmentação |
| M5 → M6 | **Liberado** | 4 campeões medidos em teste cego disjunto + VRAM; pendente reavaliação `N=2.500` em `Q4_K_M` e auditoria humana |
| M6 encerra | **Fechado no escopo TCC** | Elemento JSON estruturado emitido em `44.298` processos (`0` erros); micro-RAG diferencial $t$ vs. $t-1$ e gêmeo em ciclo futuro |
