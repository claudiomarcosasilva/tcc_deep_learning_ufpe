# Links de Download — Modelos, Massas e Cadernos Google Colab (TCC PJe-TRF3)

Os mesmos 19 arquivos, com nome de uso e célula de download, estão no caderno [`indice_materiais_colab.ipynb`](notebooks/indice_materiais_colab.ipynb).

Esta página centraliza todos os **19 artefatos hospedados no Google Drive** do projeto — organizados em **Modelos Treinados**, **Massa Processada (`40k`)**, **Cadernos de Inferência/Teste ao Vivo** e **Cadernos de Análises & Telemetria** — junto aos respectivos atalhos diretos para abrir no Google Colab e aos espelhos locais no repositório.

- **Índice principal da entrega final:** [`00_indice.md`](00_indice.md)
- **Estatísticas e telemetria consolidada:** [`estatisticas_treino.md`](estatisticas_treino.md)
- **Base metodológica unificada:** [`referencias_tecnicas.md`](referencias_tecnicas.md)

---

## 1. Modelos Treinados (Checkpoints, Fundação DAPT e GGUF)

| Artefato | Papel no Pipeline | Descrição Técnica | ID no Google Drive | Link de Download (Google Drive) |
| :--- | :--- | :--- | :--- | :--- |
| **`s5-nano` Quantizado (`Q4_K_M`)** | **M5 / M6 — Resumo (Produção)** | `Qwen3.5-4B` / `maritaca-ai/S5-nano` (`LoRA 30k`) fundido e quantizado em `GGUF 4-bit` (`2,55 GiB`) para Ollama / `llama.cpp` | `1YKyjlhbsr8ZV1oBH9dkkSrfl2h7sZniY` | [Download Google Drive](https://drive.google.com/file/d/1YKyjlhbsr8ZV1oBH9dkkSrfl2h7sZniY/view?usp=drive_link) |
| **`s5-nano` Expandido (Fundido `BF16`)** | **M5 — Resumo (Pesos Densos)** | Modelo `S5-nano` (`4,21B` parâmetros) após fusão algébrica do adaptador LoRA `30k` em `BF16` (`7,83 GiB`, `tie_word_embeddings=true`) | `1JFQpV-goAvDj1hfYY_o4put-XoneGJ_9` | [Download Google Drive](https://drive.google.com/file/d/1JFQpV-goAvDj1hfYY_o4put-XoneGJ_9/view?usp=drive_link) |
| **Modelo NER (`ner_stjiris`)** | **M5 — Extração de Entidades** | `STJ-IRIS Large` (`67,2k` vocab) ajustado em `40` rótulos `BIOES` com decodificação restrita de Viterbi | `1OXY7xs917yEc--20MkmPJ8NQlXtQ1rf9` | [Download Google Drive](https://drive.google.com/file/d/1OXY7xs917yEc--20MkmPJ8NQlXtQ1rf9/view?usp=drive_link) |
| **Modelo Segmentação (`seg_stjiris`)** | **M5 — Segmentação Estrutural** | `STJ-IRIS Large` (`67,2k` vocab) em `3` estados monotônicos (`CABECALHO` / `CORPO` / `ASSINATURA`) + Viterbi $O(T)$ | `1HgVmd9FQWyPAWJ_1iTxkr2WJpMh2ZLzx` | [Download Google Drive](https://drive.google.com/file/d/1HgVmd9FQWyPAWJ_1iTxkr2WJpMh2ZLzx/view?usp=drive_link) |
| **Modelo Classificador (`stjiris_tapt`)** | **M5 — Classificação Tipo Fino** | `STJ-IRIS Large` pós-TAPT (`67,2k` vocab) com cabeça linear de `60` classes finas e truncamento Cabeça+Cauda | `12oZsJf1y9jApeVyqm1wAn08bnnlE9UA-` | [Download Google Drive](https://drive.google.com/file/d/12oZsJf1y9jApeVyqm1wAn08bnnlE9UA-/view?usp=drive_link) |
| **Modelo `STJ-IRIS` Apenas DAPT (`modelo_stj`)** | **M3 — Fundação Compartilhada** | Checkpoint fundação pós-DAPT (`2` épocas MLM, `1,36B` tokens úteis, `67.212` tokens) sem fine-tuning de tarefa | `1ssGqeQzeLX2Yl2kjMVU2Wl6DRuik6cSE` | [Download Google Drive](https://drive.google.com/file/d/1ssGqeQzeLX2Yl2kjMVU2Wl6DRuik6cSE/view?usp=drive_link) |

---

## 2. Massa Processada pelo Pipeline Completo (`40k`)

| Artefato | Conteúdo e Origem | ID no Google Drive | Link de Download (Google Drive) |
| :--- | :--- | :--- | :--- |
| **Massa `40k` Pipeline Completo** | Saída integral de **`40.000` documentos** processados ponta a ponta pelos 4 modelos em cadeia (`NER` $\to$ `Segmentação` $\to$ `Classificação` $\to$ `Resumo`) | `11trfCt3MpNHdo6tBMMkmHdwa0N5Mogkg` | [Download Google Drive](https://drive.google.com/file/d/11trfCt3MpNHdo6tBMMkmHdwa0N5Mogkg/view?usp=drive_link) |

---

## 3. Cadernos Google Colab — Inferência, Pipeline Integrado e Teste ao Vivo

| Caderno | Escopo Funcional | ID no Google Drive | Google Drive | Abrir no Colab | Cópia Local no Repositório |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`pipeline_completo_4_modelos_colab`** | Orquestração ponta a ponta dos **4 modelos** (`NER` $\to$ `Seg` $\to$ `Cls` $\to$ `Resumo`), processamento em lote com retomada e UI Gradio unificada | `1CkrDMFSKu6BdYCWyLOTjVDSYTMZBv9LG` | [Drive](https://drive.google.com/file/d/1CkrDMFSKu6BdYCWyLOTjVDSYTMZBv9LG/view?usp=drive_link) | [Colab](https://colab.research.google.com/drive/1CkrDMFSKu6BdYCWyLOTjVDSYTMZBv9LG) | [`pipeline_completo_4_modelos_colab.ipynb`](../../experimentos/m6_orquestracao/pipeline/workspace/novos_experimentos/pipeline_completo/pipeline_completo_4_modelos_colab.ipynb) |
| **`testa_ner`** | Teste isolado de **NER** (`ner_stjiris` `BIOES` + Viterbi), inspeção nas amostras JSONL (`exemplo.jsonl` / `exemplo_completo.jsonl`) e UI Gradio | `1eKuG6EucD-aysZrxsvsBt4U05dde6SqK` | [Drive](https://drive.google.com/file/d/1eKuG6EucD-aysZrxsvsBt4U05dde6SqK/view?usp=drive_link) | [Colab](https://colab.research.google.com/drive/1eKuG6EucD-aysZrxsvsBt4U05dde6SqK) | [`notebooks/testa_ner.ipynb`](notebooks/testa_ner.ipynb) |
| **`testa_segmentacao`** | Teste isolado de **Segmentação** (`seg_stjiris` 3 estados + Viterbi monotônico $O(T)$), amostra `amostra_ner_750.jsonl` e UI Gradio | `1y9FwBCCnQlwk--SAS9dYe4nERMPJ7g_A` | [Drive](https://drive.google.com/file/d/1y9FwBCCnQlwk--SAS9dYe4nERMPJ7g_A/view?usp=drive_link) | [Colab](https://colab.research.google.com/drive/1y9FwBCCnQlwk--SAS9dYe4nERMPJ7g_A) | [`notebooks/testa_segmentacao.ipynb`](notebooks/testa_segmentacao.ipynb) |
| **`teste_classificador`** | Teste isolado de **Classificação Tipo Fino** (`60` classes `stjiris_tapt`, truncamento Cabeça+Cauda Top-K) e UI Gradio | `1D1K_k1FKlU_gQ5XKRXXyxlmizL23LKQK` | [Drive](https://drive.google.com/file/d/1D1K_k1FKlU_gQ5XKRXXyxlmizL23LKQK/view?usp=drive_link) | [Colab](https://colab.research.google.com/drive/1D1K_k1FKlU_gQ5XKRXXyxlmizL23LKQK) | [`notebooks/teste_classificador.ipynb`](notebooks/teste_classificador.ipynb) |
| **`testa_resumo`** | Teste isolado de **Resumo Abstrativo** (`S5-nano` `GGUF Q4_K_M` via servidor Ollama no Colab), truncamento `35%/65%` e UI Gradio | `17Mgocpv2s8Er7JJHwhSoWcXNOmWM68Kc` | [Drive](https://drive.google.com/file/d/17Mgocpv2s8Er7JJHwhSoWcXNOmWM68Kc/view?usp=drive_link) | [Colab](https://colab.research.google.com/drive/17Mgocpv2s8Er7JJHwhSoWcXNOmWM68Kc) | [`notebooks/testa_resumo.ipynb`](notebooks/testa_resumo.ipynb) |

---

## 4. Cadernos Google Colab — Análises Quantitativas, Gráficos e Telemetria

| Caderno | Escopo Analítico | ID no Google Drive | Google Drive | Abrir no Colab | Cópia Local no Repositório |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`telemetria_geral`** | Consolidação global de hardware, tempos, VRAM, curvas de convergência e deploy (`DAPT` $\to$ `TAPT` $\to$ `NER` $\to$ `Seg` $\to$ `Cls` $\to$ `Resumo Qwen3.5`) | `1nM2UXwnAkjugWzdiLtEEcvyq_U8pUk0m` | [Drive](https://drive.google.com/file/d/1nM2UXwnAkjugWzdiLtEEcvyq_U8pUk0m/view?usp=drive_link) | [Colab](https://colab.research.google.com/drive/1nM2UXwnAkjugWzdiLtEEcvyq_U8pUk0m) | [`notebooks/telemetria_geral.ipynb`](notebooks/telemetria_geral.ipynb) |
| **`analise_ner_finetune_colab`** | Análise profunda do NER supervisionado (`ner_stjiris`, `ner_bert`, `desotimizado`, smokes, box plots e ablações zero-shot `NER-10`/`NER-11`) | `1-dah41IGV6AaRBwUR6eef2LDfLovV9Ec` | [Drive](https://drive.google.com/file/d/1-dah41IGV6AaRBwUR6eef2LDfLovV9Ec/view?usp=drive_link) | [Colab](https://colab.research.google.com/drive/1-dah41IGV6AaRBwUR6eef2LDfLovV9Ec) | [`notebooks/analise_ner_finetune_colab.ipynb`](notebooks/analise_ner_finetune_colab.ipynb) |
| **`analise_segmentacao_finetune_colab`** | Análise profunda da Segmentação (`Viterbi` $0\to 1\to 2$, reacerto de buckets `v1 -> v2`, IoU e ablações `seg_stjiris` vs. controles) | `1ItyLWO13uJKoCXLj7UB1KBGS60JlrJ7c` | [Drive](https://drive.google.com/file/d/1ItyLWO13uJKoCXLj7UB1KBGS60JlrJ7c/view?usp=drive_link) | [Colab](https://colab.research.google.com/drive/1ItyLWO13uJKoCXLj7UB1KBGS60JlrJ7c) | [`notebooks/analise_segmentacao_finetune_colab.ipynb`](notebooks/analise_segmentacao_finetune_colab.ipynb) |
| **`analise_classificacao_finetune_colab`** | Análise profunda da Classificação (`RTX 5060 Ti`, `121,7k` PPL templates, currículo `Q1..Q4`, *Logit Adjustment* $\tau^*$ e ganho em `>512`) | `1V2pCQFkmfpaF2jMF4RPaOzMvTlkXNVXo` | [Drive](https://drive.google.com/file/d/1V2pCQFkmfpaF2jMF4RPaOzMvTlkXNVXo/view?usp=drive_link) | [Colab](https://colab.research.google.com/drive/1V2pCQFkmfpaF2jMF4RPaOzMvTlkXNVXo) | [`notebooks/analise_classificacao_finetune_colab.ipynb`](notebooks/analise_classificacao_finetune_colab.ipynb) |
| **`analise_resumo_finetune_colab`** | Análise profunda da destilação *black-box* (`DeepSeek -> S5-nano` LoRA `30k`), fusão `BF16`, quantização `GGUF Q4_K_M` e bootstrap `2.500` docs | `1BtNbUWzETXJ7zJdouKqOqMeHRtIDA0WU` | [Drive](https://drive.google.com/file/d/1BtNbUWzETXJ7zJdouKqOqMeHRtIDA0WU/view?usp=drive_link) | [Colab](https://colab.research.google.com/drive/1BtNbUWzETXJ7zJdouKqOqMeHRtIDA0WU) | [`notebooks/analise_resumo_finetune_colab.ipynb`](notebooks/analise_resumo_finetune_colab.ipynb) |
| **`comparacao_buckets`** | Auditoria de invariância `TVD`, distribuição por tipo e progressão de dificuldade entre *shards* (`M2`) | `1G7KjLwtIp7WdiwQ3cwgYBZ6tod9BLPdu` | [Drive](https://drive.google.com/file/d/1G7KjLwtIp7WdiwQ3cwgYBZ6tod9BLPdu/view?usp=drive_link) | [Colab](https://colab.research.google.com/drive/1G7KjLwtIp7WdiwQ3cwgYBZ6tod9BLPdu) | [`tratamento_dados/comparacao_buckets.ipynb`](tratamento_dados/comparacao_buckets.ipynb) |
| **`comparacao_massas`** | Comparativo estatístico entre massas brutas, deduplicação `Drain + TF-IDF` e subamostras fiéis (`M2`) | `17yMuCWCx_3tt-1ouwNrICLgwO8KFaIXE` | [Drive](https://drive.google.com/file/d/17yMuCWCx_3tt-1ouwNrICLgwO8KFaIXE/view?usp=drive_link) | [Colab](https://colab.research.google.com/drive/17yMuCWCx_3tt-1ouwNrICLgwO8KFaIXE) | [`tratamento_dados/comparacao_massas.ipynb`](tratamento_dados/comparacao_massas.ipynb) |

---

## 5. Como Baixar Qualquer Artefato via CLI (`gdown`)

Em terminal Linux ou célula do Google Colab, basta informar o ID listado nas tabelas acima:

```bash
pip install -q gdown

# Exemplo: baixar o modelo quantizado s5-nano (Q4_K_M)
gdown --id 1YKyjlhbsr8ZV1oBH9dkkSrfl2h7sZniY -O s5-nano-pje-resumo-Q4_K_M.gguf

# Exemplo: baixar o checkpoint NER (ner_stjiris)
gdown --id 1OXY7xs917yEc--20MkmPJ8NQlXtQ1rf9

# Exemplo: baixar a massa 40k processada pelo pipeline completo
gdown --id 11trfCt3MpNHdo6tBMMkmHdwa0N5Mogkg
```
