# M6 — Objetivo

Encerrar o escopo deste TCC na integração ponta a ponta dos 4 micro-modelos campeões ([`01_pipeline_4_modelos_pje.py`](../../../novos_experimentos/pipeline_completo/01_pipeline_4_modelos_pje.py)), emitindo um elemento JSON estruturado canônico por documento processado ([`run_150k/resposta.jsonl`](../../../resumo_experimentos/pipeline_completo/run_150k/resposta.jsonl)).

O documento entra nos 3 encoders locais (`NER`, `Segmentação`, `Classificação` sobre `secoes.corpo`) e segue em paralelo via HTTP para o sumarizador `s5-nano` (`GGUF Q4_K_M`). A camada de **micro-RAG diferencial** ($t$ vs. $t-1$) e a integração na malha de simulação do **gêmeo digital de processo** ficam explicitamente delimitadas para o ciclo seguinte (fora do escopo entregue neste TCC).

## Campos do contrato canônico e fronteira de entrega

| Campo | Origem | Estado no TCC |
|---|---|---|
| Processo (`cnj20`), `id`, tipo PJe normalizado | M1 / Orquestrador | **Entregue** (`44.298` docs) |
| Seções em texto plano, com offsets (`CABECALHO` / `CORPO` / `ASSINATURA`) | Segmentador (`seg_stjiris`) | **Entregue** (`0` fallbacks) |
| Entidades com `start`, `end`, `confianca` e rótulo | NER (`ner_stjiris`) | **Entregue** (`403.656` spans) |
| Tipo funcional (`60` classes), confiança, margem e flag de abstenção | Classificador (`stjiris_tapt`) | **Entregue** (`1,02%` abstenção) |
| Síntese abstrativa e latências por estágio | Sumarizador (`s5-nano Q4_K_M`) | **Entregue** (`0` vazios; `0,86%` sem pontuação terminal) |
| Linhagem: seleção, semente, DAPT pai, TAPT, motor | Manifesto / Meta | **Entregue** (`selecao_processos.meta.json`) |
| `fase_anterior_consultada`, `delta` e tagueamento de 4 domínios | Micro-RAG / Gêmeo digital | **Projeto futuro** *(fora da entrega atual)* |

Um campo de tagueamento entre quatro domínios (jurídico-processual, médico-pericial, administrativo-previdenciário ou controle interno) e a comparação diferencial entre fases consecutivas pertencem ao estágio consumidor futuro sobre o JSON já produzido. O ciclo atual contém um único DAPT no PJe previdenciário, sem abrir quatro pré-treinos.
