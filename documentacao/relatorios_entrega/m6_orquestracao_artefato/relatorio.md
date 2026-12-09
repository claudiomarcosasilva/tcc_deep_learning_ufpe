# M6 — Relatório de Orquestração e do Artefato Final

**Estado do Marco:** **Fechado no escopo do TCC** *(2026-12-07)* — os **4 micro-modelos campeões de M5** foram integrados em um **orquestrador único** ([`01_pipeline_4_modelos_pje.py`](../../../experimentos/m6_orquestracao/pipeline/workspace/novos_experimentos/pipeline_completo/01_pipeline_4_modelos_pje.py)) e validados em escala sobre **`44.298` processos distintos CNJ-20** do PJe-TRF3 (`run_150k/resposta.jsonl`), com **zero erros de execução**.

Os módulos de **micro-RAG diferencial** (consulta entre fases sucessivas), **gêmeo digital de processo** e malhas `SUPE`/`TOC` permanecem explicitamente delimitados como **projeto futuro consumidor** deste artefato canônico.

---

## 1. Arquitetura do Orquestrador Único (`01_pipeline_4_modelos_pje.py`)

O script [`01_pipeline_4_modelos_pje.py`](../../../experimentos/m6_orquestracao/pipeline/workspace/novos_experimentos/pipeline_completo/01_pipeline_4_modelos_pje.py) consolida, em um único processo Python (`Neuron`, GPU RTX 5060 Ti `16 GB VRAM` + servidor HTTP local para o decoder quantizado), a execução em cadeia dos 4 motores sobre um objeto transiente em memória (`DocumentoTransiente`), persistindo linha a linha em `resposta.jsonl` com retomada automática por `id`.

```mermaid
flowchart LR
    SEL["1. Selecao CNJ-20 (seed=42) -> 1 peca/processo (114.168 unicos de 1.042.907)"] --> NORM["2. normalizar_tipo_legivel (tipo_pje)"]
    NORM --> NER["3. MotorNER (ner_stjiris | 11 classes + Viterbi BIOES)"]
    NER --> SEG["4. MotorSegmentacao (seg_stjiris | 3 estados + Viterbi Monotonico)"]
    SEG -->|"Recorte limpo: secoes.corpo"| CLS["5. MotorClassificacao (stjiris_tapt | 60 classes + limiar/margem)"]
    CLS --> RES["6. ClienteResumoS5 (s5-nano Q4_K_M | HTTP paralelo c/ Corpo + Tipo)"]
    RES --> OUT["7. resposta.jsonl (44.298 CNJ-20 gravados | 0 erros)"]
    OUT -.->|"Escopo Futuro"| FUT["Micro-RAG Diferencial + Gemeo Digital (Delta entre Fases)"]
```

### Contratos Implementados em `01_pipeline_4_modelos_pje.py`

- **Seleção anti-viés por processo (`selecionar_processos_cnj20`):** varreu todos os **`1.042.907` arquivos** em `dados_experimentos/textos_limpos_total/`, descartou apenas `3` arquivos abaixo de `200` bytes e selecionou **1 peça aleatória (`seed=42`) por `CNJ-20` distinto**, resultando em **`114.168` processos únicos** catalogados em [`selecao_processos.meta.json`](../../../estatisticas/m6_orquestracao/pipeline/run_150k/selecao_processos.meta.json).
- **Três encoders simultâneos na GPU local (`FP16`/autocast) + decoder `Q4_K_M` via HTTP:** `MotorNER`, `MotorSegmentacao` e `MotorClassificacao` operam juntos com baixa pegada (`< 3 GB` em FP16) e janelamento em lote (`batch_janelas=32`), executando em **`~58 ms` medianos somados por documento**, enquanto o decoder `GGUF Q4_K_M` (`2,55 GiB`) roda em servidor HTTP externo/local separado (a soma `6,72 GiB` refere-se à pegada em disco do stack completo, não à VRAM de treino).
- **Concorrência assíncrona no resumo (`ThreadPoolExecutor` + `ClienteResumoS5`):** enquanto a GPU local processa os 3 encoders do próximo documento, múltiplas *threads* despacham o recorte `corpo` + `[TIPO: ...]` via HTTP (`openai` / `ollama`) para o `s5-nano-pje`, removendo `<think>` se presente e elevando a vazão global para **`~2,35 docs/s`** (`~7,6×` mais rápido que a soma sequencial pura das latências médias).
- **Controle de abstenção na classificação:** o limiar padrão (`--limiar-confianca 0.25` e `--margem-empate 0.05`) marca predições ambíguas como `NAO_CLASSIFICADO` (`rejeitado=true`), preservando ainda o `top_k` completo para auditoria posterior.
- **Versão Colab unificada:** o mesmo fluxo foi empacotado com interface **Gradio** e retomada incremental em [`pipeline_completo_4_modelos_colab.ipynb`](../../../experimentos/m6_orquestracao/pipeline/workspace/novos_experimentos/pipeline_completo/pipeline_completo_4_modelos_colab.ipynb) (Google Drive ID documentado em [`links_download_cadernos.md`](../links_download_cadernos.md)).

---

## 2. Telemetria Auditada da Execução em Escala (`run_150k/resposta.jsonl`)

A bateria gravada em [`run_150k/`](../../../estatisticas/m6_orquestracao/pipeline/run_150k/selecao_processos.meta.json) rodou continuamente em **2026-12-07** (`08:46:17` às `13:59:52 -03:00`, **`~5,23 horas`**), alcançando **`44.298` documentos CNJ-20 distintos válidos** (`132,44 MB`), com **`0` registros em `erros.jsonl` (`0` bytes)** e `1` última linha parcial (`44.299`, bytes nulos de interrupção controlada perfeitamente retomável pelo mecanismo de checkpoint `id`).

### 2.1 Desempenho e Saída por Estágio (`N = 44.298` documentos reais)

| Estágio | Motor Campeão | Volume / Cobertura Medida | Qualidade / Integridade Operacional | Latência Média (`ms`) | `p50` (`ms`) | `p90` (`ms`) | `p99` (`ms`) |
| :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: |
| **1. NER** | `ner_stjiris` (`11` tipos `BIOES` + Viterbi) | **`403.656` entidades** (`99,90%` dos docs com $\ge 1$; média **`9,11`** / `p50 = 8,0`) | Top-5 classes: `ADVOGADO` (`54.129`), `OAB` (`53.937`), `POLO_ATIVO` (`53.167`), `POLO_PASSIVO` (`41.707`), `MAGISTRADO` (`39.868`) | `56,49` | **`23,65`** | `95,97` | `507,23` |
| **2. Segmentação** | `seg_stjiris` (`3` estados + Viterbi $O(T)$) | Médias: `401,5` ch (`CAB`), **`3.320,7` ch** (`CORPO`), `228,8` ch (`ASS`) | **`0` fallbacks** para texto completo (`0,000%` de falha de separação) | `54,42` | **`22,25`** | `103,35` | `482,33` |
| **3. Classificação** | `stjiris_tapt` (`60` classes + `Head+Tail`) | `60` classes ativas previstas sobre o `corpo` recortado | **`450` abstenções** `NAO_CLASSIFICADO` (`1,02%`); confiança Top-1 média **`0,90`** (`p50 = 0,96`) | `17,77` | **`12,41`** | `24,98` | `41,78` |
| **4. Resumo** | `s5-nano-pje` (`Qwen3.5-4B` `GGUF Q4_K_M`) | Média **`248,2` chars** / **`38,6` palavras** (`p50 = 243 ch / 38 pal.`) | **`0` resumos vazios (`0,000%`)**, **`0` vazamentos `<think>`**, e **`383` (`0,86%`)** sem fechamento de pontuação terminal (`.!?`, incl. truncamento pontual de datas) | `3.130,72` | **`2.822,16`** | `5.290,43` | `8.617,29` |
| **Soma dos Estágios** | **4 Motores Encadeados** | **`44.298` processos CNJ-20 únicos** | **`0` erros registrados em `erros.jsonl`** | `3.259,40` | **`2.902,28`** | `5.536,88` | `9.285,11` |

> [!NOTE]
> A soma mediana dos **3 modelos BERT juntos é de apenas `58,31 ms/doc`** (`2,0%` da latência total do documento). Como `01_pipeline_4_modelos_pje.py` despacha o estágio de resumo em `ThreadPoolExecutor` sobre HTTP paralelamente ao avanço dos encoders na GPU local, o tempo real médio de parede observado nos `44.298` documentos foi de apenas **`~425 ms/doc`** (`~2,35 docs/s`). *(Nota de auditoria: o benchmark pareado `RES-05` `N=2.500` de `ROUGE-L = 0,6866` foi medido sobre o modelo fundido `BF16`; em produção `Q4_K_M` foram auditados integridade, formato e taxa de `0,86%` de resumos sem pontuação final, permanecendo a suíte pareada `N=2.500` em `Q4_K_M` como verificação complementar pendente.)*

### 2.2 Distribuição das Top-10 Classes Previstas em Produção (`N = 44.298`)

| Ranking | Classe Fina Prevista (`stjiris_tapt`) | Ocorrências | % do Lote | Ranking | Classe Fina Prevista (`stjiris_tapt`) | Ocorrências | % do Lote |
| :---: | :--- | ---: | ---: | :---: | :--- | ---: | ---: |
| `1` | `manifestacao_ciencia` | `3.071` | `6,93%` | `6` | `sentenca_merito_beneficio` | `2.024` | `4,57%` |
| `2` | `acordao_recurso_embargos` | `2.400` | `5,42%` | `7` | `decisao_sobrestamento_tema` | `1.790` | `4,04%` |
| `3` | `intimacao_contrarrazoes_recurso` | `2.268` | `5,12%` | `8` | `resultado_pedido_tutela` | `1.630` | `3,68%` |
| `4` | `intimacao_manifestacao_calculos` | `2.234` | `5,04%` | `9` | `finalizacao_acao` | `1.585` | `3,58%` |
| `5` | `conferencia_documental` | `2.150` | `4,85%` | `10` | `sentenca_aposentadoria` | `1.578` | `3,56%` |

---

## 3. Exemplo Real Auditado do Elemento Estruturado (`linha 619` de `resposta.jsonl`)

O registro real abaixo (amostrado em regime estacionário de `run_150k/resposta.jsonl`) ilustra o ganho direto da composição dos 4 modelos: embora o arquivo estivesse rotulado no PJe apenas como `Sentença`, a segmentação isolou o `corpo` (`1.195` chars), o classificador identificou corretamente tratar-se de **`decisao_sobrestamento_tema`** (`94,07%`) e o resumidor `s5-nano` sintetizou com precisão os períodos especiais e o **Tema 1209 do STF**:

> *(Nota LGPD: embora o registro seja originário de peça pública da Consulta Pública do PJe-TRF3, os identificadores pessoais — número CNJ, ID interno do documento, nome da parte ativa, advogado, OAB e magistrado — foram pseudonimizados neste exemplo, preservando integralmente a estrutura JSON e o comprimento exato dos spans auditados.)*

```json
{
  "id": "XXXXXXXXX2020403XXXX000ID:_REDACTED_-_2023-09-06_18:20:10.036_-_Sentença_(Sentença)",
  "cnj20": "XXXXXXXXX2020403XXXX",
  "tipo_pje": "Sentença",
  "ner": {
    "por_tipo": {
      "ORGAO_JULGADOR": ["JUIZADO ESPECIAL FEDERAL DA 3a REGIÃO"],
      "NUMERO_PROCESSO": ["XXXXXXX-XX.2020.4.03.XXXX"],
      "POLO_ATIVO": ["[POLO_ATIVO_01]"],
      "ADVOGADO": ["[ADVOGADO_ANONIMIZADO]"],
      "OAB": ["SPXXXXXX"],
      "POLO_PASSIVO": ["INSTITUTO NACIONAL DO SEGURO SOCIAL - INSS"],
      "DATA_HORA": ["25/03/2022"],
      "MAGISTRADO": ["[MAGISTRADO_ANONIMIZADO]"]
    },
    "n_entidades": 8,
    "entidades": [
      {"tipo": "ORGAO_JULGADOR", "texto": "JUIZADO ESPECIAL FEDERAL DA 3a REGIÃO", "start": 17, "end": 54, "confianca": 0.6406},
      {"tipo": "NUMERO_PROCESSO", "texto": "XXXXXXX-XX.2020.4.03.XXXX", "start": 103, "end": 128, "confianca": 0.6919},
      {"tipo": "POLO_ATIVO", "texto": "[POLO_ATIVO_01]", "start": 171, "end": 186, "confianca": 0.9951}
    ]
  },
  "segmentacao": {
    "fronteiras_char": {"corpo": 300, "assinatura": 1495},
    "tamanhos_char": {"cabecalho": 300, "corpo": 1195, "assinatura": 228, "total": 1723},
    "usou_fallback_texto_completo": false
  },
  "classificacao": {
    "classe_final": "decisao_sobrestamento_tema",
    "confianca_topo": 0.940749,
    "margem_top1_top2": 0.934001,
    "rejeitado": false,
    "truncado_cabeca_cauda": false
  },
  "resumo": "A decisão converte o julgamento em diligência e determina a suspensão do processo, com base no Tema 1209 do STF (reconhecimento da atividade de vigilante como especial por exposição a perigo), até ulterior determinação do STF. Os períodos em discussão são de 22/07/2002 a 17/11/2017 e de 13/11/2017 a 09/07/2019.",
  "latencias_ms": {"ner": 36.13, "segmentacao": 48.52, "classificacao": 19.97, "resumo": 3856.24}
}
```

---

## 4. Linhagem Completa dos Artefatos Integrados em M6

| Motor | Checkpoint / Artefato em Produção | DAPT Pai (`M3`) | TAPT (`M4`) | Massa / Semente | Telemetria Completa |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Segmentação** | [`seg_stjiris/melhor_checkpoint`](../../../estatisticas/m5_segmentacao/finetune/modelos_treinados/seg_stjiris/telemetria_completa_treino.json) | `modelo_stj` (`67,2k`) | Dispensado (`M4`) | `199.996` docs (`seed=42`) | [`estatisticas_treino.md`](../estatisticas_treino.md) |
| **NER** | [`ner_stjiris/melhor_checkpoint`](../../../estatisticas/m5_ner/finetune/modelos_treinados/ner_stjiris/resumo_treino_ner.json) | `modelo_stj` (`67,2k`) | Dispensado (`M4`) | `109.007` docs (`seed=42`) | [`estatisticas_treino.md`](../estatisticas_treino.md) |
| **Classificação** | [`stjiris_tapt/melhor_checkpoint`](../../../estatisticas/m5_classificacao/tipo_fino/treino_completo_5060/stjiris_tapt/relatorio_experimento.json) | `modelo_stj` (`67,2k`) | `modelo_tapt_stj` (`50k` corpo) | `198.755` docs (`4` ép.) | [`estatisticas_treino.md`](../estatisticas_treino.md) |
| **Resumo** | `s5-nano-pje-resumo-Q4_K_M.gguf` | `—` (`Qwen3.5-4B` híbrido) | `—` (Destilação *black-box*) | `30.000` pares `DeepSeek` | [`estatisticas_treino.md`](../estatisticas_treino.md) |

---

## 5. Fronteira de Escopo — Projeto Futuro (Fora do TCC Atual)

Conforme definido no memorial de 25 de novembro de 2026 e no contrato de fechamento deste marco, permanecem explicitamente reservados para o **ciclo / tese seguinte**, consumindo diretamente o JSON emitido por [`01_pipeline_4_modelos_pje.py`](../../../experimentos/m6_orquestracao/pipeline/workspace/novos_experimentos/pipeline_completo/01_pipeline_4_modelos_pje.py):

1. **Micro-RAG diferencial entre fases consecutivas:** comparação estruturada entre a peça $t$ e o registro imediatamente anterior $t-1$ do mesmo `cnj20` para emissão dos campos `fase_anterior_consultada`, `delta` (entradas, revogações, controles satisfeitos/violados) e tagueamento de domínio (`jurídico-processual`, `médico-pericial`, `administrativo-previdenciário`, `controle interno` — van der Aalst, 2016; Park & van der Aalst, 2020; evitando RAG sobre histórico bruto conforme Liu et al., 2023).
2. **Gêmeo digital de processo, `SUPE` e `TOC`:** malha de simulação de fluxos processuais alimentada pela massa `40k+` já processada.
