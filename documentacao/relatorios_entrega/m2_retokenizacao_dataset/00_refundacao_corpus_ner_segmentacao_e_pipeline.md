# M2 — Desdobramento 0: Refundação de Dados (Segmentação V2, Censo, NER Limpo) e Transição Pré-Buckets

Este documento registra a **camada de refundação e engenharia de dados pré-bucket** que conectou a coleta e primeira limpeza do [M1](../m1_captacao_ingestao/relatorio.md) à retokenização, deduplicação (`Drain + TF-IDF`), `profiling_corpus` e particionamento em *buckets* do **M2**. Consolida os diagnósticos de `docs/melhorar/` (a fonte ficou no repositório de laboratório), [`relatorio_edge_cases_segmentacao_cabecalho.md`](../../../docs/relatorio_edge_cases_segmentacao_cabecalho.md), [`relatorio_dataset_e_plano_treinamento_segmentacao.md`](../../../docs/relatorio_dataset_e_plano_treinamento_segmentacao.md), [`relatorio_dataset_e_plano_treinamento.md`](../../../docs/relatorio_dataset_e_plano_treinamento.md), [`relatorio_padrao_limpo_ner.md`](../../../docs/relatorio_padrao_limpo_ner.md) e os módulos Python em [`processamento_dados/`](../../../processamento_dados/README.md), [`transformacao_e_treinamento/exportadores/`](../../../transformacao_e_treinamento/exportadores/02_exportar_formatos_ner.py) e [`scripts_experimentos/ner/`](../../../scripts_experimentos/ner/01_montar_dataset_ner.py).

---

## Fluxo Evolutivo da Refundação até os Buckets de M2

```mermaid
flowchart TD
    D1["Raiz Dispersa (~1,38M arq / 8 GB) + V1 NER/Seg"] --> REF["Reestruturação docs/melhorar + Configurador de Paths"]
    REF --> SEG["Refundação Segmentação V1 para V2 (55.410 Edge Cases)"]
    SEG --> CENSO["Censo Tri-Modal (1.042.907 docs) + Bug trata_tipo_arquivo (147 vs 44)"]
    REF --> NER2["Refundação NER Padrão Limpo V2 (pipeline_ner_consolidado.py)"]
    NER2 --> EXP["Exportadores Pre-Bucket (01/02_exportar_* e 01_montar_dataset_ner.py)"]
    EXP --> VAZ["Diagnostico vazamentos_processo.json (Cabeca/Cauda sem Buckets)"]
    CENSO --> M2["Motor Canonico M2 (profiling_corpus -> Drain+TF-IDF -> Subamostras -> Buckets)"]
    VAZ --> M2
```

---

## 1. Reestruturação Arquitetural da Raiz e Pontos de Reforço (`docs/melhorar/` e `processamento_dados/`)

Na transição da exploração inicial para a escala de `1M+` documentos, os ativos estavam espalhados de forma plana na raiz (~`1.380.000` arquivos e ~`8,0 GB` entre `metadados_processos`, `descoberta`, `pseudo_label`, `valida_parser_documento`, `batimento_label*`, `amostra_dataset` e `documentos_processos`). O plano de reforço documentado em `docs/melhorar/RELATORIO_DIRETORIOS_E_PLANO_AGRUPAMENTO.md` (a fonte ficou no repositório de laboratório), `MAPA_SCRIPTS_E_PIPELINE.md` (a fonte ficou no repositório de laboratório), `GUIA_EXECUCAO_EXPERIMENTOS.md` (a fonte ficou no repositório de laboratório) e `ATUALIZACAO_CONFIGURADOR_PATHS.py` (a fonte ficou no repositório de laboratório) reorganizou o fluxo em troncos desacoplados:

- **`preparacao_datasets/dados/00_coleta_bruta/` → `04_corpus_processado/`:** segregação por estágio do ciclo de vida com *shims* de retrocompatibilidade.
- **[`processamento_dados/`](../../../processamento_dados/README.md) (2ª etapa de tratamento e pré-ML):**
  - `dicionario_insumo/`: metadados de domínio jurídico e tabelas TPU CNJ ([`classes.json`](../../../processamento_dados/dicionario_insumo/classes.json), [`assuntos.json`](../../../processamento_dados/dicionario_insumo/assuntos.json)).
  - `scripts_preparacao/` ([`01_gerar_dados_experimentos_mini.py`](../../../processamento_dados/scripts_preparacao/01_gerar_dados_experimentos_mini.py)): gerador de espelho seguro `dados_experimentos_mini/`, limitando `.jsonl` às primeiras `N` linhas e amostrando tipos mais frequentes para viabilizar ensaios rápidos no host `Demiurgo-dev` sem listar diretórios de 1 milhão de arquivos.
  - `processamento/` ([`template_estrutura.py`](../../../processamento_dados/processamento/template_estrutura.py), [`pipeline_ner_consolidado.py`](../../../processamento_dados/processamento/pipeline_ner_consolidado.py), [`mini_perfil_estrutura.py`](../../../processamento_dados/processamento/mini_perfil_estrutura.py)): mascaramento estrutural (`XXXXX`) e cobertura de templates HTML PJe antes da escala `Drain + TF-IDF`.

---

## 2. Refundação da Segmentação Estrutural V1 → V2 e Auditoria de *Edge Cases*

A preparação de texto segmentado (`[CABECALHO]`, `[CORPO]`, `[ASSINATURA_RODAPE]`) exigiu retrabalho metodológico profundo, documentado em [`docs/relatorio_edge_cases_segmentacao_cabecalho.md`](../../../docs/relatorio_edge_cases_segmentacao_cabecalho.md) e [`docs/relatorio_dataset_e_plano_treinamento_segmentacao.md`](../../../docs/relatorio_dataset_e_plano_treinamento_segmentacao.md).

Sobre os **`1.042.904` documentos limpos** submetidos ao segmentador heurístico V1 (`detectar_cortes_segmentacao`):
- **`987.494` arquivos (`94,69%`)** formaram o **Grupo 0** (`<= 15` linhas no cabeçalho, mantidos intactos sem risco de regressão).
- **`55.410` arquivos (`5,31%`)** apresentaram mais de `15` linhas entre `[CABECALHO]` e `[/CABECALHO]`, sendo isolados para diagnóstico forense em `delimitado_correcao/` e classificados em **3 macrogrupos (10 submotivos)**:

| Macrogrupo | Código / Submotivo | Qtd. Arquivos | % dos `55.410` | Causa-Raiz e Ação na Refundação V2 |
|---|---|---:|---:|---|
| **Grupo 1 (Legítimos `>15` linhas)** | `1A` Cabeçalho duplo JEF/TR/CPE | `1.071` | `1,93%` | Template institucional duplo genuíno → **mantido/apendado (`100%`)** |
| **Grupo 1 (Legítimos `>15` linhas)** | `1B` Litisconsórcio / múltiplos advogados | `3.115` | `5,62%` | Dezenas de exequentes/sucessores/chaves de citação → **mantido/apendado (`100%`)** |
| **Grupo 1 (Legítimos `>15` linhas)** | `1C` Cabeçalho correto c/ título na última linha | `1.560` | `2,82%` | Título espaçado com *typo* (ex.: `J U LG A D O`) → **reparo V2 (`1.553` recuperados)** |
| **Grupo 2 (Anomalias V1 reparáveis)** | `2C` Cabeçalho repetido em Acórdãos (`Relatório`/`Voto`/`Ementa`) | `30.382` | `54,83%` | PJe repete cabeçalho antes do Voto e da Ementa → **corte V2 no 1º `RELATÓRIO`/`VOTO` (`29.950` recuperados)** |
| **Grupo 2 (Anomalias V1 reparáveis)** | `2D` Título/abertura não mapeada no topo | `9.318` | `16,82%` | Títulos sem espaço/diacrítico normalizado → **`_compactar_titulo` / `compactar_titulo_estrito` (`9.052` recuperados)** |
| **Grupo 2 (Anomalias V1 reparáveis)** | `2A` Vazamento por falso polo no corpo/assinatura | `8.577` | `15,48%` | Bug `last_polo_idx` varrendo `Relator`/`PROCURADOR FEDERAL` no corpo → **trava antes do 1º título (`8.488` recuperados)** |
| **Grupo 2 (Anomalias V1 reparáveis)** | `2E` Transição polos → prosa sem título isolado | `732` | `1,32%` | Ato sem título destacado após `REU:` → **corte na primeira linha de prosa (`>140` chars) (`576` recuperados)** |
| **Grupo 2 (Anomalias V1 reparáveis)** | `2B` Vazamento por `"Tópico síntese do julgado"` | `268` | `0,48%` | `Autor:` no resumo final puxava `last_polo_idx` → **ignorar polos pós-título (`267` recuperados)** |
| **Grupo 3 (Outliers / Lixo)** | `3A` Página de login PJe (sessão expirada) | `25` | `0,05%` | HTML de erro de autenticação do scraper → **expurgado para `falha_segmento/`** |
| **Grupo 3 (Outliers / Lixo)** | `3C` GEDPRO (2011–2013) / tabelas / fundidos | `362` | `0,65%` | Quebra em 3 linhas por campo ou certidões tabulares → **isolado em `falha_segmento/`** |

**Saldo pós-validador V2 (`validar_qualidade_corte`):** dos `50.837` submetidos ao reparo (`1C` + `Grupo 2`), **`49.886` (`98,13%`)** foram recuperados e validados (`951` reprovados por excederem 50 linhas ou terem densidade de metadados `< 0,55`). Somando `987.494` (Grupo 0) + `4.186` (`1A+1B`) + `49.886` (reparados V2), atingiu-se **`1.041.566` documentos segmentados válidos (`99,87%` de retenção)** em `dados_experimentos/segmentados/{delimitado,posicoes,json}` — exatamente a população que alimentou o M2 — restando apenas **`1.338` (`0,13%`)** isolados em `falha_segmento/` (base de treino de um *Gatekeeper* binário e pares `(chosen, rejected)` para DPO/GRPO).

---

## 3. Censo Tri-Modal, Bug `trata_tipo_arquivo` (`147` vs `44` Classes) e Gênese do Profiling

O censo executado por [`processamento_dados/profiling/01_relatorio_distribuicao_tokens_por_tipo.py`](../../../processamento_dados/profiling/01_relatorio_distribuicao_tokens_por_tipo.py) e documentado em [`docs/relatorio_dataset_e_plano_treinamento.md`](../../../docs/relatorio_dataset_e_plano_treinamento.md) varreu **`1.042.907` arquivos** de `textos_limpos_total/` (**`541.301.369` palavras**, `~717,1M` subwords BERT estimados pelo fator `1,32`, mediana `161` palavras / `215` tokens; `3` arquivos com `0` palavras foram ignorados pelo segmentador, resultando nos `1.042.904`).

### 3.1. Distribuição Tri-Modal e Implicação Arquitetural

| Grupo Documental | Participação | Tipos Representativos | Cobertura por Janela BERT Estimada (`512 → 800 → 1024`) | Consequência Direta no Desenho do M2 |
|---|---:|---|---|---|
| **Grupo A — Atos Operacionais Curtos** | **`67,1%`** | `_atoordinatorio` (`274,7k`), `_despacho` (`175,6k`), `_certidao` (`146,9k`), `_despachodeinspecao` (`49,7k`), `_certidaotransitoemjulgado` (`43,3k`) | `90,07%` (`_despacho`) a `99,97%` (`_certidaotransitoemjulgado`) já cabem em **`512` tokens** | Dominavam quase `60%` do volume com alta repetição de templates; exigiram **deduplicação `Drain + TF-IDF`** e **balanceamento por temperatura** + ***Sequence Packing*** |
| **Grupo B — Atos Judiciais Médios** | **`17,8%`** | `_decisao` (`132,5k`), `_intimacaodepauta` (`38,8k`), `_termodeaudiencia` (`8,1k`), `_sentencatipob` (`3,8k`), `_sentencatipoc` (`1,8k`) | `_intimacaodepauta`: `33,57% → 86,33% → 98,01%`; `_decisao`: `53,10% → 71,20% → 79,67%`; `_termodeaudiencia`: `63,31% → 90,72% → 93,53%` | Justificam **redução de fertilidade via extensão de vocabulário** (`249 → 280` palavras em `512` equivale a expandir cobertura sem custo quadrático adicional em `L=512`) |
| **Grupo C — Peças de Mérito Longas** | **`13,8%`** | `_sentenca` (`96,5k`, med. `1.480` tok), `_acordao` (`39,1k`, med. `2.281` tok), `_sentencatipoa` (`4,9k`, med. `3.246` tok) | Apenas `25,44%` (`_sentenca`) e `0,44%` (`_acordao`) cabem em `512` (`40,02%` e `10,90%` em `1024`) | Exigem **Segmentador Estrutural** (isolando `[CABECALHO] + [ASSINATURA_RODAPE]` `< 400` tok) ou **vistas Cabeça+Cauda / *sliding window*** e profiling causal `8k/16k` |

### 3.2. Causa-Raiz da Divergência `147` vs `44` Classes (`trata_tipo_arquivo`)

A função [`trata_tipo_arquivo`](../../../libs/separadores.py#L10-L21) extraía o rótulo documental usando `texto.split("(")` seguido de **`partes[1]`** (o *primeiro* parêntese do nome do arquivo, também replicado em [`02_exportar_formatos_ner.py`](../../../transformacao_e_treinamento/exportadores/02_exportar_formatos_ner.py#L160-L165)). Como a classe oficial do PJe ocupa sempre o **último parêntese** (`..._-_{titulo_livre}_({Classe_PJe}).txt`), **`279` arquivos** cujo título continha parênteses intermediários (ex.: `(retificação)`, `(INSS)`, `(execução invertida)`, `(art. 535 CPC)`, `()`) geraram **103 rótulos espúrios** além das **44 classes canônicas reais** do PJe — explicando integralmente por que `corpus_total` registra **`147` tipos** e `corpus_deduplicado` registra **`139` tipos** (`8` desses rótulos micro-espúrios foram eliminados ou incorporados nos `0,0015%` removidos na deduplicação). O uso correto do último parêntese (`partes[-1]`) foi incorporado nos scripts posteriores de profiling e amostragem (`trata_tipo_ultimo_parenteses` em `01_relatorio_distribuicao_tokens_por_tipo.py` e em [`08_amostra_corpos.py`](../../../novos_experimentos/base_comum/adaptacao/08_amostra_corpos.py)).

---

## 4. Refundação do Padrão Limpo NER (`relatorio_padrao_limpo_ner.md`) e Pipeline Pré-Buckets

### 4.1. Vícios da V1 (`validacao_parser/consolidado/`) vs. Refundação V2 (`dados_experimentos/ner/`)

A auditoria registrada em [`docs/relatorio_padrao_limpo_ner.md`](../../../docs/relatorio_padrao_limpo_ner.md) detectou quatro falhas críticas na primeira massa de batimento (`validacao_parser/consolidado/`, `198.048` docs de M1):
1. **Contaminação por *boilerplate* nos spans:** `ASSINATURA` incluía `"Assinado eletronicamente por:\n..."` e `PRAZO` incluía `"Prazo: 05 (cinco) dias"` / `"no prazo de 15 (quinze) dias"`.
2. **Omissão da entidade `OAB`:** o registro `SP240429` era descartado da anotação.
3. **Schema heterogêneo:** `polo_ativo`/`polo_passivo` alternavam `dict` e `list` com blocos multilinha não parseados.
4. **Sobreposição de spans:** buscas textuais sem resolução de conflito permitiam colisão de offsets em esquemas BIO/BIOES.

A refundação V2 em [`processamento_dados/processamento/pipeline_ner_consolidado.py`](../../../processamento_dados/processamento/pipeline_ner_consolidado.py) (e [`experimentos/experimento_ner/pipeline_ner_consolidado.py`](../../../experimentos/experimento_ner/pipeline_ner_consolidado.py)) reestruturou o acervo em **`dados_experimentos/ner/{labels, textos_limpos, dataset_consolidado}`** (`279.323` docs na escala global, com splits de `251.390` treino / `27.933` validação), introduzindo:
- **11 classes canônicas puras:** `POLO_ATIVO`, `POLO_PASSIVO`, `ADVOGADO`, `OAB` (`oab_uf` + `oab_numero`), `MAGISTRADO`, `ORGAO_JULGADOR`, `NUMERO_PROCESSO`, `PRAZO`, `DATA_HORA`, `VALOR_CAUSA` e `TERCEIRO`.
- **Texto plano agnóstico NFKC** (`extrair_texto_agnostico_pje`) e **alinhador guloso sem sobreposição** (`alinhar_e_resolver_spans`), validado na amostra mini (`800` docs → `192` com Base64, **`1.590 / 1.590` spans** verificados por `assert texto[start:end] == span['text']`, `0` erros em `1,8 s`).

### 4.2. Linhagem dos Exportadores e Protótipos Pré-Bucket até o Motor Definitivo

Antes da padronização de *shards* binários `np.memmap` sem vazamento em `novos_experimentos/base_comum/dataset_creator/`, três camadas de scripts materializaram e diagnosticaram os desafios de janela e vazamento:

1. **Exportador inicial (`CorpusItem` legado):** [`transformacao_e_treinamento/exportadores/01_exportar_dataset_ner.py`](../../../transformacao_e_treinamento/exportadores/01_exportar_dataset_ner.py) lia `DIR_PSEUDO_LABEL` via `CorpusItem.carregar_do_disco` e gravava `train.jsonl` / `val.jsonl` por embaralhamento simples.
2. **Exportador universal multi-formato pós-refundação:** [`transformacao_e_treinamento/exportadores/02_exportar_formatos_ner.py`](../../../transformacao_e_treinamento/exportadores/02_exportar_formatos_ner.py) passou a consumir diretamente `dados_experimentos/ner/dataset_consolidado/`, convertendo os offsets canônicos em **5 formatos** (`BIO`, `BIOES`, `ChatML` para Qwen2.5 SFT/QLoRA, `inline_markup` XML/colchetes e `span_jsonl`), com opção `--segregado` (ainda utilizando `random.shuffle` por documento, sem balanceamento entre buckets nem isolamento por processo).
3. **Montador de Vistas Cabeça+Cauda e Auditor de Vazamentos (`scripts_experimentos/ner/`):** [`01_montar_dataset_ner.py`](../../../scripts_experimentos/ner/01_montar_dataset_ner.py) introduziu transformações cruciais que pavimentaram o desenho do M2/M5:
   - Recorte em vistas **`cabeca` (`1.800` chars) e `cauda` (`1.600` chars)** com recálculo exato de spans (`spans_integros`, `vistas_separadas`) e auditoria do que caía no miolo (`spans_fora`, `fora_da_cabeca_*`), além de corte de documentos com `< 10` palavras;
   - Geração explícita de **`vazamentos_processo.json`**, detectando processos que apareciam simultaneamente em mais de um split (`train`/`validation`/`test`) nos JSONLs legados — diagnóstico que motivou a regra estrita de **isolamento `zero leakage` por `processo_id`** em `_motor_buckets_dataset.py` e `dataset_creator_bert_ner.py`;
   - Protótipo de fine-tuning pré-bucket em [`02_treino_encoder_ner.py`](../../../scripts_experimentos/ner/02_treino_encoder_ner.py) (`bf16`, `LoRA r=16`, sequência `512`, `DataCollatorForTokenClassification`), posteriormente substituído pelo treino escalável em buckets binários no M5.
