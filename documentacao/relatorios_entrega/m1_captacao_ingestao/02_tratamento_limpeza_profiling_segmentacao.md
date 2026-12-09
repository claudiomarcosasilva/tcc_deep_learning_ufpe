# M1 — Desdobramento 2: Primeiro Tratamento, Profiling Estrutural, Viabilidade e Segmentação em Texto Plano

Este documento consolida a engenharia de pós-chegada do **Milestone 1**: a unificação de registros via `CorpusItem`, a limpeza de ruído HTML/JSF, a microamostragem estratificada para profiling estrutural, o diagnóstico zero-shot de segmentação (Sentence-BERT e BERTopic) e a consolidação da massa segmentada em texto plano via pipeline de *Data Quality* V1+V2.

---

## 1. Unificação de Registros Pós-Chegada (`CorpusItem`)

Conforme `SPEC-corpus-item.md` e `preparacao_datasets/tratamento_de_dados/dataset/corpus_item.py`, após a coleta bruta é necessário cruzar fontes originalmente dispersas por arquivo. A classe `CorpusItem` realiza o *join* determinístico pelo identificador estável do documento (`stem` do arquivo `.txt`/`.json`):

- **Entradas unificadas:** HTML bruto (buscado em ordem em `DIR_DOCUMENTOS`, `DIR_BATIMENTO_COMPLEMENTO` ou recursivamente em `DIR_AMOSTRAS`), metadado do processo (`metadados_processos`), texto limpo, `pseudo_labels`, registro de `batimento` (incluindo tupla `match_polo_ativo`, `match_polo_passivo`, `match_advogado` e `status`), `classe_judicial`, `assunto`, `segmentos` e `rotulos`.
- **Resiliência:** caminhos ou camadas ausentes produzem `None` em vez de interromper o iterador com exceções, permitindo filtros dedicados (`iterar_corpus`, `filtrar_corpus_prioritario` para Despachos/Atos Ordinatórios e `iterar_batimento`).

---

## 2. Limpeza HTML/JSF e Normalização para Texto Plano

Os arquivos em `documentos_processos/*.txt` não são texto puro, mas páginas XHTML completas do PJe contendo cascas do framework **Ajax4jsf / RichFaces**, scripts de reCAPTCHA, folhas de estilo inline, barras de botões (`Imprimir`, `Gerar PDF`) e dezenas de imagens decorativas embutidas em `data:image/png;base64`. Esse boilerplate elevava o tamanho médio por arquivo bruto para **`~48 KB`** (`> 45 KB`) mesmo em peças com menos de 20 linhas de conteúdo jurídico útil.

Seguindo `SPEC-extracao-texto.md`, implementaram-se dois extratores complementares:

1. **Extrator de 1ª fase (`tratamento_de_dados/parsers/html_limpeza.py` — `extrair_texto_limpo_html`):**
   - Remove comentários HTML e descarta integralmente árvores de `script`, `style`, `noscript`, `svg`, `canvas`, `object`, `embed`, `iframe`, `head`, `meta` e `link`;
   - Purga tags `<img>` com `data:image` ou `src` superior a 200 caracteres (imagens Base64 de layout/brasão);
   - Converte `<br>` e `<hr>` em quebras de linha e insere quebras estruturais ao redor de tags de bloco (`p`, `div`, `h1`–`h6`, `li`, `tr`, `table`), normalizando espaços horizontais e linhas vazias excessivas.
2. **Extrator agnóstico normalizado (`processamento_dados/processamento/pipeline_ner_consolidado.py` — `extrair_texto_agnostico_pje`):**
   - Evolui a limpeza com normalização Unicode **`NFKC`** e padronização estrita de espaçamento para alinhamento exato de *character offsets* (`start`, `end`) na exportação multi-formato de NER.

### Resultado Consolidado da Limpeza

- **Redução de armazenamento:** corte médio de **`78%`** no tamanho dos arquivos em disco (dado citado no 1º e 2º IEEE). *Nota metodológica de rigor ([relatorio.md](relatorio.md)):* essa taxa de `78%` refere-se exclusivamente à redução de bytes em disco frente ao HTML bruto, não devendo ser confundida com a cobertura de janela de `512` tokens.
- **Censo do acervo limpo (`dados_experimentos/textos_limpos_total/`):** **`1.042.907` arquivos de texto puro**, somando **`541.301.369` palavras** (`wc -w`), com média de **`519,0` palavras** e mediana de **`161` palavras** por documento (`05_metricas_medidas_e_hipoteses.md`).

---

## 3. Microamostragem Física e Profiling Estrutural de HTML

Para evitar varreduras repetitivas de mais de 1 milhão de HTMLs durante o estudo de layout (`SPEC-profiling-estrutura.md` e `SPEC-batimento-ner.md`), construiu-se a microamostra estratificada física `amostra_dataset/` (`DIR_AMOSTRAS`):

- **Escala da microamostra:** `42` tipos documentais organizados em subpastas por tipo (`~200` a `~220` exemplos por tipo nas categorias principais, além de maior volume nas classes dominantes). Os relatórios registram **`21.119` arquivos indexados** na corrida de profiling estrutural (`preparacao_datasets/dados/03_amostras_segmentacao/profiling_estrutura/RELATORIO.md`, 12/08/2026) e **`21.670` documentos** no relatório incremental IEEE de agosto de 2026 (`docs/relatorio_incremental_ieee.tex`).

### Achados da Corrida de Profiling Estrutural (`2026-08-12T19:05:48Z`)

O script `gerar_profiling_estrutura` avaliou **`2.543` documentos** (`n_por_tipo=80`, `seed=42`, `6` workers, `0` erros, `14,47 s`), substituindo valores variáveis (Base64, CNJ, IDs `j_id*`, hashes, timestamps, `ViewState`) pelo token `XXXXX` antes de calcular esqueletos estruturais (`shallow_sig_hash`):

| Critério / Achado | Medida na Amostra (`n = 2.543`) | Implicação para Extração e Segmentação |
|---|---|---|
| **Seletor global de teor (`div.folha`)** | **100,0% (`2.543 / 2.543`)** | Confirmou `div.folha` como container universal do conteúdo da peça dentro do shell PJe (`container-fluid content impresso`). |
| **Tokens universais de template** | `44` tokens a `100%`; `46` tokens a `≥95%` | Elementos de UI (`ui:Imprimir`, `ui:Gerar PDF`, `ui:ID do documento:`) aparecem em 100% das peças e devem ser descartados antes do corpo. |
| **Editor rico (`ProseMirror` / `bd-cabecalho` / `data-mostrar`)** | `~52%` global (ex.: `91%` em `Decisão_Extintiva_em_Recurso_Inominado`, `100%` `bd-assinatura` em decisões monocráticas) | Comum em peças decisórias; raro em certidões simples, exigindo fallback textual quando o editor rico não está presente. |
| **Presença de `data-polo` na amostra** | `~33%` global (`98%`–`99%` em decisões monocráticas terminativas) | Viável como *ground truth* fraco de NER, mas insuficiente como marcador universal de segmentação. |
| **Heterogeneidade interna dos tipos volumosos** | Poucos tokens HTML discriminativos `≥80%` em Despacho, Sentença, Certidão e Ato Ordinatório | Demonstrou que a segmentação robusta deve apoiar-se em **âncoras textuais** (`Vistos`, `DECIDO`, `CERTIFICO`, `INTIME-SE`, `Defiro`, `Cumpra-se`, `FUNDAMENTO`, `Publique-se`) e não apenas em classes CSS. |

---

## 4. Premissa de Texto Plano e Estudo de Viabilidade (SBERT × BERTopic)

### 4.1. Premissa Mandatória: Segmentação Agnóstica ao HTML

Conforme estabelecido no 2º relatório incremental IEEE (Draft 4, Seção III-A), o micro-modelo de segmentação **não pode depender de tags HTML ou atributos do DOM do PJe**. Em produção forense realista, o sistema ingere petições anexadas em PDF, peças digitalizadas via OCR e mensagens de e-mail com citações judiciais — entradas desprovidas de marcação JSF/ProseMirror. Portanto:

- Os scripts baseados em HTML/DOM (`segmenta_documento.py` e heurísticas V1+V2) atuaram **exclusivamente na fase offline de preparação de dados** como fatiadores heurísticos para produzir o dataset rotulado de treino em texto puro.

### 4.2. Diagnóstico Zero-Shot com Sentence-BERT e BERTopic (`n = 80` documentos, `1.150` unidades)

Antes de construir o dataset massivo e treinar segmentadores supervisionados, conduziu-se um estudo duplo (`RELATORIO_sbert_vs_segmentos.md` e `RELATORIO_bertopic_vs_segmentos.md`, `2026-08-13`) sobre **`80` documentos** (`n_por_tipo=10`, `seed=42`) divididos em **`1.150` unidades/parágrafos** (`1.126` após filtrar `outro`), usando embeddings **`sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`** e split estratificado por documento (`GroupShuffleSplit`, `test_size=0,3`):

#### Resultados Sentence-BERT (`RELATORIO_sbert_vs_segmentos.md` e Tabela II do Draft 4)

| Estratégia Avaliada | Acurácia | F1-Macro | F1-Weighted | Pureza / F1-Corte | Detalhamento por Classe / Observação |
|---|---:|---:|---:|---:|---|
| **Classificador por Centróides** | `0,6667` | `0,5683` | `0,7198` | — | F1: Cabeçalho `0,77`, Corpo `0,78`, Assinatura `0,65`, Footer `0,07` (`support=2`) |
| **$k$-NN ($k=5$, split treino/teste)** | **`0,8912`** | **`0,6616`** | **`0,8840`** | — | F1: Cabeçalho `0,83`, Corpo `0,85`, **Assinatura `0,97`**, Footer `0,00` (`support=2`) |
| **Change-Point (cosseno linear, janela ±1)** | — | — | — | **`0,6297`** | Threshold quantil `0,1993`; Precision `0,4969`, **Recall `0,8595`** (`159` TP / `161` FP / `26` FN) |
| **K-Means ($k=4$, não-supervisionado)** | — | `0,3060`* | `0,1759`** | `0,6075` | *Reportado como NMI (`0,3060`); **Reportado como ARI (`0,1759`) |
| **Protótipos Manuais (NN)** | `0,4805` | `0,3591` | — | — | Baixa cobertura sem calibração por exemplo real |

> **Nota de auditoria (Draft 3 → Draft 4):** o resumo do Draft 3 referia-se equivocadamente a `0,8912` como F1-macro; o Draft 4 corrigiu explicitamente a leitura conforme a Tabela II e `RELATORIO_sbert_vs_segmentos.md`: **`0,8912` é a Acurácia** e **`0,6616` é o F1-Macro** (puxado para baixo pela classe `footer`, que possuía apenas `support=2` no split de teste).

#### Resultados BERTopic (`RELATORIO_bertopic_vs_segmentos.md`)

- **Configuração:** `19` tópicos induzidos sobre `1.150` parágrafos dos `80` documentos.
- **Métricas globais:** *Homogeneity* `0,6286`, ***Completeness* `0,2837`**, *V-measure / NMI* `0,3909`, *ARI* `0,2290`.
- **Pureza e ordenação:** pureza média **por tópico** de **`0,8459`** (`9` tópicos de *chrome* PJe com pureza `≥0,85`), porém pureza média **por segmento gold** de apenas `0,3339` (ex.: `cabecalho` `0,18`, `corpo` `0,56`, `assinatura` `0,22`). A sequência temporal canônica emergiu em **`71/80` (`88,8%`)** dos documentos, mas `12` tópicos misturaram *chrome* com teor.

#### Conclusão do Diagnóstico

As representações densas em texto plano separam naturalmente o *chrome* institucional (cabeçalho/assinatura eletrônica) do corpo argumentativo. Contudo, como a fundamentação jurídica se dispersa em dezenas de subtópicos semânticos (baixa *completeness* `0,2837`) e o *change-point* não-supervisionado gera muitos falsos positivos internos (`161` FP), abordagens puramente zero-shot/não-supervisionadas não bastam para delimitação exata — consolidando a decisão de gerar uma massa maciça fatiada em texto puro para **treinamento supervisionado em M5**.

---

## 5. Segmentação Heurística em Escala Total e *Data Quality* V1+V2 (`99,87%` de Retenção)

### 5.1. Fatiador Heurístico Offline (`segmenta_documento.py`)

O módulo `preparacao_datasets/tratamento_de_dados/validacao/segmenta_documento.py` implementa a detecção offline de blocos usando âncoras combinadas de HTML e texto:

- **Âncoras:** brasão (`data:image/`), imagem e texto de assinatura (`imgSign.png`, `"Assinado eletronicamente por:"`), identificador (`"ID do documento:"`), botões de rodapé (`"Imprimir"`, `"Gerar PDF"`, `imgCodBarras`), marcadores de início de teor (`TEOR_INICIO_RE`: `Vistos`, `DECIDO`, `Relatório`, `CERTIFICO`, `ACORDAM`, `FUNDAMENTO`, `DISPOSITIVO`, `Trata-se`, `Cuida-se`) e rótulos de polos/advogados (`POLO_ROTULO_RE`, `ADVOGADO_ROTULO_RE`).
- **Classificação de segmentabilidade:** `SEGMENTAVEL` (âncora de cabeçalho + âncora de assinatura), `PARCIAL` (apenas uma das âncoras) e `NAO_SEGMENTAVEL`.

### 5.2. Pipeline de *Data Quality* em Dois Estágios (V1 + V2)

Partindo dos `1.042.907` textos limpos de `textos_limpos_total/`, excluíram-se `3` arquivos vazios (zero palavras), resultando em **`1.042.904` documentos avaliados** (`dados_experimentos/segmentados/`):

```mermaid
flowchart LR
    IN["1.042.904 docs válidos (de 1.042.907 limpos - 3 vazios)"] --> G0["Grupo 0: 987.494 (94,69%) - Cabeçalho canônico <= 15 linhas"]
    IN --> EDGE["Edge-cases > 15 linhas: 55.410 (5,31%) - Categorias 1A..3C"]
    EDGE --> REINT["Reintegração direta (1A + 1B): 4.186 docs (1.071 JEF/TR + 3.115 litisconsórcios)"]
    EDGE --> V2["Motor Cirúrgico V2 (grupos 1C e 2A..2E): 50.837 docs"]
    EDGE --> OUT["Outliers 3A/3C: 387 docs"]
    V2 --> REP["Reparados e validados: 49.886 (98,13% taxa de reparo)"]
    V2 --> REJ["Reparos rejeitados: 951 docs"]
    G0 --> OK["Massa Segmentada Retida: 1.041.566 (99,87%)"]
    REINT --> OK
    REP --> OK
    OUT --> FAIL["falha_segmento/: 1.338 anomalias (0,13%)"]
    REJ --> FAIL
```

| Estágio / Estrato | Quantidade | Proporção | Descrição / Artefato |
|---|---:|---:|---|
| **Avaliados na segmentação** | **1.042.904** | `100,00%` | Excluídos 3 arquivos vazios de `1.042.907` (`relatorio_retencao_final.json`) |
| **Grupo 0 (Canônicos `≤ 15` linhas)** | `987.494` | `94,69%` | Cabeçalhos canônicos validados na primeira passagem (V1) |
| **Edge-cases auditados (`> 15` linhas)** | `55.410` | `5,31%` | Classificados em 10 categorias forenses (`1A..1C`, `2A..2E`, `3A..3C`) |
| **Reintegrados diretamente (`1A` + `1B`)** | `4.186` | `0,40%` | `1.071` cabeçalhos duplos JEF/TR (`1A`) + `3.115` litisconsórcios/múltiplos advogados (`1B`) |
| **Reparados pelo motor V2 (`encontrar_linha_corte_v2`)** | `49.886` | `98,13%` de `50.837` | Corrigiu vazamento de falsos polos na fundamentação, `"Tópico síntese do julgado"` do INSS e relatórios/votos sem marcador de topo (`1C`, `2A..2E`) |
| **Massa segmentada final retida** | **1.041.566** | **`99,87%`** | Exportada em texto puro sem markup HTML em `dados_experimentos/segmentados/` (`delimitado/`, `json/`, `posicoes/` e `datasets_treino/{bio,chatml}`) |
| **Isolados em `falha_segmento/`** | **1.338** | `0,13%` | `387` outliers (`3A`, `3C`) + `951` reparos rejeitados (inclui `25` páginas de sessão expirada de login do PJe) |

---

## 6. Módulos Complementares de Preparação em `processamento_dados/`

O tronco `processamento_dados/` atua como ponte entre `preparacao_datasets/` e os experimentos de modelagem (`M2`+):

1. **Profiling estatístico de palavras e janelas (`processamento_dados/profiling/01_relatorio_distribuicao_tokens_por_tipo.py`):**
   - Varre `dados_experimentos/textos_limpos_total/`, calcula estatísticas descritivas de box-plot (`min`, `P10`, `Q1`, `mediana`, `Q3`, `P90`, `P95`, `P99`, `max`, `IQR`) e estima cobertura em janelas de contexto (`<=512`, `<=800`, `<=1024`, `<=2048`, `>2048` tokens usando fator empírico `1,32`).
   - Corrige anomalias de nomeação causadas por múltiplos parênteses no nome do arquivo por meio de `trata_tipo_ultimo_parenteses()`.
2. **Espelho leve de inspeção (`processamento_dados/scripts_preparacao/01_gerar_dados_experimentos_mini.py`):**
   - Cria uma árvore espelhada `dados_experimentos_mini/` preservando schema completo para leitura rápida sem varrer diretórios de 1M+ arquivos (amostrando primeiras `N` linhas de `.jsonl`, um arquivo por tipo até `--teto-exemplos` e checando escrita real em montagens NFS com `pode_criar_arquivo()`).
3. **Dicionários TPU (`processamento_dados/dicionario_insumo/`):**
   - Mantém `classes.json` e `assuntos.json` localmente para enriquecimento e mapeamento de domínio sem dependência contínua da rede.
