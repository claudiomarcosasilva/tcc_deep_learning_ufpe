# M1 — Desdobramento 1: Arquitetura, Sistemas de Coleta e Organização do Acervo Bruto

Este documento detalha o propósito arquitetural do **Milestone 1 (Captação e Ingestão)**, a engenharia dos sistemas de extração implementados em `preparacao_datasets/extracao_pje/` e `preparacao_datasets/tratamento_de_dados/parsers/`, os conectores para o **PJe TRF3** e a **API Pública do DataJud / TPU (CNJ)**, as convenções de nomenclatura e a reconciliação quantitativa do acervo bruto coletado.

---

## 1. Propósito e Alinhamento Arquitetural

Conforme especificado em `docs/specs/SPEC-arquitetura.md`, nos dois relatórios incrementais IEEE (`docs/relatorio_incremental_ieee.tex` e `docs/relatorio_incremental_2_ieee.tex` — Draft 4) e no memorial arquitetural de 25 de novembro de 2026 ([memória arquitetural](../00_memoria_arquitetural.md)), a captação do M1 foi projetada para substituir o paradigma de modelos monolíticos de linguagem (*all-in-one*) por uma **federação de micro-modelos desacoplados** voltada a fluxos processuais reais:

1. **Extração de Entidades (NER):** identificação de polos processuais (`POLO_ATIVO`, `POLO_PASSIVO`, `ADVOGADO`, `MAGISTRADO`) e entidades acessórias (`OAB`, `ASSINATURA`, `PRAZO`, `ORGAO_JULGADOR`, `NUMERO_PROCESSO`, `DATA_HORA`, `VALOR_CAUSA`).
2. **Segmentação Estrutural em Texto Plano:** partição agnóstica de peças jurídicas em seções canônicas (`Cabeçalho`, `Corpo` / fundamentação, `Assinatura` e rodapé).
3. **Resumo Executivo:** síntese abstrativa direcionada ao dispositivo decisório ou teor da manifestação.
4. **Classificação Condicionada à Fase / Objetivo:** identificação da classe e do objetivo operacional do ato processual (suportada pelo cruzamento com a API do DataJud, sujeita ao *kill-switch* de piso mínimo de 150.000 documentos validados).

### Por que coletar o fluxo completo de 1º Grau/JEF em vez de apenas jurisprudência superior

A análise empírica da massa coletada no PJe do Tribunal Regional Federal da 3ª Região (TRF3) demonstrou uma assimetria estrutural crítica: **Atos Ordinatórios (`26,34%`), Despachos (`16,83%`) e Certidões (`13,90%`) somam `57,07%`** de todos os documentos tramitados, superando largamente Sentenças (`10,29%`) e Acórdãos (`3,75%`). Como a literatura jurídica tradicional concentra-se quase exclusivamente em acórdãos de tribunais superiores, a captação integral do 1º grau e dos Juizados Especiais Federais (JEF, com forte predominância previdenciária) constitui a base empírica necessária para automatizar a triagem operacional do fluxo processual.

```mermaid
flowchart TD
    subgraph FONTES["Fontes Externas e Insumos"]
        MASSAS["Massas CNJ e Filtros (massas/filtro.py, base_1..5)"]
        TPU["TPU CNJ (apis_abertas.py + classes.json / assuntos.json)"]
        PJE["Portal Consulta Pública PJe TRF3 (1º Grau / JEF)"]
        DATAJUD["API Pública DataJud (CNJ ElasticSearch)"]
    end

    subgraph COLETORES["Sistemas de Extração (preparacao_datasets/extracao_pje/)"]
        RUNNER["runner.py (Orquestrador Multi-Worker + Pool SOCKS5h)"]
        WORKER["worker.py (ColetorPJe: JSF ViewState + Regex 2 Etapas)"]
        ORQ["processo_base_consulta.py (OrquestradorProcessos Async: Lote 500, Semáforo 100)"]
        PARSER_PJE["parser_pje.py & parser_documentos.py (Parse HTML Detalhe)"]
    end

    subgraph CAMADA0["Camada 00: Acervo Bruto e Cache (dados/00_coleta_bruta/)"]
        META["metadados_processos/*.json (114.175 processos)"]
        DOCS["documentos_processos/*.txt (1.045.341 HTMLs brutos)"]
        VAZIOS["processos_vazios/*.json (Sem hit na busca)"]
        CACHE_DJ["Cache DataJud (/dados/cache_jud/ + /srv/jus_percorre/)"]
    end

    MASSAS --> RUNNER
    TPU --> MASSAS
    MASSAS --> ORQ
    PJE --> WORKER
    RUNNER --> WORKER
    WORKER --> PARSER_PJE
    PARSER_PJE --> META
    WORKER --> DOCS
    WORKER --> VAZIOS
    DATAJUD --> ORQ
    ORQ --> CACHE_DJ
```

---

## 2. Sistemas Reais de Captação (`preparacao_datasets/extracao_pje/`)

O tronco `preparacao_datasets/` foi estruturado de forma modular para futuro desacoplamento como repositório autônomo (`extrator`), mantendo shims de compatibilidade em `cargas/`, `coleta_pje/` e `servicos/`. Os módulos de captação dividem-se em três subsistemas principais:

| Subsistema | Arquivo Principal | Classes / Funções-Chave | Papel Técnico no M1 |
|---|---|---|---|
| **Orquestração PJe** | `extracao_pje/workers/runner.py` | `rodar_multi_workers()` | Divide as massas (`filtro`, `base_1`, `base_2`) em fatias contíguas por `multiprocessing.Process`, atribuindo portas SOCKS5h dedicadas (`porta_inicio + i`) a cada worker. |
| **Worker PJe** | `extracao_pje/workers/worker.py` | `ColetorPJe`, `executar_worker_coleta()`, `valida_consulta_base()`, `valida_consulta_resp()`, `verificar_sem_resultados()`, `processo_ja_coletado()` | Executa a pesquisa CNJ no formulário JSF, valida estrutura HTML em duas etapas via regex, aplica *skip* idempotente, gerencia reconexões de sessão (até 3 tentativas) e baixa metadados e peças HTML. |
| **Sessão HTTP/Proxy** | `extracao_pje/workers/pje_sessao.py` | `criar_sessao_pje()`, `criar_headers_padrao()`, `is_valid_url()` | Constrói sessões `requests.Session` com cabeçalhos de navegador Chrome/Linux e suporte a proxy `socks5h://` (com `verify=False` documentado em `SPEC-coleta-pje.md`). |
| **Legado / Protótipos PJe** | `extracao_pje/apis/inicia_pje.py`, `pje_resumo_processo.py` | `busca_anexos`, `circuito_menor()`, `testa_processo.py`..`testa_processo7.py` | Implementações iniciais da coleta (referenciadas em `SPEC-coleta-pje.md`) que originaram a arquitetura consolidada de `worker.py` e `runner.py`. |
| **Parsers de Interface PJe** | `tratamento_de_dados/parsers/parser_pje.py`, `parser_documentos.py`, `parser_documentos_imp.py` | `PjeParser`, `PaginaPjeExtraida`, `parse_detalhe_processo()` | Extraem campos ocultos JSF (`javax.faces.ViewState`), aplicam máscara CNJ, analisam hits de busca e extraem as 5 chaves canônicas da tela de detalhe. |
| **Cliente API DataJud** | `extracao_pje/apis/consulta_processo.py` | `limpa()`, `faz_query()`, `pega_info_processo()`, `pega_info_processo_async()`, `guarda()`, `fguarda()`, `checa_fguarda()` | Normaliza CNJ em 20 dígitos, consulta o endpoint ElasticSearch público do DataJud (`ApiKey` via `configurador.acesso`), registra telemetria de latência e persiste cache de sucesso. |
| **Orquestrador Async DataJud** | `extracao_pje/workers/processo_base_consulta.py` | `OrquestradorProcessos` | Dispara consultas assíncronas em lotes de `500` processos com `httpx.AsyncClient` (`timeout=300s`) e `asyncio.Semaphore(100)`, filtrando processos já cacheados por `checa_fguarda()`. |
| **Cliente TPU CNJ & Dicionários** | `extracao_pje/apis/apis_abertas.py`, `processamento_dados/dicionario_insumo/` | `pega_classe()`, `pega_assunto()`, `classes.json`, `assuntos.json` | Resolvem códigos numéricos de classes e assuntos processuais nas Tabelas Processuais Unificadas (TPU) do CNJ para composição das massas de filtro (`massas/base*.py`). |

### 2.1. Mecânica da Coleta no Portal PJe TRF3

O fluxo executado por `ColetorPJe` em `extracao_pje/workers/worker.py` segue um protocolo defensivo contra quedas de sessão JSF e alterações de layout:

1. **Idempotência (*skip* prévio):** `processo_ja_coletado(processo)` verifica se já existe `metadados_processos/{processo}.json` ou `processos_vazios/{processo}.json`, evitando recoletas redundantes.
2. **Abertura e Validação da Pesquisa (`prepara_pesquisa` + `valida_consulta_base`):** realiza `GET` na URL de consulta pública e exige quatro marcadores regex simultâneos no HTML: cabeçalho da tabela (`fPP:processosTable:...`), label de referência (`processoReferenciaInput`), botão de pesquisa com handler `executarReCaptcha` (`fPP:searchProcessos`) e bloco de aviso da Resolução CNJ (`alert alert-info`). Em seguida, `PjeParser` captura todos os inputs/selects do formulário JSF e cria o alias `view_state` para `javax.faces.ViewState`.
3. **Submissão e Triagem (`pesquisa_processo`):** aplica a máscara CNJ via `aplicar_mascara_cnj()`, monta o payload JSF e executa `POST`. Caso `verificar_sem_resultados()` detecte a mensagem `"Sua pesquisa não encontrou nenhum processo disponível."` dentro de `dl.rich-messages`, grava o marcador em `processos_vazios/{processo}.json`. Caso contrário, `valida_consulta_resp()` confirma a presença de linhas `rich-table-row` e `extrair_resultados_pesquisa()` coleta os links de detalhe.
4. **Extração de Detalhe e Download de Peças (`obter_detalhes_processo`):** acessa cada `link_detalhe` com até 4 tentativas, executando `parse_detalhe_processo()` (`parser_documentos.py` / `parser_documentos_imp.py`), que extrai o schema estável de 5 chaves de topo:
   - `dados_do_processo` (`div.propertyView` → `div.name` / `div.value`, com fallback para tags `<b>`);
   - `polo_ativo` (`tbody#j_id149:processoPartesPoloAtivoResumidoList:tb`);
   - `polo_passivo` (`tbody#j_id149:processoPartesPoloPassivoResumidoList:tb`);
   - `movimentacoes_do_processo` (`div#j_id149:processoEventoPanel_body` e `tbody#j_id149:processoEvento:tb`);
   - `documentos_juntados_ao_processo` (`div#j_id149:processoDocumentoGridTabPanel_body` e `tbody#j_id149:processoDocumentoGridTab:tb`, extraindo URLs de `openPopUp(..., 'URL')`).
   *(Observação registrada em `SPEC-parser-documentos.md`: os IDs `j_id149:*` são acoplados à renderização JSF do portal PJe e constituem ponto conhecido de fragilidade caso a interface do tribunal seja alterada).*
5. **Persistência Controlada:** para cada documento válido (`is_valid_url`), aguarda `sleep(delay)` (padrão `1,0 s`), baixa o HTML bruto da peça em `documentos_processos/`, injeta `path_arquivo` e `info` no dicionário do processo e serializa o JSON de metadados.

### 2.2. Mecânica da Consulta na API Pública DataJud e TPU (CNJ)

Conforme `SPEC-consulta-processo.md` e `SPEC-massas-filtro.md`, a integração com o DataJud fornece metadados estruturados oficiais e alimenta a trilha de classificação por objetivo operacional:

- **Endpoint e Autenticação:** requisições `POST` para `https://api-publica.datajud.cnj.jus.br/api_publica_{tribunal}/_search` com query ElasticSearch `{"query": {"match": {"numeroProcesso": "<20 dígitos>"}}}`, validando `tribunal` contra `tribunais_federais` ∪ `tribunais_estaduais`. A credencial `ApiKey` é carregada em tempo de execução a partir de `configurador.acesso` (mantida fora da documentação e do controle de versão).
- **Modos de Execução:**
  - *Síncrono (`pega_info_processo`):* usa sessão thread-safe via `threading.local()` (`obter_sessao_thread_safe`).
  - *Assíncrono (`pega_info_processo_async` + `OrquestradorProcessos`):* processa listas `(tribunal, processo)` em lotes de `500` itens (evitando sobrecarga de corrotinas em memória) com `asyncio.Semaphore(100)` sobre um único `httpx.AsyncClient` (`timeout=300s`).
- **Telemetria e Cache:** todas as chamadas gravam métricas de latência e status em `/srv/jus_percorre/{processo}.json` (`guarda`), enquanto respostas válidas (`HTTP 200` com JSON não vazio) são cacheadas em `/dados/cache_jud/True_{processo}.json` (`fguarda`).
- **Tabelas Processuais Unificadas (TPU) e Gatekeeper de Classificação:** `apis_abertas.py` (`pega_classe`, `pega_assunto`) e os catálogos locais `classes.json` (`1,5 MB`) e `assuntos.json` (`3,2 MB`) em `processamento_dados/dicionario_insumo/` sustentam os recortes temáticos das massas (`massas/base.py`, `base_1..5.py`, `filtro.py`, `peticao.py`, `mandado.py`). Conforme registrado no Draft 4 e em `01_consolidado.md`, a varredura DataJud para o micro-modelo de classificação fina por objetivo ficou sujeita ao critério de corte (*kill-switch*) de pelo menos `150.000` documentos validados.

---

## 3. Convenções de Nomenclatura e Organização Física do Acervo

As convenções de nomeação (`SPEC-coleta-pje.md` e `SPEC-dataset-treino.md`) e a arquitetura de diretórios (`preparacao_datasets/configurador/paths.py`) asseguram rastreabilidade determinística entre processo, metadado e peça HTML sem hardcodear caminhos absolutos:

| Artefato | Padrão de Nomeação | Diretório Canônico (`configurador.paths`) | Observação |
|---|---|---|---|
| **Metadado principal** | `{processo}.json` | `DIR_METADADOS` (`dados/00_coleta_bruta/metadados_processos/`) | Contém as 5 chaves do detalhe + `info` do hit |
| **Metadado extra (hit > 0)** | `{processo}{k_s:03d}.json` | `DIR_METADADOS` | Usado quando a pesquisa CNJ retorna múltiplos hits (`k_s > 0`) |
| **Peça documental (HTML)** | `{processo}{k:03d}{detalhes_sanitizados}.txt` | `DIR_DOCUMENTOS` (`dados/00_coleta_bruta/documentos_processos/` ou `extracao_bruto/`) | Apesar da extensão `.txt`, o conteúdo é **HTML XHTML bruto** do PJe; espaços, `/` e `\` viram `_` |
| **Processo sem resultado** | `{processo}.json` | `DIR_PROCESSOS_VAZIOS` (`dados/00_coleta_bruta/processos_vazios/`) | Registro de ausência para garantir idempotência do *skip* |

### Hierarquia das 5 Camadas em `preparacao_datasets/dados/`

1. **`00_coleta_bruta/`:** `metadados_processos/`, `processos_vazios/` e `documentos_processos/` (acervo imutável pós-coleta).
2. **`01_ner_pseudo_label/`:** `descoberta_base64/{tem,nao_tem}/` e `pseudo_labels/`.
3. **`02_auditoria_batimento/`:** `validacao_parser/{ok,falha,consolidado}/` e `batimento_parcial/{casos_parciais,contra_provas_texto,revalidacoes/}`.
4. **`03_amostras_segmentacao/`:** `amostra_balanceada_por_tipo/`, `profiling_estrutura/`, `massas_consulta/` e `relatorios_atributos/`.
5. **`04_corpus_processado/`:** `corpus_processado/{textos_limpos,secoes_segmentadas,datasets_treino,relatorios}/`.

A resolução dinâmica via `PJE_DATA_ROOT` em `preparacao_datasets/configurador/paths.py` e na ponte da raiz (`configurador/`) permite alternar entre o ambiente local e os volumes externos de processamento (`dados_experimentos/`).

---

## 4. Inventário do Acervo Bruto e Reconciliação de Universos

A coleta pública no PJe TRF3 cobriu **114.175 números CNJ distintos** e baixou **1.045.341 documentos HTML brutos** (Tabela I de `docs/relatorio_incremental_ieee.tex`, agosto de 2026):

| Tipo de Documento Judicial | Frequência | Proporção (%) |
|---|---:|---:|
| Ato Ordinatório | 275.350 | 26,34% |
| Despacho | 175.933 | 16,83% |
| Certidão | 145.300 | 13,90% |
| Decisão | 132.866 | 12,71% |
| Sentença (todas as classes) | 107.546 | 10,29% |
| Despacho de Inspeção | 49.787 | 4,76% |
| Certidão de Trânsito em Julgado | 43.421 | 4,15% |
| Acórdão | 39.203 | 3,75% |
| Intimação de Pauta | 38.916 | 3,72% |
| Termo de Audiência | 8.100 | 0,77% |
| Despacho de Prevenção | 6.959 | 0,67% |
| Informação de Irregularidade | 5.629 | 0,54% |
| Demais tipos residuais (30 categorias) | 16.331 | 1,57% |
| **Total Coletado (Consulta Pública PJe TRF3)** | **1.045.341** | **100,00%** |

### Reconciliação Estrita entre Coleta, Texto Limpo e Segmentação

Conforme o protocolo de rigor quantitativo ([00_protocolo.md](../00_protocolo.md)), os diferentes estágios do M1 operam em universos distintos e **não devem ser fundidos em um número único silencioso**:

| Universo | Contagem | Diferença / Critério | Fonte |
|---|---:|---|---|
| **Coleta bruta (HTML/TXT)** | **1.045.341** docs (`114.175` processos) | Acervo bruto da consulta pública PJe TRF3 | `docs/relatorio_incremental_ieee.tex` |
| **Censo de textos limpos** | **1.042.907** docs (`541.301.369` palavras; média `519,0`, mediana `161`) | `2.434` itens de diferença entre a contagem bruta publicada no 1º IEEE e o diretório consolidado `dados_experimentos/textos_limpos_total/` | `05_metricas_medidas_e_hipoteses.md` e `01_consolidado.md` |
| **Avaliação de segmentação** | **1.042.904** docs | Exclusão de `3` arquivos com zero palavras em `textos_limpos_total/` | `05_metricas_medidas_e_hipoteses.md` e Draft 4 |
| **Segmentados retidos (V1+V2)** | **1.041.566** (`99,87%`) | Retenção da regra V1+V2; `1.338` anomalias (`0,13%`) isoladas em `falha_segmento/` | `01_consolidado.md` e Draft 4 |
