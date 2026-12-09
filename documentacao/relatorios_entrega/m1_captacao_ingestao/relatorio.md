# M1 — Relatório Consolidado de Captação, Ingestão, Tratamento Inicial e Diagnósticos

**Estado do Marco:** **Fechado** (evidências acumuladas até `2026-11-17`, gate satisfeito em `2026-11-28`, consolidação documental completa em `2026-12-07`).

Este relatório consolida todo o ciclo de engenharia de dados do **Milestone 1** — desde a coleta distribuída no **PJe TRF3** e na API do **DataJud / TPU (CNJ)**, passando pelo primeiro tratamento (`CorpusItem`, limpeza HTML/JSF, profiling estrutural e segmentação em texto plano V1+V2), até a geração da primeira série de **pseudo-labels Base64**, auditoria de batimento em três fases, consolidação da massa de NER em cinco formatos e o **benchmarking zero-shot em escala total (`198.048` documentos)**. Nenhum número desta pasta representa métrica de modelo supervisionado ou DAPT/TAPT treinado (fronteira reservada aos marcos M2–M5).

---

## Mapa da Documentação do M1

| Documento | Papel e Conteúdo |
|---|---|
| **[relatorio.md](relatorio.md)** *(este arquivo)* | Síntese executiva, fluxo ponta a ponta, reconciliação de universos e transição M1 → M2 |
| **[01_arquitetura_e_sistemas_coleta.md](01_arquitetura_e_sistemas_coleta.md)** | Propósito arquitetural, workers PJe + SOCKS5h + JSF, orquestrador async DataJud + TPU, nomenclatura e censo da coleta bruta |
| **[02_tratamento_limpeza_profiling_segmentacao.md](02_tratamento_limpeza_profiling_segmentacao.md)** | `CorpusItem`, limpeza HTML/JSF (`78%`), profiling estrutural (`div.folha`), viabilidade SBERT/BERTopic e segmentação V1+V2 (`99,87%`) |
| **[03_ner_pseudo_labels_batimento_zeroshot.md](03_ner_pseudo_labels_batimento_zeroshot.md)** | Descoberta Base64, 5 universos de NER, revalidação dos `26.510` parciais, `pipeline_ner_consolidado.py` (`279.323` docs) e zero-shot `E0–E6` |
| **[objetivo.md](objetivo.md)** | Escopo, entregáveis e fronteiras explícitas do M1 |
| **[evidencias.md](evidencias.md)** | Matriz auditável `(Afirmação \| Universo \| Fonte)` |
| **[gate.md](gate.md)** | Critérios de aceite e abertura do M2 |
| **[status.md](status.md)** | Registro cronológico do estado do marco |
| **[destaques.md](destaques.md)** | Síntese dos principais achados e limites do M1 |

---

## Visão Ponta a Ponta do Fluxo no Milestone 1

```mermaid
flowchart TD
    subgraph CAP["1. Captação Multi-Fonte (preparacao_datasets/extracao_pje/)"]
        PJE["PJe TRF3: runner.py + worker.py (Pool SOCKS5h, JSF ViewState)"]
        DJ["DataJud & TPU CNJ: OrquestradorProcessos Async + apis_abertas.py"]
        BRUTO["00_coleta_bruta/: 1.045.341 HTMLs | 114.175 processos CNJ"]
        PJE --> BRUTO
        DJ --> CACHE_DJ["Cache DataJud + Dicionário TPU (classes.json / assuntos.json)"]
    end

    subgraph TRAT["2. Primeiro Tratamento & Segmentação (tratamento_de_dados/ & processamento_dados/)"]
        LIMPO["html_limpeza.py (-78% bytes): 1.042.907 textos limpos (541,3M palavras)"]
        PROF["amostra_dataset & profiling_estrutura: div.folha (100%) + SBERT/BERTopic"]
        SEG["Data Quality V1+V2 (1.042.904 avaliados): 1.041.566 retidos (99,87%) + 1.338 falha"]
        BRUTO --> LIMPO --> SEG
        BRUTO --> PROF --> SEG
    end

    subgraph NER["3. Pseudo-Labels Base64, Batimento & Zero-Shot"]
        B64["Descoberta Base64 (data-polo / data-mostrar): 279.326 no 2º IEEE"]
        BAT["Batimento + Revalidação 3 Fases (26.510 -> 21.150 TOTAL / 5.360 residuais)"]
        ZS["Descoberta Zero-Shot (E0-E6): 198.048 docs, 1,726M spans, F1-PJe = 0"]
        DQNER["pipeline_ner_consolidado.py: 279.323 docs (BIO, BIOES, ChatML, Inline, Span)"]
        BRUTO --> B64 --> BAT --> ZS --> DQNER
    end

    SEG --> M2["Handoff para M2: Textos Segmentados (bio/chatml) & Massa NER (5 formatos)"]
    DQNER --> M2
```

---

## 1. Propósito Arquitetural e Sistemas de Captação

O projeto substitui modelos de linguagem monolíticos (*all-in-one*) por uma **federação de micro-modelos especializados e desacoplados** (NER, Segmentação em Texto Plano, Resumo Executivo e Classificação Condicionada à Fase), alinhada ao *Domain-Driven Design* e à Arquitetura Hexagonal ([memória arquitetural](../00_memoria_arquitetural.md)).

### Por que coletar o 1º Grau/JEF em vez de apenas acórdãos superiores

A coleta na Consulta Pública do **PJe TRF3** alcançou **114.175 processos CNJ** e **1.045.341 documentos HTML** (`docs/relatorio_incremental_ieee.tex`, agosto de 2026). A distribuição empírica mostrou que peças intermediárias e operacionais — **Ato Ordinatório (`275.350`, `26,34%`), Despacho (`175.933`, `16,83%`) e Certidão (`145.300`, `13,90%`)** — somam **`57,07%`** do volume do tribunal, contra `10,29%` de Sentenças (`107.546`) e `3,75%` de Acórdãos (`39.203`). Treinar modelos apenas em jurisprudência superior não reflete a realidade operacional do fluxo processual.

### Sistemas Implementados (`preparacao_datasets/extracao_pje/` e `processamento_dados/`)

Conforme detalhado em [01_arquitetura_e_sistemas_coleta.md](01_arquitetura_e_sistemas_coleta.md), a ingestão combina três frentes:

1. **Coleta PJe TRF3 (`extracao_pje/workers/` e `parsers/`):** `runner.py` particiona as massas (`filtro`, `base_1`, `base_2`) entre `N` processos paralelos com rotação de proxies `socks5h://`. Cada `ColetorPJe` (`worker.py`) valida a página JSF em duas etapas via regex (`valida_consulta_base`, `valida_consulta_resp`), captura `javax.faces.ViewState` (`parser_pje.py`), extrai o detalhe do processo (`parse_detalhe_processo` em `parser_documentos.py` com as 5 chaves de topo estáveis) e aplica *skip* idempotente checando `DIR_METADADOS` e `DIR_PROCESSOS_VAZIOS`. As peças são baixadas com delay (`1,0 s`) e nomeadas deterministicamente como `{processo}{k:03d}{detalhes_sanitizados}.txt` (`SPEC-coleta-pje.md`).
2. **Consulta Assíncrona DataJud CNJ (`extracao_pje/apis/consulta_processo.py` e `workers/processo_base_consulta.py`):** normaliza o CNJ em 20 dígitos (`limpa()`), autentica com `ApiKey` via `configurador.acesso`, dispara lotes de `500` processos com `httpx.AsyncClient` e `asyncio.Semaphore(100)`, grava profiling em `/srv/jus_percorre/` e persiste cache de sucesso em `/dados/cache_jud/`. No Draft 4, essa varredura sustenta o objetivo operacional da classificação fina, sujeito ao *kill-switch* de piso mínimo de `150.000` documentos validados.
3. **TPU CNJ e Dicionário de Domínio (`apis_abertas.py` e `processamento_dados/dicionario_insumo/`):** resolve códigos de classes e assuntos via API TPU e os mantém em `classes.json` (`1,5 MB`) e `assuntos.json` (`3,2 MB`).

### Reconciliação de Universos da Coleta até a Segmentação

| Universo | Contagem | Nota de Reconciliação | Fonte |
|---|---:|---|---|
| **Coleta bruta (HTML/TXT)** | **1.045.341** docs (`114.175` processos) | Volume bruto baixado da consulta pública PJe TRF3 | `docs/relatorio_incremental_ieee.tex` |
| **Censo de textos limpos** | **1.042.907** docs (`541.301.369` palavras; média `519,0`, mediana `161`) | Diferença de `2.434` registros entre o 1º IEEE e o diretório consolidado `dados_experimentos/textos_limpos_total/` | `05_metricas_medidas_e_hipoteses.md` |
| **Avaliados na segmentação** | **1.042.904** docs | Exclusão de `3` arquivos com zero palavras | `05_metricas_medidas_e_hipoteses.md` |
| **Segmentados retidos (V1+V2)** | **1.041.566** (`99,87%`) | `1.338` anomalias (`0,13%`) isoladas em `falha_segmento/` | `01_consolidado.md` e Draft 4 |

---

## 2. Primeiro Tratamento, Profiling Estrutural e Segmentação em Texto Plano

Conforme detalhado em [02_tratamento_limpeza_profiling_segmentacao.md](02_tratamento_limpeza_profiling_segmentacao.md):

- **Unificação (`CorpusItem`):** `tratamento_de_dados/dataset/corpus_item.py` realiza o *join* tolerante a ausências (`None`) por `stem` entre metadados PJe, HTML bruto, texto limpo, pseudo-labels e resultados de batimento.
- **Limpeza HTML/JSF (`html_limpeza.py` e `pipeline_ner_consolidado.py`):** o HTML PJe continha casca Ajax4jsf/RichFaces, scripts reCAPTCHA e imagens Base64 que elevavam o tamanho médio a `~48 KB`. A purga de tags não-textuais reduziu o tamanho médio dos arquivos em **`78%` em disco** (medida de armazenamento, não de cobertura em janela de 512 tokens), consolidando `1.042.907` textos limpos.
- **Profiling Estrutural (`amostra_dataset`):** na microamostra estratificada de `42` tipos (`21.119` arquivos indexados na corrida de `2026-08-12` em `profiling_estrutura/RELATORIO.md`; `21.670` reportados no 1º IEEE), a análise de `2.543` documentos confirmou o seletor `div.folha` em **`100,0%`** das peças, `44` tokens de UI universais (`Imprimir`, `Gerar PDF`) e alta heterogeneidade interna nos tipos volumosos — impondo o uso de âncoras textuais (`Vistos`, `DECIDO`, `CERTIFICO`, `INTIME-SE`).
- **Premissa de Texto Plano e Viabilidade Zero-Shot (SBERT / BERTopic):** como um segmentador em produção precisa ler PDFs, OCR e e-mails sem HTML, as tags DOM foram restritas à preparação offline. Em `80` documentos (`1.150` parágrafos), o **Sentence-BERT (`k-NN`, `k=5`)** atingiu **Acurácia `0,8912`**, **F1-Macro `0,6616`** (corrigindo o abstract do Draft 3, que chamava `0,8912` de F1-macro; Assinatura obteve `0,97`, Corpo `0,85`, Cabeçalho `0,83`, e `footer` `0,00` com `support=2`) e o *change-point* obteve F1 de corte **`0,6297`** (Recall `0,8595`). O **BERTopic** atingiu pureza média por tópico de **`0,8459`** (`19` tópicos; ordem canônica emergente em `88,8%` das peças), mas baixa *completeness* (`0,2837`), confirmando que a segmentação precisa de treino supervisionado em M5.
- **Pipeline de *Data Quality* V1+V2 (`99,87%` de retenção):** sobre `1.042.904` peças válidas, `987.494` (`94,69%`, Grupo 0) tinham cabeçalhos canônicos (`≤15` linhas). Dos `55.410` casos auditados em 10 categorias forenses (`1A..3C`), `4.186` foram reintegrados (`1A` `1.071` + `1B` `3.115`) e `49.886` de `50.837` (`98,13%`) foram recuperados pelo motor cirúrgico `encontrar_linha_corte_v2`, consolidando **`1.041.566` documentos segmentados (`99,87%`)** em `dados_experimentos/segmentados/` (formatos **`bio`** e **`chatml`**, além de `json/`, `posicoes/` e `delimitado/`) e isolando `1.338` anomalias (`0,13%`, incluindo `25` páginas de login expirado) em `falha_segmento/`.

---

## 3. Pseudo-Rótulos Base64, Auditoria de Batimento e Evolução Multi-Formato de NER

Conforme detalhado em [03_ner_pseudo_labels_batimento_zeroshot.md](03_ner_pseudo_labels_batimento_zeroshot.md), a engenharia de NER partiu da descoberta de payloads JSON em Base64 (`data-polo` e `data-mostrar`) no DOM do PJe (`checa_perfil.py` e `extrai_pseudo_ner.py`).

### Quadro dos Cinco Universos de NER (Não se Somam)

| Universo | Total | O que a linha contém | Fonte |
|---|---:|---|---|
| **Auditoria do 1º IEEE** | **135.774** | `108.556` Match Total (`79,95%`), `26.510` Parcial (`19,53%`), `708` Sem Match (`0,52%`) | Tabela II do 1º IEEE |
| **Revalidação só dos `26.510`** | **26.510** | `21.150` promovidos (`79,8%`); `5.360` residuais (`20,2%`, sendo `4.133` TTF sem advogado no texto) | `relatorio_final_batimento_ner.md` |
| **Presença Base64 no 2º IEEE** | **279.326** | `191.924` Totais (`68,71%`), `6.110` Parciais (`2,19%`), `14` Sem Match (`0,01%`), `81.278` Ignorados sem `data-polo` (`29,10%`) | Tabela I do Draft 4 |
| **Benchmarking Zero-Shot (E1 Full)** | **198.048** | `1.725.971` spans silver (`191.924 + 6.110 + 14`) | Draft 4 e `RELATORIO_PERFORMANCE_NER.md` |
| **Dataset NER Multi-Formato** | **279.323** | Formatos `bio`, `bioes`, `chatml`, `inline`, `span` (+ `_menor`) | `01_consolidado.md` e Draft 4 |

### Principais Resultados da Auditoria e Enriquecimento

1. **Recuperação dos `26.510` *Hard Examples* (`revalidador.py` + `checa_match.py`):** em 3 fases (`12.031` dict + `1.818` ataque dict + `7.301` ataque list sobre `8.388` FFT/FTT/TFT com taxa de `93,8%` em FFT e `98,0%` em FTT), **`21.150` (`79,8%`)** foram promovidos a `MATCH_TOTAL`. Dos **`5.360` residuais (`20,2%`)**, `77,1%` (`4.133`) são **TTF** (advogado presente apenas no Base64, ausente no texto) — usados como *silver* de partes, **nunca** como rótulo positivo de advogado —, `19,1%` (`1.025`) são **TFT** residual, e `~140` (`FTF`/`TFF` + `33` estruturais dict) ficam em quarentena.
2. **Recuperação dos `81.278` ignorados e entidades acessórias:** `99,8%` possuíam `data-mostrar` sem `data-polo` (certidões automáticas/atos ordinatórios). O runner `03.1_run_validacao_batimento` os preservou em `DIR_VALIDA_FALHA` com texto limpo e entidades acessórias (`ASSINATURA`, `PRAZO`, `ORGAO_JULGADOR`, `NUMERO_PROCESSO`), sem contaminar o conjunto de polos.
3. **Evolução Pós-Zero-Shot para `279.323` Documentos (`pipeline_ner_consolidado.py`):** combinando extratores legados de controle de petições com filtros iterativos de *Data Quality* (remoção de prefixos como *"Assinado eletronicamente por:"* e *"no prazo de"*, isolamento de **`OAB`** e inclusão de `DATA_HORA`, `MAGISTRADO` e `VALOR_CAUSA`), gerou-se a massa final de **`279.323` documentos** em **cinco representações simultâneas**: `bio`, `bioes`, `chatml`, `inline` e `span`.

---

## 4. Descoberta Zero-Shot de NER (`E0`–`E6`) e Placar em Escala Total (`198.048` Docs)

A suíte `teste_label_modelo/descobre_entidades/` (`HW` e `E0`–`E6`) avaliou modelos públicos *off-the-shelf* (janela `512`, `stride=128`) em **três camadas ontológicas** (`menção`, `lener` via `MAPA_PJE_PARA_LENER`, e `pje`). No benchmark full (`n_docs=198.048`, `n_gold=1.725.971`, `seed=42`, `14.445.475` predições totais):

| Modelo | Modo | P (Menção) | R (Menção) | F1 (Menção) | P (LeNER) | R (LeNER) | F1 (LeNER) | F1 (PJe) | Predições |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`LeNER-base`** | Overlap | `0,2765` | **`0,8487`** | `0,4171` | `0,2294` | `0,7041` | `0,3461` | `0,0000` | `5.297.230` |
| **`LeNER-base`** | Exact | `0,1343` | `0,4123` | `0,2026` | `0,1301` | `0,3992` | `0,1962` | `0,0000` | `5.297.230` |
| **`LeNER-large`** | Overlap | `0,2959` | **`0,8398`** | `0,4376` | `0,2486` | **`0,7057`** | `0,3677` | `0,0000` | `4.898.740` |
| **`LeNER-large`** | Exact | `0,1436` | `0,4077` | `0,2124` | `0,1390` | `0,3946` | `0,2056` | `0,0000` | `4.898.740` |
| **`legal-BERT-NER`** | Overlap | **`0,3162`** | `0,7786` | **`0,4498`** | **`0,2810`** | `0,6918` | **`0,3997`** | `0,0000` | `4.249.505` |
| **`legal-BERT-NER`** | Exact | **`0,1682`** | **`0,4142`** | **`0,2393`** | **`0,1612`** | `0,3969` | **`0,2293`** | `0,0000` | `4.249.505` |

### Decisões Científicas que Emergiram do Zero-Shot

1. **Eleição do `LeNER-large` como baseline zero-shot:** o `legal-BERT-NER` obteve maior F1 aparente (`0,4498`) em referência *silver* incompleta, mas omitiu **`22,14%` das entidades reais (`382.130` spans)**. O `LeNER-large` manteve Recall de menção-overlap de **`0,8398`**, liderou o Recall com tipo mapeado (**`0,7057`**) e eliminou `398.490` predições excedentes (`-7,52%`) frente ao `LeNER-base`. A amostra preliminar `n=50` (`0,8904`) ficou fora do placar oficial por enviesamento para cima (`Δ +0,0506`).
2. **Prova do *F1-PJe = 0,0000*:** todas as cabeças públicas derivam do corpus `LeNER-Br` (acórdãos de tribunais superiores) e não emitem papéis PJe (`POLO_ATIVO`, `POLO_PASSIVO`, `ADVOGADO`, `MAGISTRADO`), resultado confirmado posteriormente em `NER-10`/`NER-11` (`f1_cauda = 0,0000` sobre `27.932` docs BIOES).
3. **Fundamentação da hipótese das 3 camadas hierárquicas (`M2`–`M5`):** a superioridade de capacidade dos encoders *Large* (24 camadas) e a distância entre acórdãos do LeNER-Br e o fluxo de 1º grau do TRF3 motivaram o pareamento controlado de **`BERTimbau-large`** (Camada 1) vs **`STJ-IRIS`** (Camada 2) submetidos ao DAPT/TAPT no PJe TRF3 (Camada 3).

> **Cruzamento posterior (M1 × M5):** a confrontação direta entre esta sondagem zero-shot e os modelos treinados em `resumo_experimentos/ner/finetune/modelos_treinados/` (com destaque para `ner_stjiris`, onde `F1-PJe = 0,0000` evolui para `f1_cauda = 0,9486` e `strict_macro_f1 = 0,9526`) está consolidada separadamente em [comparacao_sondagem_zero_shot_finetuning.md](../comparativos/comparacao_sondagem_zero_shot_finetuning.md).

---

## 5. Fechamento do Marco e Transição para o M2

**O que M1 entrega congelado (não recoletar, não regenerar):**
- Acervo bruto rastreável (`1.045.341` HTMLs, `114.175` processos CNJ) + cache DataJud/TPU;
- Censo limpo em texto puro (`1.042.907` arquivos, `541.301.369` palavras);
- Massa segmentada em texto plano via V1+V2 (`1.041.566` documentos, `99,87%` de retenção, `bio` e `chatml`);
- Massa NER consolidada pós-zero-shot (`279.323` documentos em `bio`, `bioes`, `chatml`, `inline`, `span`), além dos universos auditados de batimento (`135.774`, `26.510`, `279.326` e `198.048` zero-shot).

**Fronteira de entrega para o [M2 — Retokenização e Engenharia de Dataset](../m2_retokenizacao_dataset/relatorio.md):**
O M2 consome diretamente os `1.041.566` textos limpos segmentados produzidos no M1 para medir fertilidade lexical, expandir os vocabulários *cased* (`67.212` no `STJ-IRIS` e `67.030` no `BERTimbau-large`), calcular profiling de Guiraud/Heaps/IEOT e executar a **deduplicação em escala** (`455.953` documentos no código via Drain + TF-IDF e requisito de teto `< 500.000` / MinHash LSH do memorial de 25/11/2026), que ainda **não** faz parte do que o M1 entregou.
