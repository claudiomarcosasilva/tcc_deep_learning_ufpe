# Desdobramento 0 — Proêmio: Obtenção e Saneamento dos Rótulos nas 4 Trilhas (`Segmentação`, `NER`, `Classificação` e `Resumo`)

Antes do ajuste fino supervisionado (*fine-tuning*), o Milestone 5 dependeu de **quatro pipelines independentes de geração, auditoria e saneamento de rótulos** — nenhum deles proveniente de anotação manual direta sobre o milhão de peças do PJe/TRF3. Este proêmio cataloga os **scripts `.py` exatos**, os **problemas reais encontrados durante a extração** e as **soluções implementadas em código** em cada trilha.

---

## Visão Geral dos Quatro Proêmios de Rotulagem

| Trilha | Origem do Sinal de Rótulo | Principais Códigos `.py` Envolvidos | Problema Crítico Resolvido em Código | Massa Canônica Entregue a M5 |
| --- | --- | --- | --- | --- |
| **1. Segmentação** | Algoritmo DOM legado (V1) → Motor V2 + Data Quality | `segmenta_documento.py` → `pipeline_segmentador.py` + `04_run_tratador_retencao_edge_cases.py` → `01_preparar_dataset_segmentacao_cnj20.py` + `02_gerar_buckets_segmentacao.py` | `55.410` falsos cabeçalhos longos (`>15` linhas), páginas de login `3A`, remoção das tags `[CABECALHO]`/`[CORPO]`/`[ASSINATURA_RODAPE]` e truncamento silencioso de assinatura | `1.041.566` segmentados (`99,87%`) → `250.000` `CNJ-20` (`90.401` proc., `0` colisões) |
| **2. NER** | Metadado Base64 (`~1/4` dos docs) + Regex acessórias + Sondagem Zero-Shot (`LeNER`) + Consolidação | `checa_perfil.py`, `extrai_pseudo_ner.py`, `03_run_validacao_batimento.py`, `pipeline_ner_consolidado.py`, `01_zeroshot_lener.py`, `02_exportar_formatos_ner.py`, `01_reorganizar_bioes_cnj20.py` | Base64 URL-safe/padding, schema `dict` vs. `list` em `data-polo`, `26.510` parciais, `81.278` sem `data-polo`, *boilerplate* em acessórias, colisão de spans e *mismatch* ontológico com `LeNER` (`f1_papel=0`) | `279.323` `BIOES` (`40` tags, `75.310` `CNJ-20`) → `109.007` treino balanceado |
| **3. Classificação** | Templates Agressivos `md5` (`secoes.corpo`) + API `prospecta_api/` + Homologação | `prepara_template_classificador.py`, `prospecta_api/{criar_label_corpo,reclassificar_cauda_longa,auditar_e_propagar_rotulos}.py`, `PROMPT_LABEL_CORPO.txt`, `PROMPT_CAUDA_LONGA.txt`, `gerar_split_processo.py`, `perfil_etiquetas_finetuning.py` | **Duplo ganho do template antes da API paga:** deduplicação `250k → 122.087` moldes (`-51,17%` chamadas, *prefix cache* `71,9%`, \$7,83) **+ ofuscação prévia de nomes/dados pessoais (LGPD)**; fechamento em `60` classes (`taxonomia_v1`), *kill-switch* DataJud `<150k` e PPL `k=4` | `248.641` docs (`90.338` proc., `60` classes) → `198.755 / 24.845 / 24.851` |
| **4. Resumo** | API Runcrate `DeepSeek-V4-Flash-0731` (pipeline externo dedicado) → `resumo_maior/` → Filtros SHA-1/`CNJ-20` | Pipeline externo (`resumir_pecas.py`, `PROMPT.txt`) → `01_preparar_dataset_resumo_cnj20.py` + `telemetria_resumo.py` | `--reasoning-effort none` (zerando `thinking` na API Runcrate), `temperature=0`, `max_tokens=300`, preferência pelo dispositivo sobre ementa (`PROMPT.txt`), deduplicação SHA-1 e bloqueio de `<think>` (`RX_META_RECUSA`) | `107.183` brutos (`104.482` ok nos 3 logs principais) → `93.120` pares (`86,88%`) em `61.605` `CNJ-20` |

---

## 1. Segmentação Estrutural: Algoritmo Legado V1 DOM → Motor V2 de Alta Retenção → Texto Plano `CNJ-20`

A rotulagem estrutural em 3 estados (`CABECALHO` / `CORPO` / `ASSINATURA`) nasceu de um **algoritmo determinístico sobre a árvore DOM HTML** (V1), evoluiu para um **motor tripartite de 2 estágios** (V2) para recuperar dezenas de milhares de anomalias e só então foi convertida para **texto plano com offsets exatos sem tags HTML nem marcadores sintéticos**.

### Cadeia completa em `.py`
1. **Algoritmo Legado V1 (DOM HTML):** `segmenta_documento.py` — localiza `div.folha` / `#j_id26`, detecta a 1ª imagem `data:image/` antes da assinatura (brasão de cabeçalho), busca `imgSign.png` ou `"Assinado eletronicamente por:"` (assinatura), separa rodapés de UI (`"Imprimir"`, `"Gerar PDF"`) e usa `TEOR_INICIO_RE` + `POLO_ROTULO_RE` para delimitar o início do corpo.
2. **Motor V2 Tripartite e Auditoria Forense dos *Edge Cases*:**
   - `pipeline_segmentador.py` (`detectar_cortes_segmentacao` V1 + `consertar_corte_cabecalho_v2`);
   - `01_run_gerar_massa_segmentacao.py` e `02_run_data_quality_cabecalho.py`;
   - `03_analisar_edge_cases_cabecalho.py` e `04_run_tratador_retencao_edge_cases.py`.
3. **Dataset Canônico e Buckets `np.memmap` sem Tags Sintéticas:**
   - [`01_preparar_dataset_segmentacao_cnj20.py`](../../../experimentos/m5_segmentacao/dataset_cnj20/workspace/novos_experimentos/segmentacao/dataset_segmentacao_cnj20/01_preparar_dataset_segmentacao_cnj20.py) e [`02_gerar_buckets_segmentacao.py`](../../../experimentos/m5_segmentacao/dataset_cnj20/workspace/novos_experimentos/segmentacao/dataset_segmentacao_cnj20/02_gerar_buckets_segmentacao.py).

### Problemas concretos encontrados e corrigidos nos arquivos `.py`

| Problema Diagnóstico no Corpus | Onde Foi Resolvido em Código | Correção Implementada | Efeito Medido |
| --- | --- | --- | --- |
| **`55.410` documentos com cabeçalho `> 15` linhas (`delimitado_correcao/`)** | `03_analisar_edge_cases_cabecalho.py` e `04_run_tratador_retencao_edge_cases.py` | Taxonomia em `10` submotivos: preservou `1A/1B` (cabeçalhos duplos JEF/TR/CPE e litisconsórcios reais), reparou `1C` (título espaçado `C E R T I D Ã O` preso ao fim do cabeçalho) e `2A–2E` (*Tópico síntese do julgado* e falso `RE_POLOS` no meio da sentença puxando o corte para o fim, cabeçalho repetido em acórdãos) via `compactar_titulo_estrito` + `TITULOS_COMPACTOS_V2` | Retenção final de **`1.041.566 / 1.042.904` (`99,87%`)** no corpus segmentado |
| **Lixo de coleta (`3A` página de login PJe / `3C` fundidos)** | `pipeline_segmentador.py` (`RE_PAGINA_LOGIN_PJE`) + `04_run_tratador_retencao_edge_cases.py` | Segregação estrita de sessões expiradas e outliers em `falha_segmento/` fora da massa de treino | Expurgo automático de `~1.338` arquivos corrompidos |
| **Risco de vazamento de tags `[CABECALHO]` / `[CORPO]` / `[ASSINATURA_RODAPE]`** | `01_preparar_dataset_segmentacao_cnj20.py` | Reconstrói texto plano puro usando apenas `posicoes/` e `dapt_mlm_250000`, validando `desalinhamentos_posicoes = 0` e `diff_tamanho_chars = 0` | `250.000` docs válidos em `90.401` `CNJ-20` disjuntos (`TV = 0,001065`) |
| **Truncamento silencioso de cauda nos buckets `v1` (`old/`)** | `02_gerar_buckets_segmentacao.py` | Adição da trava `--min-cobertura-assinatura 0.98` na regeneração `v2`, garantindo janela final para o rótulo `2` (`ASSINATURA`) | `ASSINATURA ±80` subiu de `57,2%–61,0%` (`v1`) para **`100,0000%` (`0` chars de erro)** em `v2` |

---

## 2. NER Jurídico: Base64 Nativo (`~1/4` dos Docs) + Sondagem Zero-Shot `LeNER` + Ratificação por Regex e Código

A obtenção dos rótulos de NER (`11` classes / `40` tags `BIOES`) foi executada em **quatro partes coordenadas**, combinando metadados binários ocultos no HTML do PJe, parser regex determinístico de entidades acessórias e auditoria zero-shot com checkpoints jurídicos públicos.

```mermaid
flowchart LR
    HTML["HTML PJe (1.045.341 docs)"] -->|"~1/4 com tag oculta (279.326)"| B64["Parte 1: Base64 URL-safe data-polo/data-mostrar (checa_perfil + extrai_pseudo_ner)"]
    B64 --> BAT["Parte 2: Batimento + Revalidacao 26.510 + Regex Acessorias (03_run + 03_1 + pipeline_ner_consolidado.py)"]
    BAT --> CONS["198.048 Consolidados (1.725.971 spans) + 81.278 Falha/Acessorias"]
    CONS --> ZS["Parte 3: Sondagem Zero-Shot LeNER-large / base / legal-BERT (01_zeroshot_lener.py / e_1.py)"]
    ZS -->|"Recall mencao 0,8398 mas F1 papel PJe = 0,0000"| DEC{"Decisao Ontologica"}
    CONS --> EXP["Parte 4: Exportacao BIOES + Split CNJ-20 (02_exportar_formatos_ner + 01_reorganizar_bioes_cnj20.py)"]
    DEC -->|"Preserva papel PJe deterministico sem ruido LeNER"| EXP
    EXP --> OUT["279.323 docs (75.310 CNJ-20) -> 109.007 treino balanceado (40 tags BIOES)"]
```

### Parte 1 — Descoberta e Decodificação Base64 (`~26,7%` do acervo bruto)
- **Códigos `.py`:** `checa_perfil.py`, `extrai_pseudo_ner.py`, `01_run_descoberta_base64.py` e `02_run_extracao_pseudo_label.py`.
- **Problemas resolvidos em código:**
  - Dos `1.045.341` HTMLs coletados, apenas **`279.326` (`26,72%`, ~1/4 dos processos/documentos)** traziam atributos `data-polo` ou `data-mostrar` codificados em Base64 dentro de elementos DOM (`div[data-polo], div[data-mostrar]`).
  - `extrai_pseudo_ner.py` (L46–57) corrige quebras `\n`/`\r`/espaços, converte variante **URL-safe (`-`/`_`) para padrão (`+`/`/`)**, recompõe o *padding* múltiplo de `4` (`'=' * padding`) e decodifica UTF-8 para JSON.

### Parte 2 — Batimento `Parser × Base64`, Revalidação e Enriquecimento por Regex e Código
- **Códigos `.py`:** `checa_label.py`, `checa_match.py`, `revalidador.py`, `03_run_validacao_batimento.py`, `03_1_run_validacao_batimento.py`, `04_run_revalidacao_ataque.py`, os scripts exploratórios de schema `testa_revalida_batimento_ataque.py`, `testa_revalida_batimento_ataque_list.py`, `testa_revalida_batimento_dict.py` e o consolidador final `pipeline_ner_consolidado.py` / `05_run_pipeline_consolidado_limpo.py`.
- **Problemas concretos resolvidos em código:**
  1. **Polimorfismo de schema em `data-polo`:** nos JSONs extraídos do Base64, `polo_ativo` e `polo_passivo` variam entre `list` de dicionários e `dict` único, enquanto representantes (`ADVOGADO`, `PROCURADOR`, `DEFENSOR`) vêm como strings concatenadas com papel e OAB. `decodificar_descoberta_tem` (`pipeline_ner_consolidado.py`, L147–260) e os scripts `testa_revalida_*` normalizam ambos os esquemas e separam `nome` limpo, `oab`, `oab_uf` e `oab_numero` via `RE_REPRESENTANTE`.
  2. **Revalidação dos `26.510` casos `MATCH_PARCIAL`:** no 1º batimento (`135.774` docs), divergências de acento, pontuação e abreviação causavam falsas falhas (`19,53%`). `checa_match.py` + `04_run_revalidacao_ataque.py` promoveram **`21.150 / 26.510` (`79,8%`)** para `MATCH_TOTAL`; na varredura integral (`279.326` docs), ficaram **`191.924` Match Total**, **`6.110` Parcial** e **`14` Sem Match** (`198.048` em `consolidado/`).
  3. **Tratamento aditivo dos `81.278` documentos sem `data-polo`:** `99,8%` deles possuíam apenas `data-mostrar` (dados do documento sem metadado de polos). O script `03_1_run_validacao_batimento.py` extraiu exclusivamente as entidades acessórias estruturais para `DIR_VALIDA_FALHA` sem contaminar `DIR_VALIDA_CONSOLIDADO`.
  4. **Captura limpa sem *boilerplate* e resolução de colisões de spans (`pipeline_ner_consolidado.py`):** enquanto versões iniciais incluíam prefixos como `"Assinado eletronicamente por:"` ou `"Prazo: "` nos spans, `extrair_acessorias_refinadas` (L266–384) usa **Grupos de captura 1** estritos (`RE_ASSINANTE` → `MAGISTRADO` puro, `RE_PRAZO`, `RE_ORGAO_JULGADOR`, `RE_CNJ`, `RE_DATA_HORA`, `RE_VALOR_CAUSA`). A seguir, `alinhar_e_resolver_spans` (L409–466) ordena os candidatos por `(start, -(end - start))` (priorizando spans mais longos em empates de início), elimina sobreposições parciais (`start >= ultimo_end`) e impõe verificação literal `texto_limpo[start:end] == s["text"]`.

### Parte 3 — Papel Exato da Sondagem Zero-Shot (`LeNER-Br` / `legal-BERT-NER`)
- **Códigos `.py`:** `cli.py`, `e_1.py`, `e_2.py`, `e_5.py`, `avaliacao.py`, `inferencia_token.py`, e em `novos_experimentos/ner/zeroshot/`: [`01_zeroshot_lener.py`](../../../experimentos/m5_ner/zeroshot/workspace/novos_experimentos/ner/zeroshot/01_zeroshot_lener.py), [`02_zeroshot_legal_bert.py`](../../../experimentos/m5_ner/zeroshot/workspace/novos_experimentos/ner/zeroshot/02_zeroshot_legal_bert.py), [`02.1_zeroshot_legal_bert.py`](../../../experimentos/m5_ner/zeroshot/workspace/novos_experimentos/ner/zeroshot/02.1_zeroshot_legal_bert.py) e [`03_realinhar_mencao.py`](../../../experimentos/m5_ner/zeroshot/workspace/novos_experimentos/ner/zeroshot/03_realinhar_mencao.py).
- **Achados e efeito no pipeline (`RELATORIO_PERFORMANCE_NER.md`):**
  - Avaliados sobre todo o universo `consolidado/` (**`198.048` docs, `1.725.971` entidades silver**): `LeNER-large` recuperou **`0,8398`** das menções por *overlap* (`0,7057` no mapeamento grosso `lener`), provando que os spans Base64+regex cobriam entidades legítimas e justificando a adoção da arquitetura **BERT Large (`24` camadas)** em detrimento dos modelos Base (`12` camadas).
  - Contudo, **todas as três cabeças zero-shot (`LeNER-base`, `LeNER-large`, `legal-BERT-NER`) obtiveram `F1-pje = 0,0000`**, e o `LeNER-large` emitiu **`4.898.740` predições (`2,84×` o conjunto *silver*)** com precisão de menção de apenas `0,2959` devido a entidades fora do esquema PJe (pessoas citadas em jurisprudência, legislação, locais). Por isso, os códigos de exportação (`02_exportar_formatos_ner.py` e `01_reorganizar_bioes_cnj20.py`) **não fundiram predições brutas do LeNER nos rótulos de treino**: mantiveram o padrão **Base64 (`data-polo`) + Regex de Acessórias + Ratificação em Código** como ground truth *silver* limpo, deixando que o próprio modelo `ner_stjiris` pós-SFT aprendesse a generalizar além dos rótulos incompletos do cabeçalho (como depois se comprovou no teste: `Recall = 98,25%` vs. `Precision = 91,94%`).

### Parte 4 — Exportação `BIOES` e Balanceamento `CNJ-20`
- `02_exportar_formatos_ner.py` converteu os spans em `bio`, `bioes`, `chatml`, `inline` e `span` sobre os **`279.323` documentos** (`consolidado + falha`).
- [`01_reorganizar_bioes_cnj20.py`](../../../experimentos/m5_ner/finetune/workspace/novos_experimentos/ner/finetune/01_reorganizar_bioes_cnj20.py) indexou em *streaming* (`file_idx, offset`) os **`279.323` documentos** (`75.310` `CNJ-20`, **`0` quebras `BIOES`**, `40` tags válidas), gerando split `80/10/10` com **`0` colisões de `CNJ-20`** e balanceando o treino para **`109.007` docs** (`cap_cnj_treino = 3`, `alpha_tipo = 0,5`, deduplicação assistida preservando `ENTIDADES_RARAS`: `VALOR_CAUSA`, `ORGAO_JULGADOR`, `TERCEIRO`, `PRAZO`) + **`128.243` docs** reservados em `ids_cnj20_livres.jsonl`.

---

## 3. Classificação de Tipo Fino (`60` Classes): Template Agressivo (`prospecta_api/`) + Economia/Ofuscação em API Paga + Fechamento Taxonômico

Ao contrário de Segmentação e NER, o corpus de classificação não trazia `taxonomia_v1` pronta nos metadados brutos: além do *kill-switch* sobre a antiga subtarefa DataJud (`< 150.000` documentos), os rótulos funcionais sobre `secoes.corpo` foram obtidos por meio da suíte assíncrona **[`novos_experimentos/classificacao/prospecta_api/`](../../../experimentos/m5_classificacao/prospecta_api/workspace/novos_experimentos/classificacao/prospecta_api/README.md)** consumindo exclusivamente **templates validados e anonimizados**:

1. **Duplo benefício do template agressivo aliado ao consumo de tokens pagos ([`prepara_template_classificador.py`](../../../experimentos/m5_classificacao/preparacao/workspace/novos_experimentos/classificacao/prepara_template_classificador.py)):**
   - **Corte drástico de repetições antes de pagar por token:** `TemplateMaskerAgressivo` + TF-IDF `(1,2)` (`0,60`) colapsou textos repetitivos de cartório, comprimindo `250.000` peças de `dapt_mlm_250000` (`201.102` templates na versão `base`) para **`122.087` moldes únicos (`agressivo`, `-51,17%` de chamadas pagas)**, onde os `25.000` templates mais frequentes já cobrem `60,38%` de todo o corpus.
   - **Ofuscação de nomes e dados sensíveis *by design* (Privacidade / LGPD):** antes do envio de qualquer caractere à API paga, `TemplateMaskerAgressivo` substitui nomes de partes/pessoas (`<NOME_PROPRIO>`), benefícios e identificadores (`<COD_PREV>`), comarcas/datas (`<LOCAL_DATA>`), valores, contatos e números não normativos (`<NUM>`), preservando intactos os **36 termos/instituições jurídicas protegidas** (`_TERMOS_PROTEGIDOS_CAPS`) e referências normativas (`art.`, `lei`, `súmula`, `tema`). Os prompts [`PROMPT_LABEL_CORPO.txt`](../../../experimentos/m5_classificacao/prospecta_api/workspace/novos_experimentos/classificacao/prospecta_api/PROMPT_LABEL_CORPO.txt) e [`PROMPT_CAUDA_LONGA.txt`](../../../experimentos/m5_classificacao/prospecta_api/workspace/novos_experimentos/classificacao/prospecta_api/PROMPT_CAUDA_LONGA.txt) instruem explicitamente o modelo a ignorar placeholders como `<NOME_PROPRIO>`, `<CPF>`, `<COD_PREV>` e `[...texto_omitido...]` e focar unicamente no ato jurídico `<ato>_<objeto>`.
2. **Rotulagem paralela em 2 rodadas + *Prefix Cache* + Homologação (`prospecta_api/`):**
   - **Rodada 1 ([`criar_label_corpo.py`](../../../experimentos/m5_classificacao/prospecta_api/workspace/novos_experimentos/classificacao/prospecta_api/criar_label_corpo.py)):** cliente `asyncio`/`aiohttp` com controlador adaptativo **AIMD**, WAL *append-only* (`labels_stream.jsonl`) e aquecimento de *prefix cache* (`188.098.560` de `261.507.224` tokens de prompt cacheados = **`71,9%` de acerto**) sobre `DeepSeek-V4-Flash-0731` via API Runcrate (`--max-input-chars 4000`). Rotulou todos os **`122.087` templates** (`0` falhas, `148` retentativas automáticas de formato) por apenas **\$7,83**, gerando inicialmente **`15.099` rótulos brutos**.
   - **Homologação e Rodada 2 ([`reclassificar_cauda_longa.py`](../../../experimentos/m5_classificacao/prospecta_api/workspace/novos_experimentos/classificacao/prospecta_api/reclassificar_cauda_longa.py)):** `126` classes de cabeça foram consolidadas em **`57` classes canônicas** (`80` aliases); em seguida, os **`53.366` templates** da cauda longa foram reconvergidos na lista fechada via `DeepSeek-V4.1-Flash-1017` (`81,34%` absorvidos nas `57` principais + `18,62%` nos fallbacks `despacho_outros`, `certidao_outros`, `decisao_outros`) e propagados por [`auditar_e_propagar_rotulos.py`](../../../experimentos/m5_classificacao/prospecta_api/workspace/novos_experimentos/classificacao/prospecta_api/auditar_e_propagar_rotulos.py) para **`248.641` documentos válidos (`100%` cobertura)**.
3. **Particionamento sem vazamento + PPL imparcial:** [`gerar_split_processo.py`](../../../experimentos/m5_classificacao/preparacao/workspace/novos_experimentos/classificacao/gerar_split_processo.py) separou `198.755 / 24.845 / 24.851` docs (`90.338` processos, `0` vazamentos, `41,19%` de `md5_inedito` no teste) e emitiu `processos_val_teste.txt` (`17.963` processos) para isolar o TAPT (M4); [`perfil_etiquetas_finetuning.py`](../../../experimentos/m5_classificacao/tipo_fino/workspace/novos_experimentos/classificacao/tipo_fino/perfil_etiquetas_finetuning.py) calculou Pseudo-Perplexidade determinística ($K=4$ passes, *Salazar et al., 2020*) sobre `121.735` MD5s usando `modelo_stj` pós-DAPT (imparcial frente ao TAPT) para alimentar o currículo `curriculo_ppl_suave` em [`dataset_creator_bert_cls.py`](../../../experimentos/m2_dataset/dataset_creator/workspace/novos_experimentos/base_comum/dataset_creator/dataset_creator_bert_cls.py).

---

## 4. Resumo Abstrativo: Geração via API Runcrate (`DeepSeek-V4-Flash-0731`) → Curadoria `RES-D01` (`CNJ-20`)

Ao contrário do que indicava o histórico preliminar de `17/11` (quando experimentos iniciais descartaram um protótipo DeepSeek anterior e testaram Grok 4.7 / Gemini Argon em `18k` peças), **a produção em escala do corpus Teacher de resumo (`resumo_maior/`, `107.183` arquivos) foi executada via API Runcrate com `deepseek-ai/DeepSeek-V4-Flash-0731`**, utilizando um pipeline dedicado externo ao repositório:

1. **Pipeline gerador do Teacher (diretório externo `resumo_receita_deepseek_script/`):**
   - **Script e prompt:** `resumir_pecas.py` + `PROMPT.txt` (referência histórica inicial para ementa em [`scripts_experimentos/resumo/01_montar_dataset_resumo.py`](../../../experimentos/m2_dataset/dataset_creator/workspace/scripts_experimentos/resumo/01_montar_dataset_resumo.py)).
   - **Contrato estrito de prompt (`PROMPT.txt`):** exige resumo de **1 a 3 frases (`≤ ~80` palavras)**, sem interpretação aberta, captando (i) **tipo real da peça** (mesmo quando divergente do rótulo do arquivo), (ii) **objeto/benefício ou ato administrativo**, (iii) **o que foi decidido/determinado** e (iv) **`NB`, `DIB`/`DER`, períodos e tutela** exclusivamente quando presentes no texto; impõe ainda preferência pelo **dispositivo e caso concreto sobre a ementa**, proibição de copiar jurisprudência, inventar dados ou emitir títulos/markdown.
   - **Controles de API e resiliência (`resumir_pecas.py`):** usa `temperature = 0`, `max_tokens = 300` e **`--reasoning-effort none`** (contornando o fato de a API Runcrate ignorar `thinking.type=disabled`, mantendo **`0` tokens de raciocínio** e nunca usando `reasoning_content`/`thinking` como resumo); implementa retomada idempotente (`size > 0`), escrita atômica (`.tmp`) e *backoff* exponencial até `6` tentativas para `HTTP 408/409/425/429/5xx` (além de tratar `HTTP 529` *Free capacity is full*).
   - **Lotes auditados nos logs (`lote_metrics*.jsonl`):**
     - `lote_metrics40k.jsonl`: **`39.982` ok**, `0` erros (`245,95M` prompt tokens, `12,22M` cacheados, `4,63M` completion, custo **\$18,78**);
     - `lote_metrics65k.jsonl`: **`24.978` ok**, `0` erros (`95,99M` prompt tokens, `6,03M` cacheados, `2,69M` completion, custo **\$4,06**);
     - `lote_metrics.jsonl`: **`39.522` ok** (execuções em faixa gratuita/retomadas, `10,55M` cacheados; os `10.391` erros registrados referem-se sobretudo a picos `HTTP 529` antes de retomada idempotente), totalizando **`104.482` conclusões ok nos 3 logs principais** somadas ao piloto (`50`) e complementos que compõem os **`107.183` arquivos** em `resumo_experimentos/resumo/resumo_maior/`.
2. **Saneamento rigoroso em [`01_preparar_dataset_resumo_cnj20.py`](../../../experimentos/m5_resumo/destilacao/workspace/novos_experimentos/resumo/destilacao/01_preparar_dataset_resumo_cnj20.py) (`relatorio_curadoria.json`):** sobre os `107.183` arquivos pareados com `segmentados/json/<id>.json` (`secoes.corpo`), o código aplicou 6 filtros automáticos:
   - Descartou **`11.108`** corpos menores que `200` caracteres (`corpo_menor_minimo`);
   - Descartou **`2.834`** duplicatas exatas via **SHA-1 de `secoes.corpo` normalizado** (`duplicado_corpo`);
   - Descartou **`119`** casos em que o resumo ficou maior ou igual ao próprio corpo (`resumo_maior_ou_igual_corpo`);
   - Descartou **`2`** resumos abaixo de `40` caracteres e bloqueou meta-recusas / vazamento `<think>` via `RX_META_RECUSA`.
3. **Resultado limpo (`RES-D01`):** reteve **`93.120` pares (`86,88%`)** particionados com **`0` interseções de `CNJ-20`** entre os splits (`61.605` processos únicos): **`74.438` treino** (`49.273` `CNJ-20`) / **`9.359` validação** (`6.167` `CNJ-20`) / **`9.323` teste** (`6.165` `CNJ-20`), com média de `~12.306–12.418` caracteres no corpo para `~338–340` caracteres no resumo alvo.
