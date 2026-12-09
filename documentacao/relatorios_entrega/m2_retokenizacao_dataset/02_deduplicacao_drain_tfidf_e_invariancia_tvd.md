# M2 — Desdobramento 2: Deduplicação Estrutural (`Drain + TF-IDF`), Redutores de Escala e Invariância (`TVD`)

Este documento consolida a execução da deduplicação em larga escala ([`06_deduplicacao_tfidf_template.py`](../../../experimentos/m2_dataset/dataset_creator/workspace/novos_experimentos/base_comum/dataset_creator/06_deduplicacao_tfidf_template.py), [`manifesto_deduplicacao.json`](../../../estatisticas/m2_dataset/dataset_creator/deduplicacao/manifesto_deduplicacao.json)), a evolução dos scripts de adaptação (`novos_experimentos/base_comum/adaptacao/`) até os redutores de escala fiéis ([`subamostrar_massa_fiel.py`](../../../experimentos/m2_dataset/dataset_creator/workspace/novos_experimentos/base_comum/dataset_creator/subamostrar_massa_fiel.py)), o catálogo dos meta-arquivos gerados em `resumo_experimentos/base_comum/` e a auditoria visual em [`../tratamento_dados/comparacao_massas.ipynb`](../tratamento_dados/comparacao_massas.ipynb).

---

## 1. Esclarecimento Metodológico: `Drain + TF-IDF` vs. `MinHash LSH`

No memorial conceitual de 25 de novembro de 2026 ([00_memoria_arquitetural.md](../00_memoria_arquitetural.md)), a etapa de deduplicação havia sido concebida sob o nome genérico de `hash exato + MinHash LSH` (Broder, 1997; Lee et al., ACL 2022). Na implementação efetiva em código ([`06_deduplicacao_tfidf_template.py`](../../../experimentos/m2_dataset/dataset_creator/workspace/novos_experimentos/base_comum/dataset_creator/06_deduplicacao_tfidf_template.py)), adotou-se uma arquitetura **superior para documentos processuais eletrônicos**: **Template Masking inspirado em Drain (He et al., IEEE ICWS 2017) + TF-IDF L2 intra-classe + interpolação `corpo × cabecalho`**.

| Critério | `MinHash LSH` (Broder, 1997; Lee et al., ACL 2022) | `Drain + TF-IDF` (`06_deduplicacao_tfidf_template.py`) |
|---|---|---|
| **Domínio de origem** | Páginas web abertas e corpora heterogêneos sem estrutura fixa | **Logs de sistemas distribuídos** (He et al., 2017) — estrutura fixa com variáveis dinâmicas embutidas |
| **Analogia com o PJe** | Trata nomes, números CNJ, CPFs e datas como *n*-gramas aleatórios comuns | Atos ordinatórios, certidões de trânsito e intimações comportam-se como **logs estruturados** com placeholders atômicos (`REGRAS_BASE_COMUNS`: `<NUM_PROCESSO>`, `<CPF>`, `<CNPJ>`, `<OAB>`, `<REF_DOC>`, `<PRAZO>`, `<VALOR>`, `<DATA>`, `<CEP>`) e `REGRAS_CABECALHO_PJE` (`<RELATOR>`, `<AUTOR>`, `<REU>`, `<POLO_ATIVO>`, `<POLO_PASSIVO>`, `<ADVOGADOS_PARTE>`, `<JEF_LOCAL>`, etc.) |
| **Tokenização da similaridade** | Shingles genéricos sem distinção de slot | `_TOKEN_PATTERN_TFIDF = r"(?u)<[a-z0-9_]+>\|\b\w\w+\b"` preserva os placeholders `<...>` como tokens atômicos no vetor TF-IDF L2 (*n*-gramas `2–4`) |
| **Separação semântica e complexidade** | Pode colapsar classes distintas por sobreposição superficial | Opera **intra-classe** com *leader clustering* em blocos (`tamanho_bloco = 2.000`, `limiar_similaridade = 0,8`), evitando alinhamento global $O(N^2)$ (Needleman & Wunsch, 1970; Hirschberg, 1975) e preservando fronteiras de `tipo_documento` |
| **Rastreabilidade** | Assinaturas probabilísticas de hash | Separa **Template Masking** determinístico (normalização pré-deduplicação) de **Dynamic Masking** estocástico (`[MASK]` no MLM), com manifesto SHA-256 (`profiling_sha256`, `seed=42`) |

---

## 2. Execução Auditada das 4 Etapas (`manifesto_deduplicacao.json`)

Rodada oficial executada em **`2026-11-24T11:37:57Z`** (`modo_sonda: false`, `seed=42`, `limit=0`, `limiar_similaridade=0,8`, `tamanho_bloco=2.000`, `min_chars=20`, `arredondar_decimais=1`, `freq_minima_corpo=50`, `freq_minima_cabecalho=5`, `incluir_textos_mascarados=true`, duração total **`7.885,36 s` ≈ `131,4 min`**) sobre `corpus_1042000/profiling_corpus.jsonl` (`sha256: 2a0e4b056fb8ab57b531e67bb68b7bb4382ca762ceed2657b40e6803c6429412`):

| Etapa (`06_deduplicacao_tfidf_template.py`) | Motor / Critério | Volume Avaliado | Templates / Retidos | Redundância Removida | Compressão / Retenção | Tempo |
|---|---|---:|---:|---:|---:|---:|
| **1. `auditoria_morfologica`** | Motor `pyarrow` sobre profiling (por classe) | `1.041.566` | `250.661` assinaturas únicas | `790.905` | `75,93%` redundância morfológica | — |
| **2. `tfidf_corpo`** | *Template Masking* (`REGRAS_BASE_COMUNS`) + TF-IDF `2–4` | `1.040.778` válidos | `348.638` templates únicos | `692.140` | `66,50%` compressão | `103,2 min` |
| **3. `tfidf_cabecalho`** | *Template Masking* (`+ REGRAS_CABECALHO_PJE`) + TF-IDF | `1.028.669` válidos | `75.441` templates únicos | `953.228` | `92,67%` compressão | `26,9 min` |
| **4. `interpolacao` (`corpo × cabecalho`)** | 1 representante por permutação única (`permuta_corpo_cabecalho.json`, `arquivos_unicos_permutados.txt`) | `1.040.778` varridos (`1.041.566` total) | **`455.953`** | **`585.613`** (vs `1.041.566`) | **`43,81%`** varridos / **`43,77%`** total (**`2,28×`**) | **`131,4 min` total** |

### Deslocamento Seletivo da Distribuição (`TV_tipo = 0,232433`)

A deduplicação não podou documentos uniformemente: ao comparar `corpus_total` (`1.041.566`, `147` tipos) contra `corpus_deduplicado` (`455.953`, `139` tipos, `104.254` processos únicos), a distância $\text{TV}_{\text{tipo}} = 0,232433$ comprovou a **remoção concentrada de minutas cartorárias padronizadas** e o **ganho proporcional das peças decisórias** (os `8` tipos ausentes na deduplicada representavam apenas `0,0015%` da origem):

| Tipo Documental | Fatia na Origem (`1.041.566`) | Fatia na Dedup (`455.953`) | Projetado (Base Origem) | Observado na Dedup | Resíduo Estrutural |
|---|---:|---:|---:|---:|---:|
| **`_atoordinatorio`** | `26,37%` | `14,59%` | `120.216,44` | `66.524` | **`-53.692,44`** |
| **`_despachodeinspecao`** | `4,77%` | `1,20%` | `21.749,97` | `5.467` | **`-16.282,97`** |
| **`_intimacaodepauta`** | `3,73%` | `0,49%` | `17.000,30` | `2.231` | **`-14.769,30`** |
| **`_certidaotransitoemjulgado`** | `4,16%` | `1,55%` | `18.971,52` | `7.058` | **`-11.913,52`** |
| **`_despacho`** | `16,85%` | **`23,85%`** | `76.832,95` | `108.742` | **`+31.909,05`** |
| **`_sentenca`** | `9,26%` | **`15,05%`** | `42.210,30` | `68.608` | **`+26.397,70`** |
| **`_decisao`** | `12,72%` | **`18,02%`** | `57.975,69` | `82.151` | **`+24.175,31`** |
| **`_acordao`** | `3,70%` | **`7,03%`** | `16.884,30` | `32.038` | **`+15.153,70`** |

O resultado (`455.953`) atende com folga o teto `< 500.000` documentos exigido no memorial arquitetural, elevando o `IEOT` de `0,6619` para `0,7242` e a riqueza média de Guiraud de `8,6573` para `9,7388`.

---

## 3. Evolução dos Scripts de Adaptação (`adaptacao/`) até os Redutores de Escala (`dataset_creator/`)

Antes da unificação dos redutores fiéis sobre a matriz deduplicada, a pasta [`novos_experimentos/base_comum/adaptacao/`](../../../experimentos/m3_dapt/adaptacao/workspace/novos_experimentos/base_comum/adaptacao/09_montar_corpus_tapt.py) desenvolveu e testou as primeiras estratégias de amostragem sobre o acervo segmentado:

| Script | Papel na Evolução do M2 | Parâmetros / Descoberta Arquitetural |
|---|---|---|
| **[`10_perfil_corpus.py`](../../../experimentos/m3_dapt/adaptacao/workspace/novos_experimentos/base_comum/adaptacao/10_perfil_corpus.py)** | Protótipo inicial de perfil sobre `segmentados/json` | Ponderava `corpo = 1,0` e `cabecalho/assinatura_rodape = 0,5`; gerou `perfil_arquivos.jsonl` e `perfil_tipos.json` (evoluído para `03_profiling_corpus.py`) |
| **[`08_amostra_corpos.py`](../../../experimentos/m3_dapt/adaptacao/workspace/novos_experimentos/base_comum/adaptacao/08_amostra_corpos.py)** | Extrator de corpos puros (`corpos_125000/`) | Corrigiu o rótulo pelo último parêntese; `criterio: proporcional_com_piso` (`limite=125.000`, `minimo=20`, `min_chars=200`, `seed=42`) sobre `1.041.566` JSONs → `120.758` documentos e `37` divergências detectadas |
| **[`09_montar_corpus_tapt.py`](../../../experimentos/m3_dapt/adaptacao/workspace/novos_experimentos/base_comum/adaptacao/09_montar_corpus_tapt.py)** | Montador multi-receita para TAPT/DAPT (`extrategia{1..9}.json`) | Definiu 9 receitas variando composição seccional (só corpo, cabeçalho+corpo, corpo+assinatura, integral, borda estratégica) e ordenação (`intercalada` vs `bloco_por_proximidade`) |
| **[`dataset_creator/04_amostra_estratificada.py`](../../../experimentos/m2_dataset/dataset_creator/workspace/novos_experimentos/base_comum/dataset_creator/04_amostra_estratificada.py)** | Gerador `BC-04` pré-deduplicação (`888.303` docs) | Aplicava amostragem por família com temperatura $T=2$ ($c_f^{1/T}$) sobre a massa bruta; alimentou o modelo controle `modelo_stj_desotimizado` (`BC-05`) |
| **[`dataset_creator/05_montar_dataset.py`](../../../experimentos/m2_dataset/dataset_creator/workspace/novos_experimentos/base_comum/dataset_creator/05_montar_dataset.py)** | Montador por profiling pré-buckets | Distribuição por temperatura $P_i$ com piso 1, penalidade de `5%` a partir da 16ª peça da mesma assinatura e rotação `70%` canônico / `15%` permutado / `15%` só corpo no TAPT |
| **[`dataset_creator/subamostrar_massa_fiel.py`](../../../experimentos/m2_dataset/dataset_creator/workspace/novos_experimentos/base_comum/dataset_creator/subamostrar_massa_fiel.py)** | **Redutor de escala canônico + auditor `TVD` (`1.970` linhas)** | Unificou redução com *water-filling* + Maiores Restos de Hamilton, estratificação multidimensional intra-classe, leitura integral em `textos_limpos_total` (`faltantes = 0`) e auditoria automática |

---

## 4. Invariância Distribucional das Subamostras e *Total Variation Distance* (`TVD`)

A aderência entre duas distribuições discretas $P$ e $Q$ sobre o suporte $\mathcal{K}$ é medida pela **Distância de Variação Total (`TVD`)**:

$$\text{TV}(P, Q) = \frac{1}{2} \sum_{k \in \mathcal{K}} |P(k) - Q(k)|$$

A partir de `adaptacao/corpus_dapt/corpus_deduplicado` (`455.953`), `subamostrar_massa_fiel.py` extraiu cinco escalas de trabalho em **`dataset_creator/dapt_mlm_{250000,200000,150000,50000,25000}`** (**`250k`, `200k`, `150k`, `50k` e `25k`**, rotuladas na tabela como `corpus_250000..corpus_25000`; distintas dos cortes legados em `adaptacao/corpus_dapt/corpus_{150000,50000,25000}` de `80`/`55`/`50` tipos) garantindo `tipos_preservados_pct = 100,0%` (`139/139`) e `faltantes = 0` em todas elas:

### 4.1. Cadeia Completa das 7 Massas contra `corpus_deduplicado` e contra `corpus_total`

| Massa | Documentos | Redução vs Total | Redução vs Dedup | Tipos | Processos Únicos | `TV_tipo` vs Dedup | `TV_tipo` vs Total | `TV_tokens` vs Dedup | Resíduo Máx. (docs) | Resíduo Máx. (pp) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `corpus_total` | `1.041.566` | `1,00×` | — | `147` | `114.168` | `0,232433` | `0,000000` | `0,094367` | — | — |
| `corpus_deduplicado` | `455.953` | `2,28×` | `1,00×` | `139` | `104.254` | `0,000000` | `0,232433` | `0,000000` | `0,00` | `0,0000 pp` |
| `corpus_250000` | `250.000` | `4,17×` | `1,82×` | `139` | `90.401` (`86,7%`) | **`0,000169`** | `0,232485` | `0,000089` | `8,47` | **`0,0034 pp`** |
| `corpus_200000` | `200.000` | `5,21×` | `2,28×` | `139` | `83.760` (`80,3%`) | **`0,000254`** | `0,232505` | `0,000225` | `10,78` | **`0,0054 pp`** |
| **`corpus_150000`** | **`150.000`** | `6,94×` | `3,04×` | **`139`** | `74.234` (`71,2%`) | **`0,000403`** | `0,232547` | `0,000483` | `13,08` | **`0,0087 pp`** |
| `corpus_50000` | `50.000` | `20,83×` | `9,12×` | `139` | `37.812` | **`0,001710`** | `0,232951` | `0,001424` | `19,69` | **`0,0394 pp`** |
| `corpus_25000` | `25.000` | `41,66×` | `18,24×` | `139` | `21.636` | **`0,003850`** | `0,233631` | `0,003080` | `22,35` | **`0,0894 pp`** |

Observa-se duas invariâncias complementares:
1. **Frente à deduplicada:** mesmo reduzindo **`18,24×`** (`455.953 → 25.000`), nenhuma classe desaparece (`139/139`) e o maior desvio absoluto é de `22,35` documentos (`0,0894 pp`). Na subamostra estratégica **`150k`** (`dapt_mlm_150000`), a `TV_tipo` cai a **`0,000403`** (`181×` menor que a tentativa preliminar de `2026-11-28`, que tinha `TV = 0,073`).
2. **Frente à origem bruta (`corpus_total`):** todas as escalas mantêm o **mesmo afastamento estrutural desejado** provocado pela remoção de templates (`TV_tipo` entre `0,232433` e `0,233631`), provando que reduzir o volume não regride ao viés das minutas repetitivas da coleta.

### 4.2. Consistência Cruzada entre Subamostras (`250k ↔ 200k ↔ 150k ↔ 50k ↔ 25k`)

| Par (Origem → Destino) | Fator Relativo | Retenção Relativa | `TV_tipo` entre si | `TV_tokens` entre si | `TV_temp` entre si | Resíduo Máx. (docs) | Resíduo Máx. (pp) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `250k → 200k` | `1,25×` | `80,00%` | **`0,000125`** | `0,000241` | `0,001219` | `4,00` | `0,0020 pp` |
| `250k → 150k` | `1,67×` | `60,00%` | **`0,000264`** | `0,000517` | `0,001592` | `8,00` | `0,0053 pp` |
| `200k → 150k` | `1,33×` | `75,00%` | **`0,000190`** | `0,000343` | `0,001613` | `5,00` | `0,0033 pp` |
| `150k → 50k` | `3,00×` | `33,33%` | **`0,001333`** | `0,001073` | `0,002975` | `15,33` | `0,0307 pp` |
| `50k → 25k` | `2,00×` | `50,00%` | **`0,002200`** | `0,001900` | `0,003880` | `12,50` | `0,0500 pp` |
| `250k → 50k` | `5,00×` | `20,00%` | **`0,001560`** | `0,001444` | `0,003212` | `18,00` | `0,0360 pp` |
| `250k → 25k` | `10,00×` | `10,00%` | **`0,003700`** | `0,003044` | `0,004780` | `21,50` | `0,0860 pp` |

Isso fornece uma **garantia formal contra *Covariate Shift***: experimentos comparativos em `25k`, `50k`, `150k`, `200k` ou `250k` operam rigorosamente sobre a mesma distribuição jurídica.

---

## 5. Catálogo de Meta-Arquivos em `resumo_experimentos/base_comum/` e Auditoria Visual em `tratamento_dados/`

Cada pasta gerada sob [`resumo_experimentos/base_comum/adaptacao/corpus_dapt/`](../../../estatisticas/m3_dapt/adaptacao/corpus_dapt/corpus_deduplicado/protocolo.json) (`corpus_total`, `corpus_1042000`, `corpus_deduplicado`, `corpus_150000`, `corpus_50000`, `corpus_25000`) e [`resumo_experimentos/base_comum/dataset_creator/`](../../../estatisticas/m2_dataset/dataset_creator/dapt_mlm_150000/manifesto.json) (`deduplicacao/`, `dapt_mlm_{455953,250000,200000,150000,50000,25000}`) emite um contrato fechado de meta-arquivos leves para auditoria e consumo pelos motores de buckets:

| Meta-Arquivo | Localização Principal | Papel e Conteúdo Verificado |
|---|---|---|
| `protocolo.json` | `corpus_dapt/{corpus_total,corpus_deduplicado}` | Identifica o protocolo `BC-16`, `arquivos_perfilados`, `tipos_perfilados` e hiperparâmetros $\alpha=0,6$, $\beta=0,8$, $\gamma=0,4$ |
| `profiling_corpus.jsonl` *(inspeção via `profiling_corpus_mini.jsonl`)* | `corpus_dapt/*` e `dapt_mlm_*` | **43 campos por documento**: métricas léxicas (`palavras_totais`, `palavras_gt3`, `unicas_gt3`, `ttr_local`, `guiraud_doc`), temperaturas (`temperatura_classe`, `temperatura_documento`, `peso_intra`), fatiamento (`fatores`, `bucket_mlm_64`, `bucket_mlm_128`, `bucket_clm1_512`, `bucket_clm2_1024`, `spillover_*`), currículo (`score_dificuldade`, `percentil_dificuldade_global`, `faixa_curriculum`) e chave `processo_id` |
| `perfil_classes.json` | `corpus_dapt/*` e `dapt_mlm_*` | Parâmetros globais (`alfa`, `beta`, `gama`, `fertilidade_mlm`, `fertilidade_clm`) e pesos inter-classe (natural, XLM, XLM-R, UniMax, Guiraud/Heaps) |
| `bert_profiling.json` / `qwen_causal{1,2}_profiling.json` | `corpus_dapt/*` e `dapt_mlm_*` | Agregados em streaming (sem ler `profiling_corpus.jsonl` em runtime de relatório) com `IEOT`, `DIUJ`, economia de packing e matriz `tier × densidade` |
| `sumario_jsonl.json` | `dapt_mlm_{250000..25000}` | Contagens exatas linha a linha (`linhas`, `invalidas: 0`, histogramas de tokens, temperatura e faixas de currículo) |
| `comparacao_agregados.json` / `comparacao_agregados_improved.json` | `dapt_mlm_*` e `tratamento_dados/sumarios/` | Fatias de classe, pares `distancia_variacao_total` (ex.: `corpus_deduplicado → dapt_mlm_150000` com `TV = 0,000403`, `0` tipos ausentes) e projeções ponderadas pelo índice de riqueza |
| `manifesto.json` | `dapt_mlm_{455953..25000}` | Trilha de reprodutibilidade (`seed=42`, `faltantes=0`, `sem_corpo=0`, `fonte_texto_efetiva: textos_limpos_total`) + **`auditoria_distribuicao.tv_por_dimensao` em 11 dimensões** (em `150k`: `tipo_documento=0,000402`, `faixa_curriculum=0,000247`, `classe_densidade=0,000509`, `tokens_estimados=0,000483`, `maior_residuo_abs=13,08`) |

### Auditoria Visual Reprodutível (`tratamento_dados/` e `comparacao_massas.ipynb`)

A prova visual integral das 7 massas reside em [`docs/relatorio_entrega_final/tratamento_dados/comparacao_massas.ipynb`](../tratamento_dados/comparacao_massas.ipynb) (24 células Plotly interativas geradas a partir de `tratamento_dados/sumarios/*.json` pelos scripts `01_sumarizar_agregados.py`, `02_sumarizar_profiling_jsonl.py`, `04_comparacao_agregados_improved.py` e `05_comparar_multidimensional.py`), cobrindo:
1. Tabela-resumo da cadeia (`corpus_total → corpus_deduplicado → 250k..25k`);
2. Barras sobrepostas das **7 massas em cores diversas** (alternando Top 12 %, Top 6 % e contagem log);
3. Projeção proporcional vs observado com menu suspenso de **21 pares** (`21` transições);
4. Dispersão contrastiva *log-log* (`Projetado × Observado`) com diagonal $y=x$ e faixa de tolerância `±10%`;
5. Desvio relativo em pontos percentuais (`±11,8 pp` na deduplicação vs `|desvio| <= 0,09 pp` nas subamostras);
6. *Bubble Chart* dos graus de riqueza textual (`Comprimento mediano (log) × Guiraud × Fatia (%) × Índice de Riqueza`);
7. Painel multidimensional + **Matriz `7 × 7` de `TV_tipo`** entre todas as massas;
8. Coordenadas paralelas (`go.Parcoords`) sobre os Top 25 tipos;
9. Sobreposição linha a linha das curvas do JSONL (`temperatura_documento`, `score_dificuldade`, `tokens_estimados`).
