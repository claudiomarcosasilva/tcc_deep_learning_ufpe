# Desdobramento 1 — Curadoria por Template Agressivo, Base Teórica e Mistura do TAPT (`secoes.corpo`)

Este desdobramento documenta **como a massa de Task-Adaptive Pretraining (TAPT) do classificador funcional foi construída**, esclarecendo a distinção arquitetural entre **governança por template agressivo (`md5`)** e **texto real de pré-treino (`secoes.corpo`)**, a base teórica dessa separação para maximizar cobertura de variantes e generalização sem *data leakage*, e os números completos medidos em [`relatorio_mistura_tapt.json`](../../../estatisticas/m4_tapt/tapt_classificacao/profiling_tapt/relatorio_mistura_tapt.json).

---

## 1. Esclarecimento Central: Governança via Template vs. Treino sobre Texto Real

> [!IMPORTANT]
> **O TAPT não lê textos mascarados com `<NOME_PROPRIO>` ou `<NUM>`.** Os templates agressivos e seus hashes `md5` operam **exclusivamente como camada de indexação, desduplicação estrutural, ponte de rótulos e trava anti-vazamento** antes da tokenização. As janelas gravadas nos *shards* binários (`tapt_stj_mlm/`) contêm o texto jurídico **real e original** extraído de `secoes.corpo`.

A comprovação direta está em dois artefatos auditados do repositório:

1. **Extração na fonte real ([`dataset_creator_mlm.py`](../../../experimentos/m4_tapt/tapt_classificacao/workspace/novos_experimentos/classificacao/tapt/dataset_creator_mlm.py#L244-L259)):** ao materializar cada documento selecionado pelo misturador, o iterador `iter_janelas_tapt_doc` abre o JSON original do corpus (`/datasets/dados_experimentos/json_deduplicado/<nome_do_arquivo>`), extrai `dados["secoes"]["corpo"]` (removendo apenas marcadores residuais `[CABECALHO]`, `[CORPO]` e `[ASSINATURA_RODAPE]`) e o tokeniza diretamente com `vocab_stjiris` (`67.212` tokens).
2. **Inspeção *round-trip* dos binários ([`receita_manifesto.json`](../../../estatisticas/m4_tapt/tapt_classificacao/receita_manifesto.json#L753-L810)):** as 5 amostras decodificadas diretamente dos arquivos `.bin` exibem conteúdo autêntico integral — por exemplo, `"prazo de 15 ( quinze ) dias. LINS, 14 de novembro de 2025."`, `"petição de Id 370797281"` e nomes reais de partes (`"FLAVIO F AZOL I"`), sem nenhum token substituto.

Treinar o MLM sobre o texto real (e não sobre placeholders sintéticos) garante **consistência exata de distribuição de entrada** entre DAPT (M3), TAPT (M4), cálculo de pseudo-perplexidade e fine-tuning/inferência supervisionada em M5 (`stjiris_tapt`).

---

## 2. Anatomia do Template Agressivo (`prepara_template_classificador.py`)

A camada de templates nasceu em [`prepara_template_classificador.py`](../../../experimentos/m5_classificacao/preparacao/workspace/novos_experimentos/classificacao/prepara_template_classificador.py) ao cruzar o recorte M2 `dapt_mlm_250000/profiling_corpus.jsonl` (`250.000` documentos, `100%` de cobertura, `0` sem *match*) com `mapa_completo_subcategorias.json` em modo *streaming*.

Enquanto a versão **`base`** aplica apenas a assinatura canônica TF-IDF `0,80` + MD5 (`faz_md5`: NFKD sem acentos, minúsculas, sem pontuação/espaços), a versão **`agressivo`** executa duas etapas adicionais desenhadas especificamente para peças judiciais do PJe/TRF3:

1. **Normalização semântica (`TemplateMaskerAgressivo`):**
   - **Colapso de títulos espaçados:** normaliza cabeçalhos tipográficos internos como `"A T O O R D I N A T Ó R I O"` → `"ATO ORDINATÓRIO"`, `"S E N T E N Ç A"` → `"SENTENÇA"`, `"D E C I S Ã O"` → `"DECISÃO"`.
   - **Mascaramento de slots variáveis de caso:** substitui `<URL>`, `<EMAIL>`, `<TELEFONE>`, `<HORA>`, `<PERCENTUAL>`, códigos previdenciários/financeiros (`<COD_PREV>` para `NB`, `NIT`, `PIS/PASEP`, `DER`, `DIB`, `DCB`, `RMI`, `RPV`, `PRECATÓRIO`), assinaturas de comarca/data (`<LOCAL_DATA>`) e nomes próprios em caixa alta (`<NOME_PROPRIO>`).
   - **Proteção vocabular jurídica (`_TERMOS_PROTEGIDOS_CAPS`):** preserva intactos **36 termos e instituições jurídicas** em caixa alta (`INSTITUTO NACIONAL DO SEGURO SOCIAL`, `UNIAO FEDERAL`, `FAZENDA NACIONAL`, `TRIBUNAL REGIONAL FEDERAL`, `JUIZADO ESPECIAL FEDERAL`, `ATO ORDINATORIO`, `TUTELA ANTECIPADA`, `PENSAO POR MORTE`, `APOSENTADORIA POR INCAPACIDADE PERMANENTE`, entre outros), evitando que o mascaramento apague o núcleo jurídico da peça.
   - **Mascaramento seletivo de números (`<NUM>`):** substitui numerais soltos (datas, valores monetários, protocolos), **preservando números imediatamente após prefixos normativos** (`art.`, `lei`, `lei complementar`, `resolução`, `portaria`, `súmula`, `tema`, `inciso`, `§`, `decreto`, `medida provisória`).
2. **Clusterização TF-IDF `(1,2)` intra-classe (*Leader Clustering*, limiar `0,60`):** reagrupa variações redacionais mínimas de um mesmo modelo cartorário sob um único representante `md5`.

### Compressão estrutural e viabilização da rotulagem taxonômica (`resumo_cruzamento.json`)

| Versão sobre `dapt_mlm_250000` | Docs cobertos | Templates únicos (`md5`) | Taxa de compressão | Cobertura Top `25.000` templates | Custo estimado API (`4.000` chars) | Artefato-fonte |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| **`base`** (TF-IDF `0,80` + MD5) | `250.000` (`100%`) | `201.102` | `19,56%` | `29,56%` (`73.898` docs) | \$8,15 | [`base/manifesto.json`](../../../estatisticas/m5_classificacao/preparacao/template_250000/base/manifesto.json) |
| **`agressivo`** (`TemplateMaskerAgressivo` + TF-IDF `0,60`) | `250.000` (`100%`) | **`122.087`** | **`51,17%`** | **`60,38%` (`150.952` docs)** | **\$4,75** *(estim.)* | [`agressivo/manifesto.json`](../../../estatisticas/m5_classificacao/preparacao/template_250000/agressivo/manifesto.json) |

A redução de `250.000` textos para **`122.087` templates únicos** entregou **dois benefícios diretos ao consumir tokens pagos na API** ([`criar_label_corpo.py`](../../../experimentos/m5_classificacao/prospecta_api/workspace/novos_experimentos/classificacao/prospecta_api/criar_label_corpo.py) + [`PROMPT_LABEL_CORPO.txt`](../../../experimentos/m5_classificacao/prospecta_api/workspace/novos_experimentos/classificacao/prospecta_api/PROMPT_LABEL_CORPO.txt), `DeepSeek-V4-Flash-0731`, `0` falhas, custo real \$7,83): **(i) corte de `51,17%` nas chamadas** por eliminar a maior massa de peças repetidas (somado a `71,9%` de *prefix cache*), e **(ii) ofuscação prévia de nomes de partes, códigos previdenciários, contatos e valores** antes do envio externo (privacidade *by design*). Em seguida ocorreu a homologação de `126` rótulos frequentes em **`57` classes canônicas** (`80` aliases, `65,1%` dos docs válidos) e a reconvergência da cauda longa ([`reclassificar_cauda_longa.py`](../../../experimentos/m5_classificacao/prospecta_api/workspace/novos_experimentos/classificacao/prospecta_api/reclassificar_cauda_longa.py), `53.366` templates via `DeepSeek-V4.1-Flash`: **`81,34%`** absorvidos nas `57` classes e **`18,62%`** enquadrados nos `3` fallbacks `*_outros`, formando a **`taxonomia_v1` de `60` classes**).

---

## 3. Base Teórica do Uso de Templates Agressivos e Rebalanceamento no TAPT

A combinação de **template agressivo na seleção (`md5`) + texto natural no treino MLM** fundamenta-se em cinco princípios estabelecidos na literatura de pré-treinamento adaptativo e generalização de modelos de linguagem:

1. **Adaptação à Subdistribuição da Tarefa (*Domain vs. Task Shift*, Gururangan et al., ACL 2020; Chronopoulou et al., 2022):**
   - Enquanto o DAPT (M3) otimizou o espaço de representação para a linguagem judicial ampla sobre texto completo, o classificador fino decide exclusivamente sobre **`secoes.corpo`** (sem cabeçalhos nem assinaturas) e sob uma taxonomia funcional de `60` atos. O TAPT concentra `100%` dos gradientes nessa subdistribuição semântica específica, reduzindo a distância distribucional antes do fine-tuning supervisionado.
2. **Desacoplamento entre Redação Estrutural e Entidades de Caso (*Boilerplate Memorization*, Lee et al., ACL 2022; Carlini et al., ICLR 2023):**
   - Documentos judiciais massivos (p. ex. atos ordinatórios de vista, certidões de decurso de prazo e intimações de cálculos) compartilham a mesma estrutura sintática variando apenas em `CPF/NB/RPV`, datas e nomes das partes. Sem um teto estrutural por `md5`, uma amostra aleatória ou proporcional de `50k` documentos preencheria grande parte do orçamento com milhares de cópias quase idênticas, induzindo memorização de modelos cartorários majoritários e superajuste (*overfitting*) no MLM.
   - O **template agressivo** neutraliza nomes, números de benefícios e valores para enxergar o **esqueleto funcional subjacente**, permitindo impor o teto rígido **`max_docs_por_md5 = 10`** e selecionar, dentre os até `10` exemplares retidos, aqueles de **maior riqueza lexical** (índice composto por `peso_intra_guiraud` e `guiraud_doc`, Eq. $\text{riqueza}(d) = w_{\text{intra}}(d) \cdot [1 + 0{,}15 \min(10, G(d))]$). Na entrega real, isso elevou a diversidade estrutural para **`48.154` assinaturas `md5` únicas em `50.000` documentos (`96,31%`)**.
3. **Cobertura de Variantes e Regularização da Cauda Longa via Amostragem por Temperatura (Conneau & Lample, NeurIPS 2019; Arivazhagan et al., 2019):**
   - Distribuições jurídicas seguem lei de potência severa (Zipf). Uma amostragem puramente proporcional deixaria classes processuais raras (p. ex. `acordao_remessa_necessaria`, `decisao_embargos_declaracao`) com dezenas de exemplos insuficientes para adaptar os cabeçotes de atenção do BERT antes do ajuste fino.
   - A estratégia **`long_tail_equilibrada`** empregada por [`misturador_tapt.py`](../../../experimentos/m4_tapt/tapt_classificacao/workspace/novos_experimentos/classificacao/tapt/misturador_tapt.py) aplica reponderação sublinear por temperatura $\alpha = 0{,}50$:
     $$w_c = N_c^{\alpha}, \qquad \alpha = 0{,}50 \implies w_c = \sqrt{N_c}$$
     alocando cotas inteiras pelo **Método de Hamilton (maiores restos)** com piso mínimo de `1` documento por classe, seguido por **seleção intraclasse *round-robin* por `md5`** (alternando assinaturas distintas dentro da classe antes de repetir um mesmo molde) e **intercalação suave por *min-heap*** ao longo do corpus. O efeito prático é **forçar o encoder MLM a percorrer o maior espectro possível de variantes redacionais raras e longas** dentro do orçamento de `50.000` documentos.
4. **Prevenção Estrita de Vazamento Estrutural (*Target & Structural Leakage*, Kaufman et al., TKDD 2012):**
   - Em bases jurídicas, o vazamento não ocorre apenas pelo mesmo documento, mas por **atos irmãos do mesmo processo** (mesmas partes, matéria e número CNJ) ou por **modelos cartorários exclusivos** de uma vara. Por isso, o pipeline impôs duas barreiras físicas antes da geração dos shards TAPT:
     - Exclusão integral dos processos de validação e teste do classificador (`processos_val_teste.txt` gerado por [`gerar_split_processo.py`](../../../experimentos/m5_classificacao/preparacao/workspace/novos_experimentos/classificacao/gerar_split_processo.py));
     - Remoção ativa de qualquer `tapt_md5` compartilhado entre treino e validação internos do próprio TAPT (`dataset_creator_mlm.py`).
5. **Generalização para Casos Inéditos (*Unseen Templates*, `md5_inedito`):**
   - Ao limitar a redundância dos moldes dominantes e enriquecer a cauda longa e as peças extensas (`> 512` tokens), o modelo TAPT recebe menor incentivo para decorar frases fixas de alta frequência e maior exposição a transições argumentativas raras — exatamente o que sustenta ganhos em templates estruturais nunca vistos no treino supervisionado (`md5_inedito = 0,7213` e `cauda_reconvergida = 0,6905`, conforme comprovado em M5).

---

## 4. Fluxo Quantitativo da Mistura Real (`dapt_mlm_250000` → `tapt_stj_mlm`)

```mermaid
flowchart TD
    M2["Massa M2: dapt_mlm_250000 (250.000 docs)"] --> EX["Filtro Zero Leakage: exclui processos_val_teste.txt (-49.983 docs)"]
    EX --> CURTO["Filtro Corpo Minimo >= 10 palavras (-854 docs)"]
    CURTO --> POOL["Pool Elegivel: 199.163 docs (76 classes, 33,22% longos)"]
    POOL --> CAP["Teto Global max_docs_por_md5 = 10 ordenado por Guiraud (-33.798 clones)"]
    CAP --> PCAP["Pool Pos-Cap: 165.365 docs"]
    PCAP --> TEMP["Amostragem Temperatura alpha=0,50 + Hamilton + Round-Robin MD5"]
    TEMP --> OUT["profiling_tapt.jsonl: 50.000 docs (48.154 MD5s unicos = 96,3%)"]
```

Os indicadores exatos extraídos de [`relatorio_mistura_tapt.json`](../../../estatisticas/m4_tapt/tapt_classificacao/profiling_tapt/relatorio_mistura_tapt.json) comprovam o ganho simultâneo em cobertura rara, extensão documental, diversidade estrutural e entropia:

| Indicador de Curadoria | Pool Elegível (`antes` do cap/mistura) | Massa TAPT (`depois`, `limit = 50.000`) | Variação / Efeito |
| --- | ---: | ---: | --- |
| **Linhas lidas no profiling M2** | `250.000` | — | Origem `dapt_mlm_250000/profiling_corpus.jsonl` |
| **Descartados por `processos_val_teste.txt`** | `49.983` (`17.963` processos) | **`0` vazamentos** | `zero_overlap_exclusao_ok: true` |
| **Descartados por corpo `< 10` palavras** | `854` | — | Remoção de fragmentos vazios |
| **Pool pós-filtros / pós-cap (`max_md5 = 10`)** | `199.163` / `165.365` | **`50.000`** | Eliminação de `33.798` repetições de molde |
| **Assinaturas `md5` únicas / Máx. por `md5`** | — | **`48.154`** (`96,31%`) / **`10`** | Máximo estrutural respeitado à risca |
| **Classes ativas cobertas** | `76` | **`76` (`100%`)** | Nenhuma classe descartada na redução |
| **Classes raras (`< 500` docs) / Peso na amostra** | `19` (`0,99%` dos docs) | **`19/19` (`2,82%` dos docs)** | **`+2,85×`** de concentração na cauda rara |
| **Documentos longos (`> 512` tokens estimados)** | `66.163` (`33,22%`) | **`18.535` (`37,07%`)** | **`+3,85 pp`** de peças extensas preservadas |
| **Entropia de Shannon / Normalizada** | `3,7532` / `0,8666` | **`4,0267` / `0,9298`** | **`+0,0632`** na entropia normalizada |

### Nota forense sobre as `76` classes ativas no TAPT vs. `60` classes no Classificador

Embora a taxonomia final supervisionada de M5 utilize **`60` classes** (`57` canônicas + `3` fallbacks `despacho_outros`, `certidao_outros`, `decisao_outros`), o relatório do misturador TAPT contabiliza **`76` classes ativas** (`perfil_classes.json`). A verificação direta em [`misturador_tapt.py`](../../../experimentos/m4_tapt/tapt_classificacao/workspace/novos_experimentos/classificacao/tapt/misturador_tapt.py#L562-L573) explica exatamente o motivo:

- O TAPT consumiu `templates_labels_final_consolidado.json`, que possui `63` etiquetas válidas (`60` principais + `3` fallbacks de menor volume: `intimacao_outros` [`87` sel.], `sentenca_outros` [`34` sel.], `outros` [`9` sel.]);
- Para documentos cujo template estava marcado como `template_invalido`, o misturador aplicou *fallback* controlado para `tipo_documento_agrupado` (`13` categorias originais do PJe com prefixo `_`, como `_despachodeinspecao` [`226` sel.], `_certidao` [`170` sel.], `_certidaodecorreicao` [`30` sel.]).

Como o TAPT é **pré-treino autossupervisionado (MLM sem rótulo na perda)**, esse *fallback* permite aproveitar redações jurídicas legítimas mesmo quando o template estrutural bruto falhou na API, mantendo zero impacto ou contaminação na matriz de `60` rótulos do classificador supervisionado.
