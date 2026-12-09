# M2 — Relatório Consolidado de Retokenização, Refundação de Corpus e Engenharia de Datasets

**Estado do Marco:** **Fechado** (tokenização fechada em `2026-11-12`, profiling em `2026-11-16`, deduplicação `Drain + TF-IDF` em `2026-11-24`, auditoria TVD das 7 massas e 8 buckets em `2026-12-01`, consolidação integral em `2026-12-07`).

Este relatório consolida o **Milestone 2** — a camada de refundação, retokenização, redução de escala e engenharia de *buckets* que interliga o acervo bruto/tratado do [M1](../m1_captacao_ingestao/relatorio.md) aos ciclos de pré-treino adaptativo ([M3](../m3_dapt_fundacao/relatorio.md)), TAPT ([M4](../m4_taps/relatorio.md)) e ajuste fino supervisionado ([M5](../m5_finetune_testes/relatorio.md)). Partindo da refundação de segmentação (`99,87%` de retenção em `1.041.566` documentos), censo tri-modal (`1.042.907` textos) e NER limpo (`279.323` docs), o marco entrega **expansão cirúrgica de vocabulário *cased* com inicialização pela média dos subwords** (`67.212` e `67.030` tokens), **deduplicação estrutural `Drain + TF-IDF` abaixo do teto de `500.000` documentos** (`455.953` retidos, fator `2,28×`) com prova formal de invariância por **Total Variation Distance (`TVD`)**, e **família completa de geradores de *buckets* binários `np.memmap`** para MLM, NER, Classificação e CLM sob *Competence-based Curriculum Learning* sem vazamento por `processo_id`.

---

## Mapa da Documentação do M2

| Documento | Papel e Conteúdo |
|---|---|
| **[relatorio.md](relatorio.md)** *(este arquivo)* | Síntese executiva, ponte da refundação V1→V2, esclarecimento `Drain + TF-IDF` vs `MinHash LSH`, invariância `TVD`, ganho `IEOT` multi-arquitetura, síntese para o IEEE e transição M2 → M3/M5 |
| **[00_refundacao_corpus_ner_segmentacao_e_pipeline.md](00_refundacao_corpus_ner_segmentacao_e_pipeline.md)** | Reestruturação `docs/melhorar/`, `processamento_dados/`, Segmentação V1→V2 (`55.410` *edge cases* → `99,87%`), Censo tri-modal + bug `trata_tipo_arquivo` (`147` vs `44`), NER Padrão Limpo V2 e transição pré-buckets (`exportadores/` e `scripts_experimentos/ner/`) |
| **[01_retokenizacao_e_expansao_vocabulario.md](01_retokenizacao_e_expansao_vocabulario.md)** | `base_comum/tokenizer` (`BC-01..14`, `01.5`, `01.6`), scripts `scripts_experimentos/preparacao_modelo/01..04`, extensão *cased* `67.212`/`67.030`, inicialização pela média dos subwords (`tokens_adicionados.joblib`) e fertilidade |
| **[02_deduplicacao_drain_tfidf_e_invariancia_tvd.md](02_deduplicacao_drain_tfidf_e_invariancia_tvd.md)** | `Drain + TF-IDF` (`06_deduplicacao_tfidf_template.py`), `manifesto_deduplicacao.json`, evolução `adaptacao/` → `subamostrar_massa_fiel.py`, `TVD` nas 7 massas (`250k..25k`), catálogo de meta-arquivos e [`comparacao_massas.ipynb`](../tratamento_dados/comparacao_massas.ipynb) |
| **[03_profiling_ieot_curriculum_e_buckets.md](03_profiling_ieot_curriculum_e_buckets.md)** | Guiraud + Lei de Heaps ($\beta_H=0,52$), temperaturas $P_i$ e $I_d$, profiling multi-arquitetura (`BERT 512`, `Qwen 8k/16k`), argumento $O(L^2)$, família `dataset_creator_{bert_mlm,bert_ner,bert_cls,qwen_clm,causal}` e [`comparacao_buckets.ipynb`](../tratamento_dados/comparacao_buckets.ipynb) |
| **[04_fator_curriculum_e_analise_balanceamento.md](04_fator_curriculum_e_analise_balanceamento.md)** | Isolamento matemático e teórico do fator composto de *curriculum* (`0,45 / 0,40 / 0,15`), temperaturas inter/intra-classe, *water-filling* + Hamilton, paridade em 11 dimensões nos `dapt_mlm_*` e benefícios para TAPT / *smoke tests* |
| **[05_pre_tokenizacao_e_shards.md](05_pre_tokenizacao_e_shards.md)** | Arquitetura de pré-tokenização offline e *shards* binários `np.memmap` (MosaicML `MDS` + `MosaicBERT` + `Megatron-LM`), contratos MLM/NER/CLS/Seg e *Virtual Epoch Schedules* (`.npy`) |
| **[../tratamento_dados/00_indice.md](../tratamento_dados/00_indice.md)** | Relatórios auxiliares, scripts reprodutíveis (`01..05`), sumários JSON leves e cadernos interativos Plotly |
| **[objetivo.md](objetivo.md)** · **[evidencias.md](evidencias.md)** · **[gate.md](gate.md)** · **[status.md](status.md)** · **[destaques.md](destaques.md)** | Governança, matriz de evidências verificadas, gate satisfeito, destaques e linha do tempo |

---

## Fluxo Ponta a Ponta do Milestone 2

```mermaid
flowchart TD
    M1["Acervo M1 + Refundacao V2: Seg V2 (1.041.566 / 99,87%) + Censo (1.042.907) + NER Limpo (279.323)"] --> PREP["Reorganizacao docs/melhorar e Pre-Buckets (processamento_dados, exportadores, scripts_experimentos)"]
    M1 --> TOK["Extensao Cased + Media Subwords (03_estender_vocabulario.py): 67.212 STJ-IRIS | 67.030 BERTimbau-L"]
    M1 --> PROF["Profiling Multi-Arquitetura (03_profiling_corpus.py + 03.1): 512 / 8192 / 16384 tok"]
    PROF --> DEDUP["Deduplicacao Drain + TF-IDF (06_deduplicacao_tfidf_template.py): 455.953 docs (2,28x), 139 tipos, IEOT 0,7242"]
    DEDUP --> SUB["Redutores Fieis (subamostrar_massa_fiel.py): 250k (TV 0,00017) | 150k (0,00040) | 25k (0,00385)"]
    DEDUP --> BCK["Familia de Buckets np.memmap (_motor_buckets_dataset.py): MLM (8 buckets / 433.242), NER, CLS, CLM"]
    PREP -. "Diagnostico de vazamento por processo" .-> BCK
    TOK --> M3["Handoff M3/M4/M5: modelo_stj, modelo_bert e buckets balanceados sem vazamento"]
    BCK --> M3
```

---

## 1. Refundação de Dados (Segmentação V2, Censo Tri-Modal, NER Limpo) e Transição Pré-Buckets

Conforme detalhado em [00_refundacao_corpus_ner_segmentacao_e_pipeline.md](00_refundacao_corpus_ner_segmentacao_e_pipeline.md), o M2 não partiu de arquivos passivos: consolidou três refundações estruturais antes de congelar o `profiling_corpus.jsonl` e os *buckets* de treino:

- **Reestruturação Arquitetural (`docs/melhorar/` e `processamento_dados/`):** consolidou `~1,38M` arquivos (`~8,0 GB`) dispersos na raiz em troncos desacoplados (`preparacao_datasets/dados/00..04`), criou o espelho seguro `dados_experimentos_mini/` (`01_gerar_dados_experimentos_mini.py`) e os insumos TPU/mascaramento estrutural (`processamento_dados/`).
- **Refundação da Segmentação V1 → V2 (`relatorio_edge_cases_segmentacao_cabecalho.md`, `relatorio_dataset_e_plano_treinamento_segmentacao.md`):** a auditoria forense dos `55.410` cabeçalhos `> 15` linhas (`5,31%` de `1.042.904`) recuperou `4.186` legítimos (`1A`/`1B`) e corrigiu `49.886 / 50.837` (`98,13%`) falhas heurísticas (`2C` `30.382` cabeçalhos repetidos em Acórdãos, `2A/2B` `8.845` bug `last_polo_idx`, `2D/2E` `10.050` títulos espaçados), alcançando **`1.041.566` documentos válidos (`99,87%`)** em `segmentados/{delimitado,posicoes,json}` e isolando `1.338` (`0,13%`) em `falha_segmento/`.
- **Censo Tri-Modal e Bug `trata_tipo_arquivo` (`relatorio_dataset_e_plano_treinamento.md`, `libs/separadores.py`):** o censo de `1.042.907` textos (`541.301.369` palavras / `~717,1M` tokens) provou a separação em **Grupo A (`67,1%` curtos)**, **Grupo B (`17,8%` médios, com `_intimacaodepauta` saltando `33,57% → 98,01%` entre `512` e `1024` tokens)** e **Grupo C (`13,8%` longos, `_sentenca` mediana `1.480` tok, `_acordao` `2.281` tok)**. Explicou ainda por que `corpus_total` exibe `147` tipos (e `corpus_deduplicado`, `139`) em vez das `44` classes canônicas do PJe: `partes[1]` em vez de `partes[-1]` fragmentou `279` arquivos com parênteses no título (ex.: `(INSS)`, `(art. 535 CPC)`), falha sanada nos extratores seguintes (`01_relatorio_distribuicao_tokens_por_tipo.py`, `08_amostra_corpos.py`).
- **Refundação NER Padrão Limpo e Evolução Pré-Bucket (`relatorio_padrao_limpo_ner.md`, `exportadores/`, `scripts_experimentos/ner/`):** expurgou prefixos de *boilerplate* (`"Assinado eletronicamente por:"`, `"no prazo de"`), incluiu `OAB` entre as **11 classes canônicas** e aplicou alinhamento guloso NFKC (`1.590 / 1.590 = 0` erros na mini). Os exportadores pré-bucket (`01/02_exportar_*`) e o montador Cabeça+Cauda (`01_montar_dataset_ner.py` — que emitiu `vazamentos_processo.json`) evidenciaram o risco de vazamento entre splits, levando à adoção do **isolamento `zero leakage` por `processo_id`** em `_motor_buckets_dataset.py` e `dataset_creator_bert_ner.py`.

---

## 2. Esclarecimento Metodológico: `Drain + TF-IDF` vs. `MinHash LSH`

Embora o memorial arquitetural de 25 de novembro de 2026 ([00_memoria_arquitetural.md](../00_memoria_arquitetural.md)) mencionasse `MinHash LSH`, o módulo efetivamente implementado e executado no repositório ([`06_deduplicacao_tfidf_template.py`](../../../experimentos/m2_dataset/dataset_creator/workspace/novos_experimentos/base_comum/dataset_creator/06_deduplicacao_tfidf_template.py)) empregou **Template Masking inspirado em Drain (He et al., IEEE ICWS 2017) + TF-IDF L2 intra-classe + interpolação `corpo × cabecalho`**:

- **Por que `Drain + TF-IDF` é superior ao `MinHash LSH` no PJe:** o `MinHash LSH` (Broder, 1997; Lee et al., ACL 2022) detecta quase-duplicatas via *n*-gramas aleatórios em texto livre da web. Em sistemas processuais eletrônicos, atos ordinatórios, certidões de trânsito em julgado e intimações comportam-se como **logs estruturados** com variáveis dinâmicas (CNJ, CPF, CNPJ, OAB, datas, valores e partes embutidos em templates fixos). O *Template Masking* (`REGRAS_BASE_COMUNS` + `REGRAS_CABECALHO_PJE` preservando placeholders `<...>`) normaliza esses slots e o *leader clustering* intra-classe em blocos (`2.000`, limiar `0,8`) elimina redundâncias sem misturar tipos documentais distintos.
- **Execução auditada (`manifesto_deduplicacao.json`, `2026-11-24`, `7.885,36 s`):** após `auditoria_morfologica` (`75,93%` redundância morfológica), `tfidf_corpo` comprimiu `1.040.778` docs para `348.638` templates (`66,50%`), `tfidf_cabecalho` comprimiu `1.028.669` para `75.441` (`92,67%`) e a `interpolacao` produziu **`455.953` documentos únicos** (`139` tipos, `104.254` processos únicos, fator **`2,28×`**) — atendendo o teto `< 500.000`. O desvio estrutural ($\text{TV}_{\text{tipo}} = 0,232433$) confirma a poda de minutas repetitivas (`_atoordinatorio` caiu `-53.692` docs frente à projeção proporcional) e a valorização relativa de `_despacho` (`16,85% → 23,85%`), `_decisao` (`12,72% → 18,02%`), `_sentenca` (`9,26% → 15,05%`) e `_acordao` (`3,70% → 7,03%`).

---

## 3. Retokenização Cased e Inicialização Informada de Embeddings

Conforme detalhado em [01_retokenizacao_e_expansao_vocabulario.md](01_retokenizacao_e_expansao_vocabulario.md) e implementado em [`scripts_experimentos/preparacao_modelo/01..04_*.py`](../../../experimentos/m2_dataset/dataset_creator/workspace/scripts_experimentos/preparacao_modelo/03_estender_vocabulario.py), `BERTimbau-large` e `STJ-IRIS` partiam de **`29.794` peças** (`25.884` unidades semânticas) e fertilidade *cased* de **`2,0566` tokens/palavra** (`249,0` palavras em `512` tokens).

| Tokenizador Avaliado | Vocabulário | Tokens / Palavra | Variação | Palavras em `512` |
|---|---:|---:|---:|---:|
| `STJ-IRIS` / `BERTimbau` Original (*Cased*) | `29.794` | `2,0566` | `0,00%` | `249,0` |
| **`STJ-IRIS` Estendido *Cased* (`vocab_stjiris`)** | **`67.212`** (`+37.418`) | **`1,8305`** | **`-10,99%`** (`-122,3M` tok) | **`280,0`** (`+31,0`) |
| **`BERTimbau-L` Estendido (`vocab_bertimbau_large`)** | **`67.030`** (`+37.236`) | **`1,9008`** | **`-7,58%`** (`-84,3M` tok) | **`269,0`** (`+20,0`) |
| `WordPiece PJe` Retreino (*lower-case*, *held-out* `18,9k`) | `35.768` | `1,3971` | `-31,68%` | `366,5` |

As `15.001` novas unidades semânticas (`>= 4` letras, `>= 20` ocorrências no corpo, `--sem-marcas`) foram inicializadas pela **média dos subtokens originais** (`03_estender_vocabulario.py`, mapeamento persistido em `tokens_adicionados.joblib` e `termos_adicionados.json`; Tai et al., 2020; Hewitt, 2021; Minixhofer et al., 2022; Hong et al., 2021; Dobler & de Melo, 2023), evitando choque de gradiente no DAPT.

---

## 4. Invariância Distribucional das Subamostras e *Total Variation Distance* (`TVD`)

A partir de `corpus_deduplicado` (`455.953`), [`subamostrar_massa_fiel.py`](../../../experimentos/m2_dataset/dataset_creator/workspace/novos_experimentos/base_comum/dataset_creator/subamostrar_massa_fiel.py) empregou alocação por ***water-filling* com piso unitário (`1`) + Método dos Maiores Restos de Hamilton** e estratificação multidimensional `(faixa_curriculum, classe_densidade, bucket_mlm_64)`, preservando **todas as `139 / 139` classes** e `faltantes = 0` ([02_deduplicacao_drain_tfidf_e_invariancia_tvd.md](02_deduplicacao_drain_tfidf_e_invariancia_tvd.md)). Medida pela Distância de Variação Total ($\text{TV}(P, Q) = \frac{1}{2} \sum_{k \in \mathcal{K}} |P(k) - Q(k)|$):

- **`250k` (`1,82×` vs dedup):** $\text{TV}_{\text{tipo}} = \mathbf{0,000169}$ (resíduo máximo `0,0034 pp`, `90.401` processos únicos).
- **`200k` (`2,28×` vs dedup):** $\text{TV}_{\text{tipo}} = \mathbf{0,000254}$ (resíduo máximo `0,0054 pp`, `83.760` processos únicos).
- **`150k` (`3,04×` vs dedup):** $\text{TV}_{\text{tipo}} = \mathbf{0,000403}$ (resíduo máximo `0,0087 pp`, `74.234` processos únicos; $\text{TV}$ em todas as 11 dimensões auditada em `manifesto.json`).
- **`50k` (`9,12×` vs dedup):** $\text{TV}_{\text{tipo}} = \mathbf{0,001710}$ (resíduo máximo `0,0394 pp`).
- **`25k` (`18,24×` vs dedup / `41,66×` vs bruto):** $\text{TV}_{\text{tipo}} = \mathbf{0,003850}$ (resíduo máximo `0,0894 pp`).

Entre subamostras adjacentes (`250k↔200k`, `250k↔150k`, etc.), $\text{TV}_{\text{tipo}}$ permanece em `0,000125`–`0,003700`, fornecendo uma **garantia formal contra *Covariate Shift***. A decomposição matemática isolada desse fator composto (postos `0,45 / 0,40 / 0,15`, temperaturas inter/intra-classe, *water-filling* + Hamilton, auditoria das 11 dimensões em `manifesto.json` e benefícios para recortes TAPT e *smoke tests*) está documentada em [04_fator_curriculum_e_analise_balanceamento.md](04_fator_curriculum_e_analise_balanceamento.md). Todo o conjunto de meta-arquivos (`protocolo.json`, `perfil_classes.json`, `bert_profiling.json`, `sumario_jsonl.json`, `comparacao_agregados*.json`, `manifesto.json`) é auditável visualmente em [`comparacao_massas.ipynb`](../tratamento_dados/comparacao_massas.ipynb) e [`comparacao_buckets.ipynb`](../tratamento_dados/comparacao_buckets.ipynb).

---

## 5. Salto Multi-Arquitetura (`IEOT`), Riqueza de Guiraud e Família de Buckets `np.memmap`

Conforme detalhado em [03_profiling_ieot_curriculum_e_buckets.md](03_profiling_ieot_curriculum_e_buckets.md), o agregador [`03.1_profiling_corpus.py`](../../../experimentos/m2_dataset/dataset_creator/workspace/novos_experimentos/base_comum/dataset_creator/03.1_profiling_corpus.py) mediu o ganho em três arquiteturas:

| Métrica / Arquitetura | `corpus_total` (Bruto `1,04M`) | `corpus_deduplicado` (`456k`) | Subamostra `150k` | Ganho / Efeito Prático |
|---|---:|---:|---:|---|
| **BERT `512` — `IEOT`** (`bert_profiling.json`) | `0,6619` (`338,87` tok/jan) | **`0,7242`** (`370,78` tok/jan) | **`0,7231`** (`370,25` tok/jan) | **`+9,4%`** de ocupação real da GPU (`+31,91` tok/jan) |
| **BERT `512` — Riqueza de Guiraud** | `8,6573` | **`9,7388`** | **`9,7356`** | **`+12,5%`** de diversidade lexical média |
| **Qwen `8.192` — `IEOT`** (`qwen_causal1_profiling.json`) | `0,1457` (`85,43%` pad) | **`0,2079`** (`79,21%` pad) | — | Economia projetada c/ packing: **`79,20%`** (`488.577 → 101.628` jan) |
| **Qwen `16.384` — `IEOT`** (`qwen_causal2_profiling.json`) | `0,0751` (`92,49%` pad) | **`0,1099`** (`89,01%` pad) | — | Economia projetada c/ packing: **`89,01%`** (`462.270 → 50.814` jan) |
| **Fertilidade *Cased* (`STJ-IRIS`)** | `2,0566` (`249,0` pal./512) | — | `1,8305` (`-10,99%`) | **`280,0` palavras** na mesma janela de `512` (`+31` palavras) |

- **Otimização $O(L^2)$ e Família de Buckets (`_motor_buckets_dataset.py`):** o *Sequence Packing* sem contaminação cruzada (`MAX_SPANS_POR_JANELA = 24`; Krell et al., 2021; Portes et al., NeurIPS 2023) reduz em `27,51%` as janelas BERT (`1.265.666 → 917.458`). Sobre essa base, a suíte grava *shards* binários `np.memmap` específicos por tarefa: `dataset_creator_bert_mlm.py` (**8 buckets** em `buckets_stj_mlm_adaptativo`, `433.242` linhas, **`TV_tipo` `0,00075`–`0,00093`**, `bucket_000..001` com `44,3%` Fácil → `bucket_002..007` com `37,9%` Difícil), `dataset_creator_bert_ner.py` (*sliding window* `stride=64` sem packing inter-docs e sem descarte de *spillover*), `dataset_creator_bert_cls.py` (4 *schedules* virtuais `.npy` por época) e `dataset_creator_qwen_clm.py` / `dataset_creator_causal.py`.

---

## 6. Síntese para Redação IEEE / Monografia (Seção de Tratamento de Dados)

> "Para além dos procedimentos usuais de sanitização, a transição entre o corpus bruto (1.041.566 documentos) e o conjunto de pré-treino adaptativo fundamentou-se em dois pilares: deduplicação estrutural baseada em *Template Masking* estilo *Drain* complementada por TF-IDF intra-classe, reduzindo a redundância em 2,28× (455.953 peças únicas retidas), e estratificação com controle estrito de Distância de Variação Total (TVD). Conforme mensurado, a subamostra representativa de 150.000 documentos alcançou uma TVD de apenas 0,000403 frente à massa deduplicada, preservando a integralidade das 139 classes jurídicas ativas. Concomitantemente, a expansão *cased* do vocabulário do tokenizador (67.212 tokens no STJ-IRIS e 67.030 no BERTimbau-large) reduziu a fertilidade lexical em 10,99% (2,0566 → 1,8305, elevando a janela de 512 tokens de 249 para 280 palavras), o que, aliado à eliminação de carimbos repetitivos, elevou o Índice de Eficiência de Ocupação Tensorial (IEOT) de 0,6619 para 0,7242 (+9,4%), incrementando a densidade informacional útil em +31,91 tokens reais por janela de 512 posições (338,87 → 370,78) e a Riqueza média de Guiraud em +12,5% (8,6573 → 9,7388). Por fim, a partição do corpus em oito buckets de treinamento (433.242 instâncias) estruturados sob *Competence-based Curriculum Learning* manteve a variação de TVD circunscrita ao intervalo de 0,00075 a 0,00093, assegurando convergência suave sem violação da premissa estocástica independente e identicamente distribuída (I.I.D.)."

---

## 7. Transição M2 → M3 e Referências Bibliográficas

**Handoff para o [M3 — DAPT e Artefato Fundação](../m3_dapt_fundacao/relatorio.md):** os dois vocabulários *cased* estendidos (`67.212` e `67.030`) e os 8 buckets da massa deduplicada (`455.953` docs) alimentaram diretamente o pré-treino MLM de `modelo_stj` (perda final `1,139`, PPL val `1,671`) e `modelo_bert` (perda final `1,110`, PPL val `1,639`), deixando a amostra pré-deduplicação `BC-04` (`888.303` docs) isolada como controle (`modelo_stj_desotimizado`).

### Referências Consolidadas do Milestone 2

- **Bengio, Y., Louradour, J., Collobert, R., & Weston, J. (2009).** *Curriculum Learning*. ICML, 41–48.
- **Broder, A. Z. (1997).** *On the resemblance and containment of documents*. Compression and Complexity of Sequences (SEQUENCES), 21–29.
- **Chung, H. W., et al. (2023).** *UniMax: Fairer and more Effective Language Sampling for Large-Scale Multilingual Pretraining*. ICLR.
- **Conneau, A., et al. (2020).** *Unsupervised Cross-lingual Representation Learning at Scale (XLM-RoBERTa)*. ACL, 8440–8451.
- **Dobler, K., & de Melo, G. (2023).** *FOCUS: Effective Embedding Initialization for Monolingual Specialization of Multilingual Models*. EMNLP, 13440–13454.
- **Guiraud, P. (1954).** *Les Caractères Statistiques du Vocabulaire*. Paris: PUF.
- **He, P., Zhu, J., Zheng, Z., & Lyu, M. R. (2017).** *Drain: An Online Log Parsing Approach with Fixed Depth Tree*. IEEE ICWS, 33–40.
- **Heaps, H. S. (1978).** *Information Retrieval: Computational and Theoretical Aspects*. Academic Press.
- **Hewitt, J. (2021).** *Initializing New Word Embeddings for Pretrained Language Models*. Stanford NLP Technical Notes.
- **Hirschberg, D. S. (1975).** *A linear space algorithm for computing maximal common subsequences*. Communications of the ACM, 18(6), 341–343.
- **Hong, J., et al. (2021).** *AVocaDo: Strategy for Adapting Vocabulary to Downstream Domain*. EMNLP, 4692–4700.
- **Krell, M. M., et al. (2021).** *Efficient Sequence Packing without Cross-Contamination*. arXiv:2107.02027.
- **Lee, K., et al. (2022).** *Deduplicating Training Data Makes Language Models Better*. ACL, 8424–8445.
- **Minixhofer, B., Paischer, F., & Rekabsaz, N. (2022).** *WECHSEL: Effective initialization of subword embeddings for cross-lingual transfer*. NAACL, 3992–4006.
- **Muennighoff, N., et al. (2023).** *Scaling Data-Constrained Language Models*. NeurIPS.
- **Platanios, E. A., Stretcu, O., Neubig, G., Póczos, B., & Mitchell, T. M. (2019).** *Competence-based Curriculum Learning for Neural Machine Translation*. NAACL-HLT, 1162–1172.
- **Portes, J., et al. (2023).** *MosaicBERT: A Bidirectional Encoder Optimized for Fast Pretraining*. NeurIPS, vol. 36.
- **Soviany, P., Ionescu, R. T., Rota, P., & Sebe, N. (2022).** *Curriculum Learning: A Survey*. IEEE TPAMI / IJCV.
- **Tai, W., et al. (2020).** *exBERT: Extending Pre-trained Models with Domain-Specific Vocabulary Under Constrained Training Resources*. Findings of EMNLP, 1433–1439.
