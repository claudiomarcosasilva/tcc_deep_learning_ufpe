# Base Metodológica Unificada e Referências Técnicas — TCC PJe-TRF3

Este documento consolida o **referencial teórico, algorítmico e arquitetural completo** que sustenta o projeto PJe-TRF3, organizado por **grandes áreas técnicas** (`Arquitetura`, `M1–M2 Dados & Shards`, `M3 DAPT`, `M4 TAPT`, `M5 Fine-Tuning` e `M5–M6 Avaliação & Orquestração`) e subdividido por **experimento/etapa concreta**.

Para cada obra ou padrão citado, explicita-se o **Grau de Aderência Metodológica**, o **experimento exato em que foi aplicado** e um **comentário técnico detalhado** explicando se o método foi seguido à risca, adaptado ao domínio jurídico-previdenciário/hardware ou estendido autoralmente no código do TCC.

- **Telemetria quantitativa e tempos reais associados:** [`estatisticas_treino.md`](estatisticas_treino.md) · [`telemetria_geral.ipynb`](notebooks/telemetria_geral.ipynb)
- **Memória conceitual de arquitetura:** [`00_memoria_arquitetural.md`](00_memoria_arquitetural.md)

---

## Legenda de Aderência e Mapa Visual das Famílias Metodológicas

| Etiqueta de Aderência | Significado no Repositório PJe-TRF3 |
| :--- | :--- |
| **`Seguido à risca`** | Formulação matemática, algoritmo ou protocolo experimental aplicado fielmente ao artigo original. |
| **`Adaptado ao domínio / hardware`** | Técnica original preservada em essência, porém adaptada ao domínio jurídico do TRF3 ou aos limites de `RTX 5060 Ti` (`15,48 GiB`) / `L40`–`L40S` (`44,39 GiB`). |
| **`Estendido autoralmente`** | Ideia seminal usada como alicerce para uma extensão própria construída nos scripts do TCC (ex.: formato de *shards* com invariância `TVD`, Viterbi monotônico de 3 estados, currículo por perplexidade do TAPT). |
| **`Referência de ablação / substituída`** | Método avaliado em ablação, previsto inicialmente ou comparado na literatura e conscientemente substituído/descartado no ciclo de produção. |

```mermaid
flowchart TB
    ARCH["Area 1: Arquitetura & Backbones (Evans, Cockburn, BERTimbau, STJ-IRIS)"] --> DATA["Area 2: M1-M2 Dados, Drain+TF-IDF, Guiraud/TVD & Shards estilo MosaicML/Krell"]
    DATA --> DAPT["Area 3: M3 DAPT (Gururangan et al., Tai/Hewitt/WECHSEL, MosaicBERT 4D, AdamW)"]
    DAPT -->|"Ramo Classificacao"| TAPT["Area 4: M4 TAPT (Carlini et al., Temperature Sampling, Sun Head+Tail)"]
    DAPT -->|"Ramos Diretos (dispensa TAPT)"| FT_NS["Area 5a/b: M5 NER & Segmentacao (LeNER-Br, Ratinov&Roth BIOES, Viterbi Monotonico)"]
    TAPT --> FT_CLS["Area 5c: M5 Classificacao 60cl (Sun LLRD, Label Smoothing, Bengio PPL, Menon Logit Adj.)"]
    DATA -->|"Pares DeepSeek Black-Box"| FT_RES["Area 5d: M5 Resumo Qwen3.5/S5-nano (Kim&Rush, Yang DeltaNet, Hu LoRA BF16, GGUF Q4_K_M)"]
    FT_NS --> EVAL["Area 6: M5-M6 Calibracao & Orquestracao (Guo ECE, Brier, McNemar, Efron Bootstrap, Liu Lost in the Middle)"]
    FT_CLS --> EVAL
    FT_RES --> EVAL
```

### Índice Rápido por Área

| Área Metodológica | Marco(s) | Subseções Cobertas | Principais Artefatos e Experimentos |
| :--- | :---: | :--- | :--- |
| **1. Arquitetura & Modelos-Base** | `M0–M6` | `1.1` Micro-Modelos & Process Mining · `1.2` Cascata BERT → STJ-IRIS | [`00_memoria_arquitetural.md`](00_memoria_arquitetural.md) |
| **2. Dados, Retokenização & Shards** | `M1–M2` | `2.1` Tokenização & Fertilidade · `2.2` Deduplicação `Drain` · `2.3` Profiling & Currículo · `2.4` Buckets `MosaicML`/`Krell` | [`m2_retokenizacao_dataset/`](m2_retokenizacao_dataset/relatorio.md) |
| **3. DAPT (Fundação de Domínio)** | `M3` | `3.1` Adaptação Contínua & Anti-Esquecimento · `3.2` Inicialização de Embeddings · `3.3` Ablação `ReLoRA` | [`m3_dapt_fundacao/`](m3_dapt_fundacao/relatorio.md) |
| **4. TAPT (Adaptação de Tarefa)** | `M4` | `4.1` Template Agressivo & Temperatura · `4.2` `doc_sentences` + Cabeça-Cauda · `4.3` Matriz de Dispensa | [`m4_taps/`](m4_taps/relatorio.md) |
| **5. Fine-Tuning Especializado** | `M5` | `5.1` NER · `5.2` Segmentação 3-Estados · `5.3` Classificação 60 Classes · `5.4` Resumo `Qwen3.5-4B` (`S5-nano`) | [`m5_finetune_testes/`](m5_finetune_testes/relatorio.md) |
| **6. Avaliação, Calibração & M6** | `M5–M6` | `6.1` Calibração & Significância Estatística · `6.2` Micro-RAG Diferencial · `6.3` Contexto Institucional | [`m6_orquestracao_artefato/`](m6_orquestracao_artefato/relatorio.md) |

---

## Área 1 — Arquitetura Sistêmica, Cascata de Herança e Modelos-Base (`M0–M6`)

### 1.1 Arquitetura de Micro-Modelos e Mineração de Processos

1. **Evans, E. (2003).** *Domain-Driven Design: Tackling Complexity in the Heart of Software*. Addison-Wesley.
   - **Aderência:** `Adaptado ao domínio / hardware`
   - **Uso no TCC:** Desenho conceitual e modularização de `M5`–`M6` ([`00_memoria_arquitetural.md`](00_memoria_arquitetural.md)).
   - **Comentário Técnico e Adaptação:** Cada um dos quatro motores especializados (Segmentação, NER, Classificação e Resumo) é modelado como um *Bounded Context* independente com linguagem ubíqua e vocabulário de saída próprio (ex.: 40 rótulos `BIOES` no NER, 3 estados na Segmentação, 60 tipos finos na Classificação), evitando acoplamento entre os pesos das tarefas após o congelamento do DAPT.

2. **Cockburn, A. (2005).** *Hexagonal Architecture (Ports and Adapters)*. Alistair Cockburn Blog / Technical Pattern.
   - **Aderência:** `Adaptado ao domínio / hardware`
   - **Uso no TCC:** Contratos de entrada/saída do pipeline integrado (`M5`/`M6`) — [`01_pipeline_4_modelos_pje.py`](../../experimentos/m6_orquestracao/pipeline/workspace/novos_experimentos/pipeline_completo/01_pipeline_4_modelos_pje.py).
   - **Comentário Técnico e Adaptação:** Os micro-modelos comunicam-se estritamente via portas estruturadas: a Segmentação entrega texto plano com offsets (`CABECALHO`, `CORPO`, `ASSINATURA`), e a porta de entrada de Classificação e Resumo consome o `CORPO` já delimitado (sem marcas HTML/JSF), culminando na emissão do artefato estruturado final.

3. **van der Aalst, W. M. P. (2016).** *Process Mining: Data Science in Action* (2ª ed.). Springer · & **Park, G., & van der Aalst, W. M. P. (2020).** *Action-Oriented Process Mining: Bridging the Gap Between Insights and Actions*. *ICPM Workshops*.
   - **Aderência:** `Adaptado ao domínio / hardware`
   - **Uso no TCC:** Tipagem multi-domínio das movimentações do PJe-TRF3 e delimitação do artefato diferencial em `M6` ([`00_memoria_arquitetural.md`](00_memoria_arquitetural.md)).
   - **Comentário Técnico e Adaptação:** Modela o fluxo processual previdenciário como sequência de transições de estado entre quatro subdomínios (jurídico-processual, médico-pericial, administrativo-previdenciário e controle interno), restringindo o escopo deste TCC à emissão do registro estruturado de mudança de estado (gêmeo completo diferido para trabalho futuro).

<br>

### 1.2 Cascata de Herança dos Backbones Encoders

4. **Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, Ł., & Polosukhin, I. (2017).** *Attention Is All You Need*. *Advances in Neural Information Processing Systems (NeurIPS)*, 30.
   - **Aderência:** `Seguido à risca` (nos encoders BERT) / `Adaptado` (combinado com atenção linear no Qwen3.5)
   - **Uso no TCC:** Backbone Transformer multi-head em todos os modelos BERT (`24` camadas, `16` cabeças, `hidden=1024`) e nas `8` camadas *Full Attention* do `S5-nano` (`Qwen3.5-4B`).
   - **Comentário Técnico e Adaptação:** Os encoders operam com atenção bidirecional escalada por produto interno (executada via backend `SDPA` do PyTorch com máscara `4D` booleana), enquanto o decoder de resumo intercala atenção quadrática a cada 4 camadas lineares (`Gated DeltaNet`).

5. **Devlin, J., Chang, M.-W., Lee, K., & Toutanova, K. (2019).** *BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding*. *Proc. of NAACL-HLT*, pp. 4171–4186.
   - **Aderência:** `Adaptado ao domínio / hardware`
   - **Uso no TCC:** Nível 1 da cascata de herança (`M3` DAPT, `M4` TAPT e cabeças lineares de `M5`).
   - **Comentário Técnico e Adaptação:** Manteve-se integralmente a arquitetura `BERT-large` (`24` blocos Transformer, `1024` dimensões ocultas, `WordPiece` *cased* e *Masked Language Modeling* com `15%` de probabilidade de máscara). Conforme a prática pós-RoBERTa, a perda de *Next Sentence Prediction (NSP)* foi removida durante `M3`/`M4`.

6. **Liu, Y., Ott, M., Goyal, N., Du, J., Joshi, M., Chen, D., Levy, O., Lewis, M., Zettlemoyer, L., & Stoyanov, V. (2019).** *RoBERTa: A Robustly Optimized BERT Pretraining Approach*. *arXiv:1907.11692*.
   - **Aderência:** `Seguido à risca`
   - **Uso no TCC:** Collator de mascaramento dinâmico MLM (`M3` [`dapt_bert/nucleo.py`](../../experimentos/m3_dapt/dapt_bert/workspace/novos_experimentos/base_comum/dapt_bert/nucleo.py), `M4` [`treinar_tapt_bert.py`](../../experimentos/m4_tapt/tapt_classificacao/workspace/novos_experimentos/classificacao/tapt/treinar_tapt_bert.py)).
   - **Comentário Técnico e Adaptação:** Seguiu-se à risca a substituição do mascaramento estático em disco pelo **mascaramento dinâmico online** (sorteio de novas máscaras a cada época sobre *buckets* `np.memmap`), acompanhada da eliminação do objetivo NSP e de sequências contínuas empacotadas até `512` tokens.

7. **Souza, F., Nogueira, R., & Lotufo, R. (2020).** *BERTimbau: Pretrained BERT Models for Brazilian Portuguese*. *Proc. of BRACIS*, LNCS vol. 12525, Springer, pp. 403–417.
   - **Aderência:** `Seguido à risca`
   - **Uso no TCC:** Nível 2 da cascata e trilha completa de ablação `modelo_bert` (`DAPT`), `ner_bert` (`NER`), `seg_bert` (`Segmentação`) e `bertimbau_dapt` (`Classificação`) — [`m3_dapt_fundacao/`](m3_dapt_fundacao/02_comparativo_modelos_dinamica_2_epocas_e_efetividade.md).
   - **Comentário Técnico e Adaptação:** Utilizou-se o checkpoint `neuralmind/bert-large-portuguese-cased` como referência em português brasileiro geral, recebendo a mesma expansão vocabular (~`67,0k`) e DAPT que o modelo jurídico para isolar o efeito do pré-treino legal prévio.

8. **Chalkidis, I., Fergadiotis, M., Malakasiotis, P., Aletras, N., & Androutsopoulos, I. (2020).** *LEGAL-BERT: The Muppets Straight Out of Law School*. *Findings of EMNLP*, pp. 2898–2904 · & **Superior Tribunal de Justiça (STJ) (2024).** *Projeto IRIS: Inteligência Artificial no STJ e Modelos de Linguagem Jurídicos* (`stjiris/bert-large-portuguese-cased-legal-mlm`).
   - **Aderência:** `Seguido à risca`
   - **Uso no TCC:** Nível 3 da cascata e **backbone campeão** (`modelo_stj`, `modelo_tapt_stj`, `ner_stjiris`, `seg_stjiris`, `cls_stjiris_tapt`).
   - **Comentário Técnico e Adaptação:** Aplicou-se a fundamentação do *LEGAL-BERT* via modelo brasileiro especializado `STJ-IRIS Large` (pré-treinado em jurisprudência do STJ), estendendo-o em seguida com o quarto nível de especialização para o rito previdenciário/cível do TRF3.

9. **Conneau, A., et al. (2020).** *Unsupervised Cross-lingual Representation Learning at Scale (`XLM-R`)*. *Proc. of ACL*, pp. 8440–8451.
   - **Aderência:** `Referência de ablação / substituída`
   - **Uso no TCC:** Critério comparativo de heterogeneidade terminológica e ablações preliminares de tokenizer/encoder ([`00_memoria_arquitetural.md`](00_memoria_arquitetural.md), [`05_ablacao_roberta.py`](../../experimentos/m5_ner/finetune/workspace/novos_experimentos/ner/finetune/05_ablacao_roberta.py)).
   - **Comentário Técnico e Adaptação:** Utilizado como referência teórica de robustez diante de latinismos e variação lexical; na produção, o backbone principal permaneceu no ecossistema monolíngue *cased* `STJ-IRIS Large`.

10. **Zago, R. M., & Pedotti, L. A. S. (2024).** *BERTugues: A Novel BERT Transformer Model Pre-trained for Brazilian Portuguese*. *Semina: Ciências Exatas e Tecnológicas*, vol. 45.
    - **Aderência:** `Referência de ablação / substituída`
    - **Uso no TCC:** Referência bibliográfica das comparações de encoders em português no relatório IEEE Draft 4 (`relatorio_incremental_2_ieee.tex` (a fonte ficou no repositório de laboratório)).
    - **Comentário Técnico e Adaptação:** Contextualiza a escolha arquitetural do ecossistema BERT português antes da consolidação definitiva entre `BERTimbau Large` e `STJ-IRIS Large`.

---

## Área 2 — Preparação de Dados, Retokenização, Deduplicação e Shards (`M1–M2`)

### 2.1 Retokenização, Fertilidade e Expansão Vocabular

11. **Wu, Y., et al. (2016) / Schuster, M., & Nakajima, K. (2012).** *WordPiece (Google Neural Machine Translation / Japanese & Korean Voice Search)* · & **Sennrich, R., Haddow, B., & Birch, A. (2016).** *Neural Machine Translation of Rare Words with Subword Units (`BPE`)*. *Proc. of ACL*.
    - **Aderência:** `Adaptado ao domínio / hardware`
    - **Uso no TCC:** Diagnóstico comparativo de subwording (`M2`: [`01_retokenizacao_e_expansao_vocabulario.md`](m2_retokenizacao_dataset/01_retokenizacao_e_expansao_vocabulario.md)) nos scripts [`01_fertilidade_tokenizers.py`](../../experimentos/m2_vocabulario/tokenizer/workspace/novos_experimentos/base_comum/tokenizer/01_fertilidade_tokenizers.py), [`11_fertilidade_bpe_qwen.py`](../../experimentos/m2_vocabulario/tokenizer/workspace/novos_experimentos/base_comum/tokenizer/11_fertilidade_bpe_qwen.py) e [`12_fertilidade_bpe_roberta.py`](../../experimentos/m2_vocabulario/tokenizer/workspace/novos_experimentos/base_comum/tokenizer/12_fertilidade_bpe_roberta.py).
    - **Comentário Técnico e Adaptação:** Demonstrou-se que o `WordPiece` *cased* original (`29.794` tokens) fragmentava excessivamente siglas previdenciárias (`INSS`, `CNIS`, `RMI`, `DIB`, `DER`) e artigos legais, motivando a ampliação controlada da tabela `WordPiece` em vez de treinar um tokenizador BPE do zero que invalidaria os pesos do `STJ-IRIS`.

12. **Rust, P., Pfeiffer, J., Vulić, I., Ruder, S., & Gurevych, I. (2021).** *How Good is Your Tokenizer? On the Monolingual Performance of Multilingual Language Models*. *Proc. of ACL*, pp. 3118–3135.
    - **Aderência:** `Seguido à risca`
    - **Uso no TCC:** Métrica formal de fertilidade (subwords por palavra) e taxa de `[UNK]` em [`02_candidatos_vocabulario.py`](../../experimentos/m2_vocabulario/tokenizer/workspace/novos_experimentos/base_comum/tokenizer/02_candidatos_vocabulario.py) e [`03_estender_vocabulario.py`](../../experimentos/m2_vocabulario/tokenizer/workspace/novos_experimentos/base_comum/tokenizer/03_estender_vocabulario.py).
    - **Comentário Técnico e Adaptação:** Seguiram-se diretamente os critérios do artigo para medir o ganho de compressão marginal até o ponto de inflexão (*elbow*), estabilizando o vocabulário em **`67.212`** (`STJ-IRIS`) e **`67.030`** (`BERTimbau`) — gerando reduções reais de `-10,54%` tokens no NER, `-9,59%` na Segmentação e `+5,15 pp` em textos `>512` na Classificação.

<br>

### 2.2 Deduplicação Estrutural e Controle de Redundância (`06_deduplicacao_tfidf_template.py`)

13. **Lee, K., Ippolito, D., Nystrom, A., Zhang, C., Eck, D., Callison-Burch, C., & Carlini, N. (2022).** *Deduplicating Training Data Makes Language Models Better*. *Proc. of ACL*, pp. 8424–8445 · & **Hernandez, D., et al. (2022).** *Scaling Laws and Interpretability of Learning from Repeated Data*. *arXiv:2205.10487*.
    - **Aderência:** `Seguido à risca`
    - **Uso no TCC:** Justificativa teórica e limiar de corte `< 500k` docs em `M2` ([`02_deduplicacao_drain_tfidf_e_invariancia_tvd.md`](m2_retokenizacao_dataset/02_deduplicacao_drain_tfidf_e_invariancia_tvd.md)) e teto por template em `M4` ([`misturador_tapt.py`](../../experimentos/m4_tapt/tapt_classificacao/workspace/novos_experimentos/classificacao/tapt/misturador_tapt.py)).
    - **Comentário Técnico e Adaptação:** Evitou a memorização severa de despachos-carimbo e certidões repetitivas do PJe, reduzindo o corpus de adaptação para **`455.953` documentos únicos** (`~56%` de corte) e elevando o `IEOT` de `0,6619` para `0,7242`.

14. **Broder, A. Z. (1997).** *On the Resemblance and Containment of Documents (`MinHash / LSH`)*. *Proc. of Compression and Complexity of Sequences*, IEEE, pp. 21–29.
    - **Aderência:** `Referência de ablação / substituída`
    - **Uso no TCC:** Previsto no memorial inicial como filtro genérico de quase-duplicatas ([`00_memoria_arquitetural.md`](00_memoria_arquitetural.md)) e substituído em `M2` pela arquitetura `Drain + TF-IDF` ([`02_deduplicacao_drain_tfidf_e_invariancia_tvd.md`](m2_retokenizacao_dataset/02_deduplicacao_drain_tfidf_e_invariancia_tvd.md)).
    - **Comentário Técnico e Adaptação:** `MinHash LSH` sobre *shingles* arbitrários é ideal para web scraping aberto, mas documentos do PJe são gerados a partir de minutas/templates rígidos variando apenas em nomes, datas, CPFs e números de benefício; por isso, um extrator de templates (`Drain`) somado a cosseno `TF-IDF` atingiu maior precisão estrutural sem descartar sentenças raras.

15. **He, P., Zhu, J., Zheng, Z., & Lyu, M. R. (2017).** *Drain: An Online Log Parsing Approach with Fixed Depth Tree*. *Proc. of IEEE ICWS*, pp. 33–40.
    - **Aderência:** `Adaptado ao domínio / hardware`
    - **Uso no TCC:** Deduplicação estrutural em [`06_deduplicacao_tfidf_template.py`](../../experimentos/m2_dataset/dataset_creator/workspace/novos_experimentos/base_comum/dataset_creator/06_deduplicacao_tfidf_template.py) e geração de templates MD5 para Classificação/TAPT ([`prepara_template_classificador.py`](../../experimentos/m5_classificacao/preparacao/workspace/novos_experimentos/classificacao/prepara_template_classificador.py)).
    - **Comentário Técnico e Adaptação:** O conceito de árvore de profundidade fixa e mascaramento de tokens variáveis do algoritmo *Drain* (originalmente projetado para logs de servidores) foi transportado para peças processuais eletrônicas, separando o esqueleto redacional constante das entidades de caso (CPF, NB, datas, nomes) e permitindo agrupar variantes por `template_md5`.

16. **Salton, G., & Buckley, C. (1988).** *Term-Weighting Approaches in Automatic Text Retrieval (`TF-IDF`)*. *Information Processing & Management*, 24(5), pp. 513–523.
    - **Aderência:** `Adaptado ao domínio / hardware`
    - **Uso no TCC:** Poda intra-template em [`06_deduplicacao_tfidf_template.py`](../../experimentos/m2_dataset/dataset_creator/workspace/novos_experimentos/base_comum/dataset_creator/06_deduplicacao_tfidf_template.py) e métrica `cosseno_tfidf` na avaliação de sumarização ([`05_comparar_resumos.py`](../../experimentos/m5_resumo/destilacao/workspace/novos_experimentos/resumo/destilacao/05_comparar_resumos.py)).
    - **Comentário Técnico e Adaptação:** Aplicado em dois papéis: (a) detectar quase-duplicatas residuais dentro do mesmo grupo estrutural; e (b) medir preservação lexical ponderada por raridade terminológica nos resumos da `M5`.

<br>

### 2.3 Profiling Estatístico, Invariância (`TVD`) e Curriculum Learning

17. **Guiraud, P. (1954).** *Les Caractères Statistiques du Vocabulaire*. Paris: Presses Universitaires de France · & **Heaps, H. S. (1978).** *Information Retrieval: Computational and Theoretical Aspects*. Academic Press.
    - **Aderência:** `Adaptado ao domínio / hardware`
    - **Uso no TCC:** Cálculo do índice de riqueza lexical ($R = V / \sqrt{N}$) com projeção sublinear baseada na Lei de Heaps (parametrização $\beta_H = 0,52$ escolhida neste projeto) em [`03_profiling_corpus.py`](../../experimentos/m2_dataset/dataset_creator/workspace/novos_experimentos/base_comum/dataset_creator/03_profiling_corpus.py) e ordenação de representantes por `template_md5` no `M4` ([`misturador_tapt.py`](../../experimentos/m4_tapt/tapt_classificacao/workspace/novos_experimentos/classificacao/tapt/misturador_tapt.py)).
    - **Comentário Técnico e Adaptação:** Enquanto a forma funcional $V \propto N^{\beta}$ advém de Heaps (1978) e a razão $V/\sqrt{N}$ de Guiraud (1954), o expoente $\beta_H = 0,52$ é parametrização própria deste pipeline. O índice integrou o escore composto de complexidade textual para ordenar o *curriculum* do DAPT (`8,657` pré → `9,739` pós-deduplicação) e garantiu no TAPT que, ao impor o teto de 10 exemplos por MD5, fossem retidos os exemplares lexicalmente mais ricos.

18. **Bengio, Y., Louradour, J., Collobert, R., & Weston, J. (2009).** *Curriculum Learning*. *Proc. of ICML*, pp. 41–48 · & **Soviany, P., Ionescu, R. T., Rota, P., & Sebe, N. (2022).** *Curriculum Learning: A Survey*. *IJCV*, 130, pp. 1526–1565.
    - **Aderência:** `Estendido autoralmente`
    - **Uso no TCC:** Ordenação determinística na Época 1 do DAPT (`bucket_000` → `bucket_007` sem *shuffle*, [`dapt_bert/nucleo.py`](../../experimentos/m3_dapt/dapt_bert/workspace/novos_experimentos/base_comum/dapt_bert/nucleo.py)) e currículo suave por quartis de perplexidade (`Q1 → Q4`) na Classificação (`M5`, [`ordenador_buckets_cls.py`](../../experimentos/m5_classificacao/tipo_fino/workspace/novos_experimentos/classificacao/tipo_fino/ordenador_buckets_cls.py)).
    - **Comentário Técnico e Adaptação:** Estendeu o princípio *easy-to-hard* em duas implementações distintas: no DAPT, via mistura progressiva de complexidade estrutural na Época 1 liberada com *shuffle* completo na Época 2; na Classificação, usando a perplexidade (`PPL`) medida pelo `modelo_tapt_stj` em `121.735` templates para expor o classificador primeiro aos blocos `Q1`–`Q3` e finalizar a Época 1 no bloco `Q4` mais difícil.

19. **Distância de Variação Total (`TVD` — Total Variation Distance):** $\mathrm{TVD}(P, Q) = \frac{1}{2}\sum_{k} |P(k) - Q(k)|$.
    - **Aderência:** `Seguido à risca`
    - **Uso no TCC:** Controle de fidelidade estratificada nas subamostras e distribuição dos *shards* em [`subamostrar_massa_fiel.py`](../../experimentos/m2_dataset/dataset_creator/workspace/novos_experimentos/base_comum/dataset_creator/subamostrar_massa_fiel.py) e [`_motor_buckets_dataset.py`](../../experimentos/m2_dataset/dataset_creator/workspace/novos_experimentos/base_comum/dataset_creator/_motor_buckets_dataset.py).
    - **Comentário Técnico e Adaptação:** Utilizada como invariante matemático rígido na geração de cada *bucket*, assegurando que todas as fatias mantivessem `TV_tipo` entre `0,00075` e `0,00093` frente à população deduplicada e zero *data leakage* por `processo_id`.

<br>

### 2.4 Geração de Buckets, Pre-Tokenização e Shards Estilo `MosaicML` + `Krell`

20. **MosaicML (2022–2024).** *MosaicML StreamingDataset (`MDS` — Mosaic Data Shard Format): Deterministic Mid-Epoch Resumability and Zero-Copy Sharded Mixing*. Documentação e Especificação Técnica (`streaming` / MosaicML) · & **Shoeybi, M., et al. (2019).** *Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism* (formato binário indexado `.bin/.idx`). *arXiv:1909.08053*.
    - **Aderência:** `Estendido autoralmente`
    - **Uso no TCC:** Arquitetura de persistência binária dos dados pré-tokenizados em `M2`, `M3` e `M5` ([`_motor_buckets_dataset.py`](../../experimentos/m2_dataset/dataset_creator/workspace/novos_experimentos/base_comum/dataset_creator/_motor_buckets_dataset.py), [`dataset_creator_bert_mlm.py`](../../experimentos/m2_dataset/dataset_creator/workspace/novos_experimentos/base_comum/dataset_creator/dataset_creator_bert_mlm.py), [`05_pre_tokenizacao_e_shards.md`](m2_retokenizacao_dataset/05_pre_tokenizacao_e_shards.md)).
    - **Comentário Técnico e Adaptação:** Nem o formato `MDS` padrão da MosaicML nem o `.bin/.idx` do Megatron-LM embutem estratificação jurídica por tipo de peça ou estágios de currículo por *shard*. O TCC inspirou-se na filosofia **zero-copy e leitura sequencial determinística por *shards*** do `MDS`/`Megatron` e construiu o formato autoral de quatro arquivos por *bucket* (`bucket_NNN.bin` via `np.memmap`, `.len`, `.spans` e `.meta.json`), embarcando nativamente invariância `TVD`, `score_dificuldade`, índice de Guiraud médio, `n_warmup` e integridade `sha256` — zerando o overhead de tokenização em CPU e sustentando `18,7k–30,3k tok/s` constantes em GPU.

21. **Krell, M. M., Kosec, M., Perez, S. P., & Fitzgibbon, A. (2021).** *Efficient Sequence Packing without Cross-Contamination: Accelerating Large Language Models without Impacting Accuracy*. *arXiv:2107.02027*.
    - **Aderência:** `Seguido à risca`
    - **Uso no TCC:** Empacotamento denso multi-documento de até `512` tokens sem atenção cruzada em `M2`/`M3` ([`dapt_bert/nucleo.py`](../../experimentos/m3_dapt/dapt_bert/workspace/novos_experimentos/base_comum/dapt_bert/nucleo.py), [`01_arquitetura_dapt_mlm_e_inicializacao_embeddings.md`](m3_dapt_fundacao/01_arquitetura_dapt_mlm_e_inicializacao_embeddings.md)).
    - **Comentário Técnico e Adaptação:** Seguido à risca através do arquivo auxiliar `.spans`: cada segmento `(a, b)` recebe uma máscara booleana de bloco independente e tem seus `position_ids` reiniciados a `0..b-a-1`, eliminando contaminação de gradiente/atenção entre documentos contíguos dentro da mesma janela de `512` tokens.

22. **Portes, J., Trott, A., Havens, S., King, D., Venigalla, A., Nadeem, M., Sardana, N., Khudia, D., & Frankle, J. (2023).** *MosaicBERT: A Bidirectional Encoder Optimized for Fast Pretraining*. *Advances in Neural Information Processing Systems (NeurIPS)*, vol. 36.
    - **Aderência:** `Adaptado ao domínio / hardware`
    - **Uso no TCC:** Máscara de atenção `4D` booleana `[B, 1, L, L]` em `SDPA` no `DAPT` (`M3`) e `TAPT` (`M4`) ([`dapt_bert/nucleo.py`](../../experimentos/m3_dapt/dapt_bert/workspace/novos_experimentos/base_comum/dapt_bert/nucleo.py#L217-L240), [`02_mudanca_doc_sentences_treino_tapt_e_impacto_cls.md`](m4_taps/02_mudanca_doc_sentences_treino_tapt_e_impacto_cls.md)).
    - **Comentário Técnico e Adaptação:** Adotou-se a ideia central de empacotamento denso sem desperdício de `[PAD]` com atenção em bloco do *MosaicBERT*, porém **sem alterar a arquitetura base** do `STJ-IRIS`/`BERTimbau` (mantendo embeddings posicionais absolutos e *head* GELU clássica no lugar de ALiBi/GLU) para garantir 100% de compatibilidade com os checkpoints pré-treinados existentes.

---

## Área 3 — DAPT: Adaptação Contínua de Domínio (`M3`)

### 3.1 Estratégia de Adaptação em Domínio Amplo e Controle de Esquecimento

23. **Gururangan, S., Marasović, A., Swayamdipta, S., Lo, K., Beltagy, I., Downey, D., & Smith, N. A. (2020).** *Don't Stop Pretraining: Adapt Language Models to Domains and Tasks*. *Proc. of ACL*, pp. 8342–8360.
    - **Aderência:** `Seguido à risca`
    - **Uso no TCC:** Paradigma central de dois estágios `DAPT → TAPT` em `M3` e `M4` ([`treinar_dapt_bert.py`](../../experimentos/m3_dapt/dapt_bert/workspace/novos_experimentos/base_comum/dapt_bert/treinar_dapt_bert.py), [`relatorio.md`](m3_dapt_fundacao/relatorio.md)).
    - **Comentário Técnico e Adaptação:** O DAPT foi treinado sobre o *superset* não-rotulado deduplicado do PJe-TRF3 (`1.407.677` janelas por época; `1,365B` tokens úteis acumulados nas `2` épocas do `modelo_stj`) e congelado como artefato fundacional imutável antes de qualquer especialização em tarefas.

24. **Chronopoulou, A., Peters, M. E., & Dodge, J. (2022).** *Efficient Hierarchical Domain Adaptation for Pretrained Language Models*. *Proc. of NAACL*, pp. 1336–1351.
    - **Aderência:** `Adaptado ao domínio / hardware`
    - **Uso no TCC:** Justificativa da cascata hierárquica de 4 níveis (`BERT → BERTimbau → STJ-IRIS → DAPT TRF3`) ([`00_memoria_arquitetural.md`](00_memoria_arquitetural.md)).
    - **Comentário Técnico e Adaptação:** Sustenta a adição sequencial de especialização de domínio em níveis cada vez mais específicos sem treinar do zero.

25. **McCloskey, M., & Cohen, N. J. (1989).** *Catastrophic Interference in Connectionist Networks*. *Psychology of Learning and Motivation*, 24, pp. 109–165 · & **Kirkpatrick, J., et al. (2017).** *Overcoming Catastrophic Forgetting in Neural Networks (`EWC`)*. *PNAS*, 114(13), pp. 3521–3526.
    - **Aderência:** `Adaptado ao domínio / hardware`
    - **Uso no TCC:** Política anti-esquecimento catastrófico em `M3` e `M4` ([`00_memoria_arquitetural.md`](00_memoria_arquitetural.md)).
    - **Comentário Técnico e Adaptação:** Em lugar de computar matrizes de informação de Fisher por passo (*EWC* explícito), controlou-se o esquecimento catastrófico por três travas operacionais: warmup linear (`1.000` passos no DAPT; `148` no TAPT), decaimento cosseno suave com `lr` moderado (`2,5e-5` e `1,0e-5`) e isolamento de ramos a partir de um DAPT congelado.

26. **Loshchilov, I., & Hutter, F. (2019).** *Decoupled Weight Decay Regularization (`AdamW`)*. *Proc. of ICLR*.
    - **Aderência:** `Seguido à risca`
    - **Uso no TCC:** Otimizador padrão (`adamw_torch_fused`, `weight_decay=0,01`, *scheduler* `cosine`) em DAPT, TAPT e Fine-Tuning (`M3`–`M5`).
    - **Comentário Técnico e Adaptação:** Executado via kernels fundidos CUDA (`adamw_torch_fused`) para maximizar vazão de memória na `L40`, `L40S` e `RTX 5060 Ti`.

<br>

### 3.2 Inicialização dos Embeddings Expandidos (`10_transferir_embeddings.py`, `dapt_bert/nucleo.py`)

27. **Tai, W., Kung, H. T., Dong, X. L., Comiter, M., & Kuo, C.-F. (2020).** *exBERT: Extending Pre-trained Models with Domain-specific Vocabulary Under Constrained Training Resources*. *Findings of EMNLP*, pp. 1433–1439 · **Hewitt, J. (2021).** *Initializing New Word Embeddings from Pretrained Vocabulary*. Stanford NLP Note · & **Minixhofer, B., Paischer, F., & Rekabsaz, N. (2022).** *WECHSEL: Effective Initialization of Subword Embeddings for Cross-lingual Transfer of Monolingual Language Models*. *Proc. of NAACL*, pp. 3992–4006.
    - **Aderência:** `Adaptado ao domínio / hardware`
    - **Uso no TCC:** Inicialização dos `37.418` (`STJ-IRIS`) e `37.236` (`BERTimbau`) novos tokens antes do DAPT em [`10_transferir_embeddings.py`](../../experimentos/m2_vocabulario/tokenizer/workspace/novos_experimentos/base_comum/tokenizer/10_transferir_embeddings.py) e [`dapt_bert/nucleo.py`](../../experimentos/m3_dapt/dapt_bert/workspace/novos_experimentos/base_comum/dapt_bert/nucleo.py) ([`01_arquitetura_dapt_mlm_e_inicializacao_embeddings.md`](m3_dapt_fundacao/01_arquitetura_dapt_mlm_e_inicializacao_embeddings.md)).
    - **Comentário Técnico e Adaptação:** Cada novo termo do domínio previdenciário/TRF3 foi decomposto pelo tokenizador pai e inicializado exatamente com a **média semântica dos vetores de suas subpalavras constituintes** (*mean-of-subwords*); na minoria dos termos sem decomposição suportada, aplicou-se a média global da matriz com ruído gaussiano na variância original. Isso permitiu estabilidade imediata desde a Época 1 sem congelar o restante do encoder como no *exBERT* original.

<br>

### 3.3 Ablação Parameter-Efficient no Pré-Treino (`ReLoRA`)

28. **Lialin, V., Deshpande, V., Yao, X., & Rumshisky, A. (2023).** *ReLoRA: High-Rank Training Through Low-Rank Updates*. *arXiv:2307.05695* / *ICLR 2024*.
    - **Aderência:** `Referência de ablação / substituída`
    - **Uso no TCC:** Ablação negativa em `M3` ([`02_comparativo_modelos_dinamica_2_epocas_e_efetividade.md`](m3_dapt_fundacao/02_comparativo_modelos_dinamica_2_epocas_e_efetividade.md)).
    - **Comentário Técnico e Adaptação:** Testado como alternativa de pré-treino contínuo econômico; consumiu ~`40 GB` de VRAM, não convergiu para perda MLM útil e degradou os pesos do encoder base, confirmando a superioridade do **Full MLM em `bf16` + *gradient checkpointing*** (`~19,77 GiB` em `20,22 h`).

---

## Área 4 — TAPT: Task-Adaptive Pretraining (`M4`)

### 4.1 Curadoria com Template Agressivo e Mistura Long-Tail (`misturador_tapt.py`)

29. **Carlini, N., Ippolito, D., Jagielski, M., Lee, K., Tramèr, F., & Zhang, C. (2023).** *Quantifying Memorization Across Neural Language Models*. *Proc. of ICLR*.
    - **Aderência:** `Adaptado ao domínio / hardware`
    - **Uso no TCC:** Uso do **template agressivo** (obfuscação de entidades nomeadas, CPFs, datas e valores) combinado ao teto `max_docs_por_md5 = 10` ordenado por Guiraud em [`misturador_tapt.py`](../../experimentos/m4_tapt/tapt_classificacao/workspace/novos_experimentos/classificacao/tapt/misturador_tapt.py) e [`prepara_template_classificador.py`](../../experimentos/m5_classificacao/preparacao/workspace/novos_experimentos/classificacao/prepara_template_classificador.py) ([`01_curadoria_template_agressivo_e_mistura_tapt.md`](m4_taps/01_curadoria_template_agressivo_e_mistura_tapt.md)).
    - **Comentário Técnico e Adaptação:** Removeu `33.798` clones estruturais do pool de TAPT, impedindo que a adaptação de tarefa decorasse strings nominais de partes/processos e direcionando o MLM exclusivamente para a estrutura sintático-decisória das `76` classes.

30. **Conneau, A., & Lample, G. (2019).** *Cross-lingual Language Model Pretraining (`XLM`)*. *Advances in Neural Information Processing Systems (NeurIPS)*, 32 · & **Arivazhagan, N., et al. (2019).** *Massively Multilingual Neural Machine Translation in the Wild: Findings and Challenges*. *arXiv:1907.05019*.
    - **Aderência:** `Seguido à risca`
    - **Uso no TCC:** Amostragem suavizada por temperatura ($\alpha = 0,5$, probabilidade proporcional a $p_c^{\alpha}$) no balanceamento das `76` classes e `19` classes raras de [`misturador_tapt.py`](../../experimentos/m4_tapt/tapt_classificacao/workspace/novos_experimentos/classificacao/tapt/misturador_tapt.py).
    - **Comentário Técnico e Adaptação:** Aplicada diretamente a formulação de suavização exponencial por classe para elevar a presença da cauda longa jurídica nos `50.000` documentos do `modelo_tapt_stj`, reduzindo a perplexidade de validação de `2,1831` para `1,9735` em `83,38 min` na `RTX 5060 Ti`.

<br>

### 4.2 Mudança de Packing (`doc_sentences` + Cabeça-Cauda) e Dispensa Seletiva de TAPT

31. **Sun, C., Qiu, X., Xu, Y., & Huang, X. (2019).** *How to Fine-Tune BERT for Text Classification?* *Proc. of CCL*, LNCS vol. 11856, Springer, pp. 194–206.
    - **Aderência:** `Seguido à risca`
    - **Uso no TCC:** Estratégia de truncamento **Cabeça-Cauda (`Head+Tail`)** em documentos `>512` tokens no TAPT (`M4`, [`dataset_creator_mlm.py`](../../experimentos/m4_tapt/tapt_classificacao/workspace/novos_experimentos/classificacao/tapt/dataset_creator_mlm.py)) e na Classificação (`M5`, [`03_finetune_tipo_fino.py`](../../experimentos/m5_classificacao/tipo_fino/workspace/novos_experimentos/classificacao/tipo_fino/03_finetune_tipo_fino.py)), além de **LLRD** descrito na Seção 5.3.
    - **Comentário Técnico e Adaptação:** Preserva simultaneamente o cabeçalho/premissas iniciais e a parte dispositiva/conclusiva final da peça processual, essencial em acórdãos e sentenças longas onde o dispositivo reside no terço final.

32. **Adaptação do Collator `4D` para `doc_sentences` (`CollatorMlBlocos`) e Dispensa Empírica de TAPT em NER/Segmentação (`M4`):**
    - **Aderência:** `Adaptado ao domínio / hardware`
    - **Uso no TCC:** [`02_mudanca_doc_sentences_treino_tapt_e_impacto_cls.md`](m4_taps/02_mudanca_doc_sentences_treino_tapt_e_impacto_cls.md) · [`03_dispensa_tapt_ner_segmentacao_e_matriz_ramos.md`](m4_taps/03_dispensa_tapt_ner_segmentacao_e_matriz_ramos.md).
    - **Comentário Técnico e Adaptação:** Ao migrar para `doc_sentences` (alinhando o TAPT ao exato regime de entrada da Classificação), adaptou-se `CollatorMlBlocos` passando `spans = [[0, comp]]` na máscara `4D` `[B, 1, L, L]` (bloqueando atenção em `[PAD]`). Conforme evidência empírica documentada em `M4`, o TAPT foi **dispensado para NER e Segmentação** por dois motivos complementares: saturação já obtida pelo DAPT em nível de tokens/fronteiras e o risco de o template agressivo descaracterizar entidades nominais e marcas literais de início/fim de documento.

---

## Área 5 — Fine-Tuning Especializado dos 4 Micro-Modelos (`M5`)

### 5.1 NER — Reconhecimento de Entidades Nomeadas (`06_treinar_avaliar_ner_bioes.py`)

33. **Luz de Araujo, P. H., de Campos, T. E., de Oliveira, R. R. R., Stauffer, M., Couto, S., & Bermejo, P. (2018).** *LeNER-Br: A Dataset for Named Entity Recognition in Brazilian Legal Text*. *Proc. of PROPOR*, LNCS vol. 11113, Springer, pp. 440–445.
    - **Aderência:** `Referência de ablação / adaptada`
    - **Uso no TCC:** Fase inicial zero-shot ([`01_zeroshot_lener.py`](../../experimentos/m5_ner/zeroshot/workspace/novos_experimentos/ner/zeroshot/01_zeroshot_lener.py)) acumulada com o arquivo binário `Base64` (`data-polo`) do PJe + validação por regex para geração de rótulos (`M5.0`) e baseline ablativo `NER-10`/`NER-11` ([`03_analise_profunda_ner_finetune_ablacoes_e_smokes.md`](m5_finetune_testes/03_analise_profunda_ner_finetune_ablacoes_e_smokes.md)).
    - **Comentário Técnico e Adaptação:** Enquanto o *LeNER-Br* adota 6 categorias genéricas (`PESSOA`, `JURISPRUDENCIA`, `LEGISLACAO` etc.) no domínio de tribunais estaduais/superiores, o TCC precisava distinguir **papéis processuais no PJe** (`POLO_ATIVO`, `POLO_PASSIVO`, `ADVOGADO`, `MAGISTRADO`, etc.), razão pela qual o *LeNER* funcionou como decalque inicial e baseline comparativo frente aos `40` rótulos `BIOES` supervisionados (`Strict Micro-F1 = 0,9499` no `ner_stjiris`).

34. **Ratinov, L., & Roth, D. (2009).** *Design Challenges and Misconceptions in Named Entity Recognition (`BILOU/BIOES`)*. *Proc. of CoNLL*, pp. 147–155.
    - **Aderência:** `Seguido à risca`
    - **Uso no TCC:** Esquema de anotação em `40` tags `BIOES` (`Begin`, `Inside`, `Outside`, `End`, `Single`) em [`01_reorganizar_bioes_cnj20.py`](../../experimentos/m5_ner/finetune/workspace/novos_experimentos/ner/finetune/01_reorganizar_bioes_cnj20.py) e [`06_treinar_avaliar_ner_bioes.py`](../../experimentos/m5_ner/finetune/workspace/novos_experimentos/ner/finetune/06_treinar_avaliar_ner_bioes.py).
    - **Comentário Técnico e Adaptação:** A distinção explícita de fronteiras finais (`E-`) e entidades unitárias (`S-`) melhorou a demarcação exata de spans frente ao padrão `BIO` simples.

35. **Viterbi, A. (1967).** *Error Bounds for Convolutional Codes and an Asymptotically Optimum Decoding Algorithm*. *IEEE Transactions on Information Theory*, 13(2), pp. 260–269.
    - **Aderência:** `Adaptado ao domínio / hardware`
    - **Uso no TCC:** Decodificação restrita pós-emissão em inferência no NER ([`06_treinar_avaliar_ner_bioes.py`](../../experimentos/m5_ner/finetune/workspace/novos_experimentos/ner/finetune/06_treinar_avaliar_ner_bioes.py)).
    - **Comentário Técnico e Adaptação:** Aplicado sobre as *log-probabilities* da cabeça linear do encoder na inferência (sem o custo de treinar matriz de transição CRF em tempo de *backpropagation*), zerando **`100%` das transições gramaticalmente inválidas** `BIOES` (ex.: `20.649 → 0` no smoke, `5.207 → 0` no `ner_stjiris` Full).

36. **Tjong Kim Sang, E. F., & De Meulder, F. (2003).** *Introduction to the CoNLL-2003 Shared Task: Language-Independent Named Entity Recognition* · & **Nakayama, H. (2018).** *seqeval: A Python Framework for Sequence Labeling Evaluation*.
    - **Aderência:** `Seguido à risca`
    - **Uso no TCC:** Protocolo de avaliação estrita por entidade inteira (`strict_micro_f1`, `strict_macro_f1`) e parcial (`08_avaliar_spans.py` — [`03_analise_profunda_ner_finetune_ablacoes_e_smokes.md`](m5_finetune_testes/03_analise_profunda_ner_finetune_ablacoes_e_smokes.md)).
    - **Comentário Técnico e Adaptação:** Toda comparação de ablação do NER exige acerto exato tanto de fronteira (`start`, `end`) quanto de tipo processual.

<br>

### 5.2 Segmentação Estrutural 3-Estados + Viterbi Monotônico (`05_treinar_avaliar_segmentacao.py`)

37. **Viterbi, A. (1967) — Extensão Autoral: *Sequence Labeling Monotônico de 3 Estados ($0 \to 1 \to 2$)*:**
    - **Aderência:** `Estendido autoralmente`
    - **Uso no TCC:** Motor completo de segmentação de peças em [`05_treinar_avaliar_segmentacao.py`](../../experimentos/m5_segmentacao/finetune/workspace/novos_experimentos/segmentacao/finetune/05_treinar_avaliar_segmentacao.py) e [`02_gerar_buckets_segmentacao.py`](../../experimentos/m5_segmentacao/dataset_cnj20/workspace/novos_experimentos/segmentacao/dataset_segmentacao_cnj20/02_gerar_buckets_segmentacao.py) ([`04_analise_profunda_segmentacao_viterbi_buckets_e_ablacoes.md`](m5_finetune_testes/04_analise_profunda_segmentacao_viterbi_buckets_e_ablacoes.md)).
    - **Comentário Técnico e Adaptação:** Diferentemente do Viterbi clássico em CRF irrestrito ou de rótulos `BIOES`, o TCC desenvolveu uma programação dinâmica $O(T)$ com **restrição estrutural monotônica estrita** sobre os 3 macro-estados do documento (`0: CABECALHO`, `1: CORPO`, `2: ASSINATURA`), permitindo apenas transições $\{0\to 0,\; 0\to 1,\; 1\to 1,\; 1\to 2,\; 2\to 2\}$, aliada à **reconciliação triangular** das médias ponderadas nas sobreposições de janelas e reacerto de *buckets* `v1 → v2` com `shift_weight`. Resultado medido em `25.002` documentos de teste: **`287 → 0` violações monotônicas** no `seg_stjiris` e **`IoU Macro = 0,998824`**.

38. **Malik, V., Sanjay, R., Guha, S. K., Hazarika, A., Nigam, S. K., Bhattacharya, A., & Modi, A. (2022).** *Semantic Segmentation of Legal Documents via Rhetorical Roles*. *Proc. of NLLP Workshop (EMNLP)*.
    - **Aderência:** `Adaptado ao domínio / hardware`
    - **Uso no TCC:** Referencial conceitual contrastado em [`04_analise_profunda_segmentacao_viterbi_buckets_e_ablacoes.md`](m5_finetune_testes/04_analise_profunda_segmentacao_viterbi_buckets_e_ablacoes.md).
    - **Comentário Técnico e Adaptação:** Enquanto a segmentação retórica clássica busca múltiplos papéis discursivos não-monotônicos (Fatos, Argumentos, Ratio, Decisão) em nível de sentença, a porta `M5.4 → M6` exige delimitação monotônica determinística por *offset* de caractere (`CABECALHO` / `CORPO` / `ASSINATURA`) livre de ruído HTML para alimentar a Classificação e o Resumo.

<br>

### 5.3 Classificação Tipo Fino — 60 Classes (`03_finetune_tipo_fino.py`, `RTX 5060 Ti`)

39. **Howard, J., & Ruder, S. (2018).** *Universal Language Model Fine-tuning for Text Classification (`ULMFiT`)*. *Proc. of ACL*, pp. 328–339 · & **Sun, C., et al. (2019).** *How to Fine-Tune BERT for Text Classification?* (LLRD).
    - **Aderência:** `Seguido à risca`
    - **Uso no TCC:** *Layer-wise Learning Rate Decay* (`llrd = 0,95`) + cabeça de classificação com taxa `5×` superior (`lr = 2e-5`, `lr_cabeca = 1e-4`) em [`03_finetune_tipo_fino.py`](../../experimentos/m5_classificacao/tipo_fino/workspace/novos_experimentos/classificacao/tipo_fino/03_finetune_tipo_fino.py).
    - **Comentário Técnico e Adaptação:** Garante adaptação ágil da camada de projeção `60`-vias enquanto preserva de forma gradual o conhecimento semântico-jurídico das camadas inferiores do `modelo_tapt_stj`.

40. **Szegedy, C., Vanhoucke, V., Ioffe, S., Shlens, J., & Wojna, Z. (2016).** *Rethinking the Inception Architecture for Computer Vision* (`Label Smoothing`) · & **Müller, R., Kornblith, S., & Hinton, G. E. (2019).** *When Does Label Smoothing Help?* *Advances in Neural Information Processing Systems (NeurIPS)*, 32.
    - **Aderência:** `Seguido à risca`
    - **Uso no TCC:** `label_smoothing = 0,05` no treino de `60` classes com rótulos prospectados via LLM ([`03_finetune_tipo_fino.py`](../../experimentos/m5_classificacao/tipo_fino/workspace/novos_experimentos/classificacao/tipo_fino/03_finetune_tipo_fino.py)).
    - **Comentário Técnico e Adaptação:** Impede o colapso de confiança (*overconfidence*) em rótulos fronteiriços da taxonomia v1 e melhora a calibração probabilística (`ECE = 0,0327`).

41. **Menon, A. K., Jayasumana, S., Rawat, A. S., Jain, H., Veit, A., & Kumar, S. (2021).** *Long-Tail Learning via Logit Adjustment*. *Proc. of ICLR*.
    - **Aderência:** `Seguido à risca`
    - **Uso no TCC:** Etapa de pós-calibração `logit_adjustment` ($\tau^*$) sobre logits de validação/teste em [`03_finetune_tipo_fino.py`](../../experimentos/m5_classificacao/tipo_fino/workspace/novos_experimentos/classificacao/tipo_fino/03_finetune_tipo_fino.py) e [`06_analise_profunda_classificacao_ppl_tapt_e_60_classes.md`](m5_finetune_testes/06_analise_profunda_classificacao_ppl_tapt_e_60_classes.md).
    - **Comentário Técnico e Adaptação:** Aplicado em modo *post-hoc* ($f_y(x) - \tau \log \pi_y$) para compensar o desbalanceamento natural entre tipos processuais frequentes (despachos/atos ordinatórios) e a cauda longa das 60 classes.

42. **Yoran, O., Wolfson, T., Bogin, B., Katz, U., Deutch, D., & Berant, J. (2023).** *Answering Questions by Meta-Reasoning over Multiple Chains of Thought (`MCR`)*. *Proc. of EMNLP*.
    - **Aderência:** `Referência de ablação / substituída` *(distinguida explicitamente)*
    - **Uso no TCC:** Desambiguação conceitual registrada em [`00_memoria_arquitetural.md`](00_memoria_arquitetural.md).
    - **Comentário Técnico e Adaptação:** O acrônimo `MCR` presente nos memoriais iniciais designa a camada de classificação contrastiva/hierárquica em nível de texto estruturado e **não** adota a amostragem de cadeias de pensamento generativas sem *offset* auditável proposta por Yoran et al.

<br>

### 5.4 Resumo Abstrativo — `Qwen3.5-4B` / `maritaca-ai/S5-nano`, LoRA BF16 e GGUF (`03_treinar_avaliar_s5_nano.py`)

43. **Hinton, G., Vinyals, O., & Dean, J. (2015).** *Distilling the Knowledge in a Neural Network*. *arXiv:1503.02531* · & **Kim, Y., & Rush, A. M. (2016).** *Sequence-Level Knowledge Distillation*. *Proc. of EMNLP*, pp. 1317–1327.
    - **Aderência:** `Seguido à risca`
    - **Uso no TCC:** Destilação **Professor–Aluno *black-box*** em regime fechado (`DeepSeek → S5-nano` sobre `30.000` pares) em [`03_treinar_avaliar_s5_nano.py`](../../experimentos/m5_resumo/destilacao/workspace/novos_experimentos/resumo/destilacao/03_treinar_avaliar_s5_nano.py) ([`05_analise_profunda_resumo_destilacao_lora_fusao_e_gguf.md`](m5_finetune_testes/05_analise_profunda_resumo_destilacao_lora_fusao_e_gguf.md)).
    - **Comentário Técnico e Adaptação:** Como a API do professor *DeepSeek* não fornece distribuição completa de *logits* nem gradientes, aplicou-se exatamente a **Sequence-Level Knowledge Distillation** de Kim & Rush (2016): minimizar a entropia cruzada causal sobre sequências-alvo completas geradas deterministicamente pelo professor sob contrato rígido de parágrafo único e fidedignidade fática.

44. **Yang, S., Kautz, J., & Hatamizadeh, A. (2025).** *Gated Delta Networks: Improving Mamba2 with Delta Rule (`Gated DeltaNet`)*. *Proc. of ICLR 2025* · & **Alibaba Qwen Team / Maritaca AI (2025–2026).** *Qwen3.5-4B Hybrid Architecture (`S5-nano`: 24 Gated DeltaNet + 8 Full Attention Layers)*.
    - **Aderência:** `Seguido à risca` *(como arquitetura base do modelo aluno)*
    - **Uso no TCC:** Modelo causal `maritaca-ai/S5-nano` (`4.205.751.296` parâmetros, `vocab = 248.320`, janela `4.096` no treino) em [`03_treinar_avaliar_s5_nano.py`](../../experimentos/m5_resumo/destilacao/workspace/novos_experimentos/resumo/destilacao/03_treinar_avaliar_s5_nano.py).
    - **Comentário Técnico e Adaptação:** Por ser uma arquitetura híbrida linear-quadrática (`full_attention_interval = 4`) radicalmente distinta dos encoders `BERT`, demandou mapeamento específico de alvos LoRA cobrindo tanto projeções clássicas (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`) quanto projeções recorrentes lineares da DeltaNet (`in_proj_qkv`, `in_proj_z`, `in_proj_a`, `in_proj_b`, `out_proj`), congelando os parâmetros de visão na CPU (`visao_params_cpu = 0`).

45. **Hu, E. J., Shen, Y., Wallis, P., Allen-Zhu, Z., Li, Y., Wang, S., Wang, L., & Chen, W. (2022).** *LoRA: Low-Rank Adaptation of Large Language Models*. *Proc. of ICLR*.
    - **Aderência:** `Seguido à risca`
    - **Uso no TCC:** Treino `res_03_s5_lora_bf16_30k` (`r=32`, `alpha=64`, `dropout=0,05`, `248` projeções = `64.929.792` parâmetros ou `1,54%`) e fusão algébrica `res_03_s5_fundido_bf16` (`W' = W + (\alpha/r)BA`).
    - **Comentário Técnico e Adaptação:** Executado nativamente em **`BF16` sem quantização dos pesos base** na `L40S`, permitindo fusão sem perda de quantização-desquantização e preservando explicitamente `tie_word_embeddings = true` (`4,21B` parâmetros totais em `7,834 GiB`).

46. **Chen, T., Xu, B., Zhang, C., & Guestrin, C. (2016).** *Training Deep Nets with Sublinear Memory Cost (`Gradient Checkpointing`)*. *arXiv:1604.06174*.
    - **Aderência:** `Seguido à risca`
    - **Uso no TCC:** Desbloqueio do `batch=4` na `NVIDIA L40S` (`res_03_smoke_fast_b4_gc` e `res_03_s5_lora_bf16_30k`) após falha OOM de `res_03_smoke_fast_b4`.
    - **Comentário Técnico e Adaptação:** Reduziu a duração prevista de `~60,0 h` (`batch=2`) para **`16,29 h` reais** (`2,98×` de aceleração no smoke, economizando `~43,7 h` de GPU dentro dos `38,32 GiB` alocados).

47. **Dettmers, T., Pagnoni, A., Holtzman, A., & Zettlemoyer, L. (2023).** *QLoRA: Efficient Finetuning of Quantized LLMs*. *NeurIPS* · **Liu, S.-Y., et al. (2024).** *DoRA: Weight-Decomposed Low-Rank Adaptation*. *ICML* · & **Zhang, J., Zhao, Y., Saleh, M., & Liu, P. J. (2020).** *PEGASUS: Pre-training with Extracted Gap-sentences for Abstractive Summarization*. *ICML*.
    - **Aderência:** `Referência de ablação / substituída`
    - **Uso no TCC:** `PEGASUS` constava na proposta inicial (`docs/proposta.pdf` / IEEE 1) e nas ablações de arquiteturas encoder-decoder (`T5`/`PEGASUS`/`Qwen 1.5B–3B` em [`prata/`](../../experimentos/m5_resumo/prata/workspace/novos_experimentos/resumo/prata/02_finetune_qwen_1_5b.py)); `QLoRA`/`DoRA` constam no planejamento de alternativa para `RTX 5060 Ti 16 GB` ([`00_memoria_arquitetural.md`](00_memoria_arquitetural.md)).
    - **Comentário Técnico e Adaptação:** Com a disponibilização da `L40S 48 GB` e o salto para o modelo híbrido brasileiro `S5-nano` (`Qwen3.5-4B`), substituiu-se `PEGASUS` e dispensou-se `QLoRA` durante o treino (adotando LoRA `BF16` puro), deslocando a quantização para o pós-treino em `GGUF Q4_K_M`.

48. **Gerganov, G., & Comunidade `llama.cpp` (2023–2025).** *GGUF v3 Binary Model Format & K-Quants Mixed Precision (`Q4_K_M`)*.
    - **Aderência:** `Seguido à risca`
    - **Uso no TCC:** Exportação final de produção em `s5-nano-pje-resumo-Q4_K_M.gguf` (`378` tensores, `42` entradas KV) — [`05_analise_profunda_resumo_destilacao_lora_fusao_e_gguf.md`](m5_finetune_testes/05_analise_profunda_resumo_destilacao_lora_fusao_e_gguf.md).
    - **Comentário Técnico e Adaptação:** Comprimiu o modelo fundido de `7,846 GiB` (`GGUF BF16`) para **`2,553 GiB`** (`32,54%` = compressão de **`3,073×`**), viabilizando *serving* local em M6 (`44.298` documentos, `0` vazios, `0` `<think>`, `383` [`0,86%`] sem pontuação terminal). As métricas pareadas de qualidade (`N=2.500`, `ROUGE-L = 0,6866` e `89,54%` de dispositivo) foram aferidas sobre o modelo `BF16`, restando a suíte pareada direta em `Q4_K_M` como verificação complementar.

49. **Lin, C.-Y. (2004).** *ROUGE: A Package for Automatic Evaluation of Summaries*. *ACL Workshop on Text Summarization Branches Out*, pp. 74–81.
    - **Aderência:** `Adaptado ao domínio / hardware`
    - **Uso no TCC:** Métrica primária `ROUGE-1/2/L` combinada a métricas jurídicas autorais em [`05_comparar_resumos.py`](../../experimentos/m5_resumo/destilacao/workspace/novos_experimentos/resumo/destilacao/05_comparar_resumos.py).
    - **Comentário Técnico e Adaptação:** Como o `ROUGE` puro não detecta inversão de resultado jurídico (ex.: trocar *"procedente"* por *"improcedente"* mantendo alto overlap lexical) nem alucinação de valores/datas, foi estendido com **Acurácia/F1 de Dispositivo Jurídico** (`89,54%` / `0,9042`), **Ancoragem Numérica** (`98,97%`) e **Taxa de Alucinação Numérica** (`1,59%`).

---

## Área 6 — Avaliação Estatística, Calibração e Orquestração de Contexto (`M5–M6`)

### 6.1 Calibração Probabilística e Inferência Estatística Pareada

50. **Guo, C., Pleiss, G., Sun, Y., & Weinberger, K. Q. (2017).** *On Calibration of Modern Neural Networks (`ECE`)*. *Proc. of ICML*, pp. 1321–1330 · & **Brier, G. W. (1950).** *Verification of Forecasts Expressed in Terms of Probability (`Brier Score`)*. *Monthly Weather Review*, 78(1), pp. 1–3.
    - **Aderência:** `Seguido à risca`
    - **Uso no TCC:** Módulo padronizado [`telemetria/avaliacao.py`](../../experimentos/m2_dataset/dataset_creator/workspace/novos_experimentos/base_comum/telemetria/avaliacao.py) e relatórios de NER (`ECE = 0,0028`), Segmentação (`ECE = 0,00044`) e Classificação (`ECE = 0,0327`).
    - **Comentário Técnico e Adaptação:** Fundamenta a confiabilidade dos limiares de decisão e dos diagramas de confiabilidade em todo o `M5`.

51. **McNemar, Q. (1947).** *Note on the Sampling Error of the Difference Between Correlated Proportions or Percentages*. *Psychometrika*, 12(2), pp. 153–157 · & **Efron, B. (1979).** *Bootstrap Methods: Another Look at the Jackknife*. *The Annals of Statistics*, 7(1), pp. 1–26.
    - **Aderência:** `Seguido à risca`
    - **Uso no TCC:** Teste pareado de McNemar em Segmentação/Classificação ([`m5_finetune_testes/relatorio.md`](m5_finetune_testes/relatorio.md)) e *bootstrap* pareado de `2.500` documentos em [`05_comparar_resumos.py`](../../experimentos/m5_resumo/destilacao/workspace/novos_experimentos/resumo/destilacao/05_comparar_resumos.py) (`IC 95%`, $p < 10^{-4}$ no ganho $\Delta\text{ROUGE-L} = +0,4192$ e $\Delta\text{Disp. Acc} = +66,54\text{ pp}$ vs. piso extrativo).
    - **Comentário Técnico e Adaptação:** Assegura rigor inferencial nas conclusões comparativas entre modelos e ablações sobre exatamente os mesmos documentos de teste.

<br>

### 6.2 Orquestração de Contexto em M6 e Motivação Institucional

52. **Liu, N. F., Lin, K., Hewitt, J., Paranjape, A., Bevilacqua, M., Petroni, F., & Liang, P. (2023).** *Lost in the Middle: How Language Models Use Long Contexts*. *Transactions of the Association for Computational Linguistics (TACL)*, 12, pp. 157–173.
    - **Aderência:** `Adaptado ao domínio / hardware` *(delimitado ao escopo futuro pós-M6)*
    - **Uso no TCC:** Fundamentação do projeto futuro de **micro-RAG diferencial** consumidor do JSON estruturado de `M6` ([`00_memoria_arquitetural.md`](00_memoria_arquitetural.md), [`m6_orquestracao_artefato/relatorio.md`](m6_orquestracao_artefato/relatorio.md)).
    - **Comentário Técnico e Adaptação:** Embasou o descarte de *prompts* monolíticos contendo dezenas de peças brutas do processo; no ciclo futuro pós-TCC, o módulo diferencial injetará apenas o estado estruturado da peça imediatamente anterior ($t-1$) ao lado da peça atual ($t$).

53. **Conselho Nacional de Justiça (CNJ) (2024).** *Relatório Justiça em Números 2024* · **Monteiro, J. C. S., & Zanchettin, C. (2025).** *Domain-Adaptive Pre-training and Transfer Learning for Brazilian Legal Documents*. *Artificial Intelligence and Law* · & **Souza, S. R. S., et al. (2024/2026).** *Document Classification and Named Entity Recognition in Legal Texts Using Deep Learning Architectures*. *Applied Soft Computing*, vol. 154, 1113xx.
    - **Aderência:** `Referência de ablação / substituída` *(referências de contexto e trabalhos correlatos)*
    - **Uso no TCC:** Contextualização do gargalo processual brasileiro e estado da arte de NLP jurídico nacional em `docs/relatorio_incremental_2_ieee.tex` (a fonte ficou no repositório de laboratório).
    - **Comentário Técnico e Adaptação:** Fornecem a base quantitativa institucional e o comparativo acadêmico para a arquitetura de micro-modelos adotada neste TCC.

---

## Índice Bibliográfico Consolidado (Ordem Alfabética)

1. Arivazhagan, N., et al. (2019). *Massively Multilingual Neural Machine Translation in the Wild: Findings and Challenges*. arXiv:1907.05019.
2. Bengio, Y., Louradour, J., Collobert, R., & Weston, J. (2009). *Curriculum Learning*. ICML.
3. Brier, G. W. (1950). *Verification of Forecasts Expressed in Terms of Probability*. Monthly Weather Review, 78(1).
4. Broder, A. Z. (1997). *On the Resemblance and Containment of Documents*. Compression and Complexity of Sequences (IEEE).
5. Carlini, N., et al. (2023). *Quantifying Memorization Across Neural Language Models*. ICLR.
6. Chalkidis, I., Fergadiotis, M., Malakasiotis, P., Aletras, N., & Androutsopoulos, I. (2020). *LEGAL-BERT: The Muppets Straight Out of Law School*. Findings of EMNLP.
7. Chen, T., Xu, B., Zhang, C., & Guestrin, C. (2016). *Training Deep Nets with Sublinear Memory Cost*. arXiv:1604.06174.
8. Chronopoulou, A., Peters, M. E., & Dodge, J. (2022). *Efficient Hierarchical Domain Adaptation for Pretrained Language Models*. NAACL.
9. Cockburn, A. (2005). *Hexagonal Architecture (Ports and Adapters)*.
10. Conneau, A., & Lample, G. (2019). *Cross-lingual Language Model Pretraining*. NeurIPS.
11. Conneau, A., et al. (2020). *Unsupervised Cross-lingual Representation Learning at Scale (XLM-R)*. ACL.
12. Conselho Nacional de Justiça — CNJ (2024). *Relatório Justiça em Números 2024*. Brasília.
13. Dettmers, T., Pagnoni, A., Holtzman, A., & Zettlemoyer, L. (2023). *QLoRA: Efficient Finetuning of Quantized LLMs*. NeurIPS.
14. Devlin, J., Chang, M.-W., Lee, K., & Toutanova, K. (2019). *BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding*. NAACL-HLT.
15. Efron, B. (1979). *Bootstrap Methods: Another Look at the Jackknife*. The Annals of Statistics, 7(1).
16. Evans, E. (2003). *Domain-Driven Design: Tackling Complexity in the Heart of Software*. Addison-Wesley.
17. Gerganov, G., & `llama.cpp` Contributors (2023–2025). *GGUF v3 Specification & K-Quants (`Q4_K_M`)*.
18. Guiraud, P. (1954). *Les Caractères Statistiques du Vocabulaire*. PUF.
19. Guo, C., Pleiss, G., Sun, Y., & Weinberger, K. Q. (2017). *On Calibration of Modern Neural Networks*. ICML.
20. Gururangan, S., et al. (2020). *Don't Stop Pretraining: Adapt Language Models to Domains and Tasks*. ACL.
21. He, P., Zhu, J., Zheng, Z., & Lyu, M. R. (2017). *Drain: An Online Log Parsing Approach with Fixed Depth Tree*. IEEE ICWS.
22. Heaps, H. S. (1978). *Information Retrieval: Computational and Theoretical Aspects*. Academic Press.
23. Hernandez, D., et al. (2022). *Scaling Laws and Interpretability of Learning from Repeated Data*. arXiv:2205.10487.
24. Hewitt, J. (2021). *Initializing New Word Embeddings from Pretrained Vocabulary*. Stanford NLP.
25. Hinton, G., Vinyals, O., & Dean, J. (2015). *Distilling the Knowledge in a Neural Network*. arXiv:1503.02531.
26. Howard, J., & Ruder, S. (2018). *Universal Language Model Fine-tuning for Text Classification (ULMFiT)*. ACL.
27. Hu, E. J., et al. (2022). *LoRA: Low-Rank Adaptation of Large Language Models*. ICLR.
28. Kim, Y., & Rush, A. M. (2016). *Sequence-Level Knowledge Distillation*. EMNLP.
29. Kirkpatrick, J., et al. (2017). *Overcoming Catastrophic Forgetting in Neural Networks*. PNAS, 114(13).
30. Krell, M. M., Kosec, M., Perez, S. P., & Fitzgibbon, A. (2021). *Efficient Sequence Packing without Cross-Contamination*. arXiv:2107.02027.
31. Lee, K., et al. (2022). *Deduplicating Training Data Makes Language Models Better*. ACL.
32. Lialin, V., Deshpande, V., Yao, X., & Rumshisky, A. (2023). *ReLoRA: High-Rank Training Through Low-Rank Updates*. ICLR 2024.
33. Lin, C.-Y. (2004). *ROUGE: A Package for Automatic Evaluation of Summaries*. ACL Workshop.
34. Liu, N. F., et al. (2023). *Lost in the Middle: How Language Models Use Long Contexts*. TACL, 12.
35. Liu, S.-Y., et al. (2024). *DoRA: Weight-Decomposed Low-Rank Adaptation*. ICML.
36. Liu, Y., et al. (2019). *RoBERTa: A Robustly Optimized BERT Pretraining Approach*. arXiv:1907.11692.
37. Loshchilov, I., & Hutter, F. (2019). *Decoupled Weight Decay Regularization (AdamW)*. ICLR.
38. Luz de Araujo, P. H., et al. (2018). *LeNER-Br: A Dataset for Named Entity Recognition in Brazilian Legal Text*. PROPOR.
39. Malik, V., et al. (2022). *Semantic Segmentation of Legal Documents via Rhetorical Roles*. NLLP / EMNLP.
40. McCloskey, M., & Cohen, N. J. (1989). *Catastrophic Interference in Connectionist Networks*. Psychology of Learning and Motivation, 24.
41. McNemar, Q. (1947). *Note on the Sampling Error of the Difference Between Correlated Proportions or Percentages*. Psychometrika, 12(2).
42. Menon, A. K., et al. (2021). *Long-Tail Learning via Logit Adjustment*. ICLR.
43. Minixhofer, B., Paischer, F., & Rekabsaz, N. (2022). *WECHSEL: Effective Initialization of Subword Embeddings*. NAACL.
44. Monteiro, J. C. S., & Zanchettin, C. (2025). *Domain-Adaptive Pre-training and Transfer Learning for Brazilian Legal Documents*. Artificial Intelligence and Law.
45. MosaicML (2022–2024). *MosaicML StreamingDataset (`MDS` — Mosaic Data Shard Format)*.
46. Müller, R., Kornblith, S., & Hinton, G. E. (2019). *When Does Label Smoothing Help?* NeurIPS, 32.
47. Nakayama, H. (2018). *seqeval: A Python Framework for Sequence Labeling Evaluation*.
48. Park, G., & van der Aalst, W. M. P. (2020). *Action-Oriented Process Mining*. ICPM Workshops.
49. Portes, J., et al. (2023). *MosaicBERT: A Bidirectional Encoder Optimized for Fast Pretraining*. NeurIPS, 36.
50. Ratinov, L., & Roth, D. (2009). *Design Challenges and Misconceptions in Named Entity Recognition*. CoNLL.
51. Rust, P., et al. (2021). *How Good is Your Tokenizer? On the Monolingual Performance of Multilingual Language Models*. ACL.
52. Salton, G., & Buckley, C. (1988). *Term-Weighting Approaches in Automatic Text Retrieval*. IPM, 24(5).
53. Schuster, M., & Nakajima, K. (2012). *Japanese and Korean Voice Search (WordPiece)* · & Wu, Y., et al. (2016). *Google's NMT System*.
54. Sennrich, R., Haddow, B., & Birch, A. (2016). *Neural Machine Translation of Rare Words with Subword Units (BPE)*. ACL.
55. Shoeybi, M., et al. (2019). *Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism*. arXiv:1909.08053.
56. Souza, F., Nogueira, R., & Lotufo, R. (2020). *BERTimbau: Pretrained BERT Models for Brazilian Portuguese*. BRACIS.
57. Souza, S. R. S., et al. (2024/2026). *Document Classification and Named Entity Recognition in Legal Texts Using Deep Learning Architectures*. Applied Soft Computing, 154.
58. Soviany, P., Ionescu, R. T., Rota, P., & Sebe, N. (2022). *Curriculum Learning: A Survey*. IJCV, 130.
59. Superior Tribunal de Justiça — STJ (2024). *Projeto IRIS: Modelos de Linguagem Jurídicos*.
60. Sun, C., Qiu, X., Xu, Y., & Huang, X. (2019). *How to Fine-Tune BERT for Text Classification?* CCL.
61. Szegedy, C., et al. (2016). *Rethinking the Inception Architecture for Computer Vision (Label Smoothing)*. CVPR.
62. Tai, W., et al. (2020). *exBERT: Extending Pre-trained Models with Domain-specific Vocabulary*. Findings of EMNLP.
63. Tjong Kim Sang, E. F., & De Meulder, F. (2003). *Introduction to the CoNLL-2003 Shared Task*. CoNLL.
64. van der Aalst, W. M. P. (2016). *Process Mining: Data Science in Action*. Springer.
65. Vaswani, A., et al. (2017). *Attention Is All You Need*. NeurIPS, 30.
66. Viterbi, A. (1967). *Error Bounds for Convolutional Codes and an Asymptotically Optimum Decoding Algorithm*. IEEE Trans. Inf. Theory, 13(2).
67. Yang, S., Kautz, J., & Hatamizadeh, A. (2025). *Gated Delta Networks: Improving Mamba2 with Delta Rule*. ICLR 2025.
68. Yoran, O., et al. (2023). *Answering Questions by Meta-Reasoning over Multiple Chains of Thought (MCR)*. EMNLP.
69. Zago, R. M., & Pedotti, L. A. S. (2024). *BERTugues: A Novel BERT Transformer Model Pre-trained for Brazilian Portuguese*. Semina.
70. Zhang, J., Zhao, Y., Saleh, M., & Liu, P. J. (2020). *PEGASUS: Pre-training with Extracted Gap-sentences for Abstractive Summarization*. ICML.
