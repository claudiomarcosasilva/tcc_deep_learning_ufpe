# Memória arquitetural

Adaptação do memorial de planejamento de **25 de novembro de 2026** para o repositório. Esta página registra o **desenho arquitetural de partida** e sua fundamentação teórica; o que foi efetivamente executado, ajustado ou dispensado até o fechamento de **2026-12-09** consta em [00_estado.md](00_estado.md) e nos relatórios de **M1 a M6**. A bibliografia está no final. Números do acervo estão em [00_estado.md](00_estado.md) e nos relatórios de M1 e M2.

## Reconciliação: Desenho Inicial (25/11) → Execução Efetiva (M2–M6)

| Frente | Desenho inicial (25/11) | Execução efetiva fechada (M2–M6) |
|---|---|---|
| **Deduplicação (`M2`)** | Hash exato + MinHash LSH (`< 500k`) | **Template Masking (estilo Drain) + TF-IDF intra-classe** (`1.041.566 → 455.953` docs; `139` tipos preservados; `8` *shards* `np.memmap`). |
| **TAPT (`M4`)** | Ramos sequencial, contrastivo e funcionais | **TAPT MLM dedicado à classificação** (`modelo_tapt_stj`, `50.000` corpos, `83,4 min`); formalmente dispensado para NER e Segmentação (treinados sobre texto completo). |
| **Classificação (`M5`)** | Camada MCR sobre TAPT contrastivo | **DAPT + TAPT + currículo por PPL + LLRD + *label smoothing*** em `stjiris_tapt` (`60` classes; F1-Macro `0,8115`; `+5,15 pp` em peças `>512` tokens). |
| **Resumo (`M5`)** | Qwen + QLoRA/DoRA/KiLoRA focado em ementa | Destilação **DeepSeek-V4-Flash → S5-nano (`4,21B`, LoRA BF16 `r=32`)** focada no **dispositivo decisório** (`ROUGE-L 0,6866` em BF16), exportada em **GGUF `Q4_K_M`** (`2,55 GiB`). |
| **Orquestração / Gêmeo (`M6`)** | Micro-RAG diferencial (`t` vs. `t-1`) no mesmo ciclo | **Artefato JSON consolidado + triagem** entregues (`44.298` processos, `1,02%` abstenção); **Micro-RAG diferencial, grafos e gêmeo digital** deslocados para o ciclo seguinte. |

## Inflexão

O eixo deixa de ser o encadeamento inferencial cedo e passa a ser preparação, adaptação hierárquica e especialização progressiva. SUPE e TOC permanecem nomeados e fora da ordem crítica. A camada MCR nasce só no fine-tuning da classificação, depois que o DAPT e o TAPT contrastivo já separaram o espaço.

Quatro objetivos estruturam o ciclo:

1. Alinhar o espaço vetorial ao domínio antes do fine-tuning, para a tarefa final convergir com menos passo.
2. Expor o modelo ao corpus processual de modo que invariantes de fluxo e desvios de controle possam ser auditados.
3. Tratar cada micromodelo como contexto delimitado, no sentido de Evans (2003) e de portas e adaptadores (Cockburn, 2005). A porta de saída é o artefato estruturado. A porta de entrada do resumo é o corpo já segmentado.
4. Encerrar este ciclo no artefato diferencial. A malha de simulação do gêmeo de processo consome esse artefato em trabalho futuro.

## Cascata de herança

Cada nível herda o anterior e estreita a distribuição. O backbone deste ciclo é essa cascata. O treino do zero fica fora.

| Nível | Marco | O que a camada absorve | Fonte |
|---|---|---|---|
| 1 | BERT | Sintaxe, atenção bidirecional, MLM | Devlin et al., 2019 |
| 2 | BERTimbau | Morfologia e semântica do português brasileiro | Souza, Nogueira e Lotufo, 2020 |
| 3 | STJ-Iris, família Legal-BERT em português | Jargão, fórmula forense, norma, argumento de tribunal | Chalkidis et al., 2020 |
| 4 | PJe TRF3 previdenciário | Rito eletrônico, laudo, PPP, CNIS, incapacidade, aposentadoria, padrão local de decisão | Gururangan et al., 2020; Chronopoulou et al., 2022 |

XLM-R (Conneau et al., 2020) entra como critério de representação robusta diante de variação terminológica, latinismo e heterogeneidade de entrada. Os pesos de partida continuam os do STJ-Iris.

A especialização em camadas aumenta a densidade local e estreita a generalização aberta. O esquecimento catastrófico está em Kirkpatrick et al. (2017) e em McCloskey e Cohen (1989). O controle deste perfil tem três peças: taxa com aquecimento linear e decaimento cosseno; um único artefato pós-DAPT congelado; TAPTs leves em ramos isolados, para uma tarefa não reescrever o peso compartilhado das outras.

## Vocabulário

O WordPiece cased de BERTimbau e STJ-Iris fragmenta sigla, número de benefício, artigo e termo técnico. A expansão cria um endereço atômico e preserva caixa: INSS, CNIS, RMI, DIB e DER permanecem distintos da palavra comum.

Token novo que o tokenizador antigo partia em subpalavras nasce na média desses vetores (Tai et al., 2020; Hewitt, 2021; Minixhofer et al., 2022). Termo sem subpalavra de apoio nasce na média da matriz, com perturbação gaussiana na escala da variância original. Entra quem passa de um limiar de frequência medido no corpus de adaptação. A fertilidade é tokens divididos por palavras, antes e depois. A adição para no cotovelo, quando a compressão marginal estabiliza e a matriz `|V| × d_model` ainda cabe na placa. No aquecimento, a porção antiga da matriz fica intacta ou recebe taxa menor. Tokenizer de uma família não entra no encoder de outra.

Rust et al. (2021) justificam medir o tokenizador no domínio. Essa medição, no acervo deste TCC, já está fechada em M2.

## Deduplicação e mistura

Duplicata exata e quase-duplicata fazem o modelo memorizar despacho padrão, certidão automática e carimbo (Lee et al., 2022; Hernandez et al., 2022). O filtro pedido é hash exato mais MinHash LSH. O teto da massa de DAPT é 500 mil documentos únicos e relevantes. O teto não é cota para apagar sentença, acórdão ou laudo raro: a peça repetida sai; a peça rara fica. O acervo bruto passa de um milhão. A massa de treino nova é o subconjunto denso, abaixo desse teto.

A mistura reamostra ato ordinatório, despacho e certidão para que não sufoquem sentença, laudo e acórdão. Curriculum learning ordena a época por complexidade estrutural, extensão e densidade semântica (Bengio et al., 2009; Soviany et al., 2022). Primeiro a mistura fica balanceada. Depois a ordem da época vai do estruturalmente simples ao denso. Corpo com menos de 40 caracteres não entra. O piso de 200 caracteres, que descartaria certidão cujo corpo útil fica perto de 190, não se aplica aqui.

Na execução fechada de M2 ([m2_retokenizacao_dataset/relatorio.md](m2_retokenizacao_dataset/relatorio.md)), em lugar de *MinHash LSH*, adotou-se remoção estrutural por **Template Masking (estilo Drain) + TF-IDF intra-classe**, reduzindo `1.041.566` para **`455.953` documentos** (`< 500k`), com `curriculum` (Guiraud, Heaps com $\beta_H = 0,52$, $P_i$, $I_d$) e *packing* em `8` *shards* `np.memmap`. A receita preliminar de `888.301` textos (`BC-05`) permanece como linha de base pré-deduplicação.

## Dois estágios

DAPT é adaptação de domínio no sentido de Gururangan et al. (2020): o superset do domínio, não só o subconjunto que já tem rótulo de tarefa. Uma época piloto precede qualquer passe longo. O entregável é um checkpoint imutável, ponto único dos ramos seguintes.

Cada TAPT nasce desse artefato, em pasta e checkpoint próprios. É a segunda etapa de Gururangan: subconjunto estreito da tarefa, sem reabrir o DAPT.

| Ramo | Massa | O que aprende |
|---|---|---|
| Sequencial | 10% a 15% do corpus deduplicado, só cadeias de atos do mesmo processo | Transição de fase, causalidade temporal, continuidade |
| Contrastivo | Pares e conjuntos de peças morfologicamente próximas e juridicamente distintas, e o inverso | Fronteira fina de tipo e de estado |
| Funcionais | Fatias curtas de extração e de síntese | NER e resumo, sem mexer no peso dos outros ramos |

O TAPT sequencial é a fatia formada por sequências. Tarefa que não precise de TAPT próprio faz o fine-tuning direto no artefato DAPT.

## Fine-tuning e orquestração

NER senta no ramo funcional de extração, ou no DAPT se esse TAPT ainda não existir. O rótulo é papel do PJe, com offset de caractere. O zero-shot jurídico acha menção e erra o papel; a cabeça nova é o conserto. Segmentação em texto plano é a porta que o NER e o resumo leem: cabeçalho, corpo e assinatura, sem as marcas de seção dentro do texto de treino.

Classificação senta no TAPT contrastivo. A camada MCR nasce só aqui. Nos memoriais, MCR é classificação hierárquica e multi-contexto, com representação contrastiva. É distinta do Multi-Chain Reasoning de Yoran et al. (2023), que amostra cadeias de pensamento e não produz offset auditável.

Resumo senta no ramo de síntese. O alvo continua a ementa ou o tópico de síntese já presente na peça. O modelo generativo deste perfil é o Qwen, polido por adaptação de baixo posto nas camadas finais. QLoRA é a técnica com referência e com cabimento na RTX 5060 Ti (Dettmers et al., 2023). DoRA é a alternativa nomeada (Liu et al., 2024). KiLoRA está no memorial sem paper preso.

O documento entra nos três motores em paralelo. As três saídas alimentam um micro-RAG que consulta só a fase imediatamente anterior. O retorno é o delta: o que entrou, o que deixou de valer, qual controle foi satisfeito ou violado, qual transição de estado ocorreu. RAG monolítico sobre o histórico bruto fica de fora. Contexto longo perde informação no meio (Liu et al., 2023).

O processo real cruza quatro domínios no mesmo fluxo: jurídico-processual, médico-pericial, administrativo-previdenciário e controle interno (van der Aalst, 2016; Park e van der Aalst, 2020). Isso abre um DAPT no PJe previdenciário e um campo no artefato dizendo qual domínio o delta toca.

## Artefato do que mudou

| Campo | Origem |
|---|---|
| Processo, documento, fase atual | M1 |
| Tipo e estado | Classificador, camada MCR |
| Seções em texto plano, com offsets | Segmentador |
| Entidades com start, end e rótulo | NER |
| Síntese do conteúdo decisório ou fático | Sumarizador |
| Fase anterior consultada | Micro-RAG |
| Delta: informação nova, controle, transição | Micro-RAG |
| Linhagem: corpus, semente, DAPT pai, TAPT, motor | Manifesto do marco |

## Referências

- Bengio, Louradour, Collobert e Weston (2009). Curriculum Learning. ICML.
- Chalkidis, Fergadiotis, Malakasiotis, Aletras e Androutsopoulos (2020). LEGAL-BERT. Findings of EMNLP.
- Chronopoulou, Peters e Dodge (2022). Efficient Hierarchical Domain Adaptation. NAACL.
- Cockburn (2005). Hexagonal Architecture (Ports and Adapters).
- Conneau et al. (2020). Unsupervised Cross-lingual Representation Learning at Scale. ACL.
- Dettmers, Pagnoni, Holtzman e Zettlemoyer (2023). QLoRA. NeurIPS.
- Devlin, Chang, Lee e Toutanova (2019). BERT. NAACL-HLT.
- Evans (2003). Domain-Driven Design. Addison-Wesley.
- Gururangan et al. (2020). Don't Stop Pretraining. ACL.
- Hernandez et al. (2022). Scaling Laws and Interpretability of Learning from Repeated Data. arXiv:2205.10487.
- Hewitt (2021). Initializing New Word Embeddings. Stanford NLP.
- Kirkpatrick et al. (2017). Overcoming catastrophic forgetting. PNAS.
- Lee et al. (2022). Deduplicating Training Data Makes Language Models Better. ACL.
- Liu, N. F. et al. (2023). Lost in the Middle. TACL.
- Liu, S. Y. et al. (2024). DoRA. ICML.
- McCloskey e Cohen (1989). Catastrophic interference in connectionist networks.
- Minixhofer, Paischer e Rekabsaz (2022). WECHSEL. NAACL.
- Park e van der Aalst (2020). Action-Oriented Process Mining. ICPM Workshops.
- Rust et al. (2021). How Good is Your Tokenizer? ACL.
- Souza, Nogueira e Lotufo (2020). BERTimbau. BRACIS.
- Soviany, Ionescu, Rota e Sebe (2022). Curriculum Learning: A Survey. IJCV.
- Tai et al. (2020). exBERT. Findings of EMNLP.
- van der Aalst (2016). Process Mining. Springer.
- Krell et al. (2021) e Portes et al. (2023) sustentam o sequence packing já medido no Draft 4.
