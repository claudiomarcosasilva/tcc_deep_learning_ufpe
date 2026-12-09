# Relatório Final Consolidado — TCC PJe-TRF3 (00 → M1..M6 → Anexos)

Este volume único reúne integralmente todas as **72 páginas** da entrega final do projeto PJe-TRF3, organizadas na sequência cronológica e arquitetural dos marcos (**Abertura `00` $\to$ `M1` $\to$ `M2` $\to$ `M3` $\to$ `M4` $\to$ `M5` $\to$ `M6`**) e encerradas com a **Base Metodológica Unificada**, as **Estatísticas e Telemetria Geral de Treino** e os **Links de Download e Cadernos Colab**.

> [!NOTE]
> **Nota de Alinhamento Metodológico e Governança (Revisão 2026-12-09):**
> 1. **Massas M2 (`dapt_mlm_*` vs. `corpus_dapt/*`):** as subamostragens fiéis com `139/139` tipos e `TV_tipo = 0,000403` (`150k`) residem em `dataset_creator/dapt_mlm_{250000..25000}`; pastas homônimas antigas em `adaptacao/corpus_dapt/corpus_{150000,50000,25000}` preservam o corte legado (`80`/`55`/`50` tipos).
> 2. **DAPT M3 (Proveniência, Batch e Razão `~4×`):** lote efetivo dos balanceados = `32 × 2 = 64`; `1,365B` / `1,411B` são tokens úteis acumulados em `2` épocas (`≤0,721B`/`ép.`); `trainer_state.json` grava a `eval_loss` da Época 1 (`0,5579` / `0,5361`) e `relatorio_treino.json` registra a da Época 2 (`0,5133` / `0,4940`); a razão `~4×` (`40,70 h` → `10,11–10,48 h/ép.`) compara regimes distintos sem inferência causal isolada.
> 3. **Baseline `SEG-01` (`n = 25.002`):** `CORPO ±80 = 0,3220` (`32,20%`) e `Span Exato F1 = 0,1490` (`14,90%`), definindo ganho real de `+84,46 pp` até `seg_stjiris` (`0,99363`).
> 4. **Efeito real do DAPT + Expansão Vocabular:** em Segmentação e NER há **empate estatístico no teto** contra `29,8k` com ganho de eficiência (`-8,77%` a `-9,63%` de tempo) e liderança em `dedup`/`0 chars`; na Classificação sob corte rígido de `512` tokens há ganho qualitativo direto (`+0,64 pp` global; `+5,15 pp` em peças `>512`).
> 5. **Rótulos *Silver* e Modelo Quantizado:** os rótulos derivam de pipelines determinísticos/destilados (*silver*) sem auditoria humana estratificada em escala; na sumarização, o benchmark pareado `RES-05` (`N = 2.500`, `ROUGE-L = 0,6866`) foi medido em `BF16`, enquanto o servidor `Q4_K_M` (`2,55 GiB`) foi auditado operacionalmente em M6 (`44.298` docs, `0` vazios, `383` [`0,86%`] sem pontuação final), permanecendo o re-teste `N = 2.500` em `Q4_K_M` como verificação complementar.
> 6. **Fronteira M6:** `6,72 GiB` representa a pegada em disco do stack (`3` encoders FP16 `< 3 GB` em GPU local + `Q4_K_M` via HTTP); **micro-RAG diferencial ($t$ vs. $t-1$)** e **gêmeo digital** integram o projeto futuro consumidor deste JSON.

## Sumário Geral

| Parte | Escopo | Páginas Incluídas |
| :--- | :--- | :---: |
| [Parte 0 — Documentos de Abertura e Controle](#parte-0-documentos-de-abertura-e-controle) | Raiz | `6` |
| [Parte 1 — M1: Captação, Ingestão e Diagnóstico](#parte-1-m1-captação-ingestão-e-diagnóstico) | m1_captacao_ingestao | `9` |
| [Parte 2 — M2: Retokenização, Deduplicação, Shards e Tratamento de Dados](#parte-2-m2-retokenização-deduplicação-shards-e-tratamento-de-dados) | m2_retokenizacao_dataset | `16` |
| [Parte 3 — M3: DAPT e Artefato Fundação](#parte-3-m3-dapt-e-artefato-fundação) | m3_dapt_fundacao | `9` |
| [Parte 4 — M4: TAPTs Isolados e Dispensas Formais](#parte-4-m4-tapts-isolados-e-dispensas-formais) | m4_taps | `9` |
| [Parte 5 — M5: Fine-Tuning Especializado, Proêmio de Rótulos e Comparativos](#parte-5-m5-fine-tuning-especializado-proêmio-de-rótulos-e-comparativos) | m5_finetune_testes | `14` |
| [Parte 6 — M6: Orquestração dos 4 Micro-Modelos e Artefato Final](#parte-6-m6-orquestração-dos-4-micro-modelos-e-artefato-final) | m6_orquestracao_artefato | `6` |
| [Parte 7 — Base Metodológica, Telemetria de Treino e Links de Download](#parte-7-base-metodológica-telemetria-de-treino-e-links-de-download) | Raiz | `3` |

---


## Parte 0 — Documentos de Abertura e Controle


> **Documento original:** [`00_indice.md`](00_indice.md)

### Entrega final por milestonas

Base da consolidação que fecha o ciclo incremental IEEE. O diário até 17 de novembro de 2026 permanece em `docs/relatorios_tcc_entregas/` (a fonte ficou no repositório de laboratório). Os pontos experimentais permanecem no repositório de laboratório (`docs/experimentos/`). Esta pasta cruza o que já foi medido com o memorial de 25 de novembro de 2026.

Snapshot desta montagem: **2026-12-09 (Revisão Auditada)**.

#### Síntese

Os relatórios IEEE fecham a engenharia do acervo. O memorial de 25 de novembro redireciona o que ainda pode ser treinado: cascata BERT → BERTimbau → STJ-Iris → DAPT previdenciário do PJe TRF3, massa densa abaixo de 500 mil documentos, um artefato DAPT congelado, TAPTs em ramos isolados e, no fim, o artefato do que mudou. O gêmeo de processo fica para a tese seguinte.

| Marco                      | Estado  | Relatório                                                                      |
| -------------------------- | ------- | ------------------------------------------------------------------------------ |
| [M1 Captação e ingestão](m1_captacao_ingestao/relatorio.md)     | **Fechado** | [m1_captacao_ingestao/relatorio.md](m1_captacao_ingestao/relatorio.md)         |
| [M2 Retokenização e dataset](m2_retokenizacao_dataset/relatorio.md) | **Fechado** *(2026-12-07)* | [m2_retokenizacao_dataset/relatorio.md](m2_retokenizacao_dataset/relatorio.md) |
| [M3 DAPT e artefato fundação](m3_dapt_fundacao/relatorio.md) | **Fechado** *(2026-12-07)* | [m3_dapt_fundacao/relatorio.md](m3_dapt_fundacao/relatorio.md) |
| [M4 TAPTs isolados](m4_taps/relatorio.md) | **Concluído (CLS) + Dispensas** *(2026-12-07)* | [m4_taps/relatorio.md](m4_taps/relatorio.md) |
| [M5 Fine-tuning e bateria](m5_finetune_testes/relatorio.md) | **Fechado** *(2026-12-07)* | [m5_finetune_testes/relatorio.md](m5_finetune_testes/relatorio.md) |
| [M6 Orquestração e artefato final](m6_orquestracao_artefato/relatorio.md) | **Fechado (Escopo TCC)** *(2026-12-07)* | [m6_orquestracao_artefato/relatorio.md](m6_orquestracao_artefato/relatorio.md) |

A massa depois da deduplicação e as subamostras estão em [tratamento_dados/00_indice.md](tratamento_dados/00_indice.md), e o quadro único de entregas está em [00_estado.md](00_estado.md).

#### Arquivos da raiz

| Arquivo                                                  | Uso                                                                  |
| -------------------------------------------------------- | -------------------------------------------------------------------- |
| [00_protocolo.md](00_protocolo.md)                       | Regras de governança, atualização e critérios de gate entre marcos   |
| [00_mapa_ieee.md](00_mapa_ieee.md)                       | Evolução agosto → Draft 4 e o deslocamento de 25/11                  |
| [00_memoria_arquitetural.md](00_memoria_arquitetural.md) | Cascata, vocabulário, deduplicação, DAPT/TAPT e fronteira no delta   |
| [00_matriz_riscos.md](00_matriz_riscos.md)               | Risco, controle e estado no repositório                              |
| [00_estado.md](00_estado.md)                             | Uma linha por marco                                                  |
| [estatisticas_treino.md](estatisticas_treino.md)         | Telemetria consolidada de treino, períodos e hardware (DAPT → Resumo)|
| [telemetria_geral.ipynb](notebooks/telemetria_geral.ipynb)| Notebook Colab autossuficiente com tabelas e gráficos de telemetria  |
| [referencias_tecnicas.md](referencias_tecnicas.md)       | Base metodológica unificada: obras, autores e adaptações por fase    |
| [links_download_cadernos.md](links_download_cadernos.md)| Links Google Drive/Colab de modelos, massa 40k e todos os cadernos   |
| [indice_materiais_colab.ipynb](notebooks/indice_materiais_colab.ipynb) | Índice Colab dos mesmos 19 arquivos, com nome de uso e download por chave |
| [relatorio_consolidado.md](relatorio_consolidado.md)    | Documento único consolidado reunindo todas as 72 páginas (00 → M1..M6 → anexos)|
| [relatorio_consolidado.pdf](relatorio_consolidado.pdf)  | Versão PDF compilada (143 págs. A4) com sumário, tabelas ajustadas e todas as 30 figuras |
| [nota_tecnica_sintetica_tcc.md](nota_tecnica_sintetica_tcc.md) | Nota de Referência Técnica Sintética (M1–M6, CPT hierárquico, contrato canônico e síntese executiva) |
| [nota_tecnica_sintetica_tcc.pdf](nota_tecnica_sintetica_tcc.pdf) | Versão PDF da Nota de Referência Técnica Sintética (13 págs. A4, 10 figuras 300 DPI e 36 referências 1:1) |
| [nota_tecnica_sintetica_tcc_imp.pdf](nota_tecnica_sintetica_tcc_imp.pdf) | Revisão: tempo de parede do DAPT sem equivalência de perda, eval Ép. 1 (`trainer_state`) + Ép. 2 (`relatorio_treino`), preenchimento de 33,8% e subamostras `dapt_mlm_*` |
| [nota_tecnica_expandida_tcc.pdf](nota_tecnica_expandida_tcc.pdf) | Versão expandida alinhada a `nota_tecnica_sintetica_tcc_imp.pdf` (16 págs. A4, matrizes numéricas M1–M6, leitura de erros, 8 figuras 300 DPI e 49 referências 1:1) |
| [relatorio_final_tcc_ieee.tex](entrega_final_ieee/relatorio_final_tcc_ieee.tex) | Artigo final de entrega no template oficial `IEEEtran` (autocontido com `IEEEtran.cls` e `figuras/`) |
| [relatorio_final_tcc_ieee.pdf](entrega_final_ieee/relatorio_final_tcc_ieee.pdf) | Versão PDF final no template `IEEEtran` (10 págs. 2 colunas, diagrama TikZ, 8 figuras 300 DPI e 43 referências 1:1) |
| [relatorio_final_tcc_imp.pdf](entrega_final_ieee/relatorio_final_tcc_imp.pdf) | Revisão do artigo, com a leitura qualitativa dos erros (abstenção, papéis fracos, resumo fiel e resumo cortado) |

Cada milestona guarda `objetivo.md`, `evidencias.md`, `gate.md`, `status.md`, `relatorio.md` e `destaques.md`.

#### Fontes

- 1º incremental: `docs/relatorio_incremental_ieee.tex` (agosto de 2026).
- 2º incremental, Draft 4: `docs/relatorio_incremental_2_ieee.tex` (17 de novembro de 2026). O arquivo `relatorio_incremental_1_ieee.tex` é a mesma entrega, com um typo. Não existe `relatorio_incremental_3_ieee.tex`.
- Diário: `docs/relatorios_tcc_entregas/`, snapshot de 17 de novembro de 2026.
- Diretrizes de perfil arquitetural e memorial de redirecionamento de 25 de novembro de 2026 adaptados em [00_memoria_arquitetural.md](00_memoria_arquitetural.md).

---

> **Documento original:** [`00_estado.md`](00_estado.md)

### Estado das milestonas

Atualizado em **2026-12-09 (Revisão Auditada)**. A coluna “medido” cita universo e artefato auditado. Detalhes e histórico em cada `status.md`.

| Marco | Estado | Medido | Pendente para o próximo gate |
| --- | --- | --- | --- |
| [M1 Captação](m1_captacao_ingestao/relatorio.md) | **Fechado** | `1.045.341` HTML e `114.175` processos (1º IEEE). `1.042.907` textos limpos (censo). `1.041.566` segmentados de `1.042.904` (`99,87%`). NER `279.323` (*silver*). Comparativo zero-shot vs. SFT fechado | Nenhum. Não recoletar |
| [M2 Massa](m2_retokenizacao_dataset/relatorio.md) | **Fechado** *(2026-12-07)* | Vocabulário cased `67.212` / `67.030`. Fertilidade `2,0566 → 1,8305` (`-10,99%`). Deduplicada: `455.953` docs (`Drain + TF-IDF`). Subamostras curriculares (`dapt_mlm_150000` com `TV_tipo = 0,000403` vs. deduplicada e `0,232547` vs. bruta, `139/139` tipos). `8` shards `np.memmap` + *schedules* `.npy` (`00_`..`05_`) | Nenhum |
| [M3 DAPT](m3_dapt_fundacao/relatorio.md) | **Fechado** *(2026-12-07)* | `modelo_stj` (`20,22 h`, `PPL` Ép. 1 `1,7470` [`trainer_state.json`] → Ép. 2 `1,6708` [`relatorio_treino.json`]) e `modelo_bert` (`20,95 h`, `PPL 1,7093 → 1,6389`) em `2` épocas (`hibrido_equilibrado` + máscara 4D MosaicBERT + Época 1 ordenada sem shuffle); controle em regime distinto `modelo_stj_desotimizado` (`BC-05`, `40,70 h`, `1` ép., `29,8k`, lote `16`). `S5-nano` DAPT abandonado | Nenhum |
| [M4 TAPs](m4_taps/relatorio.md) | **Concluído (CLS) + Dispensas (`NER`/`Seg`)** *(2026-12-07)* | `modelo_tapt_stj` (pai `modelo_stj`, `seed = 42`, `50k` selecionados via Template Agressivo `122.087` MD5s / `48.154` únicos; excluídos `17.963` processos `val+teste`; texto real `secoes.corpo` em `doc_sentences` + `cabeca_cauda`; `47.538` treino + `2.327` val; `PPL 2,1831 → 1,8857 → 1,9735` em `83,4 min` na 5060 Ti). Dispensas formais documentadas para NER e Segmentação | Apenas ramos Sequencial (`cadeias CNJ`) e Contrastivo explícito em escopo futuro (não bloqueiam M5) |
| [M5 Fine-tune](m5_finetune_testes/relatorio.md) | **Fechado** *(2026-12-07)* | Proêmios `.py` + SFT completo em teste cego disjunto: `seg_stjiris` (`Span F1 = 0,99363`, `-8,77%` tempo), `ner_stjiris` (`f1_cauda = 0,9486`, `dedup = 0,9788`, `-9,63%` tempo), `stjiris_tapt` (`F1-Macro = 0,8115`, `+5,15 pp` `>512` tok) e `s5-nano-pje-resumo` (`ROUGE-L = 0,6866`, `Ancoragem = 98,41%` [`98,97%` global], `Dispositivo = 89,54%` medidos em BF16; `GGUF Q4_K_M` `2,55 GiB` para *serving*) | Nenhum (libera M6; reavaliação `N=2.500` em `Q4_K_M` como verificação complementar) |
| [M6 Delta](m6_orquestracao_artefato/relatorio.md) | **Fechado (Escopo TCC)** *(2026-12-07)* | Orquestrador único `01_pipeline_4_modelos_pje.py` integrando os 4 campeões (`Q4_K_M` via HTTP); `run_150k/resposta.jsonl` com **`44.298` CNJ-20 válidos** (`0` erros, `~2,35 docs/s`, `403.656` ent., `450` [`1,02%`] abstenções, `383` [`0,86%`] resumos sem pontuação terminal) | Projeto futuro: micro-RAG diferencial ($t$ vs. $t-1$) e gêmeo de processo |

Infraestrutura operacional distribuída entre estações locais com GPUs dedicadas (`RTX 5060 Ti`, `NVIDIA L40` / `L40S`) para treino e orquestração em produção, e estação separada de auditoria e leitura, preservando íntegras as bases brutas originais e persistindo artefatos em `resumo_experimentos/`.

---

> **Documento original:** [`00_memoria_arquitetural.md`](00_memoria_arquitetural.md)

### Memória arquitetural

Adaptação do memorial de planejamento de **25 de novembro de 2026** para o repositório. Esta página registra o **desenho arquitetural de partida** e sua fundamentação teórica; o que foi efetivamente executado, ajustado ou dispensado até o fechamento de **2026-12-09** consta em [00_estado.md](00_estado.md) e nos relatórios de **M1 a M6**. A bibliografia está no final. Números do acervo estão em [00_estado.md](00_estado.md) e nos relatórios de M1 e M2.

#### Reconciliação: Desenho Inicial (25/11) → Execução Efetiva (M2–M6)

| Frente | Desenho inicial (25/11) | Execução efetiva fechada (M2–M6) |
|---|---|---|
| **Deduplicação (`M2`)** | Hash exato + MinHash LSH (`< 500k`) | **Template Masking (estilo Drain) + TF-IDF intra-classe** (`1.041.566 → 455.953` docs; `139` tipos preservados; `8` *shards* `np.memmap`). |
| **TAPT (`M4`)** | Ramos sequencial, contrastivo e funcionais | **TAPT MLM dedicado à classificação** (`modelo_tapt_stj`, `50.000` corpos, `83,4 min`); formalmente dispensado para NER e Segmentação (treinados sobre texto completo). |
| **Classificação (`M5`)** | Camada MCR sobre TAPT contrastivo | **DAPT + TAPT + currículo por PPL + LLRD + *label smoothing*** em `stjiris_tapt` (`60` classes; F1-Macro `0,8115`; `+5,15 pp` em peças `>512` tokens). |
| **Resumo (`M5`)** | Qwen + QLoRA/DoRA/KiLoRA focado em ementa | Destilação **DeepSeek-V4-Flash → S5-nano (`4,21B`, LoRA BF16 `r=32`)** focada no **dispositivo decisório** (`ROUGE-L 0,6866` em BF16), exportada em **GGUF `Q4_K_M`** (`2,55 GiB`). |
| **Orquestração / Gêmeo (`M6`)** | Micro-RAG diferencial (`t` vs. `t-1`) no mesmo ciclo | **Artefato JSON consolidado + triagem** entregues (`44.298` processos, `1,02%` abstenção); **Micro-RAG diferencial, grafos e gêmeo digital** deslocados para o ciclo seguinte. |

#### Inflexão

O eixo deixa de ser o encadeamento inferencial cedo e passa a ser preparação, adaptação hierárquica e especialização progressiva. SUPE e TOC permanecem nomeados e fora da ordem crítica. A camada MCR nasce só no fine-tuning da classificação, depois que o DAPT e o TAPT contrastivo já separaram o espaço.

Quatro objetivos estruturam o ciclo:

1. Alinhar o espaço vetorial ao domínio antes do fine-tuning, para a tarefa final convergir com menos passo.
2. Expor o modelo ao corpus processual de modo que invariantes de fluxo e desvios de controle possam ser auditados.
3. Tratar cada micromodelo como contexto delimitado, no sentido de Evans (2003) e de portas e adaptadores (Cockburn, 2005). A porta de saída é o artefato estruturado. A porta de entrada do resumo é o corpo já segmentado.
4. Encerrar este ciclo no artefato diferencial. A malha de simulação do gêmeo de processo consome esse artefato em trabalho futuro.

#### Cascata de herança

Cada nível herda o anterior e estreita a distribuição. O backbone deste ciclo é essa cascata. O treino do zero fica fora.

| Nível | Marco | O que a camada absorve | Fonte |
|---|---|---|---|
| 1 | BERT | Sintaxe, atenção bidirecional, MLM | Devlin et al., 2019 |
| 2 | BERTimbau | Morfologia e semântica do português brasileiro | Souza, Nogueira e Lotufo, 2020 |
| 3 | STJ-Iris, família Legal-BERT em português | Jargão, fórmula forense, norma, argumento de tribunal | Chalkidis et al., 2020 |
| 4 | PJe TRF3 previdenciário | Rito eletrônico, laudo, PPP, CNIS, incapacidade, aposentadoria, padrão local de decisão | Gururangan et al., 2020; Chronopoulou et al., 2022 |

XLM-R (Conneau et al., 2020) entra como critério de representação robusta diante de variação terminológica, latinismo e heterogeneidade de entrada. Os pesos de partida continuam os do STJ-Iris.

A especialização em camadas aumenta a densidade local e estreita a generalização aberta. O esquecimento catastrófico está em Kirkpatrick et al. (2017) e em McCloskey e Cohen (1989). O controle deste perfil tem três peças: taxa com aquecimento linear e decaimento cosseno; um único artefato pós-DAPT congelado; TAPTs leves em ramos isolados, para uma tarefa não reescrever o peso compartilhado das outras.

#### Vocabulário

O WordPiece cased de BERTimbau e STJ-Iris fragmenta sigla, número de benefício, artigo e termo técnico. A expansão cria um endereço atômico e preserva caixa: INSS, CNIS, RMI, DIB e DER permanecem distintos da palavra comum.

Token novo que o tokenizador antigo partia em subpalavras nasce na média desses vetores (Tai et al., 2020; Hewitt, 2021; Minixhofer et al., 2022). Termo sem subpalavra de apoio nasce na média da matriz, com perturbação gaussiana na escala da variância original. Entra quem passa de um limiar de frequência medido no corpus de adaptação. A fertilidade é tokens divididos por palavras, antes e depois. A adição para no cotovelo, quando a compressão marginal estabiliza e a matriz `|V| × d_model` ainda cabe na placa. No aquecimento, a porção antiga da matriz fica intacta ou recebe taxa menor. Tokenizer de uma família não entra no encoder de outra.

Rust et al. (2021) justificam medir o tokenizador no domínio. Essa medição, no acervo deste TCC, já está fechada em M2.

#### Deduplicação e mistura

Duplicata exata e quase-duplicata fazem o modelo memorizar despacho padrão, certidão automática e carimbo (Lee et al., 2022; Hernandez et al., 2022). O filtro pedido é hash exato mais MinHash LSH. O teto da massa de DAPT é 500 mil documentos únicos e relevantes. O teto não é cota para apagar sentença, acórdão ou laudo raro: a peça repetida sai; a peça rara fica. O acervo bruto passa de um milhão. A massa de treino nova é o subconjunto denso, abaixo desse teto.

A mistura reamostra ato ordinatório, despacho e certidão para que não sufoquem sentença, laudo e acórdão. Curriculum learning ordena a época por complexidade estrutural, extensão e densidade semântica (Bengio et al., 2009; Soviany et al., 2022). Primeiro a mistura fica balanceada. Depois a ordem da época vai do estruturalmente simples ao denso. Corpo com menos de 40 caracteres não entra. O piso de 200 caracteres, que descartaria certidão cujo corpo útil fica perto de 190, não se aplica aqui.

Na execução fechada de M2 ([m2_retokenizacao_dataset/relatorio.md](m2_retokenizacao_dataset/relatorio.md)), em lugar de *MinHash LSH*, adotou-se remoção estrutural por **Template Masking (estilo Drain) + TF-IDF intra-classe**, reduzindo `1.041.566` para **`455.953` documentos** (`< 500k`), com `curriculum` (Guiraud, Heaps com $\beta_H = 0,52$, $P_i$, $I_d$) e *packing* em `8` *shards* `np.memmap`. A receita preliminar de `888.301` textos (`BC-05`) permanece como linha de base pré-deduplicação.

#### Dois estágios

DAPT é adaptação de domínio no sentido de Gururangan et al. (2020): o superset do domínio, não só o subconjunto que já tem rótulo de tarefa. Uma época piloto precede qualquer passe longo. O entregável é um checkpoint imutável, ponto único dos ramos seguintes.

Cada TAPT nasce desse artefato, em pasta e checkpoint próprios. É a segunda etapa de Gururangan: subconjunto estreito da tarefa, sem reabrir o DAPT.

| Ramo | Massa | O que aprende |
|---|---|---|
| Sequencial | 10% a 15% do corpus deduplicado, só cadeias de atos do mesmo processo | Transição de fase, causalidade temporal, continuidade |
| Contrastivo | Pares e conjuntos de peças morfologicamente próximas e juridicamente distintas, e o inverso | Fronteira fina de tipo e de estado |
| Funcionais | Fatias curtas de extração e de síntese | NER e resumo, sem mexer no peso dos outros ramos |

O TAPT sequencial é a fatia formada por sequências. Tarefa que não precise de TAPT próprio faz o fine-tuning direto no artefato DAPT.

#### Fine-tuning e orquestração

NER senta no ramo funcional de extração, ou no DAPT se esse TAPT ainda não existir. O rótulo é papel do PJe, com offset de caractere. O zero-shot jurídico acha menção e erra o papel; a cabeça nova é o conserto. Segmentação em texto plano é a porta que o NER e o resumo leem: cabeçalho, corpo e assinatura, sem as marcas de seção dentro do texto de treino.

Classificação senta no TAPT contrastivo. A camada MCR nasce só aqui. Nos memoriais, MCR é classificação hierárquica e multi-contexto, com representação contrastiva. É distinta do Multi-Chain Reasoning de Yoran et al. (2023), que amostra cadeias de pensamento e não produz offset auditável.

Resumo senta no ramo de síntese. O alvo continua a ementa ou o tópico de síntese já presente na peça. O modelo generativo deste perfil é o Qwen, polido por adaptação de baixo posto nas camadas finais. QLoRA é a técnica com referência e com cabimento na RTX 5060 Ti (Dettmers et al., 2023). DoRA é a alternativa nomeada (Liu et al., 2024). KiLoRA está no memorial sem paper preso.

O documento entra nos três motores em paralelo. As três saídas alimentam um micro-RAG que consulta só a fase imediatamente anterior. O retorno é o delta: o que entrou, o que deixou de valer, qual controle foi satisfeito ou violado, qual transição de estado ocorreu. RAG monolítico sobre o histórico bruto fica de fora. Contexto longo perde informação no meio (Liu et al., 2023).

O processo real cruza quatro domínios no mesmo fluxo: jurídico-processual, médico-pericial, administrativo-previdenciário e controle interno (van der Aalst, 2016; Park e van der Aalst, 2020). Isso abre um DAPT no PJe previdenciário e um campo no artefato dizendo qual domínio o delta toca.

#### Artefato do que mudou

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

#### Referências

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

---

> **Documento original:** [`00_mapa_ieee.md`](00_mapa_ieee.md)

### Mapa dos incrementais IEEE

O ciclo incremental tem dois relatórios. A numeração dos arquivos não segue a ordem das entregas.

| Arquivo | Papel | Data |
|---|---|---|
| `docs/relatorio_incremental_ieee.tex` | 1º incremental. Captação, pseudo-rótulo Base64, batimento da auditoria de 135.774 documentos, limpeza JSF e protocolo de baselines | Agosto de 2026 |
| `docs/relatorio_incremental_1_ieee_draft3_historico.tex` | 2º incremental, Draft 3. Zero-shot de NER, segmentação em texto plano, JSON canônico | Por volta de 5 de novembro de 2026 |
| `docs/relatorio_incremental_1_ieee.tex` | 2º incremental, Draft 4. Igual ao `_2_`, com o typo “obve” | 17 de novembro de 2026 |
| `docs/relatorio_incremental_2_ieee.tex` | Mesma Quarta Entrega, Draft 4, com o typo corrigido. Fonte preferida para citação | 17 de novembro de 2026 |
| `docs/relatorio_incremental_3_ieee.tex` | Não existe | — |

A “Terceira Entrega” nomeada no cronograma do segundo relatório foi absorvida em vermelho no Draft 4. Ela não gerou um PDF próprio. O fechamento do ciclo incremental é o Draft 4. A monografia e esta pasta absorvem o que o Draft 4 deixou em curso.

Classe LaTeX comum: `\documentclass[conference]{IEEEtran}`. Autor: Claudio Marcos de Almeida Silva, Especialização em Deep Learning, UFPE.

#### O que cada entrega já podia escrever

**Agosto de 2026.** Coleta da consulta pública do PJe TRF3: 1.045.341 documentos e 114.175 processos. Ground truth fraco em `data-polo` / `data-mostrar`. Auditoria de 135.774 documentos: 108.556 match total, 26.510 match parcial, 708 sem match. Limpeza HTML associada a redução média de 78% no tamanho de arquivo. Baselines nomeados: BERTimbau para NER e Pegasus para resumo. O orquestrador ainda aparecia como gêmeo digital.

**Draft 3.** Zero-shot E1 em 198.048 documentos e 1.725.971 entidades silver. LeNER-large eleito pelo recall de menção por overlap (0,8398) e pelo recall com tipo (0,7057). F1 de papel PJe igual a 0 nas três cabeças. Sentence-BERT em 80 documentos: acurácia k-NN 0,8912 e F1-macro 0,6616. O abstract do Draft 3 citava 0,8912 como F1-macro; o Draft 4 corrige. BERTopic: pureza média 0,8459. Segmentação passa a ser micro-modelo de primeira classe e lê texto plano. O produto deixa de ser o gêmeo em runtime e passa a ser um JSON canônico.

**Draft 4, 17 de novembro de 2026.** NER rotulado em 279.323 documentos e cinco esquemas. Segmentação heurística: 1.041.566 retidos de 1.042.904 (99,87%). Vocabulário cased 67.212 (STJ-Iris) e 67.030 (BERTimbau-large). Fertilidade 2,0566 → 1,8305 (−10,99%) e WordPiece PJe 1,3971 (−31,68%). Profiling com Guiraud, Heaps (β_H = 0,52), temperaturas P_i e I_d, IEOT = 0,6619 na janela 512. Amostra estratificada BC-04 com 888.303 documentos. Naive MLM do STJ-Iris em conclusão. Destilação Grok 4.7 e Gemini Argon → `maritaca-ai/S5-nano`, 18.000 de um teto de 150.000. Classificação por objetivo condicionada ao piso DataJud de 150.000.

#### O que 25 de novembro desloca

O memorial posterior ao Draft 4 mantém o objetivo dos IEEE (NER, classificação, resumo e segmentação em texto plano, com saída estruturada) e muda a ordem:

| No Draft 4 | Depois de 25/11 |
|---|---|
| Amostra de DAPT com 888.303 documentos e acervo de cerca de 1,04 milhão | Massa de treino abaixo de 500 mil documentos únicos e relevantes, depois de hash exato e MinHash LSH |
| TAPT como série temporal e atos de alto I_d dentro do mesmo passe | Três ramos isolados a partir de um checkpoint DAPT congelado: sequencial, contrastivo e funcional |
| MLflow não aparece como registro do artefato | Artefato fundação versionado. Sem MLflow no servidor, o contrato é diretório de checkpoint com manifesto |
| Resumo por destilação no S5-nano | Qwen polido por QLoRA no ramo de síntese. A destilação de 18 mil permanece evidência já existente |
| JSON canônico | Artefato diferencial: o que mudou em relação à fase anterior, via micro-RAG curto |
| Gêmeo digital adiado ao mestrado | Confirmado fora deste ciclo. O escopo encerra no elemento estruturado |

Receita já medida no Draft 4 permanece resultado daquela partição. O perfil manda na massa nova: deduplicar primeiro.

---

> **Documento original:** [`00_matriz_riscos.md`](00_matriz_riscos.md)

### Matriz de riscos

A coluna de risco e a de controle vêm do memorial de 25 de novembro de 2026. A coluna de estado reflete o **fechamento auditado em 2026-12-09**. Fonte do estado: [00_estado.md](00_estado.md) e os `status.md` de cada marco.

| Etapa | Risco | Controle | Estado no repositório |
|---|---|---|---|
| Expansão de tokenizador | Fragmentação de sigla previdenciária e choque de gradiente nos embeddings novos | Média dos subtokens, limiar de frequência, porção antiga da matriz intacta no aquecimento | **Mitigado e medido em M2/M3.** Vocabulário *cased* `67.212` (`STJ-Iris`) e `67.030` (`BERTimbau-large`). Fertilidade `2,0566 → 1,8305` (`-10,99%`); inicialização pela média dos subtokens absorvida em `1.000` passos no DAPT (`22,02 → 3,46`). |
| Deduplicação abaixo de 500 mil | Memorização de despacho padrão e desperdício de passo | *Template Masking* (estilo *Drain*) e TF-IDF intra-classe em `06_deduplicacao_tfidf_template.py` | **Mitigado e medido em M2.** `corpus_deduplicado` (`455.953` docs, `139` tipos); `TV_tipo = 0,2324` vs. origem (`1.041.566`); `IEOT 0,6619 → 0,7242`. Subamostras fiéis `dapt_mlm_*` preservam `139/139` tipos (`TV_tipo = 0,000403` em `150k`). |
| DAPT e curriculum | Esquecimento catastrófico, mistura entre docs e reprodutibilidade | Warm-up, cosine decay, `8` buckets `np.memmap`, máscara 4D, artefato congelado e manifesto | **Concluído em M3 com ressalva.** `modelo_stj` (`20,22 h`) e `modelo_bert` (`20,95 h`) fechados em `2` épocas (`eval_loss` Ép. 1 em `trainer_state.json` + Ép. 2 em `relatorio_treino.json`). **Risco residual:** `receita_treino.json` não grava `seed` nem SHA-256 do dataset. |
| TAPTs isolados | Uma tarefa reescreve o peso das outras | Ramos leves isolados a partir do DAPT congelado | **Concluído no ramo funcional CLS + Dispensas.** `modelo_tapt_stj` (`50k` em `secoes.corpo`, `seed=42`, `zero_leakage=true`, `83,4 min`). NER e Segmentação dispensados de TAPT formalmente; ramos Sequencial e Contrastivo ficam para ciclo futuro. |
| Fine-tuning, quantização e rótulos *silver* | Fronteira ambígua, ausência de ouro humano em escala e perda em quantização 4-bit | Calibração/Viterbi nos encoders; LoRA BF16 (`S5-nano`) para resumo; validação `Q4_K_M` em produção | **Fechado em M5 com dois riscos residuais documentados:** (1) rótulos de treino/teste são *silver* (Base64+regex/LLM) sem auditoria humana estratificada em escala; (2) benchmark pareado `RES-05` (`N=2.500`, `ROUGE-L = 0,6866`) foi medido em `BF16`, enquanto `Q4_K_M` foi auditado operacionalmente em M6 (`44.298` docs, `0` vazios, `383` [`0,86%`] sem pontuação final). |
| Micro-RAG diferencial e gêmeo digital | Contexto longo perde o meio da história; o delta $t$ vs. $t-1$ exige histórico por CNJ | JSON canônico estruturado por peça entregue em M6; micro-RAG e gêmeo no ciclo seguinte | **Delimitado fora do TCC.** M6 entregou `44.298` processos (`1` peça/`CNJ-20` em `run_150k/resposta.jsonl`); comparação sequencial $t$ vs. $t-1$, micro-RAG e gêmeo permanecem para etapa futura. |

#### Gates liberados e pendências pós-TCC

| Gate | Situação | Observação |
|---|---|---|
| M2 → M3 | **Liberado** | `455.953` docs deduplicados (`Drain + TF-IDF`), fertilidade, `IEOT`, Guiraud/Heaps e `8` buckets `np.memmap` medidos |
| M3 → M4/M5 | **Liberado (com ressalva)** | Diretórios auto-contidos `modelo_stj`/`modelo_bert` (`concluido: true`); incluir `seed` e SHA-256 em futuras receitas |
| M4 → M5 | **Liberado** | `modelo_tapt_stj` (`seed=42`) para Classificação e dispensas formais de TAPT para NER e Segmentação |
| M5 → M6 | **Liberado** | 4 campeões medidos em teste cego disjunto + VRAM; pendente reavaliação `N=2.500` em `Q4_K_M` e auditoria humana |
| M6 encerra | **Fechado no escopo TCC** | Elemento JSON estruturado emitido em `44.298` processos (`0` erros); micro-RAG diferencial $t$ vs. $t-1$ e gêmeo em ciclo futuro |

---

> **Documento original:** [`00_protocolo.md`](00_protocolo.md)

### Protocolo de atualização

Data de abertura: **2026-11-28** · Última revisão de governança: **2026-12-09**.

Esta pasta é a base do relatório de entrega final. Ela não substitui o diário `docs/relatorios_tcc_entregas/` nem a documentação de ponto em `docs/experimentos/`.

#### O que entra como resultado

Um número só entra em `relatorio.md` ou em `00_estado.md` quando a fonte nomeia o universo: coleta, censo, batimento, zero-shot, tokenizer, profiling, treino ou avaliação em teste cego. A fonte é o `.tex` IEEE, um arquivo de `docs/relatorios_tcc_entregas/`, um relatório de `docs/experimentos/` ou um JSON/JSONL auditado de `resumo_experimentos/`.

O memorial de 25 de novembro de 2026 descreveu o desenho inicial; na revisão de **2026-12-09**, todos os marcos de M1 a M6 possuem execução fechada documentada em [00_estado.md](00_estado.md), permanecendo em aberto apenas verificações complementares e itens de ciclo futuro explicitamente delimitados (ramos Sequencial/Contrastivo de M4, micro-RAG diferencial e gêmeo digital pós-M6, auditoria humana estratificada em escala e reavaliação `N=2.500` em `Q4_K_M`).

Uma conclusão muda um fator de cada vez — e comparações entre experimentos que variam simultaneamente massa, lote, vocabulário e hardware (como DAPT otimizado vs. controle `BC-05`) devem explicitar que comparam regimes distintos em tempo de parede, sem inferência causal isolada.

#### Como atualizar

1. Ler o depósito do ponto em `resumo_experimentos/<categoria>/<experimento>/` e o confronto já escrito em `docs/experimentos/`.
2. Atualizar `status.md` e `relatorio.md` da milestona que recebeu a medida.
3. Atualizar a linha correspondente em [00_estado.md](00_estado.md) e, se o risco mudou de estado, a coluna da [00_matriz_riscos.md](00_matriz_riscos.md).
4. Manter o bloco histórico anterior quando útil, marcando-o explicitamente como arquivado/superado quando substituído por fechamento posterior.

Não regenerar descoberta, pseudo-label nem batimento para fechar um item daqui. Para inspeção rápida de esquema, usar `profiling_corpus_mini.jsonl` e os agregados `bert_profiling.json`, `qwen_causal1_profiling.json`, `qwen_causal2_profiling.json` e `perfil_classes.json`.

#### Gate entre marcos (Situação no Fechamento)

Um marco só abre o seguinte quando o gate do anterior existe em arquivo, com identificação clara de corpus e linhagem. O texto detalhado de cada critério está em `gate.md` da milestona:

- **M1 → M2 (Atendido):** acervo rastreável até documento e processo (`1.045.341` HTMLs, `1.041.566` segmentados, `279.323` NER *silver*).
- **M2 → M3 (Atendido):** massa deduplicada abaixo de `500 mil` (`455.953` docs via `Drain + TF-IDF`), fertilidade antes/depois, expansão de vocabulário (`67.212` / `67.030`), ordem de currículo e `8` *shards* `np.memmap`.
- **M3 → M4/M5 (Atendido com ressalva):** diretórios auto-contidos `modelo_stj` / `modelo_bert` com `concluido: true` (linhagem assegurada pelo caminho lógico e contagem de janelas; inclusão explícita de `seed`/SHA-256 em `receita_treino.json` registrada como melhoria futura).
- **M4 → M5 (Atendido):** checkpoint próprio `modelo_tapt_stj` (`seed = 42`, `zero_leakage = true`) para Classificação e dispensas formais documentadas para NER e Segmentação.
- **M5 → M6 (Atendido):** métricas completas por tarefa em teste cego disjunto (`CNJ-20`), regressão contra controles e medição de VRAM/latência.
- **M6 (Encerrado no escopo TCC):** emissão do elemento JSON estruturado canônico em `run_150k/resposta.jsonl` (`44.298` documentos válidos, `0` erros); micro-RAG diferencial e gêmeo digital reservados para etapa seguinte.

#### Restrições de integridade

Esta pasta não altera `docs/relatorio_incremental_ieee.tex`, `docs/relatorio_incremental_2_ieee.tex`, `docs/proposta.tex`, `docs/experimentos/` nem arquivos brutos/treinos em `resumo_experimentos/`. Os artefatos finais de entrega coexistem com a mesma linha de evidências nos três documentos revisados (`relatorio_consolidado`, `nota_tecnica_sintetica_tcc_imp`, `nota_tecnica_expandida_tcc` e `relatorio_final_tcc_ieee`).

---

## Parte 1 — M1: Captação, Ingestão e Diagnóstico


> **Documento original:** [`m1_captacao_ingestao/relatorio.md`](m1_captacao_ingestao/relatorio.md)

### M1 — Relatório Consolidado de Captação, Ingestão, Tratamento Inicial e Diagnósticos

**Estado do Marco:** **Fechado** (evidências acumuladas até `2026-11-17`, gate satisfeito em `2026-11-28`, consolidação documental completa em `2026-12-07`).

Este relatório consolida todo o ciclo de engenharia de dados do **Milestone 1** — desde a coleta distribuída no **PJe TRF3** e na API do **DataJud / TPU (CNJ)**, passando pelo primeiro tratamento (`CorpusItem`, limpeza HTML/JSF, profiling estrutural e segmentação em texto plano V1+V2), até a geração da primeira série de **pseudo-labels Base64**, auditoria de batimento em três fases, consolidação da massa de NER em cinco formatos e o **benchmarking zero-shot em escala total (`198.048` documentos)**. Nenhum número desta pasta representa métrica de modelo supervisionado ou DAPT/TAPT treinado (fronteira reservada aos marcos M2–M5).

---

#### Mapa da Documentação do M1

| Documento | Papel e Conteúdo |
|---|---|
| **[relatorio.md](m1_captacao_ingestao/relatorio.md)** *(este arquivo)* | Síntese executiva, fluxo ponta a ponta, reconciliação de universos e transição M1 → M2 |
| **[01_arquitetura_e_sistemas_coleta.md](m1_captacao_ingestao/01_arquitetura_e_sistemas_coleta.md)** | Propósito arquitetural, workers PJe + SOCKS5h + JSF, orquestrador async DataJud + TPU, nomenclatura e censo da coleta bruta |
| **[02_tratamento_limpeza_profiling_segmentacao.md](m1_captacao_ingestao/02_tratamento_limpeza_profiling_segmentacao.md)** | `CorpusItem`, limpeza HTML/JSF (`78%`), profiling estrutural (`div.folha`), viabilidade SBERT/BERTopic e segmentação V1+V2 (`99,87%`) |
| **[03_ner_pseudo_labels_batimento_zeroshot.md](m1_captacao_ingestao/03_ner_pseudo_labels_batimento_zeroshot.md)** | Descoberta Base64, 5 universos de NER, revalidação dos `26.510` parciais, `pipeline_ner_consolidado.py` (`279.323` docs) e zero-shot `E0–E6` |
| **[objetivo.md](m1_captacao_ingestao/objetivo.md)** | Escopo, entregáveis e fronteiras explícitas do M1 |
| **[evidencias.md](m1_captacao_ingestao/evidencias.md)** | Matriz auditável `(Afirmação \| Universo \| Fonte)` |
| **[gate.md](m1_captacao_ingestao/gate.md)** | Critérios de aceite e abertura do M2 |
| **[status.md](m1_captacao_ingestao/status.md)** | Registro cronológico do estado do marco |
| **[destaques.md](m1_captacao_ingestao/destaques.md)** | Síntese dos principais achados e limites do M1 |

---

#### Visão Ponta a Ponta do Fluxo no Milestone 1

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

#### 1. Propósito Arquitetural e Sistemas de Captação

O projeto substitui modelos de linguagem monolíticos (*all-in-one*) por uma **federação de micro-modelos especializados e desacoplados** (NER, Segmentação em Texto Plano, Resumo Executivo e Classificação Condicionada à Fase), alinhada ao *Domain-Driven Design* e à Arquitetura Hexagonal ([memória arquitetural](00_memoria_arquitetural.md)).

##### Por que coletar o 1º Grau/JEF em vez de apenas acórdãos superiores

A coleta na Consulta Pública do **PJe TRF3** alcançou **114.175 processos CNJ** e **1.045.341 documentos HTML** (`docs/relatorio_incremental_ieee.tex`, agosto de 2026). A distribuição empírica mostrou que peças intermediárias e operacionais — **Ato Ordinatório (`275.350`, `26,34%`), Despacho (`175.933`, `16,83%`) e Certidão (`145.300`, `13,90%`)** — somam **`57,07%`** do volume do tribunal, contra `10,29%` de Sentenças (`107.546`) e `3,75%` de Acórdãos (`39.203`). Treinar modelos apenas em jurisprudência superior não reflete a realidade operacional do fluxo processual.

##### Sistemas Implementados (`preparacao_datasets/extracao_pje/` e `processamento_dados/`)

Conforme detalhado em [01_arquitetura_e_sistemas_coleta.md](m1_captacao_ingestao/01_arquitetura_e_sistemas_coleta.md), a ingestão combina três frentes:

1. **Coleta PJe TRF3 (`extracao_pje/workers/` e `parsers/`):** `runner.py` particiona as massas (`filtro`, `base_1`, `base_2`) entre `N` processos paralelos com rotação de proxies `socks5h://`. Cada `ColetorPJe` (`worker.py`) valida a página JSF em duas etapas via regex (`valida_consulta_base`, `valida_consulta_resp`), captura `javax.faces.ViewState` (`parser_pje.py`), extrai o detalhe do processo (`parse_detalhe_processo` em `parser_documentos.py` com as 5 chaves de topo estáveis) e aplica *skip* idempotente checando `DIR_METADADOS` e `DIR_PROCESSOS_VAZIOS`. As peças são baixadas com delay (`1,0 s`) e nomeadas deterministicamente como `{processo}{k:03d}{detalhes_sanitizados}.txt` (`SPEC-coleta-pje.md`).
2. **Consulta Assíncrona DataJud CNJ (`extracao_pje/apis/consulta_processo.py` e `workers/processo_base_consulta.py`):** normaliza o CNJ em 20 dígitos (`limpa()`), autentica com `ApiKey` via `configurador.acesso`, dispara lotes de `500` processos com `httpx.AsyncClient` e `asyncio.Semaphore(100)`, grava profiling em `/srv/jus_percorre/` e persiste cache de sucesso em `/dados/cache_jud/`. No Draft 4, essa varredura sustenta o objetivo operacional da classificação fina, sujeito ao *kill-switch* de piso mínimo de `150.000` documentos validados.
3. **TPU CNJ e Dicionário de Domínio (`apis_abertas.py` e `processamento_dados/dicionario_insumo/`):** resolve códigos de classes e assuntos via API TPU e os mantém em `classes.json` (`1,5 MB`) e `assuntos.json` (`3,2 MB`).

##### Reconciliação de Universos da Coleta até a Segmentação

| Universo | Contagem | Nota de Reconciliação | Fonte |
|---|---:|---|---|
| **Coleta bruta (HTML/TXT)** | **1.045.341** docs (`114.175` processos) | Volume bruto baixado da consulta pública PJe TRF3 | `docs/relatorio_incremental_ieee.tex` |
| **Censo de textos limpos** | **1.042.907** docs (`541.301.369` palavras; média `519,0`, mediana `161`) | Diferença de `2.434` registros entre o 1º IEEE e o diretório consolidado `dados_experimentos/textos_limpos_total/` | `05_metricas_medidas_e_hipoteses.md` |
| **Avaliados na segmentação** | **1.042.904** docs | Exclusão de `3` arquivos com zero palavras | `05_metricas_medidas_e_hipoteses.md` |
| **Segmentados retidos (V1+V2)** | **1.041.566** (`99,87%`) | `1.338` anomalias (`0,13%`) isoladas em `falha_segmento/` | `01_consolidado.md` e Draft 4 |

---

#### 2. Primeiro Tratamento, Profiling Estrutural e Segmentação em Texto Plano

Conforme detalhado em [02_tratamento_limpeza_profiling_segmentacao.md](m1_captacao_ingestao/02_tratamento_limpeza_profiling_segmentacao.md):

- **Unificação (`CorpusItem`):** `tratamento_de_dados/dataset/corpus_item.py` realiza o *join* tolerante a ausências (`None`) por `stem` entre metadados PJe, HTML bruto, texto limpo, pseudo-labels e resultados de batimento.
- **Limpeza HTML/JSF (`html_limpeza.py` e `pipeline_ner_consolidado.py`):** o HTML PJe continha casca Ajax4jsf/RichFaces, scripts reCAPTCHA e imagens Base64 que elevavam o tamanho médio a `~48 KB`. A purga de tags não-textuais reduziu o tamanho médio dos arquivos em **`78%` em disco** (medida de armazenamento, não de cobertura em janela de 512 tokens), consolidando `1.042.907` textos limpos.
- **Profiling Estrutural (`amostra_dataset`):** na microamostra estratificada de `42` tipos (`21.119` arquivos indexados na corrida de `2026-08-12` em `profiling_estrutura/RELATORIO.md`; `21.670` reportados no 1º IEEE), a análise de `2.543` documentos confirmou o seletor `div.folha` em **`100,0%`** das peças, `44` tokens de UI universais (`Imprimir`, `Gerar PDF`) e alta heterogeneidade interna nos tipos volumosos — impondo o uso de âncoras textuais (`Vistos`, `DECIDO`, `CERTIFICO`, `INTIME-SE`).
- **Premissa de Texto Plano e Viabilidade Zero-Shot (SBERT / BERTopic):** como um segmentador em produção precisa ler PDFs, OCR e e-mails sem HTML, as tags DOM foram restritas à preparação offline. Em `80` documentos (`1.150` parágrafos), o **Sentence-BERT (`k-NN`, `k=5`)** atingiu **Acurácia `0,8912`**, **F1-Macro `0,6616`** (corrigindo o abstract do Draft 3, que chamava `0,8912` de F1-macro; Assinatura obteve `0,97`, Corpo `0,85`, Cabeçalho `0,83`, e `footer` `0,00` com `support=2`) e o *change-point* obteve F1 de corte **`0,6297`** (Recall `0,8595`). O **BERTopic** atingiu pureza média por tópico de **`0,8459`** (`19` tópicos; ordem canônica emergente em `88,8%` das peças), mas baixa *completeness* (`0,2837`), confirmando que a segmentação precisa de treino supervisionado em M5.
- **Pipeline de *Data Quality* V1+V2 (`99,87%` de retenção):** sobre `1.042.904` peças válidas, `987.494` (`94,69%`, Grupo 0) tinham cabeçalhos canônicos (`≤15` linhas). Dos `55.410` casos auditados em 10 categorias forenses (`1A..3C`), `4.186` foram reintegrados (`1A` `1.071` + `1B` `3.115`) e `49.886` de `50.837` (`98,13%`) foram recuperados pelo motor cirúrgico `encontrar_linha_corte_v2`, consolidando **`1.041.566` documentos segmentados (`99,87%`)** em `dados_experimentos/segmentados/` (formatos **`bio`** e **`chatml`**, além de `json/`, `posicoes/` e `delimitado/`) e isolando `1.338` anomalias (`0,13%`, incluindo `25` páginas de login expirado) em `falha_segmento/`.

---

#### 3. Pseudo-Rótulos Base64, Auditoria de Batimento e Evolução Multi-Formato de NER

Conforme detalhado em [03_ner_pseudo_labels_batimento_zeroshot.md](m1_captacao_ingestao/03_ner_pseudo_labels_batimento_zeroshot.md), a engenharia de NER partiu da descoberta de payloads JSON em Base64 (`data-polo` e `data-mostrar`) no DOM do PJe (`checa_perfil.py` e `extrai_pseudo_ner.py`).

##### Quadro dos Cinco Universos de NER (Não se Somam)

| Universo | Total | O que a linha contém | Fonte |
|---|---:|---|---|
| **Auditoria do 1º IEEE** | **135.774** | `108.556` Match Total (`79,95%`), `26.510` Parcial (`19,53%`), `708` Sem Match (`0,52%`) | Tabela II do 1º IEEE |
| **Revalidação só dos `26.510`** | **26.510** | `21.150` promovidos (`79,8%`); `5.360` residuais (`20,2%`, sendo `4.133` TTF sem advogado no texto) | `relatorio_final_batimento_ner.md` |
| **Presença Base64 no 2º IEEE** | **279.326** | `191.924` Totais (`68,71%`), `6.110` Parciais (`2,19%`), `14` Sem Match (`0,01%`), `81.278` Ignorados sem `data-polo` (`29,10%`) | Tabela I do Draft 4 |
| **Benchmarking Zero-Shot (E1 Full)** | **198.048** | `1.725.971` spans silver (`191.924 + 6.110 + 14`) | Draft 4 e `RELATORIO_PERFORMANCE_NER.md` |
| **Dataset NER Multi-Formato** | **279.323** | Formatos `bio`, `bioes`, `chatml`, `inline`, `span` (+ `_menor`) | `01_consolidado.md` e Draft 4 |

##### Principais Resultados da Auditoria e Enriquecimento

1. **Recuperação dos `26.510` *Hard Examples* (`revalidador.py` + `checa_match.py`):** em 3 fases (`12.031` dict + `1.818` ataque dict + `7.301` ataque list sobre `8.388` FFT/FTT/TFT com taxa de `93,8%` em FFT e `98,0%` em FTT), **`21.150` (`79,8%`)** foram promovidos a `MATCH_TOTAL`. Dos **`5.360` residuais (`20,2%`)**, `77,1%` (`4.133`) são **TTF** (advogado presente apenas no Base64, ausente no texto) — usados como *silver* de partes, **nunca** como rótulo positivo de advogado —, `19,1%` (`1.025`) são **TFT** residual, e `~140` (`FTF`/`TFF` + `33` estruturais dict) ficam em quarentena.
2. **Recuperação dos `81.278` ignorados e entidades acessórias:** `99,8%` possuíam `data-mostrar` sem `data-polo` (certidões automáticas/atos ordinatórios). O runner `03.1_run_validacao_batimento` os preservou em `DIR_VALIDA_FALHA` com texto limpo e entidades acessórias (`ASSINATURA`, `PRAZO`, `ORGAO_JULGADOR`, `NUMERO_PROCESSO`), sem contaminar o conjunto de polos.
3. **Evolução Pós-Zero-Shot para `279.323` Documentos (`pipeline_ner_consolidado.py`):** combinando extratores legados de controle de petições com filtros iterativos de *Data Quality* (remoção de prefixos como *"Assinado eletronicamente por:"* e *"no prazo de"*, isolamento de **`OAB`** e inclusão de `DATA_HORA`, `MAGISTRADO` e `VALOR_CAUSA`), gerou-se a massa final de **`279.323` documentos** em **cinco representações simultâneas**: `bio`, `bioes`, `chatml`, `inline` e `span`.

---

#### 4. Descoberta Zero-Shot de NER (`E0`–`E6`) e Placar em Escala Total (`198.048` Docs)

A suíte `teste_label_modelo/descobre_entidades/` (`HW` e `E0`–`E6`) avaliou modelos públicos *off-the-shelf* (janela `512`, `stride=128`) em **três camadas ontológicas** (`menção`, `lener` via `MAPA_PJE_PARA_LENER`, e `pje`). No benchmark full (`n_docs=198.048`, `n_gold=1.725.971`, `seed=42`, `14.445.475` predições totais):

| Modelo | Modo | P (Menção) | R (Menção) | F1 (Menção) | P (LeNER) | R (LeNER) | F1 (LeNER) | F1 (PJe) | Predições |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`LeNER-base`** | Overlap | `0,2765` | **`0,8487`** | `0,4171` | `0,2294` | `0,7041` | `0,3461` | `0,0000` | `5.297.230` |
| **`LeNER-base`** | Exact | `0,1343` | `0,4123` | `0,2026` | `0,1301` | `0,3992` | `0,1962` | `0,0000` | `5.297.230` |
| **`LeNER-large`** | Overlap | `0,2959` | **`0,8398`** | `0,4376` | `0,2486` | **`0,7057`** | `0,3677` | `0,0000` | `4.898.740` |
| **`LeNER-large`** | Exact | `0,1436` | `0,4077` | `0,2124` | `0,1390` | `0,3946` | `0,2056` | `0,0000` | `4.898.740` |
| **`legal-BERT-NER`** | Overlap | **`0,3162`** | `0,7786` | **`0,4498`** | **`0,2810`** | `0,6918` | **`0,3997`** | `0,0000` | `4.249.505` |
| **`legal-BERT-NER`** | Exact | **`0,1682`** | **`0,4142`** | **`0,2393`** | **`0,1612`** | `0,3969` | **`0,2293`** | `0,0000` | `4.249.505` |

##### Decisões Científicas que Emergiram do Zero-Shot

1. **Eleição do `LeNER-large` como baseline zero-shot:** o `legal-BERT-NER` obteve maior F1 aparente (`0,4498`) em referência *silver* incompleta, mas omitiu **`22,14%` das entidades reais (`382.130` spans)**. O `LeNER-large` manteve Recall de menção-overlap de **`0,8398`**, liderou o Recall com tipo mapeado (**`0,7057`**) e eliminou `398.490` predições excedentes (`-7,52%`) frente ao `LeNER-base`. A amostra preliminar `n=50` (`0,8904`) ficou fora do placar oficial por enviesamento para cima (`Δ +0,0506`).
2. **Prova do *F1-PJe = 0,0000*:** todas as cabeças públicas derivam do corpus `LeNER-Br` (acórdãos de tribunais superiores) e não emitem papéis PJe (`POLO_ATIVO`, `POLO_PASSIVO`, `ADVOGADO`, `MAGISTRADO`), resultado confirmado posteriormente em `NER-10`/`NER-11` (`f1_cauda = 0,0000` sobre `27.932` docs BIOES).
3. **Fundamentação da hipótese das 3 camadas hierárquicas (`M2`–`M5`):** a superioridade de capacidade dos encoders *Large* (24 camadas) e a distância entre acórdãos do LeNER-Br e o fluxo de 1º grau do TRF3 motivaram o pareamento controlado de **`BERTimbau-large`** (Camada 1) vs **`STJ-IRIS`** (Camada 2) submetidos ao DAPT/TAPT no PJe TRF3 (Camada 3).

> **Cruzamento posterior (M1 × M5):** a confrontação direta entre esta sondagem zero-shot e os modelos treinados em `resumo_experimentos/ner/finetune/modelos_treinados/` (com destaque para `ner_stjiris`, onde `F1-PJe = 0,0000` evolui para `f1_cauda = 0,9486` e `strict_macro_f1 = 0,9526`) está consolidada separadamente em [comparacao_sondagem_zero_shot_finetuning.md](comparativos/comparacao_sondagem_zero_shot_finetuning.md).

---

#### 5. Fechamento do Marco e Transição para o M2

**O que M1 entrega congelado (não recoletar, não regenerar):**
- Acervo bruto rastreável (`1.045.341` HTMLs, `114.175` processos CNJ) + cache DataJud/TPU;
- Censo limpo em texto puro (`1.042.907` arquivos, `541.301.369` palavras);
- Massa segmentada em texto plano via V1+V2 (`1.041.566` documentos, `99,87%` de retenção, `bio` e `chatml`);
- Massa NER consolidada pós-zero-shot (`279.323` documentos em `bio`, `bioes`, `chatml`, `inline`, `span`), além dos universos auditados de batimento (`135.774`, `26.510`, `279.326` e `198.048` zero-shot).

**Fronteira de entrega para o [M2 — Retokenização e Engenharia de Dataset](m2_retokenizacao_dataset/relatorio.md):**
O M2 consome diretamente os `1.041.566` textos limpos segmentados produzidos no M1 para medir fertilidade lexical, expandir os vocabulários *cased* (`67.212` no `STJ-IRIS` e `67.030` no `BERTimbau-large`), calcular profiling de Guiraud/Heaps/IEOT e executar a **deduplicação em escala** (`455.953` documentos no código via Drain + TF-IDF e requisito de teto `< 500.000` / MinHash LSH do memorial de 25/11/2026), que ainda **não** faz parte do que o M1 entregou.

---

> **Documento original:** [`m1_captacao_ingestao/objetivo.md`](m1_captacao_ingestao/objetivo.md)

### M1 — Objetivo

Captação unificada e rastreável dos fluxos documentais, metadados de movimentação, peças processuais e registros provenientes da consulta pública do **PJe da 3ª Região (TRF3)** e da **API Pública do DataJud / TPU (CNJ)** (`preparacao_datasets/extracao_pje/`), seguida pelo primeiro ciclo de tratamento (`preparacao_datasets/tratamento_de_dados/` e `processamento_dados/`): unificação em `CorpusItem`, limpeza HTML/JSF, profiling estrutural, diagnósticos de viabilidade de segmentação (SBERT e BERTopic), segmentação heurística em texto plano (V1+V2), extração de pseudo-rótulos Base64, auditoria de batimento e benchmarking zero-shot de NER (`E0–E6`).

O marco entrega um acervo rastreável até o documento e o processo. Ele **não** entrega modelo supervisionado nem pré-treino adaptativo (DAPT/TAPT).

#### Entregáveis do Marco

- **Sistemas de coleta e cache documentados:** workers multi-processo com pool SOCKS5h e validação JSF (`runner.py`, `worker.py`), parsers de pesquisa/detalhe (`parser_pje.py`, `parser_documentos.py`), orquestrador assíncrono DataJud (`processo_base_consulta.py`, `consulta_processo.py`) e dicionários/API TPU CNJ (`apis_abertas.py`, `classes.json`, `assuntos.json`).
- **Acervo bruto e metadados:** HTMLs e metadados JSON da consulta pública PJe TRF3 (`1.045.341` documentos de `114.175` processos), organizados sob `configurador/paths.py`.
- **Texto limpo e unificação:** `CorpusItem` para *join* determinístico e textos planos sem casca Ajax4jsf/JSF e imagens Base64 (`1.042.907` textos limpos, `541.301.369` palavras).
- **Profiling estrutural e diagnóstico de segmentação:** microamostra estratificada (`amostra_dataset`), seletor universal `div.folha` (`100%`), diagnósticos zero-shot SBERT/BERTopic em texto plano e segmentação heurística offline V1+V2 (`1.041.566` retidos de `1.042.904`, `99,87%`, e `1.338` isolados em `falha_segmento/`), com a retenção da regra publicada à parte da acurácia de modelos treinados.
- **Pseudo-rótulos Base64, batimento e massa NER multi-formato:** decodificação de `data-polo` e `data-mostrar`, auditoria e revalidação em três fases dos `26.510` parciais (`21.150` promovidos, `5.360` residuais), recuperação dos `81.278` ignorados com entidades acessórias, benchmarking zero-shot `E0–E6` (`198.048` documentos, `1.725.971` entidades) e massa final consolidada de `279.323` documentos nos formatos `bio`, `bioes`, `chatml`, `inline` e `span`.

#### Fora deste marco

- Recoleta ou regeneração de `descoberta/`, `pseudo_label/`, `batimento_label/` ou batimentos já publicados.
- Deduplicação massiva (`Drain + TF-IDF` / `MinHash LSH` `< 500k`), expansão de vocabulário *cased* (`67,2k`/`67,0k`) e profiling Guiraud/Heaps/IEOT (**M2**).
- Qualquer treino DAPT/TAPT (**M3–M4**), fine-tuning supervisionado ou destilação (**M5**) e orquestração diferencial (**M6**).

#### Documentação Relacionada

- Relatório principal: [relatorio.md](m1_captacao_ingestao/relatorio.md)
- Desdobramento 1: [01_arquitetura_e_sistemas_coleta.md](m1_captacao_ingestao/01_arquitetura_e_sistemas_coleta.md)
- Desdobramento 2: [02_tratamento_limpeza_profiling_segmentacao.md](m1_captacao_ingestao/02_tratamento_limpeza_profiling_segmentacao.md)
- Desdobramento 3: [03_ner_pseudo_labels_batimento_zeroshot.md](m1_captacao_ingestao/03_ner_pseudo_labels_batimento_zeroshot.md)

---

> **Documento original:** [`m1_captacao_ingestao/status.md`](m1_captacao_ingestao/status.md)

### M1 — Status

#### Atualização — `2026-12-07`

**Fechado e consolidado.** Toda a documentação técnica do Milestone 1 distribuída entre `docs/specs/`, `preparacao_datasets/`, `processamento_dados/`, `docs/experimentos_anteriores/`, relatórios incrementais IEEE e consolidados foi unificada nesta pasta sem recoleta nem regeneração de bases:

- Relatório principal reestruturado em [relatorio.md](m1_captacao_ingestao/relatorio.md).
- Desdobramentos criados: [01_arquitetura_e_sistemas_coleta.md](m1_captacao_ingestao/01_arquitetura_e_sistemas_coleta.md), [02_tratamento_limpeza_profiling_segmentacao.md](m1_captacao_ingestao/02_tratamento_limpeza_profiling_segmentacao.md) e [03_ner_pseudo_labels_batimento_zeroshot.md](m1_captacao_ingestao/03_ner_pseudo_labels_batimento_zeroshot.md).
- Governança atualizada em [objetivo.md](m1_captacao_ingestao/objetivo.md), [evidencias.md](m1_captacao_ingestao/evidencias.md), [gate.md](m1_captacao_ingestao/gate.md) e [destaques.md](m1_captacao_ingestao/destaques.md).

---

#### Registro Anterior — `2026-11-28`

**Fechado** em 2026-11-28, com evidência acumulada até 2026-11-17.

Não recoletar. Não regenerar `descoberta/`, `pseudo_label/` nem o batimento já publicado.

Pendência de redação, não de dado: a monografia cita 1.045.341 e 1.042.907 com a diferença, e cita cada universo de batimento com a fonte. Essa nota está no relatório desta pasta.

---

> **Documento original:** [`m1_captacao_ingestao/gate.md`](m1_captacao_ingestao/gate.md)

### M1 — Gate

Estado: **satisfeito** em `2026-11-17`, confirmado nesta pasta em `2026-11-28` e consolidado documentalmente em `2026-12-07`.

O memorial pede base bruta consolidada e rastreável. O acervo e sua documentação em [relatorio.md](m1_captacao_ingestao/relatorio.md) (desdobrados em [01_arquitetura_e_sistemas_coleta.md](m1_captacao_ingestao/01_arquitetura_e_sistemas_coleta.md), [02_tratamento_limpeza_profiling_segmentacao.md](m1_captacao_ingestao/02_tratamento_limpeza_profiling_segmentacao.md) e [03_ner_pseudo_labels_batimento_zeroshot.md](m1_captacao_ingestao/03_ner_pseudo_labels_batimento_zeroshot.md)) atendem integralmente:

- Sistemas de captação documentados (workers PJe TRF3 com SOCKS5h/JSF, orquestrador async DataJud CNJ e clientes/dicionários TPU).
- Coleta pública nomeada no 1º IEEE, com N de documentos (`1.045.341`) e N de processos (`114.175`).
- Texto limpo no censo (`1.042.907` arquivos, `541.301.369` palavras), com N próprio e reconciliado.
- Segmentação heurística em texto plano (V1+V2) com retenção da regra (`1.041.566` / `99,87%`), isolados contados (`1.338`) e viabilidade SBERT/BERTopic documentada.
- Pseudo-rótulo Base64 e batimento com cinco universos separados, cada um com fonte (`135.774`, `26.510`, `279.326`, `198.048` zero-shot, `279.323` multi-formato).
- Massas de treino de NER (5 formatos) e de segmentação (`bio` e `chatml`) materializadas em `dados_experimentos/`.

**O que este gate abre:** M2 pode usar esse acervo. M2 não pede recolecta nem regeneração de batimento.  
**O que este gate não libera:** DAPT estratégico. Esse passe espera o manifesto de deduplicação, vocabulário e currículo de M2 ([../m2_retokenizacao_dataset/gate.md](m2_retokenizacao_dataset/gate.md)).

---

> **Documento original:** [`m1_captacao_ingestao/evidencias.md`](m1_captacao_ingestao/evidencias.md)

### M1 — Evidências

Todas as afirmações abaixo citam explicitamente o **universo** e a **fonte** primária, em conformidade com [00_protocolo.md](00_protocolo.md). Os diferentes universos de coleta, limpeza e batimento não se somam nem se fundem silenciosamente.

| Afirmação | Universo | Fonte |
|---|---|---|
| `1.045.341` documentos HTML e `114.175` processos CNJ (Ato Ordinatório `26,34%`, Despacho `16,83%`, Certidão `13,90%`, Decisão `12,71%`, Sentença `10,29%`) | Consulta pública PJe TRF3 | `docs/relatorio_incremental_ieee.tex` (Tabela I) e [01_arquitetura_e_sistemas_coleta.md](m1_captacao_ingestao/01_arquitetura_e_sistemas_coleta.md) |
| Redução média de `78%` no tamanho dos arquivos em disco após remoção de casca JSF/Ajax4jsf e imagens Base64 | Comparação bytes HTML bruto vs texto extraído | `docs/relatorio_incremental_ieee.tex` e `docs/relatorio_incremental_2_ieee.tex` |
| `1.042.907` textos limpos e `541.301.369` palavras (média `519,0`, mediana `161`) | Censo `dados_experimentos/textos_limpos_total/` | `docs/relatorios_tcc_entregas/05_metricas_medidas_e_hipoteses.md` e `01_consolidado.md` |
| `1.042.904` documentos avaliados na segmentação; `1.041.566` retidos (`99,87%`); `49.886` reparados de `50.837` (`98,13%`) + `4.186` reintegrados (`1A`+`1B`) | Regra V1+V2 (`textos_limpos_total` menos `3` vazios) | `01_consolidado.md`, `05_metricas_medidas_e_hipoteses.md` e Draft 4 |
| `1.338` anomalias isoladas (`0,13%`, `387` outliers + `951` rejeitados, incl. `25` sessões expiradas PJe) | `dados_experimentos/segmentados/falha_segmento/` | `docs/relatorios_tcc_entregas/02_relatorio_progresso.md` e `05_metricas_medidas_e_hipoteses.md` |
| Microamostra `amostra_dataset`: `42` tipos (`21.119` indexados em `2026-08-12`; `21.670` citados no 1º IEEE); seletor `div.folha` com `100,0%` de suporte (`2.543/2.543`, `0` erros, `14,47 s`) | `amostra_dataset/` e corrida `profiling_estrutura` (`n_por_tipo=80`, `seed=42`) | `preparacao_datasets/dados/03_amostras_segmentacao/profiling_estrutura/RELATORIO.md` e `docs/relatorio_incremental_ieee.tex` |
| SBERT `k-NN` (`k=5`): acurácia `0,8912`, F1-macro `0,6616`, F1-weighted `0,8840` (Assinatura `0,97`); Change-Point F1 de corte `0,6297` (Recall `0,8595`); KMeans NMI `0,3060` | `80` documentos, `1.150` parágrafos (`GroupShuffleSplit` 30%) | `RELATORIO_sbert_vs_segmentos.md` e Tabela II do Draft 4 |
| BERTopic: `19` tópicos, pureza média por tópico `0,8459`, completeness `0,2837`, ordem canônica em `71/80` (`88,8%`) | `80` documentos, `1.150` parágrafos | `RELATORIO_bertopic_vs_segmentos.md` e Draft 4 |
| Auditoria inicial do 1º IEEE: `135.774` (`108.556` totais `79,95%`, `26.510` parciais `19,53%`, `708` sem match `0,52%`; `39,0%` Base64 útil na subamostra inicial) | Tabela II do 1º IEEE | `docs/relatorio_incremental_ieee.tex` e `docs/specs/SPEC-batimento-ner.md` |
| Revalidação dos `26.510` parciais: `21.150` promovidos (`79,8%`: `12.031` dict + `1.818` ataque dict + `7.301` ataque list de `8.388`), `5.360` residuais (`20,2%`, `4.133` TTF) | Exclusivo de `batimento_label/` (`26.510`) | `docs/experimentos_anteriores/relatorio_final_batimento_ner.md`, `ataque_list_resultado.md`, `diagnostico_match_parcial_12661.md` |
| Presença de Base64 no 2º IEEE: `279.326` (`191.924` totais `68,71%`, `6.110` parciais `2,19%`, `14` sem match `0,01%`, `81.278` ignorados sem `data-polo` `29,10%`) | Varredura global Base64 (Tabela I do 2º IEEE) | `docs/relatorio_incremental_2_ieee.tex` |
| Recuperação dos `81.278` ignorados (`99,8%` com `data-mostrar` sem `data-polo`) com entidades acessórias (`ASSINATURA`, `PRAZO`, `ORGAO_JULGADOR`, `NUMERO_PROCESSO`) | `DIR_VALIDA_FALHA` (`03.1_run_validacao_batimento`) | `docs/relatorio_incremental_2_ieee.tex` (Seção II-B.1 e VI) |
| Benchmarking Zero-Shot E1 Full: `198.048` docs (`191.924 + 6.110 + 14`), `1.725.971` entidades silver, `14.445.475` predições | `DIR_VALIDA_CONSOLIDADO` (`seed=42`) | `docs/experimentos_anteriores/RELATORIO_PERFORMANCE_NER.md` e Tabela III do Draft 4 |
| `LeNER-large` (baseline escolhido): R menção-overlap `0,8398`, F1 menção `0,4376`, R LeNER `0,7057`, `-7,52%` predições vs base; `legal-BERT-NER` omite `22,14%` (`382.130` spans); `F1-PJe = 0,0000` nas 3 cabeças; amostra `n=50` (`0,8904`) fora do placar | Full E1 (`198.048` docs) vs `n=50` | `docs/experimentos_anteriores/RELATORIO_PERFORMANCE_NER.md` e `experimentos_descoberta_ner.md` |
| NER rotulado final pós-*Data Quality* em `279.323` docs nos formatos `bio`, `bioes`, `chatml`, `inline`, `span` (+ `_menor`) | `dados_experimentos/ner/` (`pipeline_ner_consolidado.py`) | `docs/relatorios_tcc_entregas/01_consolidado.md`, `processamento_dados/processamento/pipeline_ner_consolidado.py` e Draft 4 |

A diferença entre `1.045.341` (coleta) e `1.042.907` (texto limpo) permanece explícita. Os dois N não se fundem num único “documentos coletados”.

---

> **Documento original:** [`m1_captacao_ingestao/destaques.md`](m1_captacao_ingestao/destaques.md)

### M1 — Destaques

- Coleta integral na Consulta Pública do PJe TRF3 (`1.045.341` HTMLs e `114.175` processos `CNJ-20`), mostrando que peças operacionais (`Ato Ordinatório` `26,34%`, `Despacho` `16,83%`, `Certidão` `13,90%`) somam `57,07%` do acervo, contra `10,29%` de sentenças e `3,75%` de acórdãos.
- Purga de casca HTML/JSF reduziu o tamanho médio dos arquivos em `78%` em disco (`1.042.907` textos limpos), e o motor de segmentação tripartite `V1 + V2` reteve `1.041.566` de `1.042.904` peças (`99,87%`).
- Pseudo-rótulos determinísticos de NER (*silver*) extraídos de payloads Base64 (`data-polo`/`data-mostrar` em `279.326` docs), com promoção de `21.150 / 26.510` parciais e exportação multi-formato em `279.323` documentos (`11` classes PJe, `BIOES`).
- Sondagem zero-shot em escala total (`198.048` docs, `1.725.971` entidades *silver*) comprovou `F1-PJe = 0,0000` em `LeNER-base`, `LeNER-large` e `legal-BERT-NER` por descasamento ontológico, motivando o ajuste fino supervisionado em M5.

---

> **Documento original:** [`m1_captacao_ingestao/01_arquitetura_e_sistemas_coleta.md`](m1_captacao_ingestao/01_arquitetura_e_sistemas_coleta.md)

### M1 — Desdobramento 1: Arquitetura, Sistemas de Coleta e Organização do Acervo Bruto

Este documento detalha o propósito arquitetural do **Milestone 1 (Captação e Ingestão)**, a engenharia dos sistemas de extração implementados em `preparacao_datasets/extracao_pje/` e `preparacao_datasets/tratamento_de_dados/parsers/`, os conectores para o **PJe TRF3** e a **API Pública do DataJud / TPU (CNJ)**, as convenções de nomenclatura e a reconciliação quantitativa do acervo bruto coletado.

---

#### 1. Propósito e Alinhamento Arquitetural

Conforme especificado em `docs/specs/SPEC-arquitetura.md`, nos dois relatórios incrementais IEEE (`docs/relatorio_incremental_ieee.tex` e `docs/relatorio_incremental_2_ieee.tex` — Draft 4) e no memorial arquitetural de 25 de novembro de 2026 ([memória arquitetural](00_memoria_arquitetural.md)), a captação do M1 foi projetada para substituir o paradigma de modelos monolíticos de linguagem (*all-in-one*) por uma **federação de micro-modelos desacoplados** voltada a fluxos processuais reais:

1. **Extração de Entidades (NER):** identificação de polos processuais (`POLO_ATIVO`, `POLO_PASSIVO`, `ADVOGADO`, `MAGISTRADO`) e entidades acessórias (`OAB`, `ASSINATURA`, `PRAZO`, `ORGAO_JULGADOR`, `NUMERO_PROCESSO`, `DATA_HORA`, `VALOR_CAUSA`).
2. **Segmentação Estrutural em Texto Plano:** partição agnóstica de peças jurídicas em seções canônicas (`Cabeçalho`, `Corpo` / fundamentação, `Assinatura` e rodapé).
3. **Resumo Executivo:** síntese abstrativa direcionada ao dispositivo decisório ou teor da manifestação.
4. **Classificação Condicionada à Fase / Objetivo:** identificação da classe e do objetivo operacional do ato processual (suportada pelo cruzamento com a API do DataJud, sujeita ao *kill-switch* de piso mínimo de 150.000 documentos validados).

##### Por que coletar o fluxo completo de 1º Grau/JEF em vez de apenas jurisprudência superior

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

#### 2. Sistemas Reais de Captação (`preparacao_datasets/extracao_pje/`)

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

##### 2.1. Mecânica da Coleta no Portal PJe TRF3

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

##### 2.2. Mecânica da Consulta na API Pública DataJud e TPU (CNJ)

Conforme `SPEC-consulta-processo.md` e `SPEC-massas-filtro.md`, a integração com o DataJud fornece metadados estruturados oficiais e alimenta a trilha de classificação por objetivo operacional:

- **Endpoint e Autenticação:** requisições `POST` para `https://api-publica.datajud.cnj.jus.br/api_publica_{tribunal}/_search` com query ElasticSearch `{"query": {"match": {"numeroProcesso": "<20 dígitos>"}}}`, validando `tribunal` contra `tribunais_federais` ∪ `tribunais_estaduais`. A credencial `ApiKey` é carregada em tempo de execução a partir de `configurador.acesso` (mantida fora da documentação e do controle de versão).
- **Modos de Execução:**
  - *Síncrono (`pega_info_processo`):* usa sessão thread-safe via `threading.local()` (`obter_sessao_thread_safe`).
  - *Assíncrono (`pega_info_processo_async` + `OrquestradorProcessos`):* processa listas `(tribunal, processo)` em lotes de `500` itens (evitando sobrecarga de corrotinas em memória) com `asyncio.Semaphore(100)` sobre um único `httpx.AsyncClient` (`timeout=300s`).
- **Telemetria e Cache:** todas as chamadas gravam métricas de latência e status em `/srv/jus_percorre/{processo}.json` (`guarda`), enquanto respostas válidas (`HTTP 200` com JSON não vazio) são cacheadas em `/dados/cache_jud/True_{processo}.json` (`fguarda`).
- **Tabelas Processuais Unificadas (TPU) e Gatekeeper de Classificação:** `apis_abertas.py` (`pega_classe`, `pega_assunto`) e os catálogos locais `classes.json` (`1,5 MB`) e `assuntos.json` (`3,2 MB`) em `processamento_dados/dicionario_insumo/` sustentam os recortes temáticos das massas (`massas/base.py`, `base_1..5.py`, `filtro.py`, `peticao.py`, `mandado.py`). Conforme registrado no Draft 4 e em `01_consolidado.md`, a varredura DataJud para o micro-modelo de classificação fina por objetivo ficou sujeita ao critério de corte (*kill-switch*) de pelo menos `150.000` documentos validados.

---

#### 3. Convenções de Nomenclatura e Organização Física do Acervo

As convenções de nomeação (`SPEC-coleta-pje.md` e `SPEC-dataset-treino.md`) e a arquitetura de diretórios (`preparacao_datasets/configurador/paths.py`) asseguram rastreabilidade determinística entre processo, metadado e peça HTML sem hardcodear caminhos absolutos:

| Artefato | Padrão de Nomeação | Diretório Canônico (`configurador.paths`) | Observação |
|---|---|---|---|
| **Metadado principal** | `{processo}.json` | `DIR_METADADOS` (`dados/00_coleta_bruta/metadados_processos/`) | Contém as 5 chaves do detalhe + `info` do hit |
| **Metadado extra (hit > 0)** | `{processo}{k_s:03d}.json` | `DIR_METADADOS` | Usado quando a pesquisa CNJ retorna múltiplos hits (`k_s > 0`) |
| **Peça documental (HTML)** | `{processo}{k:03d}{detalhes_sanitizados}.txt` | `DIR_DOCUMENTOS` (`dados/00_coleta_bruta/documentos_processos/` ou `extracao_bruto/`) | Apesar da extensão `.txt`, o conteúdo é **HTML XHTML bruto** do PJe; espaços, `/` e `\` viram `_` |
| **Processo sem resultado** | `{processo}.json` | `DIR_PROCESSOS_VAZIOS` (`dados/00_coleta_bruta/processos_vazios/`) | Registro de ausência para garantir idempotência do *skip* |

##### Hierarquia das 5 Camadas em `preparacao_datasets/dados/`

1. **`00_coleta_bruta/`:** `metadados_processos/`, `processos_vazios/` e `documentos_processos/` (acervo imutável pós-coleta).
2. **`01_ner_pseudo_label/`:** `descoberta_base64/{tem,nao_tem}/` e `pseudo_labels/`.
3. **`02_auditoria_batimento/`:** `validacao_parser/{ok,falha,consolidado}/` e `batimento_parcial/{casos_parciais,contra_provas_texto,revalidacoes/}`.
4. **`03_amostras_segmentacao/`:** `amostra_balanceada_por_tipo/`, `profiling_estrutura/`, `massas_consulta/` e `relatorios_atributos/`.
5. **`04_corpus_processado/`:** `corpus_processado/{textos_limpos,secoes_segmentadas,datasets_treino,relatorios}/`.

A resolução dinâmica via `PJE_DATA_ROOT` em `preparacao_datasets/configurador/paths.py` e na ponte da raiz (`configurador/`) permite alternar entre o ambiente local e os volumes externos de processamento (`dados_experimentos/`).

---

#### 4. Inventário do Acervo Bruto e Reconciliação de Universos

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

##### Reconciliação Estrita entre Coleta, Texto Limpo e Segmentação

Conforme o protocolo de rigor quantitativo ([00_protocolo.md](00_protocolo.md)), os diferentes estágios do M1 operam em universos distintos e **não devem ser fundidos em um número único silencioso**:

| Universo | Contagem | Diferença / Critério | Fonte |
|---|---:|---|---|
| **Coleta bruta (HTML/TXT)** | **1.045.341** docs (`114.175` processos) | Acervo bruto da consulta pública PJe TRF3 | `docs/relatorio_incremental_ieee.tex` |
| **Censo de textos limpos** | **1.042.907** docs (`541.301.369` palavras; média `519,0`, mediana `161`) | `2.434` itens de diferença entre a contagem bruta publicada no 1º IEEE e o diretório consolidado `dados_experimentos/textos_limpos_total/` | `05_metricas_medidas_e_hipoteses.md` e `01_consolidado.md` |
| **Avaliação de segmentação** | **1.042.904** docs | Exclusão de `3` arquivos com zero palavras em `textos_limpos_total/` | `05_metricas_medidas_e_hipoteses.md` e Draft 4 |
| **Segmentados retidos (V1+V2)** | **1.041.566** (`99,87%`) | Retenção da regra V1+V2; `1.338` anomalias (`0,13%`) isoladas em `falha_segmento/` | `01_consolidado.md` e Draft 4 |

---

> **Documento original:** [`m1_captacao_ingestao/02_tratamento_limpeza_profiling_segmentacao.md`](m1_captacao_ingestao/02_tratamento_limpeza_profiling_segmentacao.md)

### M1 — Desdobramento 2: Primeiro Tratamento, Profiling Estrutural, Viabilidade e Segmentação em Texto Plano

Este documento consolida a engenharia de pós-chegada do **Milestone 1**: a unificação de registros via `CorpusItem`, a limpeza de ruído HTML/JSF, a microamostragem estratificada para profiling estrutural, o diagnóstico zero-shot de segmentação (Sentence-BERT e BERTopic) e a consolidação da massa segmentada em texto plano via pipeline de *Data Quality* V1+V2.

---

#### 1. Unificação de Registros Pós-Chegada (`CorpusItem`)

Conforme `SPEC-corpus-item.md` e `preparacao_datasets/tratamento_de_dados/dataset/corpus_item.py`, após a coleta bruta é necessário cruzar fontes originalmente dispersas por arquivo. A classe `CorpusItem` realiza o *join* determinístico pelo identificador estável do documento (`stem` do arquivo `.txt`/`.json`):

- **Entradas unificadas:** HTML bruto (buscado em ordem em `DIR_DOCUMENTOS`, `DIR_BATIMENTO_COMPLEMENTO` ou recursivamente em `DIR_AMOSTRAS`), metadado do processo (`metadados_processos`), texto limpo, `pseudo_labels`, registro de `batimento` (incluindo tupla `match_polo_ativo`, `match_polo_passivo`, `match_advogado` e `status`), `classe_judicial`, `assunto`, `segmentos` e `rotulos`.
- **Resiliência:** caminhos ou camadas ausentes produzem `None` em vez de interromper o iterador com exceções, permitindo filtros dedicados (`iterar_corpus`, `filtrar_corpus_prioritario` para Despachos/Atos Ordinatórios e `iterar_batimento`).

---

#### 2. Limpeza HTML/JSF e Normalização para Texto Plano

Os arquivos em `documentos_processos/*.txt` não são texto puro, mas páginas XHTML completas do PJe contendo cascas do framework **Ajax4jsf / RichFaces**, scripts de reCAPTCHA, folhas de estilo inline, barras de botões (`Imprimir`, `Gerar PDF`) e dezenas de imagens decorativas embutidas em `data:image/png;base64`. Esse boilerplate elevava o tamanho médio por arquivo bruto para **`~48 KB`** (`> 45 KB`) mesmo em peças com menos de 20 linhas de conteúdo jurídico útil.

Seguindo `SPEC-extracao-texto.md`, implementaram-se dois extratores complementares:

1. **Extrator de 1ª fase (`tratamento_de_dados/parsers/html_limpeza.py` — `extrair_texto_limpo_html`):**
   - Remove comentários HTML e descarta integralmente árvores de `script`, `style`, `noscript`, `svg`, `canvas`, `object`, `embed`, `iframe`, `head`, `meta` e `link`;
   - Purga tags `<img>` com `data:image` ou `src` superior a 200 caracteres (imagens Base64 de layout/brasão);
   - Converte `<br>` e `<hr>` em quebras de linha e insere quebras estruturais ao redor de tags de bloco (`p`, `div`, `h1`–`h6`, `li`, `tr`, `table`), normalizando espaços horizontais e linhas vazias excessivas.
2. **Extrator agnóstico normalizado (`processamento_dados/processamento/pipeline_ner_consolidado.py` — `extrair_texto_agnostico_pje`):**
   - Evolui a limpeza com normalização Unicode **`NFKC`** e padronização estrita de espaçamento para alinhamento exato de *character offsets* (`start`, `end`) na exportação multi-formato de NER.

##### Resultado Consolidado da Limpeza

- **Redução de armazenamento:** corte médio de **`78%`** no tamanho dos arquivos em disco (dado citado no 1º e 2º IEEE). *Nota metodológica de rigor ([relatorio.md](m1_captacao_ingestao/relatorio.md)):* essa taxa de `78%` refere-se exclusivamente à redução de bytes em disco frente ao HTML bruto, não devendo ser confundida com a cobertura de janela de `512` tokens.
- **Censo do acervo limpo (`dados_experimentos/textos_limpos_total/`):** **`1.042.907` arquivos de texto puro**, somando **`541.301.369` palavras** (`wc -w`), com média de **`519,0` palavras** e mediana de **`161` palavras** por documento (`05_metricas_medidas_e_hipoteses.md`).

---

#### 3. Microamostragem Física e Profiling Estrutural de HTML

Para evitar varreduras repetitivas de mais de 1 milhão de HTMLs durante o estudo de layout (`SPEC-profiling-estrutura.md` e `SPEC-batimento-ner.md`), construiu-se a microamostra estratificada física `amostra_dataset/` (`DIR_AMOSTRAS`):

- **Escala da microamostra:** `42` tipos documentais organizados em subpastas por tipo (`~200` a `~220` exemplos por tipo nas categorias principais, além de maior volume nas classes dominantes). Os relatórios registram **`21.119` arquivos indexados** na corrida de profiling estrutural (`preparacao_datasets/dados/03_amostras_segmentacao/profiling_estrutura/RELATORIO.md`, 12/08/2026) e **`21.670` documentos** no relatório incremental IEEE de agosto de 2026 (`docs/relatorio_incremental_ieee.tex`).

##### Achados da Corrida de Profiling Estrutural (`2026-08-12T19:05:48Z`)

O script `gerar_profiling_estrutura` avaliou **`2.543` documentos** (`n_por_tipo=80`, `seed=42`, `6` workers, `0` erros, `14,47 s`), substituindo valores variáveis (Base64, CNJ, IDs `j_id*`, hashes, timestamps, `ViewState`) pelo token `XXXXX` antes de calcular esqueletos estruturais (`shallow_sig_hash`):

| Critério / Achado | Medida na Amostra (`n = 2.543`) | Implicação para Extração e Segmentação |
|---|---|---|
| **Seletor global de teor (`div.folha`)** | **100,0% (`2.543 / 2.543`)** | Confirmou `div.folha` como container universal do conteúdo da peça dentro do shell PJe (`container-fluid content impresso`). |
| **Tokens universais de template** | `44` tokens a `100%`; `46` tokens a `≥95%` | Elementos de UI (`ui:Imprimir`, `ui:Gerar PDF`, `ui:ID do documento:`) aparecem em 100% das peças e devem ser descartados antes do corpo. |
| **Editor rico (`ProseMirror` / `bd-cabecalho` / `data-mostrar`)** | `~52%` global (ex.: `91%` em `Decisão_Extintiva_em_Recurso_Inominado`, `100%` `bd-assinatura` em decisões monocráticas) | Comum em peças decisórias; raro em certidões simples, exigindo fallback textual quando o editor rico não está presente. |
| **Presença de `data-polo` na amostra** | `~33%` global (`98%`–`99%` em decisões monocráticas terminativas) | Viável como *ground truth* fraco de NER, mas insuficiente como marcador universal de segmentação. |
| **Heterogeneidade interna dos tipos volumosos** | Poucos tokens HTML discriminativos `≥80%` em Despacho, Sentença, Certidão e Ato Ordinatório | Demonstrou que a segmentação robusta deve apoiar-se em **âncoras textuais** (`Vistos`, `DECIDO`, `CERTIFICO`, `INTIME-SE`, `Defiro`, `Cumpra-se`, `FUNDAMENTO`, `Publique-se`) e não apenas em classes CSS. |

---

#### 4. Premissa de Texto Plano e Estudo de Viabilidade (SBERT × BERTopic)

##### 4.1. Premissa Mandatória: Segmentação Agnóstica ao HTML

Conforme estabelecido no 2º relatório incremental IEEE (Draft 4, Seção III-A), o micro-modelo de segmentação **não pode depender de tags HTML ou atributos do DOM do PJe**. Em produção forense realista, o sistema ingere petições anexadas em PDF, peças digitalizadas via OCR e mensagens de e-mail com citações judiciais — entradas desprovidas de marcação JSF/ProseMirror. Portanto:

- Os scripts baseados em HTML/DOM (`segmenta_documento.py` e heurísticas V1+V2) atuaram **exclusivamente na fase offline de preparação de dados** como fatiadores heurísticos para produzir o dataset rotulado de treino em texto puro.

##### 4.2. Diagnóstico Zero-Shot com Sentence-BERT e BERTopic (`n = 80` documentos, `1.150` unidades)

Antes de construir o dataset massivo e treinar segmentadores supervisionados, conduziu-se um estudo duplo (`RELATORIO_sbert_vs_segmentos.md` e `RELATORIO_bertopic_vs_segmentos.md`, `2026-08-13`) sobre **`80` documentos** (`n_por_tipo=10`, `seed=42`) divididos em **`1.150` unidades/parágrafos** (`1.126` após filtrar `outro`), usando embeddings **`sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`** e split estratificado por documento (`GroupShuffleSplit`, `test_size=0,3`):

###### Resultados Sentence-BERT (`RELATORIO_sbert_vs_segmentos.md` e Tabela II do Draft 4)

| Estratégia Avaliada | Acurácia | F1-Macro | F1-Weighted | Pureza / F1-Corte | Detalhamento por Classe / Observação |
|---|---:|---:|---:|---:|---|
| **Classificador por Centróides** | `0,6667` | `0,5683` | `0,7198` | — | F1: Cabeçalho `0,77`, Corpo `0,78`, Assinatura `0,65`, Footer `0,07` (`support=2`) |
| **$k$-NN ($k=5$, split treino/teste)** | **`0,8912`** | **`0,6616`** | **`0,8840`** | — | F1: Cabeçalho `0,83`, Corpo `0,85`, **Assinatura `0,97`**, Footer `0,00` (`support=2`) |
| **Change-Point (cosseno linear, janela ±1)** | — | — | — | **`0,6297`** | Threshold quantil `0,1993`; Precision `0,4969`, **Recall `0,8595`** (`159` TP / `161` FP / `26` FN) |
| **K-Means ($k=4$, não-supervisionado)** | — | `0,3060`* | `0,1759`** | `0,6075` | *Reportado como NMI (`0,3060`); **Reportado como ARI (`0,1759`) |
| **Protótipos Manuais (NN)** | `0,4805` | `0,3591` | — | — | Baixa cobertura sem calibração por exemplo real |

> **Nota de auditoria (Draft 3 → Draft 4):** o resumo do Draft 3 referia-se equivocadamente a `0,8912` como F1-macro; o Draft 4 corrigiu explicitamente a leitura conforme a Tabela II e `RELATORIO_sbert_vs_segmentos.md`: **`0,8912` é a Acurácia** e **`0,6616` é o F1-Macro** (puxado para baixo pela classe `footer`, que possuía apenas `support=2` no split de teste).

###### Resultados BERTopic (`RELATORIO_bertopic_vs_segmentos.md`)

- **Configuração:** `19` tópicos induzidos sobre `1.150` parágrafos dos `80` documentos.
- **Métricas globais:** *Homogeneity* `0,6286`, ***Completeness* `0,2837`**, *V-measure / NMI* `0,3909`, *ARI* `0,2290`.
- **Pureza e ordenação:** pureza média **por tópico** de **`0,8459`** (`9` tópicos de *chrome* PJe com pureza `≥0,85`), porém pureza média **por segmento gold** de apenas `0,3339` (ex.: `cabecalho` `0,18`, `corpo` `0,56`, `assinatura` `0,22`). A sequência temporal canônica emergiu em **`71/80` (`88,8%`)** dos documentos, mas `12` tópicos misturaram *chrome* com teor.

###### Conclusão do Diagnóstico

As representações densas em texto plano separam naturalmente o *chrome* institucional (cabeçalho/assinatura eletrônica) do corpo argumentativo. Contudo, como a fundamentação jurídica se dispersa em dezenas de subtópicos semânticos (baixa *completeness* `0,2837`) e o *change-point* não-supervisionado gera muitos falsos positivos internos (`161` FP), abordagens puramente zero-shot/não-supervisionadas não bastam para delimitação exata — consolidando a decisão de gerar uma massa maciça fatiada em texto puro para **treinamento supervisionado em M5**.

---

#### 5. Segmentação Heurística em Escala Total e *Data Quality* V1+V2 (`99,87%` de Retenção)

##### 5.1. Fatiador Heurístico Offline (`segmenta_documento.py`)

O módulo `preparacao_datasets/tratamento_de_dados/validacao/segmenta_documento.py` implementa a detecção offline de blocos usando âncoras combinadas de HTML e texto:

- **Âncoras:** brasão (`data:image/`), imagem e texto de assinatura (`imgSign.png`, `"Assinado eletronicamente por:"`), identificador (`"ID do documento:"`), botões de rodapé (`"Imprimir"`, `"Gerar PDF"`, `imgCodBarras`), marcadores de início de teor (`TEOR_INICIO_RE`: `Vistos`, `DECIDO`, `Relatório`, `CERTIFICO`, `ACORDAM`, `FUNDAMENTO`, `DISPOSITIVO`, `Trata-se`, `Cuida-se`) e rótulos de polos/advogados (`POLO_ROTULO_RE`, `ADVOGADO_ROTULO_RE`).
- **Classificação de segmentabilidade:** `SEGMENTAVEL` (âncora de cabeçalho + âncora de assinatura), `PARCIAL` (apenas uma das âncoras) e `NAO_SEGMENTAVEL`.

##### 5.2. Pipeline de *Data Quality* em Dois Estágios (V1 + V2)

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

#### 6. Módulos Complementares de Preparação em `processamento_dados/`

O tronco `processamento_dados/` atua como ponte entre `preparacao_datasets/` e os experimentos de modelagem (`M2`+):

1. **Profiling estatístico de palavras e janelas (`processamento_dados/profiling/01_relatorio_distribuicao_tokens_por_tipo.py`):**
   - Varre `dados_experimentos/textos_limpos_total/`, calcula estatísticas descritivas de box-plot (`min`, `P10`, `Q1`, `mediana`, `Q3`, `P90`, `P95`, `P99`, `max`, `IQR`) e estima cobertura em janelas de contexto (`<=512`, `<=800`, `<=1024`, `<=2048`, `>2048` tokens usando fator empírico `1,32`).
   - Corrige anomalias de nomeação causadas por múltiplos parênteses no nome do arquivo por meio de `trata_tipo_ultimo_parenteses()`.
2. **Espelho leve de inspeção (`processamento_dados/scripts_preparacao/01_gerar_dados_experimentos_mini.py`):**
   - Cria uma árvore espelhada `dados_experimentos_mini/` preservando schema completo para leitura rápida sem varrer diretórios de 1M+ arquivos (amostrando primeiras `N` linhas de `.jsonl`, um arquivo por tipo até `--teto-exemplos` e checando escrita real em montagens NFS com `pode_criar_arquivo()`).
3. **Dicionários TPU (`processamento_dados/dicionario_insumo/`):**
   - Mantém `classes.json` e `assuntos.json` localmente para enriquecimento e mapeamento de domínio sem dependência contínua da rede.

---

> **Documento original:** [`m1_captacao_ingestao/03_ner_pseudo_labels_batimento_zeroshot.md`](m1_captacao_ingestao/03_ner_pseudo_labels_batimento_zeroshot.md)

### M1 — Desdobramento 3: Pseudo-Labels Base64, Auditoria de Batimento, Evolução Multi-Formato e Descoberta Zero-Shot de NER

Este documento consolida toda a linhagem da primeira série de NER do projeto — desde a descoberta de metadados em Base64 no código-fonte HTML do PJe, passando pelas três fases de auditoria/revalidação dos casos de *Match Parcial* e pelo enriquecimento pós-zero-shot para **279.323 documentos em cinco formatos**, até a execução da suíte completa de **Descoberta Zero-Shot (`HW`, `E0`–`E6`)** e o benchmark em escala total sobre **198.048 documentos**.

---

#### 1. Descoberta e Extração de Pseudo-Labels Nativos em Base64

Para superar o gargalo de anotação manual em escala de centenas de milhares de peças jurídicas (`SPEC-batimento-ner.md`), a inspeção do DOM do PJe revelou atributos JSON codificados em Base64 injetados pelo framework de renderização em tags `div`:

- **`data-polo`:** objeto JSON estruturado contendo as partes e representantes do processo (`polo_ativo`, `polo_passivo`, `representante_polo_ativo`, `representante_polo_passivo`, `terceiro_interessado`).
- **`data-mostrar`:** flags booleanas de visibilidade das partes e representações na folha do documento.

##### Mecânica da Descoberta e Extração (`tratamento_de_dados/profiling/`)

1. **`checa_perfil.py` (`cacador_base64_json_avancado`):** percorre a árvore DOM via `selectolax.parser.HTMLParser`, descarta tags visuais/não-textuais (`img`, `svg`, `source`, `link`, `script`, `style`, `meta`), aplica a heurística de prefixo Base64 para JSON (`ey` indicando `{"` e `Wy` indicando `["`), normaliza Base64 URL-safe (`-`/`_` → `+`/`/`), corrige padding `=` e valida o `json.loads()`.
2. **`extrai_pseudo_ner.py` (`extrair_e_salvar_entidades`):** localiza `div[data-polo], div[data-mostrar]`, decodifica ambos os payloads e persiste o JSON de pseudo-label por documento em `DIR_PSEUDO_LABEL` (`dados/01_ner_pseudo_label/pseudo_labels/`).

```mermaid
flowchart LR
    HTML["HTML Bruto PJe (1.045.341 docs)"] --> DISC["Descoberta Base64 (checa_perfil.py)"]
    DISC -->|"279.326 com Base64 (2º IEEE)"| EXT["Extração data-polo / data-mostrar"]
    EXT --> BAT["Batimento Parser x Base64 (checa_label + checa_match)"]
    BAT -->|"Match Total: 191.924 / Parcial: 6.110 / Sem: 14"| CONS["DIR_VALIDA_CONSOLIDADO (198.048 docs, 1.725.971 spans)"]
    BAT -->|"Sem data-polo: 81.278 (99,8% só data-mostrar)"| FALHA["DIR_VALIDA_FALHA (81.278 docs c/ acessórias)"]
    CONS --> ZS["Benchmarking Zero-Shot (E0-E6: 198.048 docs, 14,45M preds)"]
    CONS --> DQ["Data Quality Pós-Zero-Shot (pipeline_ner_consolidado.py)"]
    FALHA --> DQ
    DQ --> NER279["Massa NER Final: 279.323 docs (BIO, BIOES, ChatML, Inline, Span)"]
```

---

#### 2. Reconciliação Rigorosa dos Cinco Universos de NER

Ao longo do projeto, cinco universos distintos de auditoria e rotulagem foram publicados com fontes próprias. Conforme regra estrita de [00_protocolo.md](00_protocolo.md), **esses números pertencem a etapas/recortes distintos e nunca devem ser somados entre si**:

| Universo | Total de Documentos | Composição Exata | Papel Metodológico | Fonte |
|---|---:|---|---|---|
| **1. Auditoria do 1º IEEE (Agosto/2026)** | **135.774** | `108.556` Match Total (`79,95%`) · `26.510` Match Parcial (`19,53%`) · `708` Sem Match (`0,52%`) | Primeira prova de viabilidade do batimento (sobre subconjunto inicial com `39,0%` de cobertura Base64 útil em `681.363` varridos / `135.066` válidos) | `docs/relatorio_incremental_ieee.tex` (Tabela II) e `SPEC-batimento-ner.md` |
| **2. Revalidação dos Hard Examples** | **26.510** | `21.150` promovidos a `MATCH_TOTAL` (`79,8%`) · `5.360` residuais (`20,2%`) | Auditoria e recuperação exclusiva dos `26.510` `MATCH_PARCIAL` de `batimento_label/` em 3 fases (`dict`, `ataque dict`, `ataque list`) | `docs/experimentos_anteriores/relatorio_final_batimento_ner.md` |
| **3. Varredura Base64 do 2º IEEE** | **279.326** | `191.924` Match Total (`68,71%`) · `6.110` Match Parcial (`2,19%`) · `14` Sem Match (`0,01%`) · `81.278` Ignorados sem `data-polo` (`29,10%`) | Varredura global de todos os `1.045.341` HTMLs pelo motor unificado de batimento | `docs/relatorio_incremental_2_ieee.tex` (Tabela I) |
| **4. Benchmarking Zero-Shot (E1 Full)** | **198.048** | `191.924 + 6.110 + 14` (`1.725.971` entidades silver `encontrados[]`) | Universo oficial do benchmark zero-shot (`DIR_VALIDA_CONSOLIDADO`) | `RELATORIO_PERFORMANCE_NER.md` e Draft 4 |
| **5. Dataset Multi-Formato Pós-*Data Quality*** | **279.323** | Exportado simultaneamente em `bio`, `bioes`, `chatml`, `inline` e `span` (+ recortes `_menor`) | Massa final consolidada de NER em `dados_experimentos/ner/` após filtros pós-zero-shot e enriquecimento estrutural | `01_consolidado.md` e Draft 4 |

---

#### 3. Auditoria de Batimento e Revalidação em Três Fases dos `26.510` Casos Parciais

O conjunto de **`26.510`** registros originalmente classificados como `MATCH_PARCIAL` em `batimento_label/` (exatamente 1 ou 2 acertos entre `match_polo_ativo`, `match_polo_passivo` e `match_advogado`) foi submetido a um ciclo completo de diagnóstico e revalidação via `preparacao_datasets/tratamento_de_dados/validacao/` (`checa_label.py`, `checa_match.py`, `revalidador.py`).

##### 3.1. Engenharia do Matcher Resiliente (`checa_match.py`)

O módulo `checa_match.py` resolveu falhas artificiais de comparação entre o parser regex (`PADRAO_POLO_ATIVO`, `PADRAO_POLO_PASSIVO`, `PADRAO_ADVOGADO` em `checa_label.py`) e os payloads Base64 heterogêneos:

- **Limpeza de papéis colados (`limpar_nome_parte` / `_ROLES_TRAILING`):** remove sufixos processuais anexados pelo PJe na mesma string (`SUCEDIDO`, `APELANTE`, `EXEQUENTE`, `LITISCONSORTE`, `PROCURADOR`, `CURADOR ESPECIAL`, etc.).
- **Normalização e guarda bidirecional (`normalizar_para_comparacao`, `_nome_casa`):** aplica normalização `NFKD` ASCII alfanumérica em minúsculas e aceita inclusão mútua (`label ⊆ parser` ou `parser ⊆ label` com comprimento mínimo `≥ 5` caracteres para evitar falsos positivos por iniciais).
- **Polimorfismo de schema (`extrair_partes_normalizadas`, `data_polo_tem_schema_dict`):** suporta `polo_ativo` / `polo_passivo` nos quatro formatos observados no PJe (`dict {tipo, partes}`, `list[dict]`, `list[str]` e `str`).
- **Prevenção de roubo de nome entre polos (`checa_label.py`):** restringiu papéis como `SUCESSOR`, `SUCEDIDO`, `CRIANÇA INTERESSADA` e `ESPÓLIO` ao padrão de polo ativo porque, quando presentes antes do réu no HTML, faziam o regex de passivo capturar o nome errado.

##### 3.2. Progressão das Três Fases (`relatorio_final_batimento_ner.md`, `ataque_list_resultado.md`, `diagnostico_match_parcial_12661.md`)

| Fase | Escopo | `MATCH_TOTAL` Ganhos | Acumulado | Ainda Parcial |
|---|---|---:|---:|---:|
| **Batimento original** | `26.510` casos parciais (`batimento_label/`) | — | `0` | `26.510` |
| **1. Revalidação schema `dict`** (`batimento_label_revalidado`) | Casos com schema `dict` | `12.031` | `12.031` | — |
| **2. Ataque `dict` residual** (`…_ataque`) | Reparse HTML com regex ampliada em `dict` | `1.818` | `13.849` | `12.661` |
| **3. Ataque schema `list`** (`…_ataque_list`) | `8.388` (`FFT` + `FTT` + `TFT`) de `12.628` casos `list` | `7.301` | **`21.150` (`79,8%`)** | **`5.360` (`20,2%`)** |

*Achado diagnóstico intermediário (`diagnostico_match_parcial_12661.md`):* nos `12.661` residuais pós-ataque dict (`12.628` `list_of_dict` + `33` dict estruturais), rodar o matcher sem reparsear o HTML produzia **`0 / 12.628`** promoções; já o reparse em amostra estratificada (`n=267`, `seed=42`) previu `~56,9%` de recuperação real. Executado o ataque em todos os `8.388` casos recuperáveis (`FFT`, `FTT`, `TFT`), obtiveram-se **`0` erros de parse**, **`0` `SEM_MATCH`** e **`7.301` promoções**:

| Estrato Antes `(Ativo, Passivo, Adv)` | Volume Processado | Promovidos a `MATCH_TOTAL` | Taxa de Promoção | Residual |
|---|---:|---:|---:|---:|
| `(False, False, True)` — `FFT` | `5.041` | `4.730` | **`93,8%`** | `311` |
| `(False, True, True)` — `FTT` | `2.541` | `2.490` | **`98,0%`** | `51` |
| `(True, False, True)` — `TFT` | `806` | `81` | `10,0%` | `725` |
| **Total do Ataque List** | **`8.388`** | **`7.301`** | **`87,0%`** | **`1.087`** |

##### 3.3. Anatomia dos `5.360` Residuais e Estratificação de Uso no Treino

| Cluster | Tupla `(A, P, Adv)` | Quantidade | % dos `5.360` | Natureza do Fenômeno | Política de Uso no Treino NER |
|---|---|---:|---:|---|---|
| **B — TTF** | `(T, T, F)` | **4.133** | `77,1%` | Polos corretos; advogado presente apenas no Base64 e ausente no texto da peça | ***Silver* de PARTES apenas.** **Nunca promover a rótulo positivo de advogado** nem incluir advogado no loss de span |
| **C — TFT** | `(T, F, T)` | **1.025** | `19,1%` | Passivo falha (regex captura advogado ou papéis atípicos como `RECORRENTE`/`APELANTE`) | **Hold-out / debug de parser** (`~1.087` somando `D`/`E` do list); não misturar no *silver* ratificado |
| **F — FTF / TFF** | `(F, T, F)` + `(T, F, F)` | **107** | `2,0%` | Capturas ruidosas (prazos/cláusulas) ou polo único (`86 + 21`) | **Quarentena / exclusão** do treino supervisionado estrito |
| **D/E — FFT / FTT** | `(F, F, T)` + `(F, T, T)` | **62** | `1,2%` | Resíduos de layout atípico pós-reparse (`39 + 23`) | Hold-out / auditoria pontual |
| **G — Estrutural dict** | — | **33** | `0,6%` | Papéis multi-parte (`LITISCONSORTE`, `ASSISTENTE`, `SUCEDIDO`) excluídos propositalmente | Canal multi-parte / quarentena |
| **Total Residual** | | **`5.360`** | **`100,0%`** | | Frente a **`21.150` (`79,8%`)** promovidos a *silver* ratificado (`MATCH_TOTAL`) |

---

#### 4. Tratamento dos `81.278` Ignorados, Entidades Acessórias e Evolução para `279.323` Docs em 5 Formatos

##### 4.1. Recuperação dos `81.278` Ignorados e Entidades Acessórias

Na varredura global do 2º IEEE (`279.326` documentos com Base64), **`81.278` (`29,10%`)** possuíam o atributo `data-mostrar` (`99,8%` dos casos), mas omitiam o objeto `data-polo` — tratando-se majoritariamente de certidões automatizadas, atos de mero expediente e despachos de inspeção. Para preservar esse volume sem corromper o conjunto supervisionado de polos (`DIR_VALIDA_CONSOLIDADO`), o runner aditivo `03.1_run_validacao_batimento` gravou essas peças em `DIR_VALIDA_FALHA` com texto limpo e **entidades acessórias** extraídas deterministicamente:

- `ASSINATURA` (magistrados/servidores signatários);
- `PRAZO` (termos temporais preclusivos);
- `ORGAO_JULGADOR` (varas, gabinetes, JEFs e turmas);
- `NUMERO_PROCESSO` (número CNJ canônico `7-2.4.1.2.4`).

##### 4.2. Exportação Inicial e Refinamento Pós-Zero-Shot (`279.323` Documentos, 5 Formatos)

Inicialmente, `preparacao_datasets/tratamento_de_dados/dataset/exportador_ner.py` (`extrair_nomes_do_data_polo`, `alinhar_spans_no_texto`, `converter_para_bio`, `exportar_corpus_item_para_hf_json`) alinhava `POLO_ATIVO`, `POLO_PASSIVO`, `ADVOGADO` e `TERCEIRO` ao texto limpo gerando BIO/IOB2 e spans.

Após os diagnósticos das corridas zero-shot (Draft 3 → Draft 4), o pipeline foi evoluído em `processamento_dados/processamento/pipeline_ner_consolidado.py` e na trilha `dados_experimentos/ner/`. Combinando algoritmos legados de controle de petições com novos extratores e ciclos iterativos de *Data Quality*, removeram-se prefixos residuais (*"Assinado eletronicamente por:"*, *"no prazo de"*), isolaram-se inscrições de **`OAB`** (UF + número via `RE_REPRESENTANTE`), incorporaram-se `DATA_HORA` e `VALOR_CAUSA` e reconciliaram-se fronteiras exatas de caracteres.

O resultado elevou a base rotulada de alta qualidade para **`279.323` documentos**, exportados simultaneamente em **cinco esquemas de anotação** em `dados_experimentos/ner/` (com versões integrais e subamostras `_menor`):

1. **`bio/` (`bio_menor/`):** esquema IOB2 clássico para encoders bidirecionais (`BERTimbau-large` e `STJ-IRIS`).
2. **`bioes/` (`bioes_menor/` / `bioses`):** esquema BIOES distinguindo tokens unitários (`S-`) e de fechamento (`E-`) para reduzir quebras em nomes extensos de partes e órgãos julgadores.
3. **`chatml/` (`chatml_menor/`):** estrutura conversacional (`sistema`/`usuário`/`assistente`) para SFT de modelos generativos causais.
4. **`inline/` (`inline_labels/`, `target_inline_labels/`, `inline_menor/`):** delimitação de entidades diretamente embutida na sequência textual.
5. **`span/` (`spam_labels/`, `span_menor/`):** lista de índices exatos `(start, end, label)` para realinhamento agnóstico a qualquer tokenizador (`offset_mapping`).

*(Nota: em `docs/experimentos/ner/zeroshot/relatorio_ner.md`, uma inspeção do recorte `bioes_menor/base_test.jsonl` de `1.000` documentos / `7.483` spans confirmou `0` quebras BIOES, `0` tokens com espaço interno e as 11 classes de papéis do schema final: `POLO_ATIVO`, `ADVOGADO`, `OAB`, `NUMERO_PROCESSO`, `MAGISTRADO`, `POLO_PASSIVO`, `DATA_HORA`, `PRAZO`, `TERCEIRO`, `ORGAO_JULGADOR` e `VALOR_CAUSA`).*

---

#### 5. Suíte de Descoberta Zero-Shot (`HW`, `E0`–`E6`) e Mismatch Ontológico

A suíte documentada em `docs/experimentos_anteriores/` (`teste_label_modelo/descobre_entidades/`) avaliou checkpoints públicos *off-the-shelf* **sem fine-tuning**, utilizando arquitetura desacoplada por *fan-out* (cada `E*` lê `repo_entrada` de forma independente e grava em `saida` sem encadear arquivos).

##### 5.1. Matriz dos Experimentos (`HW`, `E0`–`E6`)

| Experimento | Módulo | Objetivo | Modelo / Ferramenta | Papel no Fluxo |
|---|---|---|---|---|
| **`HW`** | `e_hw.py` | Sonda GPU, CUDA, VRAM livre (`RTX 5060 Ti ~15,5 GB`), `bf16` e Flash SDP | `torch.cuda` + `nvidia-smi` | Gate de infraestrutura antes das inferências |
| **`E0`** | `e_0.py` | Valida schema JSON (`id`, `conteudo`, `encontrados[]`) e distribuição silver | I/O puro (*prefix scan* 500 ou full) | Gate de integridade do corpus |
| **`E1`** | `e_1.py` | Inferência token-classification com janela deslizante (`512` / `stride=128`) e fusão por maior score | `LeNER-base`, `LeNER-large`, `legal-BERT-NER` | **Benchmark oficial em 3 camadas** |
| **`E2`** | `e_2.py` | Inferência zero-shot guiada por descritores em dois labelsets (`lener` vs `pje`) | `urchade/gliner_multi-v2.1` | Contraste zero-shot com taxonomia PJe aberta |
| **`E3`** | `e_3.py` | Diagnóstico de vocabulário (`[UNK]`, truncamento em 512, quebra de nomes próprios) | `stjiris/bert-large-portuguese-cased-legal-mlm` | Insumo direto para expansão de vocabulário e DAPT (M2/M3) |
| **`E4`** | `e_4.py` | *Blinded-NER* sem taxonomia fixa (texto truncado em `3.500` chars) | Ollama (`llama3.1:8b`), OpenAI (`gpt-4o-mini`), Gemini (`gemini-1.5-flash`) | Contraste recall vs precisão aberta sem labels prévios |
| **`E5`** | `e_5.py` | Auditoria comparativa formal em 3 camadas × 2 modos (`exact` / `overlap`) | Reutiliza pipeline `E1` | Matriz formal de mismatch ontológico |
| **`E6`** | `e_6.py` | Exportação do contrato canônico `{id, texto, pred_spans, modelo, tokenizer}` | Reutiliza pipeline `E1` | Interface formal para a etapa de fine-tuning |

##### 5.2. O Desafio do Mismatch Ontológico

Os checkpoints públicos foram treinados no dataset **LeNER-Br** (focado em acórdãos de STF/STJ e legislação estática, com rótulos `PESSOA`, `ORGANIZACAO`, `LOCAL`, `TEMPO`, `LEGISLACAO`, `JURISPRUDENCIA`), enquanto o silver PJe TRF3 rotula papéis processuais (`POLO_ATIVO`, `POLO_PASSIVO`, `ADVOGADO`, `TERCEIRO`, `ORGAO_JULGADOR`, `NUMERO_PROCESSO`, `PRAZO`, `ASSINATURA`, `DATA_HORA`).

Para medir o desempenho sem distorção, `infra/avaliacao.py` estruturou três camadas:
1. **`menção` (*untyped*):** avalia apenas se o intervalo de caracteres toca uma entidade real, ignorando o tipo.
2. **`lener` (mapeado):** traduz papéis PJe via `MAPA_PJE_PARA_LENER` (ex.: `POLO_ATIVO`/`ADVOGADO`/`ASSINATURA` → `PESSOA`; `POLO_PASSIVO`/`TERCEIRO`/`ORGAO_JULGADOR` → `ORGANIZACAO`; `PRAZO`/`DATA_HORA` → `TEMPO`).
3. **`pje` (papéis estritos):** compara diretamente o rótulo PJe cru.

---

#### 6. Resultados do Benchmarking Zero-Shot em Escala Total (`198.048` Documentos)

Conforme `RELATORIO_PERFORMANCE_NER.md` e a Tabela III do Draft 4, executou-se a corrida **full** do `E1` sobre todos os **`198.048` documentos** de `DIR_VALIDA_CONSOLIDADO` (**`1.725.971` entidades silver**, `seed=42`), totalizando **`14.445.475` predições**:

| Modelo Avaliado | Modo | P (Menção) | R (Menção) | F1 (Menção) | P (LeNER) | R (LeNER) | F1 (LeNER) | F1 (PJe)* | Predições Totais |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`LeNER-base`** | Overlap | `0,2765` | **`0,8487`** | `0,4171` | `0,2294` | `0,7041` | `0,3461` | `0,0000` | `5.297.230` |
| **`LeNER-base`** | Exact | `0,1343` | `0,4123` | `0,2026` | `0,1301` | `0,3992` | `0,1962` | `0,0000` | `5.297.230` |
| **`LeNER-large`** | Overlap | `0,2959` | `0,8398` | `0,4376` | `0,2486` | **`0,7057`** | `0,3677` | `0,0000` | `4.898.740` |
| **`LeNER-large`** | Exact | `0,1436` | `0,4077` | `0,2124` | `0,1390` | `0,3946` | `0,2056` | `0,0000` | `4.898.740` |
| **`legal-BERT-NER`** | Overlap | **`0,3162`** | `0,7786` | **`0,4498`** | **`0,2810`** | `0,6918` | **`0,3997`** | `0,0000` | **`4.249.505`** |
| **`legal-BERT-NER`** | Exact | **`0,1682`** | **`0,4142`** | **`0,2393`** | **`0,1612`** | `0,3969` | **`0,2293`** | `0,0000` | **`4.249.505`** |

*\*Nota: `F1 (PJe) = 0,0000` em todas as cabeças e modos (TP = `0`), pois nenhum checkpoint público emite papéis processuais do PJe. Na camada `menção-overlap`, os TP foram `1.464.746` (`LeNER-base`), `1.449.388` (`LeNER-large`) e `1.343.841` (`legal-BERT-NER`).*

##### Achados e Decisões Metodológicas Derivadas

1. **Viés da amostra `n=50`:** na corrida preliminar com `50` docs (`n_silver=429`), o `LeNER-large` registrou Recall de menção-overlap de `0,8904` contra `0,8398` no full (`Δ +0,0506`), provando que amostras pequenas superestimam a cobertura e justificando a execução em escala total.
2. **A armadilha do F1 em *silver* incompleto:** como `encontrados[]` não rotula todas as citações de pessoas/datas fora dos papéis de cabeçalho, modelos que predizem menos parecem ter F1 maior (`legal-BERT-NER` F1 `0,4498`), porém deixam de fora **`22,14%` das entidades reais (`382.130` spans *silver* omitidos)** — erro crítico no domínio processual.
3. **Eleição do baseline oficial (`LeNER-large`):** atingiu Recall de menção-overlap de **`0,8398`** (apenas `0,89 pp` abaixo do base), liderou o **Recall com tipo LeNER (`0,7057`)** e suprimiu **`398.490` predições excedentes (`-7,52%`)** em comparação ao `LeNER-base`.
4. **Confirmação posterior em `NER-10` e `NER-11` (`00_indice_relatorio_ner.md`):** em `27.932` docs (`211k` spans) no schema `BIOES`, `legal-bert-ner-base` e `ner-bert-base-lener` repetiram **`f1_cauda = 0,0000`** (`0` papéis processuais).
5. **Justificativa empírica para M2–M5 (DAPT + Fine-tuning + Hipótese das 3 Camadas):** o zero estrutural em papéis PJe e a distância entre acórdãos do LeNER-Br e peças operacionais do TRF3 motivaram o uso pareado de **`BERTimbau-large`** (Camada 1: PT-BR geral) e **`STJ-IRIS`** (Camada 2: jurídico superior) antes do DAPT/TAPT no PJe TRF3 (Camada 3) e do fine-tuning supervisionado sobre os `279.323` documentos rotulados.

> **Cruzamento com os resultados finais treinados (M5):** o confronto completo entre esta sondagem zero-shot de M1 e os modelos finais em `resumo_experimentos/ner/finetune/modelos_treinados/` (`ner_stjiris`, `ner_bert`, `ner_stjiris_desotimizado` e `smoke_*`) encontra-se em [../comparativos/comparacao_sondagem_zero_shot_finetuning.md](comparativos/comparacao_sondagem_zero_shot_finetuning.md).

---

## Parte 2 — M2: Retokenização, Deduplicação, Shards e Tratamento de Dados


> **Documento original:** [`m2_retokenizacao_dataset/relatorio.md`](m2_retokenizacao_dataset/relatorio.md)

### M2 — Relatório Consolidado de Retokenização, Refundação de Corpus e Engenharia de Datasets

**Estado do Marco:** **Fechado** (tokenização fechada em `2026-11-12`, profiling em `2026-11-16`, deduplicação `Drain + TF-IDF` em `2026-11-24`, auditoria TVD das 7 massas e 8 buckets em `2026-12-01`, consolidação integral em `2026-12-07`).

Este relatório consolida o **Milestone 2** — a camada de refundação, retokenização, redução de escala e engenharia de *buckets* que interliga o acervo bruto/tratado do [M1](m1_captacao_ingestao/relatorio.md) aos ciclos de pré-treino adaptativo ([M3](m3_dapt_fundacao/relatorio.md)), TAPT ([M4](m4_taps/relatorio.md)) e ajuste fino supervisionado ([M5](m5_finetune_testes/relatorio.md)). Partindo da refundação de segmentação (`99,87%` de retenção em `1.041.566` documentos), censo tri-modal (`1.042.907` textos) e NER limpo (`279.323` docs), o marco entrega **expansão cirúrgica de vocabulário *cased* com inicialização pela média dos subwords** (`67.212` e `67.030` tokens), **deduplicação estrutural `Drain + TF-IDF` abaixo do teto de `500.000` documentos** (`455.953` retidos, fator `2,28×`) com prova formal de invariância por **Total Variation Distance (`TVD`)**, e **família completa de geradores de *buckets* binários `np.memmap`** para MLM, NER, Classificação e CLM sob *Competence-based Curriculum Learning* sem vazamento por `processo_id`.

---

#### Mapa da Documentação do M2

| Documento | Papel e Conteúdo |
|---|---|
| **[relatorio.md](m2_retokenizacao_dataset/relatorio.md)** *(este arquivo)* | Síntese executiva, ponte da refundação V1→V2, esclarecimento `Drain + TF-IDF` vs `MinHash LSH`, invariância `TVD`, ganho `IEOT` multi-arquitetura, síntese para o IEEE e transição M2 → M3/M5 |
| **[00_refundacao_corpus_ner_segmentacao_e_pipeline.md](m2_retokenizacao_dataset/00_refundacao_corpus_ner_segmentacao_e_pipeline.md)** | Reestruturação `docs/melhorar/`, `processamento_dados/`, Segmentação V1→V2 (`55.410` *edge cases* → `99,87%`), Censo tri-modal + bug `trata_tipo_arquivo` (`147` vs `44`), NER Padrão Limpo V2 e transição pré-buckets (`exportadores/` e `scripts_experimentos/ner/`) |
| **[01_retokenizacao_e_expansao_vocabulario.md](m2_retokenizacao_dataset/01_retokenizacao_e_expansao_vocabulario.md)** | `base_comum/tokenizer` (`BC-01..14`, `01.5`, `01.6`), scripts `scripts_experimentos/preparacao_modelo/01..04`, extensão *cased* `67.212`/`67.030`, inicialização pela média dos subwords (`tokens_adicionados.joblib`) e fertilidade |
| **[02_deduplicacao_drain_tfidf_e_invariancia_tvd.md](m2_retokenizacao_dataset/02_deduplicacao_drain_tfidf_e_invariancia_tvd.md)** | `Drain + TF-IDF` (`06_deduplicacao_tfidf_template.py`), `manifesto_deduplicacao.json`, evolução `adaptacao/` → `subamostrar_massa_fiel.py`, `TVD` nas 7 massas (`250k..25k`), catálogo de meta-arquivos e [`comparacao_massas.ipynb`](tratamento_dados/comparacao_massas.ipynb) |
| **[03_profiling_ieot_curriculum_e_buckets.md](m2_retokenizacao_dataset/03_profiling_ieot_curriculum_e_buckets.md)** | Guiraud + Lei de Heaps ($\beta_H=0,52$), temperaturas $P_i$ e $I_d$, profiling multi-arquitetura (`BERT 512`, `Qwen 8k/16k`), argumento $O(L^2)$, família `dataset_creator_{bert_mlm,bert_ner,bert_cls,qwen_clm,causal}` e [`comparacao_buckets.ipynb`](tratamento_dados/comparacao_buckets.ipynb) |
| **[04_fator_curriculum_e_analise_balanceamento.md](m2_retokenizacao_dataset/04_fator_curriculum_e_analise_balanceamento.md)** | Isolamento matemático e teórico do fator composto de *curriculum* (`0,45 / 0,40 / 0,15`), temperaturas inter/intra-classe, *water-filling* + Hamilton, paridade em 11 dimensões nos `dapt_mlm_*` e benefícios para TAPT / *smoke tests* |
| **[05_pre_tokenizacao_e_shards.md](m2_retokenizacao_dataset/05_pre_tokenizacao_e_shards.md)** | Arquitetura de pré-tokenização offline e *shards* binários `np.memmap` (MosaicML `MDS` + `MosaicBERT` + `Megatron-LM`), contratos MLM/NER/CLS/Seg e *Virtual Epoch Schedules* (`.npy`) |
| **[../tratamento_dados/00_indice.md](tratamento_dados/00_indice.md)** | Relatórios auxiliares, scripts reprodutíveis (`01..05`), sumários JSON leves e cadernos interativos Plotly |
| **[objetivo.md](m2_retokenizacao_dataset/objetivo.md)** · **[evidencias.md](m2_retokenizacao_dataset/evidencias.md)** · **[gate.md](m2_retokenizacao_dataset/gate.md)** · **[status.md](m2_retokenizacao_dataset/status.md)** · **[destaques.md](m2_retokenizacao_dataset/destaques.md)** | Governança, matriz de evidências verificadas, gate satisfeito, destaques e linha do tempo |

---

#### Fluxo Ponta a Ponta do Milestone 2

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

#### 1. Refundação de Dados (Segmentação V2, Censo Tri-Modal, NER Limpo) e Transição Pré-Buckets

Conforme detalhado em [00_refundacao_corpus_ner_segmentacao_e_pipeline.md](m2_retokenizacao_dataset/00_refundacao_corpus_ner_segmentacao_e_pipeline.md), o M2 não partiu de arquivos passivos: consolidou três refundações estruturais antes de congelar o `profiling_corpus.jsonl` e os *buckets* de treino:

- **Reestruturação Arquitetural (`docs/melhorar/` e `processamento_dados/`):** consolidou `~1,38M` arquivos (`~8,0 GB`) dispersos na raiz em troncos desacoplados (`preparacao_datasets/dados/00..04`), criou o espelho seguro `dados_experimentos_mini/` (`01_gerar_dados_experimentos_mini.py`) e os insumos TPU/mascaramento estrutural (`processamento_dados/`).
- **Refundação da Segmentação V1 → V2 (`relatorio_edge_cases_segmentacao_cabecalho.md`, `relatorio_dataset_e_plano_treinamento_segmentacao.md`):** a auditoria forense dos `55.410` cabeçalhos `> 15` linhas (`5,31%` de `1.042.904`) recuperou `4.186` legítimos (`1A`/`1B`) e corrigiu `49.886 / 50.837` (`98,13%`) falhas heurísticas (`2C` `30.382` cabeçalhos repetidos em Acórdãos, `2A/2B` `8.845` bug `last_polo_idx`, `2D/2E` `10.050` títulos espaçados), alcançando **`1.041.566` documentos válidos (`99,87%`)** em `segmentados/{delimitado,posicoes,json}` e isolando `1.338` (`0,13%`) em `falha_segmento/`.
- **Censo Tri-Modal e Bug `trata_tipo_arquivo` (`relatorio_dataset_e_plano_treinamento.md`, `libs/separadores.py`):** o censo de `1.042.907` textos (`541.301.369` palavras / `~717,1M` tokens) provou a separação em **Grupo A (`67,1%` curtos)**, **Grupo B (`17,8%` médios, com `_intimacaodepauta` saltando `33,57% → 98,01%` entre `512` e `1024` tokens)** e **Grupo C (`13,8%` longos, `_sentenca` mediana `1.480` tok, `_acordao` `2.281` tok)**. Explicou ainda por que `corpus_total` exibe `147` tipos (e `corpus_deduplicado`, `139`) em vez das `44` classes canônicas do PJe: `partes[1]` em vez de `partes[-1]` fragmentou `279` arquivos com parênteses no título (ex.: `(INSS)`, `(art. 535 CPC)`), falha sanada nos extratores seguintes (`01_relatorio_distribuicao_tokens_por_tipo.py`, `08_amostra_corpos.py`).
- **Refundação NER Padrão Limpo e Evolução Pré-Bucket (`relatorio_padrao_limpo_ner.md`, `exportadores/`, `scripts_experimentos/ner/`):** expurgou prefixos de *boilerplate* (`"Assinado eletronicamente por:"`, `"no prazo de"`), incluiu `OAB` entre as **11 classes canônicas** e aplicou alinhamento guloso NFKC (`1.590 / 1.590 = 0` erros na mini). Os exportadores pré-bucket (`01/02_exportar_*`) e o montador Cabeça+Cauda (`01_montar_dataset_ner.py` — que emitiu `vazamentos_processo.json`) evidenciaram o risco de vazamento entre splits, levando à adoção do **isolamento `zero leakage` por `processo_id`** em `_motor_buckets_dataset.py` e `dataset_creator_bert_ner.py`.

---

#### 2. Esclarecimento Metodológico: `Drain + TF-IDF` vs. `MinHash LSH`

Embora o memorial arquitetural de 25 de novembro de 2026 ([00_memoria_arquitetural.md](00_memoria_arquitetural.md)) mencionasse `MinHash LSH`, o módulo efetivamente implementado e executado no repositório ([`06_deduplicacao_tfidf_template.py`](../../experimentos/m2_dataset/dataset_creator/workspace/novos_experimentos/base_comum/dataset_creator/06_deduplicacao_tfidf_template.py)) empregou **Template Masking inspirado em Drain (He et al., IEEE ICWS 2017) + TF-IDF L2 intra-classe + interpolação `corpo × cabecalho`**:

- **Por que `Drain + TF-IDF` é superior ao `MinHash LSH` no PJe:** o `MinHash LSH` (Broder, 1997; Lee et al., ACL 2022) detecta quase-duplicatas via *n*-gramas aleatórios em texto livre da web. Em sistemas processuais eletrônicos, atos ordinatórios, certidões de trânsito em julgado e intimações comportam-se como **logs estruturados** com variáveis dinâmicas (CNJ, CPF, CNPJ, OAB, datas, valores e partes embutidos em templates fixos). O *Template Masking* (`REGRAS_BASE_COMUNS` + `REGRAS_CABECALHO_PJE` preservando placeholders `<...>`) normaliza esses slots e o *leader clustering* intra-classe em blocos (`2.000`, limiar `0,8`) elimina redundâncias sem misturar tipos documentais distintos.
- **Execução auditada (`manifesto_deduplicacao.json`, `2026-11-24`, `7.885,36 s`):** após `auditoria_morfologica` (`75,93%` redundância morfológica), `tfidf_corpo` comprimiu `1.040.778` docs para `348.638` templates (`66,50%`), `tfidf_cabecalho` comprimiu `1.028.669` para `75.441` (`92,67%`) e a `interpolacao` produziu **`455.953` documentos únicos** (`139` tipos, `104.254` processos únicos, fator **`2,28×`**) — atendendo o teto `< 500.000`. O desvio estrutural ($\text{TV}_{\text{tipo}} = 0,232433$) confirma a poda de minutas repetitivas (`_atoordinatorio` caiu `-53.692` docs frente à projeção proporcional) e a valorização relativa de `_despacho` (`16,85% → 23,85%`), `_decisao` (`12,72% → 18,02%`), `_sentenca` (`9,26% → 15,05%`) e `_acordao` (`3,70% → 7,03%`).

---

#### 3. Retokenização Cased e Inicialização Informada de Embeddings

Conforme detalhado em [01_retokenizacao_e_expansao_vocabulario.md](m2_retokenizacao_dataset/01_retokenizacao_e_expansao_vocabulario.md) e implementado em [`scripts_experimentos/preparacao_modelo/01..04_*.py`](../../experimentos/m2_dataset/dataset_creator/workspace/scripts_experimentos/preparacao_modelo/03_estender_vocabulario.py), `BERTimbau-large` e `STJ-IRIS` partiam de **`29.794` peças** (`25.884` unidades semânticas) e fertilidade *cased* de **`2,0566` tokens/palavra** (`249,0` palavras em `512` tokens).

| Tokenizador Avaliado | Vocabulário | Tokens / Palavra | Variação | Palavras em `512` |
|---|---:|---:|---:|---:|
| `STJ-IRIS` / `BERTimbau` Original (*Cased*) | `29.794` | `2,0566` | `0,00%` | `249,0` |
| **`STJ-IRIS` Estendido *Cased* (`vocab_stjiris`)** | **`67.212`** (`+37.418`) | **`1,8305`** | **`-10,99%`** (`-122,3M` tok) | **`280,0`** (`+31,0`) |
| **`BERTimbau-L` Estendido (`vocab_bertimbau_large`)** | **`67.030`** (`+37.236`) | **`1,9008`** | **`-7,58%`** (`-84,3M` tok) | **`269,0`** (`+20,0`) |
| `WordPiece PJe` Retreino (*lower-case*, *held-out* `18,9k`) | `35.768` | `1,3971` | `-31,68%` | `366,5` |

As `15.001` novas unidades semânticas (`>= 4` letras, `>= 20` ocorrências no corpo, `--sem-marcas`) foram inicializadas pela **média dos subtokens originais** (`03_estender_vocabulario.py`, mapeamento persistido em `tokens_adicionados.joblib` e `termos_adicionados.json`; Tai et al., 2020; Hewitt, 2021; Minixhofer et al., 2022; Hong et al., 2021; Dobler & de Melo, 2023), evitando choque de gradiente no DAPT.

---

#### 4. Invariância Distribucional das Subamostras e *Total Variation Distance* (`TVD`)

A partir de `corpus_deduplicado` (`455.953`), [`subamostrar_massa_fiel.py`](../../experimentos/m2_dataset/dataset_creator/workspace/novos_experimentos/base_comum/dataset_creator/subamostrar_massa_fiel.py) empregou alocação por ***water-filling* com piso unitário (`1`) + Método dos Maiores Restos de Hamilton** e estratificação multidimensional `(faixa_curriculum, classe_densidade, bucket_mlm_64)`, preservando **todas as `139 / 139` classes** e `faltantes = 0` ([02_deduplicacao_drain_tfidf_e_invariancia_tvd.md](m2_retokenizacao_dataset/02_deduplicacao_drain_tfidf_e_invariancia_tvd.md)). Medida pela Distância de Variação Total ($\text{TV}(P, Q) = \frac{1}{2} \sum_{k \in \mathcal{K}} |P(k) - Q(k)|$):

- **`250k` (`1,82×` vs dedup):** $\text{TV}_{\text{tipo}} = \mathbf{0,000169}$ (resíduo máximo `0,0034 pp`, `90.401` processos únicos).
- **`200k` (`2,28×` vs dedup):** $\text{TV}_{\text{tipo}} = \mathbf{0,000254}$ (resíduo máximo `0,0054 pp`, `83.760` processos únicos).
- **`150k` (`3,04×` vs dedup):** $\text{TV}_{\text{tipo}} = \mathbf{0,000403}$ (resíduo máximo `0,0087 pp`, `74.234` processos únicos; $\text{TV}$ em todas as 11 dimensões auditada em `manifesto.json`).
- **`50k` (`9,12×` vs dedup):** $\text{TV}_{\text{tipo}} = \mathbf{0,001710}$ (resíduo máximo `0,0394 pp`).
- **`25k` (`18,24×` vs dedup / `41,66×` vs bruto):** $\text{TV}_{\text{tipo}} = \mathbf{0,003850}$ (resíduo máximo `0,0894 pp`).

Entre subamostras adjacentes (`250k↔200k`, `250k↔150k`, etc.), $\text{TV}_{\text{tipo}}$ permanece em `0,000125`–`0,003700`, fornecendo uma **garantia formal contra *Covariate Shift***. A decomposição matemática isolada desse fator composto (postos `0,45 / 0,40 / 0,15`, temperaturas inter/intra-classe, *water-filling* + Hamilton, auditoria das 11 dimensões em `manifesto.json` e benefícios para recortes TAPT e *smoke tests*) está documentada em [04_fator_curriculum_e_analise_balanceamento.md](m2_retokenizacao_dataset/04_fator_curriculum_e_analise_balanceamento.md). Todo o conjunto de meta-arquivos (`protocolo.json`, `perfil_classes.json`, `bert_profiling.json`, `sumario_jsonl.json`, `comparacao_agregados*.json`, `manifesto.json`) é auditável visualmente em [`comparacao_massas.ipynb`](tratamento_dados/comparacao_massas.ipynb) e [`comparacao_buckets.ipynb`](tratamento_dados/comparacao_buckets.ipynb).

---

#### 5. Salto Multi-Arquitetura (`IEOT`), Riqueza de Guiraud e Família de Buckets `np.memmap`

Conforme detalhado em [03_profiling_ieot_curriculum_e_buckets.md](m2_retokenizacao_dataset/03_profiling_ieot_curriculum_e_buckets.md), o agregador [`03.1_profiling_corpus.py`](../../experimentos/m2_dataset/dataset_creator/workspace/novos_experimentos/base_comum/dataset_creator/03.1_profiling_corpus.py) mediu o ganho em três arquiteturas:

| Métrica / Arquitetura | `corpus_total` (Bruto `1,04M`) | `corpus_deduplicado` (`456k`) | Subamostra `150k` | Ganho / Efeito Prático |
|---|---:|---:|---:|---|
| **BERT `512` — `IEOT`** (`bert_profiling.json`) | `0,6619` (`338,87` tok/jan) | **`0,7242`** (`370,78` tok/jan) | **`0,7231`** (`370,25` tok/jan) | **`+9,4%`** de ocupação real da GPU (`+31,91` tok/jan) |
| **BERT `512` — Riqueza de Guiraud** | `8,6573` | **`9,7388`** | **`9,7356`** | **`+12,5%`** de diversidade lexical média |
| **Qwen `8.192` — `IEOT`** (`qwen_causal1_profiling.json`) | `0,1457` (`85,43%` pad) | **`0,2079`** (`79,21%` pad) | — | Economia projetada c/ packing: **`79,20%`** (`488.577 → 101.628` jan) |
| **Qwen `16.384` — `IEOT`** (`qwen_causal2_profiling.json`) | `0,0751` (`92,49%` pad) | **`0,1099`** (`89,01%` pad) | — | Economia projetada c/ packing: **`89,01%`** (`462.270 → 50.814` jan) |
| **Fertilidade *Cased* (`STJ-IRIS`)** | `2,0566` (`249,0` pal./512) | — | `1,8305` (`-10,99%`) | **`280,0` palavras** na mesma janela de `512` (`+31` palavras) |

- **Otimização $O(L^2)$ e Família de Buckets (`_motor_buckets_dataset.py`):** o *Sequence Packing* sem contaminação cruzada (`MAX_SPANS_POR_JANELA = 24`; Krell et al., 2021; Portes et al., NeurIPS 2023) reduz em `27,51%` as janelas BERT (`1.265.666 → 917.458`). Sobre essa base, a suíte grava *shards* binários `np.memmap` específicos por tarefa: `dataset_creator_bert_mlm.py` (**8 buckets** em `buckets_stj_mlm_adaptativo`, `433.242` linhas, **`TV_tipo` `0,00075`–`0,00093`**, `bucket_000..001` com `44,3%` Fácil → `bucket_002..007` com `37,9%` Difícil), `dataset_creator_bert_ner.py` (*sliding window* `stride=64` sem packing inter-docs e sem descarte de *spillover*), `dataset_creator_bert_cls.py` (4 *schedules* virtuais `.npy` por época) e `dataset_creator_qwen_clm.py` / `dataset_creator_causal.py`.

---

#### 6. Síntese para Redação IEEE / Monografia (Seção de Tratamento de Dados)

> "Para além dos procedimentos usuais de sanitização, a transição entre o corpus bruto (1.041.566 documentos) e o conjunto de pré-treino adaptativo fundamentou-se em dois pilares: deduplicação estrutural baseada em *Template Masking* estilo *Drain* complementada por TF-IDF intra-classe, reduzindo a redundância em 2,28× (455.953 peças únicas retidas), e estratificação com controle estrito de Distância de Variação Total (TVD). Conforme mensurado, a subamostra representativa de 150.000 documentos alcançou uma TVD de apenas 0,000403 frente à massa deduplicada, preservando a integralidade das 139 classes jurídicas ativas. Concomitantemente, a expansão *cased* do vocabulário do tokenizador (67.212 tokens no STJ-IRIS e 67.030 no BERTimbau-large) reduziu a fertilidade lexical em 10,99% (2,0566 → 1,8305, elevando a janela de 512 tokens de 249 para 280 palavras), o que, aliado à eliminação de carimbos repetitivos, elevou o Índice de Eficiência de Ocupação Tensorial (IEOT) de 0,6619 para 0,7242 (+9,4%), incrementando a densidade informacional útil em +31,91 tokens reais por janela de 512 posições (338,87 → 370,78) e a Riqueza média de Guiraud em +12,5% (8,6573 → 9,7388). Por fim, a partição do corpus em oito buckets de treinamento (433.242 instâncias) estruturados sob *Competence-based Curriculum Learning* manteve a variação de TVD circunscrita ao intervalo de 0,00075 a 0,00093, assegurando convergência suave sem violação da premissa estocástica independente e identicamente distribuída (I.I.D.)."

---

#### 7. Transição M2 → M3 e Referências Bibliográficas

**Handoff para o [M3 — DAPT e Artefato Fundação](m3_dapt_fundacao/relatorio.md):** os dois vocabulários *cased* estendidos (`67.212` e `67.030`) e os 8 buckets da massa deduplicada (`455.953` docs) alimentaram diretamente o pré-treino MLM de `modelo_stj` (perda final `1,139`, PPL val `1,671`) e `modelo_bert` (perda final `1,110`, PPL val `1,639`), deixando a amostra pré-deduplicação `BC-04` (`888.303` docs) isolada como controle (`modelo_stj_desotimizado`).

##### Referências Consolidadas do Milestone 2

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

---

> **Documento original:** [`m2_retokenizacao_dataset/objetivo.md`](m2_retokenizacao_dataset/objetivo.md)

### M2 — Objetivo

Quatro frentes integradas, nesta ordem de dependência técnica:

1. **Refundação de corpus, segmentação V2 e saneamento NER pré-bucket:** consolidação estrutural da raiz (`docs/melhorar/`, `processamento_dados/`), recuperação de *edge cases* de segmentação (`99,87%` retidos em `1.041.566` docs), censo tri-modal (`1.042.907` textos), diagnóstico do bug `trata_tipo_arquivo` (`147` vs `44` classes) e refundação NER (`pipeline_ner_consolidado.py`, `exportadores/` e detecção de vazamentos em `01_montar_dataset_ner.py`).
2. **Vocabulário *cased* estendido com inicialização informada (`scripts_experimentos/preparacao_modelo/`):** medição de fertilidade antes e depois, preservação de caixa e acento (`do_lower_case=False`, `--sem-marcas`) e inicialização dos novos vetores pela média dos subtokens originais (`03_estender_vocabulario.py`, fallback na média global da matriz, mapa persistido em `tokens_adicionados.joblib`).
3. **Deduplicação estrutural abaixo de `500.000` documentos únicos e redução fiel de escala:** executada por **Template Masking estilo Drain + TF-IDF intra-classe** (`06_deduplicacao_tfidf_template.py`, evolução justificada frente ao `MinHash LSH` para documentos processuais estruturados), removendo minutas cartorárias repetitivas sem descartar peças raras e provando invariância por **Total Variation Distance (`TVD`)** nas subamostras estratificadas (`250k` a `25k` via `subamostrar_massa_fiel.py`).
4. **Profiling multi-arquitetura (`512/8k/16k`) e família de buckets binários `np.memmap`:** modelagem por Riqueza de Guiraud + Lei de Heaps ($\beta_H = 0,52$), temperaturas $P_i$ e $I_d$, salto de ocupação tensorial (`IEOT`), particionamento `zero leakage` por `processo_id` e *Sequence Packing* sem contaminação cruzada (`_motor_buckets_dataset.py` e empacotadores MLM/NER/CLS/CLM).

#### O que este marco afirma como fechado

- Segmentação V2 validada em **`1.041.566` documentos (`99,87%`)** e NER Padrão Limpo V2 consolidado (`dados_experimentos/ner/`, `279.323` docs globais, `0` erros de offset na mini).
- Vocabulários *cased* estendidos (`67.212` no `STJ-IRIS` e `67.030` no `BERTimbau-large`) e queda de fertilidade (`2,0566 → 1,8305`, `-10,99%`; janela de `512` ampliada de `249,0` para `280,0` palavras).
- Massa deduplicada abaixo do teto de `500.000`: **`455.953` documentos únicos** (`139` tipos, redução `2,28×` sobre `1.041.566`), com manifesto SHA-256 (`manifesto_deduplicacao.json`).
- Subamostras fiéis (`250k`, `200k`, `150k`, `50k`, `25k`) com `TV_tipo` entre `0,000169` e `0,003850` (`0,000403` em `150k`, `139/139` tipos, `faltantes = 0`).
- Profiling multi-arquitetura (`BERT 512`: `IEOT 0,6619 → 0,7242`; `Qwen 8k`: `0,1457 → 0,2079`; `Qwen 16k`: `0,0751 → 0,1099`) e **8 buckets** de treinamento (`433.242` linhas, `TV_tipo` entre `0,00075` e `0,00093`) com família binária completa (`MLM`, `NER`, `CLS`, `CLM`).

#### Documentação Relacionada

- Relatório principal: [relatorio.md](m2_retokenizacao_dataset/relatorio.md)
- Desdobramento 0 (Refundação e Pré-Buckets): [00_refundacao_corpus_ner_segmentacao_e_pipeline.md](m2_retokenizacao_dataset/00_refundacao_corpus_ner_segmentacao_e_pipeline.md)
- Desdobramento 1 (Retokenização e Embeddings): [01_retokenizacao_e_expansao_vocabulario.md](m2_retokenizacao_dataset/01_retokenizacao_e_expansao_vocabulario.md)
- Desdobramento 2 (Deduplicação e TVD): [02_deduplicacao_drain_tfidf_e_invariancia_tvd.md](m2_retokenizacao_dataset/02_deduplicacao_drain_tfidf_e_invariancia_tvd.md)
- Desdobramento 3 (Profiling Multi-Arquitetura e Buckets): [03_profiling_ieot_curriculum_e_buckets.md](m2_retokenizacao_dataset/03_profiling_ieot_curriculum_e_buckets.md)
- Desdobramento 4 (Fator de Curriculum e Balanceamento): [04_fator_curriculum_e_analise_balanceamento.md](m2_retokenizacao_dataset/04_fator_curriculum_e_analise_balanceamento.md)
- Desdobramento 5 (Pré-Tokenização e Shards Binários): [05_pre_tokenizacao_e_shards.md](m2_retokenizacao_dataset/05_pre_tokenizacao_e_shards.md)
- Análises e cadernos em `tratamento_dados/`: [../tratamento_dados/00_indice.md](tratamento_dados/00_indice.md)

---

> **Documento original:** [`m2_retokenizacao_dataset/status.md`](m2_retokenizacao_dataset/status.md)

### M2 — Status

#### Atualização — `2026-12-07` (Revisão 4 — Desdobramento 5: Pré-Tokenização Offline e Shards Binários)

- Criado o relatório isolado [05_pre_tokenizacao_e_shards.md](m2_retokenizacao_dataset/05_pre_tokenizacao_e_shards.md) formalizando a arquitetura de pré-tokenização offline e *shards* `np.memmap`, sua genealogia em **MosaicML Streaming (`MDS`)**, **MosaicBERT**, **Megatron-LM IndexedDataset**, **PyArrow IPC** e **RoBERTa Dynamic Masking**, o diferencial autoral (`TVD`, `processo_id`, *Virtual Schedules* `.npy`, `validar_round_trip_memmap` e leitor em `dapt_bert/nucleo.py`) e os 4 contratos binários (MLM/CLM, NER BIOES, Classificação e Segmentação).
- Incorporada a síntese arquitetural formal diretamente na Seção 5 de [03_profiling_ieot_curriculum_e_buckets.md](m2_retokenizacao_dataset/03_profiling_ieot_curriculum_e_buckets.md), adicionada remissão em [04_fator_curriculum_e_analise_balanceamento.md](m2_retokenizacao_dataset/04_fator_curriculum_e_analise_balanceamento.md) e atualizado o índice em [relatorio.md](m2_retokenizacao_dataset/relatorio.md), [objetivo.md](m2_retokenizacao_dataset/objetivo.md) e [evidencias.md](m2_retokenizacao_dataset/evidencias.md).

---

#### Atualização — `2026-12-07` (Revisão 3 — Desdobramento 4: Fator de Curriculum e Balanceamento)

- Criado o relatório isolado [04_fator_curriculum_e_analise_balanceamento.md](m2_retokenizacao_dataset/04_fator_curriculum_e_analise_balanceamento.md) detalhando em 6 blocos matemáticos as fórmulas, pesos (`0,45 / 0,40 / 0,15`), temperaturas inter/intra-classe (`Guiraud-Heaps`, `XLM`, `XLM-R`, `UniMax`, `adaptativa`, penalidade anti-template `0,05×`), *water-filling* + Hamilton e mistura `mista_adaptativa`, junto à auditoria das 11 dimensões em `dapt_mlm_{250000..25000}/manifesto.json` e seus benefícios para TAPT e *smoke tests*.
- Integrado no mapa de [relatorio.md](m2_retokenizacao_dataset/relatorio.md), [objetivo.md](m2_retokenizacao_dataset/objetivo.md) e [evidencias.md](m2_retokenizacao_dataset/evidencias.md).

---

#### Atualização — `2026-12-07` (Revisão 2 — Consolidação Integral)

**Fechado, revisado e integralmente rastreado.** O pacote documental do marco M2 foi ampliado para incorporar toda a linhagem de refundação de dados, scripts pré-bucket, meta-arquivos e auditoria visual em Plotly:

- Criado o desdobramento [00_refundacao_corpus_ner_segmentacao_e_pipeline.md](m2_retokenizacao_dataset/00_refundacao_corpus_ner_segmentacao_e_pipeline.md) consolidando `docs/melhorar/`, `processamento_dados/`, os 4 relatórios de refundação em `docs/` (Segmentação V2 `99,87%`, Censo Tri-Modal + diagnóstico `trata_tipo_arquivo` `147` vs `44`, e NER Padrão Limpo V2) e os exportadores/protótipos pré-bucket (`exportadores/` e `scripts_experimentos/ner/`).
- Aprofundado [01_retokenizacao_e_expansao_vocabulario.md](m2_retokenizacao_dataset/01_retokenizacao_e_expansao_vocabulario.md) com a engenharia dos scripts `scripts_experimentos/preparacao_modelo/01..04_*.py`, detalhe algorítmico da inicialização pela média dos subwords (`tokens_adicionados.joblib`) e contagens totais de tokens verificadas.
- Aprofundado [02_deduplicacao_drain_tfidf_e_invariancia_tvd.md](m2_retokenizacao_dataset/02_deduplicacao_drain_tfidf_e_invariancia_tvd.md) com as 4 etapas de `manifesto_deduplicacao.json`, evolução `adaptacao/` → `subamostrar_massa_fiel.py`, consistência cruzada entre escalas (`250k↔25k`), catálogo completo dos meta-arquivos e mapeamento das 9 visualizações de [`comparacao_massas.ipynb`](tratamento_dados/comparacao_massas.ipynb).
- Aprofundado [03_profiling_ieot_curriculum_e_buckets.md](m2_retokenizacao_dataset/03_profiling_ieot_curriculum_e_buckets.md) com o comparativo multi-arquitetura (`BERT 512`, `Qwen 8k`, `Qwen 16k` diretamente dos JSONs `bert_profiling.json` e `qwen_causal{1,2}_profiling.json`), toda a família de empacotadores `dataset_creator_{bert_mlm,bert_ner,bert_cls,qwen_clm,causal}` e os painéis de [`comparacao_buckets.ipynb`](tratamento_dados/comparacao_buckets.ipynb).
- Atualizados [relatorio.md](m2_retokenizacao_dataset/relatorio.md), [objetivo.md](m2_retokenizacao_dataset/objetivo.md), [evidencias.md](m2_retokenizacao_dataset/evidencias.md), [gate.md](m2_retokenizacao_dataset/gate.md) e [destaques.md](m2_retokenizacao_dataset/destaques.md).

---

#### Atualização — `2026-12-07`

**Fechado e consolidado.** O marco M2 passa a **satisfeito** após a consolidação completa das evidências de tokenização, deduplicação estrutural (`Drain + TF-IDF`), invariância por `TVD` nas 7 massas e auditoria dos 8 buckets:

- Relatório principal reestruturado em [relatorio.md](m2_retokenizacao_dataset/relatorio.md), incluindo o esclarecimento metodológico `Drain + TF-IDF` vs `MinHash LSH`, o argumento de hardware ($O(L^2)$ / `IEOT`), a análise de `TVD` e a síntese para o relatório IEEE.
- Desdobramentos criados: [01_retokenizacao_e_expansao_vocabulario.md](m2_retokenizacao_dataset/01_retokenizacao_e_expansao_vocabulario.md), [02_deduplicacao_drain_tfidf_e_invariancia_tvd.md](m2_retokenizacao_dataset/02_deduplicacao_drain_tfidf_e_invariancia_tvd.md) e [03_profiling_ieot_curriculum_e_buckets.md](m2_retokenizacao_dataset/03_profiling_ieot_curriculum_e_buckets.md).
- Governança atualizada em [objetivo.md](m2_retokenizacao_dataset/objetivo.md), [evidencias.md](m2_retokenizacao_dataset/evidencias.md), [gate.md](m2_retokenizacao_dataset/gate.md) e [destaques.md](m2_retokenizacao_dataset/destaques.md).

---

#### Registro Anterior — `2026-11-29`

Atualização de 29 de novembro de 2026. A pasta `corpus_dapt/corpus_deduplicado` tem **455.953** documentos e **139** tipos (`protocolo.json`). O teto de 500 mil está atendido nessa contagem. O módulo que produz a lista de únicos é `06_deduplicacao_tfidf_template.py` (Template Masking no estilo Drain e TF-IDF intra-classe). MinHash LSH não é o algoritmo desse arquivo. A comparação das fatias está em [../tratamento_dados/relatorio_deduplicacao.md](tratamento_dados/relatorio_deduplicacao.md). O Draft 4, de 17 de novembro, continua descrevendo a amostra de 888.303. Essa descrição é o resultado daquela data.

---

#### Registro Anterior — `2026-11-28`

**Parcial** em 2026-11-28.

Fechado na partição `base_comum/tokenizer` (12 de novembro de 2026) e na partição `dataset_creator` (14 a 16 de novembro de 2026): fertilidade, vocabulário cased, profiling, IEOT, curriculum e amostra BC-04.

---

> **Documento original:** [`m2_retokenizacao_dataset/gate.md`](m2_retokenizacao_dataset/gate.md)

### M2 — Gate

Estado: **satisfeito** (evidências consolidadas de `2026-11-12` a `2026-12-01`; fechamento e revisão integral em `2026-12-07`).

O memorial de 25 de novembro exige quatro peças no manifesto de M2 antes do pré-treino adaptativo estratégico, somadas à garantia de integridade da refundação dos dados de entrada:

1. **Integridade da refundação de entrada (Segmentação V2 e NER Limpo):** **Atendido.** `1.041.566` documentos segmentados válidos (`99,87%` dos `1.042.904`, após reparo de `49.886 / 50.837` *edge cases* V2 e isolamento de `1.338` falhas), censo de `1.042.907` textos limpos e diagnóstico da função `trata_tipo_arquivo` (`147` vs `44` classes); NER Padrão Limpo V2 auditado (`1.590 / 1.590 = 0` erros na mini) com transição do diagnóstico de vazamentos pré-bucket (`vazamentos_processo.json`) para isolamento por `processo_id`.
2. **Fertilidade antes e depois + inicialização informada de embeddings:** **Atendido.** `2,0566 → 1,8305` (`-10,99%`, `1.112.373.056 → 990.090.769` tokens, `249,0 → 280,0` palavras por janela de `512`) no `vocab_stjiris` pareado em `1.042.000` documentos; `1,9008` (`-7,58%`) no `vocab_bertimbau_large`; `1,3971` (`-31,68%`) no WordPiece PJe (*held-out* `18.907` docs). Vocabulários *cased* de `67.212` e `67.030` peças (`15.001` novas unidades semânticas, `--sem-marcas`) inicializados pela média dos subtokens originais em `03_estender_vocabulario.py` (`tokens_adicionados.joblib` e `termos_adicionados.json`).
3. **Ordem de currículo, profiling multi-arquitetura e *packing* sem vazamento:** **Atendido.** Guiraud + Heaps ($\beta_H = 0,52$), temperaturas $P_i$ ($\alpha=0,6, \beta=0,8, \gamma=0,4$) e $I_d$, profiling em streaming (`512`, `8.192` e `16.384` tokens), *Sequence Packing* sem contaminação cruzada (`MAX_SPANS_POR_JANELA = 24`) e **8 buckets** (`433.242` linhas, `TV_tipo` `0,00075`–`0,00093`) com isolamento `zero leakage` por `processo_id`, além dos empacotadores dedicados de NER (`stride=64`, sem packing inter-docs), CLS (4 *schedules* `.npy`) e CLM.
4. **Contagem após deduplicação abaixo de `500.000` documentos únicos e invariância `TVD`:** **Atendido.** A deduplicação executada por `06_deduplicacao_tfidf_template.py` (**Template Masking estilo Drain + TF-IDF intra-classe**) reduziu `1.041.566` documentos (`1.040.778` varridos) para **`455.953` únicos** (`139` tipos, fator `2,28×`), registrados em `manifesto_deduplicacao.json` (`profiling_sha256` e `seed=42`), com subamostras fiéis provadas por `TVD` (`0,000169` em `250k`, `0,000403` em `150k`, `0,003850` em `25k`, `139/139` tipos, `faltantes = 0`). A substituição de `MinHash LSH` por `Drain + TF-IDF` está formalmente justificada em [02_deduplicacao_drain_tfidf_e_invariancia_tvd.md](m2_retokenizacao_dataset/02_deduplicacao_drain_tfidf_e_invariancia_tvd.md).

**O que este gate libera:** alimenta os encoders balanceados de **M3** (`modelo_stj` e `modelo_bert`) em [../m3_dapt_fundacao/relatorio.md](m3_dapt_fundacao/relatorio.md), os ramos adaptativos de **M4** e os geradores de *buckets* supervisionados de **M5**.

---

> **Documento original:** [`m2_retokenizacao_dataset/evidencias.md`](m2_retokenizacao_dataset/evidencias.md)

### M2 — Evidências

Todas as métricas abaixo nomeiam explicitamente o **universo** e a **fonte** verificada no repositório, em conformidade com [00_protocolo.md](00_protocolo.md).

| Afirmação | Universo | Fonte Verificada |
|---|---|---|
| Reestruturação de `~1,38M` arq. (`~8,0 GB`) da raiz para `dados/00..04` e `processamento_dados/` | Raiz dispersa pré-migração | `RELATORIO_DIRETORIOS_E_PLANO_AGRUPAMENTO.md` (a fonte ficou no repositório de laboratório) e `MAPA_SCRIPTS_E_PIPELINE.md` (a fonte ficou no repositório de laboratório) |
| Refundação Segmentação V1→V2: `987.494` Grupo 0 + `55.410` *edge cases* → `4.186` (`1A+1B`) + `49.886 / 50.837` (`98,13%`) reparados = **`1.041.566` (`99,87%`)** + `1.338` em `falha_segmento/` | `1.042.904` documentos limpos segmentados | `relatorio_edge_cases_segmentacao_cabecalho.md` e `relatorio_dataset_e_plano_treinamento_segmentacao.md` |
| Censo tri-modal: `1.042.907` docs (`541.301.369` palavras / `~717,1M` tokens BERT); Grupo A (`67,1%`), Grupo B (`17,8%`), Grupo C (`13,8%`); diagnóstico `partes[1]` → `partes[-1]` (`147` vs `44` classes em `279` docs) | `dados_experimentos/textos_limpos_total` | `relatorio_dataset_e_plano_treinamento.md`, `01_relatorio_distribuicao_tokens_por_tipo.py` e `libs/separadores.py` |
| Refundação NER Padrão Limpo V2 (`11` classes, NFKC, sem boilerplate) + auditoria `1.590 / 1.590 = 0` erros na mini (`1,8 s`) e diagnósticos pré-bucket (`exportadores/`, `vazamentos_processo.json`) | `dados_experimentos_mini` (`800` / `192` Base64) e `dados_experimentos/ner` (`279.323` docs) | `relatorio_padrao_limpo_ner.md`, `pipeline_ner_consolidado.py`, `02_exportar_formatos_ner.py` e [`01_montar_dataset_ner.py`](../../experimentos/m2_dataset/dataset_creator/workspace/scripts_experimentos/ner/01_montar_dataset_ner.py) |
| Vocabulário original *cased* `29.794` (`25.884` unidades semânticas; `3.910` colisões = `13,12%`); **`vocab_stjiris` `67.212` (`+37.418`, `15.001` formas)**; **`vocab_bertimbau_large` `67.030` (`+37.236`)**; inicialização pela média dos subwords | Extensão *cased*, `do_lower_case=False`, `--sem-marcas` | [`valida_token_familias.json`](../../estatisticas/m2_vocabulario/tokenizer/valida_token_familias.json), [`03_estender_vocabulario.py`](../../experimentos/m2_dataset/dataset_creator/workspace/scripts_experimentos/preparacao_modelo/03_estender_vocabulario.py) e `relatorio_finalizacao.md` (a fonte ficou no repositório de laboratório) |
| Fertilidade *cased* **`2,0566 → 1,8305`** (`-10,99%`, `1.112.373.056 → 990.090.769` tok, `249,0 → 280,0` palavras/512) no `vocab_stjiris`; **`1,9008`** (`-7,58%`, `1.028.089.318` tok, `269,0` palavras) no `vocab_bertimbau_large` | Pareamento *cased* em `1.042.000` documentos e `540.879.878` palavras | [`fertilidade_stj_estendido/fertilidade.json`](../../estatisticas/m2_vocabulario/tokenizer/acervo_1024000/fertilidade_stj_estendido/fertilidade.json) e [`fertilidade_bertimbau_estendido/fertilidade.json`](../../estatisticas/m2_vocabulario/tokenizer/acervo_1024000/fertilidade_bertimbau_estendido/fertilidade.json) |
| `WordPiece PJe` (`35.768` peças, `do_lower_case=True`) `1,3971` (`-31,68%`, `366,5` pal./512); BPE `Qwen2.5-1.5B` (`2,3937`) e `BR_BERTo` (`2,5681 → 2,3312`) | *Held-out* `18.907` docs (`9.977.384` pal.) e prefixo `1.024.000` docs (`532.716.254` pal.) | [`04_fertilidade_pos_retreino.py`](../../experimentos/m2_dataset/dataset_creator/workspace/scripts_experimentos/preparacao_modelo/04_fertilidade_pos_retreino.py) e `relatorio_finalizacao.md` (a fonte ficou no repositório de laboratório) |
| Deduplicação `Drain + TF-IDF`: `1.040.778` varridos (`1.041.566` total) → **`455.953` únicos** (`139` tipos, `104.254` processos, **`2,28×`**); `auditoria_morfologica` (`75,93%`), `tfidf_corpo` (`348.638`, `66,50%`, `103,2 min`), `tfidf_cabecalho` (`75.441`, `92,67%`, `26,9 min`), `TV_tipo = 0,232433` vs total | `06_deduplicacao_tfidf_template.py` (`seed=42`, `limiar=0,8`, `2026-11-24`, `7.885,36 s`) | [`manifesto_deduplicacao.json`](../../estatisticas/m2_dataset/dataset_creator/deduplicacao/manifesto_deduplicacao.json) e [`relatorio_deduplicacao.md`](tratamento_dados/relatorio_deduplicacao.md) |
| Profiling Multi-Arquitetura (`corpus_total` → `corpus_deduplicado`): BERT `512` `IEOT 0,6619 → 0,7242` (`338,87 → 370,78` tok/jan, Guiraud `8,6573 → 9,7388`, economia packing `27,51%`); Qwen `8k` `IEOT 0,1457 → 0,2079` (`79,20%` packing); Qwen `16k` `IEOT 0,0751 → 0,1099` (`89,01%` packing) | `1.041.566` (`147` tipos) vs `455.953` (`139` tipos) em `bert_profiling.json` e `qwen_causal{1,2}_profiling.json` | [`03.1_profiling_corpus.py`](../../experimentos/m2_dataset/dataset_creator/workspace/novos_experimentos/base_comum/dataset_creator/03.1_profiling_corpus.py), `bert_profiling.json` e `qwen_causal1_profiling.json` |
| Subamostras fiéis (*water-filling* + Hamilton, `faltantes = 0`, `139/139` tipos): `250k` (`TV_tipo = 0,000169`), `200k` (`0,000254`), **`150k` (`0,000403`, `IEOT 0,7231`, `370,25` tok/jan, Guiraud `9,7356`)**, `50k` (`0,001710`), `25k` (`0,003850`, resíduo máx `0,0894 pp`) | `subamostrar_massa_fiel.py` sobre `corpus_deduplicado` (`455.953`) | [`dapt_mlm_150000/manifesto.json`](../../estatisticas/m2_dataset/dataset_creator/dapt_mlm_150000/manifesto.json), [`comparacao_agregados.json`](tratamento_dados/sumarios/comparacao_agregados.json) e [`comparacao_massas.ipynb`](tratamento_dados/comparacao_massas.ipynb) |
| Auditoria do fator composto de *curriculum* e paridade em **11 dimensões** (`tipo_documento`, `faixa_curriculum` `0,000023–0,002027`, `classe_densidade` `0,000164–0,003739`, `tokens_estimados` `0,000089–0,003080`, `score_dificuldade` `0,000757–0,007487`; terços `33,3% / 33,3% / 33,3%`) | `dapt_mlm_{250000,200000,150000,50000,25000}` frente a `455.953` | [04_fator_curriculum_e_analise_balanceamento.md](m2_retokenizacao_dataset/04_fator_curriculum_e_analise_balanceamento.md), [`03_profiling_corpus.py`](../../experimentos/m2_dataset/dataset_creator/workspace/novos_experimentos/base_comum/dataset_creator/03_profiling_corpus.py) e [`dapt_mlm_25000/manifesto.json`](../../estatisticas/m2_dataset/dataset_creator/dapt_mlm_25000/manifesto.json) |
| Família de Buckets `np.memmap`: **8 buckets MLM (`433.242` linhas, `TV_tipo 0,00075`–`0,00093`)**, `bucket_000..001` `44,3%` Fácil → `bucket_002..007` `37,9%` Difícil; além de empacotadores `NER`, `CLS` (`4` *schedules*) e `CLM` (`buckets_s5_clm_4k`: `502.520` / `26.332`) | `buckets_stj_mlm_adaptativo` e `novos_experimentos/base_comum/dataset_creator/` | [`_motor_buckets_dataset.py`](../../experimentos/m2_dataset/dataset_creator/workspace/novos_experimentos/base_comum/dataset_creator/_motor_buckets_dataset.py), [`relatorio_divisao_buckets.md`](tratamento_dados/relatorio_divisao_buckets.md), [`buckets_treino.json`](tratamento_dados/sumarios/buckets_treino.json) e [`comparacao_buckets.ipynb`](tratamento_dados/comparacao_buckets.ipynb) |
| Arquitetura de pré-tokenização offline e contratos binários `np.memmap` (`.bin`, `.len`, `.spans`, `.labels`, `.word_ids`, `char_starts`/`char_ends`, *Virtual Schedules* `.npy`, leitor sem `torch` e promoção `uint16 → int32` acima de `65.535` peças) | MLM/CLM, NER BIOES, Classificação e Segmentação `0 → 1 → 2` | [05_pre_tokenizacao_e_shards.md](m2_retokenizacao_dataset/05_pre_tokenizacao_e_shards.md), [`dapt_bert/nucleo.py`](../../experimentos/m3_dapt/dapt_bert/workspace/novos_experimentos/base_comum/dapt_bert/nucleo.py), [`dataset_creator_bert_ner.py`](../../experimentos/m2_dataset/dataset_creator/workspace/novos_experimentos/base_comum/dataset_creator/dataset_creator_bert_ner.py), [`dataset_creator_bert_cls.py`](../../experimentos/m2_dataset/dataset_creator/workspace/novos_experimentos/base_comum/dataset_creator/dataset_creator_bert_cls.py) e [`02_gerar_buckets_segmentacao.py`](../../experimentos/m5_segmentacao/dataset_cnj20/workspace/novos_experimentos/segmentacao/dataset_segmentacao_cnj20/02_gerar_buckets_segmentacao.py) |

---

> **Documento original:** [`m2_retokenizacao_dataset/destaques.md`](m2_retokenizacao_dataset/destaques.md)

### M2 — Destaques

- Expansão lexical *cased* de `29.794` para `67.212` tokens (`STJ-IRIS`, `+37.418`) e `67.030` (`BERTimbau-large`, `+37.236`), reduzindo a fertilidade de `2,0566` para `1,8305` subtokens/palavra (`-10,99%`) e elevando a capacidade útil das janelas de `512` tokens.
- Deduplicação estrutural `Drain + TF-IDF` intra-classe (`06_deduplicacao_tfidf_template.py`) reduziu `1.041.566` documentos para **`455.953`** (`2,28×`, `139` tipos, `104.254` `CNJ-20`), elevando o `IEOT` BERT-512 de `0,6619` (`33,81%` padding) para `0,7242` (`27,58%`) e Qwen 8k/16k para `0,2079` / `0,1099`.
- Subamostragens estratificadas por *water-filling* + Maiores Restos de Hamilton em `dataset_creator/dapt_mlm_{250000..25000}` preservaram **`139/139` tipos** (`TV_tipo = 0,000403` em `150k` e `0,003850` em `25k` vs. deduplicada).
- Materialização de `8` *shards* binários `np.memmap` (`bucket_000..007`, `.bin`, `.len`, `.spans`, `.meta.json`) com `TV_tipo` entre `0,00075` e `0,00093` e zero vazamento entre treino e validação por `processo_id`.

---

> **Documento original:** [`m2_retokenizacao_dataset/00_refundacao_corpus_ner_segmentacao_e_pipeline.md`](m2_retokenizacao_dataset/00_refundacao_corpus_ner_segmentacao_e_pipeline.md)

### M2 — Desdobramento 0: Refundação de Dados (Segmentação V2, Censo, NER Limpo) e Transição Pré-Buckets

Este documento registra a **camada de refundação e engenharia de dados pré-bucket** que conectou a coleta e primeira limpeza do [M1](m1_captacao_ingestao/relatorio.md) à retokenização, deduplicação (`Drain + TF-IDF`), `profiling_corpus` e particionamento em *buckets* do **M2**. Consolida os diagnósticos de `docs/melhorar/` (a fonte ficou no repositório de laboratório), `relatorio_edge_cases_segmentacao_cabecalho.md`, `relatorio_dataset_e_plano_treinamento_segmentacao.md`, `relatorio_dataset_e_plano_treinamento.md`, `relatorio_padrao_limpo_ner.md` e os módulos Python em `processamento_dados/`, `transformacao_e_treinamento/exportadores/` e [`scripts_experimentos/ner/`](../../experimentos/m2_dataset/dataset_creator/workspace/scripts_experimentos/ner/01_montar_dataset_ner.py).

---

#### Fluxo Evolutivo da Refundação até os Buckets de M2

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

#### 1. Reestruturação Arquitetural da Raiz e Pontos de Reforço (`docs/melhorar/` e `processamento_dados/`)

Na transição da exploração inicial para a escala de `1M+` documentos, os ativos estavam espalhados de forma plana na raiz (~`1.380.000` arquivos e ~`8,0 GB` entre `metadados_processos`, `descoberta`, `pseudo_label`, `valida_parser_documento`, `batimento_label*`, `amostra_dataset` e `documentos_processos`). O plano de reforço documentado em `docs/melhorar/RELATORIO_DIRETORIOS_E_PLANO_AGRUPAMENTO.md` (a fonte ficou no repositório de laboratório), `MAPA_SCRIPTS_E_PIPELINE.md` (a fonte ficou no repositório de laboratório), `GUIA_EXECUCAO_EXPERIMENTOS.md` (a fonte ficou no repositório de laboratório) e `ATUALIZACAO_CONFIGURADOR_PATHS.py` (a fonte ficou no repositório de laboratório) reorganizou o fluxo em troncos desacoplados:

- **`preparacao_datasets/dados/00_coleta_bruta/` → `04_corpus_processado/`:** segregação por estágio do ciclo de vida com *shims* de retrocompatibilidade.
- **`processamento_dados/` (2ª etapa de tratamento e pré-ML):**
  - `dicionario_insumo/`: metadados de domínio jurídico e tabelas TPU CNJ (`classes.json`, `assuntos.json`).
  - `scripts_preparacao/` (`01_gerar_dados_experimentos_mini.py`): gerador de espelho seguro `dados_experimentos_mini/`, limitando `.jsonl` às primeiras `N` linhas e amostrando tipos mais frequentes para viabilizar ensaios rápidos no host `Demiurgo-dev` sem listar diretórios de 1 milhão de arquivos.
  - `processamento/` (`template_estrutura.py`, `pipeline_ner_consolidado.py`, `mini_perfil_estrutura.py`): mascaramento estrutural (`XXXXX`) e cobertura de templates HTML PJe antes da escala `Drain + TF-IDF`.

---

#### 2. Refundação da Segmentação Estrutural V1 → V2 e Auditoria de *Edge Cases*

A preparação de texto segmentado (`[CABECALHO]`, `[CORPO]`, `[ASSINATURA_RODAPE]`) exigiu retrabalho metodológico profundo, documentado em `docs/relatorio_edge_cases_segmentacao_cabecalho.md` e `docs/relatorio_dataset_e_plano_treinamento_segmentacao.md`.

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

#### 3. Censo Tri-Modal, Bug `trata_tipo_arquivo` (`147` vs `44` Classes) e Gênese do Profiling

O censo executado por `processamento_dados/profiling/01_relatorio_distribuicao_tokens_por_tipo.py` e documentado em `docs/relatorio_dataset_e_plano_treinamento.md` varreu **`1.042.907` arquivos** de `textos_limpos_total/` (**`541.301.369` palavras**, `~717,1M` subwords BERT estimados pelo fator `1,32`, mediana `161` palavras / `215` tokens; `3` arquivos com `0` palavras foram ignorados pelo segmentador, resultando nos `1.042.904`).

##### 3.1. Distribuição Tri-Modal e Implicação Arquitetural

| Grupo Documental | Participação | Tipos Representativos | Cobertura por Janela BERT Estimada (`512 → 800 → 1024`) | Consequência Direta no Desenho do M2 |
|---|---:|---|---|---|
| **Grupo A — Atos Operacionais Curtos** | **`67,1%`** | `_atoordinatorio` (`274,7k`), `_despacho` (`175,6k`), `_certidao` (`146,9k`), `_despachodeinspecao` (`49,7k`), `_certidaotransitoemjulgado` (`43,3k`) | `90,07%` (`_despacho`) a `99,97%` (`_certidaotransitoemjulgado`) já cabem em **`512` tokens** | Dominavam quase `60%` do volume com alta repetição de templates; exigiram **deduplicação `Drain + TF-IDF`** e **balanceamento por temperatura** + ***Sequence Packing*** |
| **Grupo B — Atos Judiciais Médios** | **`17,8%`** | `_decisao` (`132,5k`), `_intimacaodepauta` (`38,8k`), `_termodeaudiencia` (`8,1k`), `_sentencatipob` (`3,8k`), `_sentencatipoc` (`1,8k`) | `_intimacaodepauta`: `33,57% → 86,33% → 98,01%`; `_decisao`: `53,10% → 71,20% → 79,67%`; `_termodeaudiencia`: `63,31% → 90,72% → 93,53%` | Justificam **redução de fertilidade via extensão de vocabulário** (`249 → 280` palavras em `512` equivale a expandir cobertura sem custo quadrático adicional em `L=512`) |
| **Grupo C — Peças de Mérito Longas** | **`13,8%`** | `_sentenca` (`96,5k`, med. `1.480` tok), `_acordao` (`39,1k`, med. `2.281` tok), `_sentencatipoa` (`4,9k`, med. `3.246` tok) | Apenas `25,44%` (`_sentenca`) e `0,44%` (`_acordao`) cabem em `512` (`40,02%` e `10,90%` em `1024`) | Exigem **Segmentador Estrutural** (isolando `[CABECALHO] + [ASSINATURA_RODAPE]` `< 400` tok) ou **vistas Cabeça+Cauda / *sliding window*** e profiling causal `8k/16k` |

##### 3.2. Causa-Raiz da Divergência `147` vs `44` Classes (`trata_tipo_arquivo`)

A função `trata_tipo_arquivo` extraía o rótulo documental usando `texto.split("(")` seguido de **`partes[1]`** (o *primeiro* parêntese do nome do arquivo, também replicado em `02_exportar_formatos_ner.py`). Como a classe oficial do PJe ocupa sempre o **último parêntese** (`..._-_{titulo_livre}_({Classe_PJe}).txt`), **`279` arquivos** cujo título continha parênteses intermediários (ex.: `(retificação)`, `(INSS)`, `(execução invertida)`, `(art. 535 CPC)`, `()`) geraram **103 rótulos espúrios** além das **44 classes canônicas reais** do PJe — explicando integralmente por que `corpus_total` registra **`147` tipos** e `corpus_deduplicado` registra **`139` tipos** (`8` desses rótulos micro-espúrios foram eliminados ou incorporados nos `0,0015%` removidos na deduplicação). O uso correto do último parêntese (`partes[-1]`) foi incorporado nos scripts posteriores de profiling e amostragem (`trata_tipo_ultimo_parenteses` em `01_relatorio_distribuicao_tokens_por_tipo.py` e em [`08_amostra_corpos.py`](../../experimentos/m3_dapt/adaptacao/workspace/novos_experimentos/base_comum/adaptacao/08_amostra_corpos.py)).

---

#### 4. Refundação do Padrão Limpo NER (`relatorio_padrao_limpo_ner.md`) e Pipeline Pré-Buckets

##### 4.1. Vícios da V1 (`validacao_parser/consolidado/`) vs. Refundação V2 (`dados_experimentos/ner/`)

A auditoria registrada em `docs/relatorio_padrao_limpo_ner.md` detectou quatro falhas críticas na primeira massa de batimento (`validacao_parser/consolidado/`, `198.048` docs de M1):
1. **Contaminação por *boilerplate* nos spans:** `ASSINATURA` incluía `"Assinado eletronicamente por:\n..."` e `PRAZO` incluía `"Prazo: 05 (cinco) dias"` / `"no prazo de 15 (quinze) dias"`.
2. **Omissão da entidade `OAB`:** o registro `SP240429` era descartado da anotação.
3. **Schema heterogêneo:** `polo_ativo`/`polo_passivo` alternavam `dict` e `list` com blocos multilinha não parseados.
4. **Sobreposição de spans:** buscas textuais sem resolução de conflito permitiam colisão de offsets em esquemas BIO/BIOES.

A refundação V2 em `processamento_dados/processamento/pipeline_ner_consolidado.py` (e `experimentos/experimento_ner/pipeline_ner_consolidado.py`) reestruturou o acervo em **`dados_experimentos/ner/{labels, textos_limpos, dataset_consolidado}`** (`279.323` docs na escala global, com splits de `251.390` treino / `27.933` validação), introduzindo:
- **11 classes canônicas puras:** `POLO_ATIVO`, `POLO_PASSIVO`, `ADVOGADO`, `OAB` (`oab_uf` + `oab_numero`), `MAGISTRADO`, `ORGAO_JULGADOR`, `NUMERO_PROCESSO`, `PRAZO`, `DATA_HORA`, `VALOR_CAUSA` e `TERCEIRO`.
- **Texto plano agnóstico NFKC** (`extrair_texto_agnostico_pje`) e **alinhador guloso sem sobreposição** (`alinhar_e_resolver_spans`), validado na amostra mini (`800` docs → `192` com Base64, **`1.590 / 1.590` spans** verificados por `assert texto[start:end] == span['text']`, `0` erros em `1,8 s`).

##### 4.2. Linhagem dos Exportadores e Protótipos Pré-Bucket até o Motor Definitivo

Antes da padronização de *shards* binários `np.memmap` sem vazamento em `novos_experimentos/base_comum/dataset_creator/`, três camadas de scripts materializaram e diagnosticaram os desafios de janela e vazamento:

1. **Exportador inicial (`CorpusItem` legado):** `transformacao_e_treinamento/exportadores/01_exportar_dataset_ner.py` lia `DIR_PSEUDO_LABEL` via `CorpusItem.carregar_do_disco` e gravava `train.jsonl` / `val.jsonl` por embaralhamento simples.
2. **Exportador universal multi-formato pós-refundação:** `transformacao_e_treinamento/exportadores/02_exportar_formatos_ner.py` passou a consumir diretamente `dados_experimentos/ner/dataset_consolidado/`, convertendo os offsets canônicos em **5 formatos** (`BIO`, `BIOES`, `ChatML` para Qwen2.5 SFT/QLoRA, `inline_markup` XML/colchetes e `span_jsonl`), com opção `--segregado` (ainda utilizando `random.shuffle` por documento, sem balanceamento entre buckets nem isolamento por processo).
3. **Montador de Vistas Cabeça+Cauda e Auditor de Vazamentos (`scripts_experimentos/ner/`):** [`01_montar_dataset_ner.py`](../../experimentos/m2_dataset/dataset_creator/workspace/scripts_experimentos/ner/01_montar_dataset_ner.py) introduziu transformações cruciais que pavimentaram o desenho do M2/M5:
   - Recorte em vistas **`cabeca` (`1.800` chars) e `cauda` (`1.600` chars)** com recálculo exato de spans (`spans_integros`, `vistas_separadas`) e auditoria do que caía no miolo (`spans_fora`, `fora_da_cabeca_*`), além de corte de documentos com `< 10` palavras;
   - Geração explícita de **`vazamentos_processo.json`**, detectando processos que apareciam simultaneamente em mais de um split (`train`/`validation`/`test`) nos JSONLs legados — diagnóstico que motivou a regra estrita de **isolamento `zero leakage` por `processo_id`** em `_motor_buckets_dataset.py` e `dataset_creator_bert_ner.py`;
   - Protótipo de fine-tuning pré-bucket em [`02_treino_encoder_ner.py`](../../experimentos/m2_dataset/dataset_creator/workspace/scripts_experimentos/ner/02_treino_encoder_ner.py) (`bf16`, `LoRA r=16`, sequência `512`, `DataCollatorForTokenClassification`), posteriormente substituído pelo treino escalável em buckets binários no M5.

---

> **Documento original:** [`m2_retokenizacao_dataset/01_retokenizacao_e_expansao_vocabulario.md`](m2_retokenizacao_dataset/01_retokenizacao_e_expansao_vocabulario.md)

### M2 — Desdobramento 1: Retokenização, Expansão de Vocabulário Cased e Inicialização de Embeddings

Este documento consolida os experimentos da frente `base_comum/tokenizer` (`BC-01` a `BC-14`, `01.5`, `01.6`), a cadeia reprodutível de scripts em [`scripts_experimentos/preparacao_modelo/`](../../experimentos/m2_dataset/dataset_creator/workspace/scripts_experimentos/preparacao_modelo/03_estender_vocabulario.py) e as medições consolidadas em `docs/experimentos/base_comum/tokenizer/relatorio_finalizacao.md` (a fonte ficou no repositório de laboratório) e [`valida_token_familias.json`](../../estatisticas/m2_vocabulario/tokenizer/valida_token_familias.json).

---

#### 1. Diagnóstico Inicial dos Tokenizadores de Partida (`BC-01`)

Os backbones bidirecionais adotados no projeto — **`BERTimbau-large`** (`neuralmind/bert-large-portuguese-cased`) e **`STJ-IRIS`** (`stjiris/bert-large-portuguese-cased-legal-mlm`) — compartilham exatamente o mesmo vocabulário WordPiece *cased* (`do_lower_case=False`):

- **Tamanho original:** **`29.794` peças** (equivalentes a **`25.884` unidades semânticas** após normalização de caixa e acento; `3.910` colisões de caixa/acento, ou `13,12%`).
- **Fertilidade inicial medida no PJe TRF3 (`02_benchmark_fertilidade.py`):**
  - Recorte pareado de **`1.042.000` documentos** (`540.879.878` palavras): **`1.112.373.056` tokens** → **`2,0566` tokens/palavra** (`249,0` palavras úteis por janela de `512` tokens).
  - Prefixo de **`1.024.000` documentos** (`532.716.254` palavras): **`2,0563` tokens/palavra** (`1.095.438.141` tokens).
  - Subamostra de **`20.000` documentos** (`7.526.781` palavras): **`2,2186` tokens/palavra** (`230,8` palavras por janela de `512`).

Como siglas jurídicas/previdenciárias (`INSS`, `CNIS`, `RMI`, `DIB`, `DER`, `OAB`, `RPV`, `CEAB`), verbetes forenses e flexões nominais são fragmentados em várias subpalavras sem conteúdo semântico autônomo, a janela fixa de `512` posições sofre truncamento prematuro em sentenças, decisões e acórdãos.

---

#### 2. Engenharia da Extensão Cirúrgica *Cased* e Inicialização Informada (`01.5`, `01.6`, `03_estender_vocabulario.py`)

Em vez de substituir a matriz lexical do zero, os scripts `01.5_preparacao_corpus_profiling.py`, `01.6_filtrar_corpus.py` e [`scripts_experimentos/preparacao_modelo/03_estender_vocabulario.py`](../../experimentos/m2_dataset/dataset_creator/workspace/scripts_experimentos/preparacao_modelo/03_estender_vocabulario.py) executaram uma extensão cirúrgica preservando caixa e acentuação (`do_lower_case=False`):

1. **Profiling Seccional Ponderado (`1.041.566` documentos segmentados do M1):** atribuiu-se peso **`1,5` ao `corpo`**, **`1,0` ao `cabecalho`** e **`0,5` à `assinatura_rodape`**.
2. **Critério de Seleção (`01.6_filtrar_corpus.py` e `selecionar_termos`):** selecionaram-se termos completamente ausentes do vocabulário alvo (mesmo em outra caixa/acento), com mínimo de **`4` caracteres** e **`>= 20` ocorrências no corpo**, dentro de `15.000` chaves tratadas (**`15.001` unidades semânticas novas** distintas após normalização, com **`0` formas já cobertas pelo vocabulário original**). Em `03_estender_vocabulario.py`, o campo `vocab_extensao` (ou `arquitetura: "secoes"`) ignora o teto legado `TETO_CAMINHO_ANTIGO = 4000` para injetar a lista completa.
3. **Preservação de Grafias Reais e Flag `--sem-marcas`:** todas as grafias observadas no corpus foram adicionadas como `added_tokens` em `tokenizer.json`, enquanto as 6 tags estruturais `TOKENS_SECAO` (`[CABECALHO]`, `[/CABECALHO]`, `[CORPO]`, `[/CORPO]`, `[ASSINATURA_RODAPE]`, `[/ASSINATURA_RODAPE]`) ficaram deliberadamente de fora por padrão (`--sem-marcas` com precedência sobre `--marcas-secao`), mantendo compatibilidade direta com NER e texto plano.
4. **Inicialização Informada pela Média dos Subtokens (`estender` em `03_estender_vocabulario.py`):** para evitar choque de gradiente na camada de entrada durante o DAPT (Tai et al., 2020; Hewitt, 2021; Minixhofer et al., 2022; Hong et al., 2021 — *AVocaDo*; Dobler & de Melo, 2023 — *FOCUS*), cada novo termo $t$ é decomposto em seus subtokens originais $S(t)$ via `_subtokens(tokenizer, termo, unk, linhas)` (removendo `unk_token_id` e índices fora da matriz base) e inicializado em precisão `float32`:
   $$\mathbf{e}_{\text{novo}}(t) = \begin{cases} \dfrac{1}{|S(t)|} \sum_{s \in S(t)} \mathbf{e}(s), & \text{se } S(t) \neq \emptyset \\ \bar{\mathbf{e}} = \dfrac{1}{|\mathcal{V}_{\text{base}}|} \sum_{v \in \mathcal{V}_{\text{base}}} \mathbf{e}(v), & \text{se } S(t) = \emptyset \end{cases}$$
   Em seguida, o vetor é convertido ao `dtype` da matriz (`novo_peso[id_linha] = vetor.to(dtype=novo_peso.dtype)`). Em `03_estender_vocabulario.py`, o fallback é exatamente a média global `peso.mean(dim=0)` (enquanto nas rodadas finais de M3 com ruído regulador para os `16` tokens sem subwords aplicou-se dispersão $\sigma = 0,01$).
5. **Proteções de Integridade de Índices e Persistência (`_ids_atribuidos`, `tokens_adicionados.joblib`):**
   - `linhas = max(len(tokenizer), max(ids) + 1)` antes de `modelo.resize_token_embeddings(linhas)`, prevenindo desalinhamento caso `add_tokens` atribua índices além de `len(tokenizer)` ou repita IDs / caia em `unk_token_id` ou `< antes`.
   - Persistência dupla ao lado dos pesos: `termos_adicionados.json` (com `"inicializacao": "media_dos_subwords"`) e [`tokens_adicionados.joblib`](../../experimentos/m2_dataset/dataset_creator/workspace/scripts_experimentos/preparacao_modelo/03_estender_vocabulario.py#L36) (mapa `grafia -> id`), além de guarda de idempotência (`ja_cobre`, exigindo `--refazer` para sobrescrever pesos).

##### Dimensão dos Vocabulários *Cased* Gerados (`valida_token_familias.json`)

| Família / Checkpoint | Base | Peças Totais | Unidades Semânticas | Colisões Caixa/Acento | Peças Novas | Formas Novas |
|---|---|---:|---:|---:|---:|---:|
| **Original (`stj_iris` / `bertimbau`)** | `29.794` padrão | `29.794` | `25.884` | `3.910` (`13,12%`) | `0` | `0` |
| **`vocab_stjiris` (Estendido)** | `stjiris/bert-large-portuguese-cased-legal-mlm` | **`67.212`** | `40.885` | `26.327` (`39,17%`) | **`+37.418`** | `15.001` |
| **`vocab_bertimbau_large` / `vocab_bertimbau`** | `neuralmind/bert-large-portuguese-cased` / `base` | **`67.030`** | `40.885` | `26.145` (`39,00%`) | **`+37.236`** | `15.001` |

*(Diferença entre as duas famílias: `53` formas normalizadas exclusivas de cada lado — `279` superfícies exclusivas no `STJ-IRIS` vs `97` no `BERTimbau` — devido à filtragem contra `vocab_stj_iris.txt` de `29.794` peças).*

---

#### 3. Cadeia Reprodutível de Scripts em `scripts_experimentos/preparacao_modelo/`

| Script | Papel no Pipeline de Vocabulário | Entradas e Regras Determinísticas | Artefatos Produzidos |
|---|---|---|---|
| **[`01_candidatos_vocabulario.py`](../../experimentos/m2_dataset/dataset_creator/workspace/scripts_experimentos/preparacao_modelo/01_candidatos_vocabulario.py)** | Levantamento exploratório de termos processuais e siglas fatiados | Regex `_PALAVRA` (`>=4` letras, filtrando `>=8` chars ou MAIÚSCULAS normalizadas NFKD), `_SIGLA` (`[A-Z]{2,8}`) e `25` `TERMOS_ESPERADOS` de controle (`EXEQUENTE`, `LITISCONSORTE`, `RPV`, `CEAB`, `INSS`, `ACÓRDÃO`) | `candidatos_vocabulario.json` |
| **[`02_benchmark_fertilidade.py`](../../experimentos/m2_dataset/dataset_creator/workspace/scripts_experimentos/preparacao_modelo/02_benchmark_fertilidade.py)** | Medição comparativa de fertilidade (`tokens / palavra`) | Palavras via `texto.split()`; tokens via `tokenizer(texto, add_special_tokens=False, truncation=False)` sem simular números sem `transformers` | `fertilidade.json` |
| **[`03_estender_vocabulario.py`](../../experimentos/m2_dataset/dataset_creator/workspace/scripts_experimentos/preparacao_modelo/03_estender_vocabulario.py)** | Extensão lexical *cased* e inicialização pela média dos subwords | Seleção `vocab_extensao` / `candidatos_frequentes`, controle `--marcas-secao` vs `--sem-marcas`, `resize_token_embeddings`, guarda `ja_cobre` / `--refazer` | `tokenizer.json`, pesos `AutoModel`, `termos_adicionados.json`, `tokens_adicionados.joblib` |
| **[`04_fertilidade_pos_retreino.py`](../../experimentos/m2_dataset/dataset_creator/workspace/scripts_experimentos/preparacao_modelo/04_fertilidade_pos_retreino.py)** | Validação estritamente *held-out* do WordPiece retreinado | Exclui `ids_treino.json` (`fora_do_treino`); carrega `BertTokenizerFast(vocab_file=vocab, do_lower_case=True)` sem ler o `tokenizer.json` incompleto de `5` peças; bloqueia sobrescrita de `fertilidade.json`; avalia `PORTA_QUEDA = 0,10` | `fertilidade_pos_retreino.json` |

---

#### 4. Comparativo Completo de Fertilidade e Ganho na Janela de `512` Tokens

| Recorte Avaliado | Tokenizador | Vocabulário | Documentos | Palavras | Tokens | Tokens / Palavra | Queda Relativa | Palavras em `512` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Pareado *Cased* (`1,042M`) | `STJ-IRIS` / `BERTimbau` Original | `29.794` | `1.042.000` | `540.879.878` | `1.112.373.056` | **`2,0566`** | `0,00%` | **`249,0`** |
| Pareado *Cased* (`1,042M`) | **`vocab_stjiris` (Estendido Cased)** | **`67.212`** | `1.042.000` | `540.879.878` | **`990.090.769`** | **`1,8305`** | **`-10,99%`** (`-122,3M` tok) | **`280,0`** (`+31,0`) |
| Pareado *Cased* (`1,042M`) | **`vocab_bertimbau_large` (Estendido)** | **`67.030`** | `1.042.000` | `540.879.878` | **`1.028.089.318`** | **`1,9008`** | **`-7,58%`** (`-84,3M` tok) | **`269,0`** (`+20,0`) |
| Pareado *Cased* (`20k`) | `STJ-IRIS` Original | `29.794` | `20.000` | `7.526.781` | — | `2,2186` | `0,00%` | `230,8` |
| Pareado *Cased* (`20k`) | `vocab_stjiris` (Estendido Cased) | `67.212` | `20.000` | `7.526.781` | — | `1,9410` | `-12,51%` | `263,8` |
| Pareado *Cased* (`20k`) | `vocab_bertimbau_large` (Estendido) | `67.030` | `20.000` | `7.526.781` | — | `2,0347` | `-8,29%` | `251,6` |
| *Held-out* WordPiece Piloto | `WordPiece PJe` (*lower-case*) | `32.768` | `1.022.907` | `530.934.260` | — | `1,3987` | `-31,99%` | `366,1` |
| *Held-out* WordPiece Retreino | `WordPiece PJe` (*lower-case*) | `35.768` | `18.907` | `9.977.384` | — | **`1,3971`** | **`-31,68%`** | **`366,5`** |
| Prefixo BPE (`1,024M`) | `Qwen2.5-1.5B-Instruct` (BPE orig.) | `151.643` | `1.024.000` | `532.716.254` | — | `2,3937` | `+16,41%` vs BERT | `213,9` |
| Prefixo BPE (`1,024M`) | `BR_BERTo` RoBERTa (orig. / `+200`) | `150.000` / `150.200` | `1.024.000` | `532.716.254` | — | `2,5681` / `2,3312` | `-9,22%` interna | `199,4` / `219,6` |

> **Verificação quantitativa exata:** com a redução de fertilidade *cased* de `2,0566` para `1,8305` (`-10,99%`), cada janela de `512` tokens no `vocab_stjiris` comporta **`280,0` palavras** contra **`249,0` palavras** no tokenizador original (`+31,0` palavras por janela, ou **`+12,45%`** de capacidade lexical sem perda de caixa/acento), economizando `122.282.287` tokens no acervo de `1,042M` documentos e superando o portão de `10%` de redução definido para o experimento.

---

#### 5. Auditoria Crítica e Decisões de Produto

1. **Por que o WordPiece PJe retreinado (`1,3971`) não substituiu o `vocab_stjiris`:** conforme documentado no próprio [`04_fertilidade_pos_retreino.py`](../../experimentos/m2_dataset/dataset_creator/workspace/scripts_experimentos/preparacao_modelo/04_fertilidade_pos_retreino.py#L29-L33) (`wordpiece_do_lower_case: true`) e em `tokenizer/relatorio_finalizacao.md` (Seções 5 e 7), o `vocab.txt` do WordPiece PJe foi treinado em minúsculas, misturando o ganho de vocabulário jurídico com o efeito de ignorar caixa e acento; além disso, o `tokenizer.json` gravado continha apenas `5` peças especiais e a tentativa `BC-10` não executou transferência da matriz lexical. Assim, `1,3971` permanece registrado como teto teórico em *lower-case*, enquanto `vocab_stjiris` (`67.212`) e `vocab_bertimbau_large` (`67.030`) seguiram para o DAPT no M3.
2. **Descarte da extensão BPE (`Qwen` / `RoBERTa`):** `Qwen2.5` (`2,3937`) e `BR_BERTo` (`2,5681 → 2,3312`, `-9,22%` abaixo de `PORTA_QUEDA = 0,10`) fragmentaram mais que o BERT original; no `S5-nano` (`maritaca-ai/S5-nano`, BPE de byte sobre Qwen3.5-4B), copiar WordPiece PJe apagaria a matriz lexical pré-treinada.
3. **Interação com o comprimento real e *packing*:** reduzir a fertilidade só economiza FLOPs de atenção ($O(L^2)$) quando combinado com *sequence packing* ou *dynamic padding*, reduzindo o número total de janelas geradas (efeito posteriormente confirmado nos *buckets* de NER e Classificação, com reduções de `-9,07%` e `-4,14%` em janelas/tokens).

---

> **Documento original:** [`m2_retokenizacao_dataset/02_deduplicacao_drain_tfidf_e_invariancia_tvd.md`](m2_retokenizacao_dataset/02_deduplicacao_drain_tfidf_e_invariancia_tvd.md)

### M2 — Desdobramento 2: Deduplicação Estrutural (`Drain + TF-IDF`), Redutores de Escala e Invariância (`TVD`)

Este documento consolida a execução da deduplicação em larga escala ([`06_deduplicacao_tfidf_template.py`](../../experimentos/m2_dataset/dataset_creator/workspace/novos_experimentos/base_comum/dataset_creator/06_deduplicacao_tfidf_template.py), [`manifesto_deduplicacao.json`](../../estatisticas/m2_dataset/dataset_creator/deduplicacao/manifesto_deduplicacao.json)), a evolução dos scripts de adaptação (`novos_experimentos/base_comum/adaptacao/`) até os redutores de escala fiéis ([`subamostrar_massa_fiel.py`](../../experimentos/m2_dataset/dataset_creator/workspace/novos_experimentos/base_comum/dataset_creator/subamostrar_massa_fiel.py)), o catálogo dos meta-arquivos gerados em `resumo_experimentos/base_comum/` e a auditoria visual em [`../tratamento_dados/comparacao_massas.ipynb`](tratamento_dados/comparacao_massas.ipynb).

---

#### 1. Esclarecimento Metodológico: `Drain + TF-IDF` vs. `MinHash LSH`

No memorial conceitual de 25 de novembro de 2026 ([00_memoria_arquitetural.md](00_memoria_arquitetural.md)), a etapa de deduplicação havia sido concebida sob o nome genérico de `hash exato + MinHash LSH` (Broder, 1997; Lee et al., ACL 2022). Na implementação efetiva em código ([`06_deduplicacao_tfidf_template.py`](../../experimentos/m2_dataset/dataset_creator/workspace/novos_experimentos/base_comum/dataset_creator/06_deduplicacao_tfidf_template.py)), adotou-se uma arquitetura **superior para documentos processuais eletrônicos**: **Template Masking inspirado em Drain (He et al., IEEE ICWS 2017) + TF-IDF L2 intra-classe + interpolação `corpo × cabecalho`**.

| Critério | `MinHash LSH` (Broder, 1997; Lee et al., ACL 2022) | `Drain + TF-IDF` (`06_deduplicacao_tfidf_template.py`) |
|---|---|---|
| **Domínio de origem** | Páginas web abertas e corpora heterogêneos sem estrutura fixa | **Logs de sistemas distribuídos** (He et al., 2017) — estrutura fixa com variáveis dinâmicas embutidas |
| **Analogia com o PJe** | Trata nomes, números CNJ, CPFs e datas como *n*-gramas aleatórios comuns | Atos ordinatórios, certidões de trânsito e intimações comportam-se como **logs estruturados** com placeholders atômicos (`REGRAS_BASE_COMUNS`: `<NUM_PROCESSO>`, `<CPF>`, `<CNPJ>`, `<OAB>`, `<REF_DOC>`, `<PRAZO>`, `<VALOR>`, `<DATA>`, `<CEP>`) e `REGRAS_CABECALHO_PJE` (`<RELATOR>`, `<AUTOR>`, `<REU>`, `<POLO_ATIVO>`, `<POLO_PASSIVO>`, `<ADVOGADOS_PARTE>`, `<JEF_LOCAL>`, etc.) |
| **Tokenização da similaridade** | Shingles genéricos sem distinção de slot | `_TOKEN_PATTERN_TFIDF = r"(?u)<[a-z0-9_]+>\|\b\w\w+\b"` preserva os placeholders `<...>` como tokens atômicos no vetor TF-IDF L2 (*n*-gramas `2–4`) |
| **Separação semântica e complexidade** | Pode colapsar classes distintas por sobreposição superficial | Opera **intra-classe** com *leader clustering* em blocos (`tamanho_bloco = 2.000`, `limiar_similaridade = 0,8`), evitando alinhamento global $O(N^2)$ (Needleman & Wunsch, 1970; Hirschberg, 1975) e preservando fronteiras de `tipo_documento` |
| **Rastreabilidade** | Assinaturas probabilísticas de hash | Separa **Template Masking** determinístico (normalização pré-deduplicação) de **Dynamic Masking** estocástico (`[MASK]` no MLM), com manifesto SHA-256 (`profiling_sha256`, `seed=42`) |

---

#### 2. Execução Auditada das 4 Etapas (`manifesto_deduplicacao.json`)

Rodada oficial executada em **`2026-11-24T11:37:57Z`** (`modo_sonda: false`, `seed=42`, `limit=0`, `limiar_similaridade=0,8`, `tamanho_bloco=2.000`, `min_chars=20`, `arredondar_decimais=1`, `freq_minima_corpo=50`, `freq_minima_cabecalho=5`, `incluir_textos_mascarados=true`, duração total **`7.885,36 s` ≈ `131,4 min`**) sobre `corpus_1042000/profiling_corpus.jsonl` (`sha256: 2a0e4b056fb8ab57b531e67bb68b7bb4382ca762ceed2657b40e6803c6429412`):

| Etapa (`06_deduplicacao_tfidf_template.py`) | Motor / Critério | Volume Avaliado | Templates / Retidos | Redundância Removida | Compressão / Retenção | Tempo |
|---|---|---:|---:|---:|---:|---:|
| **1. `auditoria_morfologica`** | Motor `pyarrow` sobre profiling (por classe) | `1.041.566` | `250.661` assinaturas únicas | `790.905` | `75,93%` redundância morfológica | — |
| **2. `tfidf_corpo`** | *Template Masking* (`REGRAS_BASE_COMUNS`) + TF-IDF `2–4` | `1.040.778` válidos | `348.638` templates únicos | `692.140` | `66,50%` compressão | `103,2 min` |
| **3. `tfidf_cabecalho`** | *Template Masking* (`+ REGRAS_CABECALHO_PJE`) + TF-IDF | `1.028.669` válidos | `75.441` templates únicos | `953.228` | `92,67%` compressão | `26,9 min` |
| **4. `interpolacao` (`corpo × cabecalho`)** | 1 representante por permutação única (`permuta_corpo_cabecalho.json`, `arquivos_unicos_permutados.txt`) | `1.040.778` varridos (`1.041.566` total) | **`455.953`** | **`585.613`** (vs `1.041.566`) | **`43,81%`** varridos / **`43,77%`** total (**`2,28×`**) | **`131,4 min` total** |

##### Deslocamento Seletivo da Distribuição (`TV_tipo = 0,232433`)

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

#### 3. Evolução dos Scripts de Adaptação (`adaptacao/`) até os Redutores de Escala (`dataset_creator/`)

Antes da unificação dos redutores fiéis sobre a matriz deduplicada, a pasta [`novos_experimentos/base_comum/adaptacao/`](../../experimentos/m3_dapt/adaptacao/workspace/novos_experimentos/base_comum/adaptacao/09_montar_corpus_tapt.py) desenvolveu e testou as primeiras estratégias de amostragem sobre o acervo segmentado:

| Script | Papel na Evolução do M2 | Parâmetros / Descoberta Arquitetural |
|---|---|---|
| **[`10_perfil_corpus.py`](../../experimentos/m3_dapt/adaptacao/workspace/novos_experimentos/base_comum/adaptacao/10_perfil_corpus.py)** | Protótipo inicial de perfil sobre `segmentados/json` | Ponderava `corpo = 1,0` e `cabecalho/assinatura_rodape = 0,5`; gerou `perfil_arquivos.jsonl` e `perfil_tipos.json` (evoluído para `03_profiling_corpus.py`) |
| **[`08_amostra_corpos.py`](../../experimentos/m3_dapt/adaptacao/workspace/novos_experimentos/base_comum/adaptacao/08_amostra_corpos.py)** | Extrator de corpos puros (`corpos_125000/`) | Corrigiu o rótulo pelo último parêntese; `criterio: proporcional_com_piso` (`limite=125.000`, `minimo=20`, `min_chars=200`, `seed=42`) sobre `1.041.566` JSONs → `120.758` documentos e `37` divergências detectadas |
| **[`09_montar_corpus_tapt.py`](../../experimentos/m3_dapt/adaptacao/workspace/novos_experimentos/base_comum/adaptacao/09_montar_corpus_tapt.py)** | Montador multi-receita para TAPT/DAPT (`extrategia{1..9}.json`) | Definiu 9 receitas variando composição seccional (só corpo, cabeçalho+corpo, corpo+assinatura, integral, borda estratégica) e ordenação (`intercalada` vs `bloco_por_proximidade`) |
| **[`dataset_creator/04_amostra_estratificada.py`](../../experimentos/m2_dataset/dataset_creator/workspace/novos_experimentos/base_comum/dataset_creator/04_amostra_estratificada.py)** | Gerador `BC-04` pré-deduplicação (`888.303` docs) | Aplicava amostragem por família com temperatura $T=2$ ($c_f^{1/T}$) sobre a massa bruta; alimentou o modelo controle `modelo_stj_desotimizado` (`BC-05`) |
| **[`dataset_creator/05_montar_dataset.py`](../../experimentos/m2_dataset/dataset_creator/workspace/novos_experimentos/base_comum/dataset_creator/05_montar_dataset.py)** | Montador por profiling pré-buckets | Distribuição por temperatura $P_i$ com piso 1, penalidade de `5%` a partir da 16ª peça da mesma assinatura e rotação `70%` canônico / `15%` permutado / `15%` só corpo no TAPT |
| **[`dataset_creator/subamostrar_massa_fiel.py`](../../experimentos/m2_dataset/dataset_creator/workspace/novos_experimentos/base_comum/dataset_creator/subamostrar_massa_fiel.py)** | **Redutor de escala canônico + auditor `TVD` (`1.970` linhas)** | Unificou redução com *water-filling* + Maiores Restos de Hamilton, estratificação multidimensional intra-classe, leitura integral em `textos_limpos_total` (`faltantes = 0`) e auditoria automática |

---

#### 4. Invariância Distribucional das Subamostras e *Total Variation Distance* (`TVD`)

A aderência entre duas distribuições discretas $P$ e $Q$ sobre o suporte $\mathcal{K}$ é medida pela **Distância de Variação Total (`TVD`)**:

$$\text{TV}(P, Q) = \frac{1}{2} \sum_{k \in \mathcal{K}} |P(k) - Q(k)|$$

A partir de `adaptacao/corpus_dapt/corpus_deduplicado` (`455.953`), `subamostrar_massa_fiel.py` extraiu cinco escalas de trabalho em **`dataset_creator/dapt_mlm_{250000,200000,150000,50000,25000}`** (**`250k`, `200k`, `150k`, `50k` e `25k`**, rotuladas na tabela como `corpus_250000..corpus_25000`; distintas dos cortes legados em `adaptacao/corpus_dapt/corpus_{150000,50000,25000}` de `80`/`55`/`50` tipos) garantindo `tipos_preservados_pct = 100,0%` (`139/139`) e `faltantes = 0` em todas elas:

##### 4.1. Cadeia Completa das 7 Massas contra `corpus_deduplicado` e contra `corpus_total`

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

##### 4.2. Consistência Cruzada entre Subamostras (`250k ↔ 200k ↔ 150k ↔ 50k ↔ 25k`)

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

#### 5. Catálogo de Meta-Arquivos em `resumo_experimentos/base_comum/` e Auditoria Visual em `tratamento_dados/`

Cada pasta gerada sob [`resumo_experimentos/base_comum/adaptacao/corpus_dapt/`](../../estatisticas/m3_dapt/adaptacao/corpus_dapt/corpus_deduplicado/protocolo.json) (`corpus_total`, `corpus_1042000`, `corpus_deduplicado`, `corpus_150000`, `corpus_50000`, `corpus_25000`) e [`resumo_experimentos/base_comum/dataset_creator/`](../../estatisticas/m2_dataset/dataset_creator/dapt_mlm_150000/manifesto.json) (`deduplicacao/`, `dapt_mlm_{455953,250000,200000,150000,50000,25000}`) emite um contrato fechado de meta-arquivos leves para auditoria e consumo pelos motores de buckets:

| Meta-Arquivo | Localização Principal | Papel e Conteúdo Verificado |
|---|---|---|
| `protocolo.json` | `corpus_dapt/{corpus_total,corpus_deduplicado}` | Identifica o protocolo `BC-16`, `arquivos_perfilados`, `tipos_perfilados` e hiperparâmetros $\alpha=0,6$, $\beta=0,8$, $\gamma=0,4$ |
| `profiling_corpus.jsonl` *(inspeção via `profiling_corpus_mini.jsonl`)* | `corpus_dapt/*` e `dapt_mlm_*` | **43 campos por documento**: métricas léxicas (`palavras_totais`, `palavras_gt3`, `unicas_gt3`, `ttr_local`, `guiraud_doc`), temperaturas (`temperatura_classe`, `temperatura_documento`, `peso_intra`), fatiamento (`fatores`, `bucket_mlm_64`, `bucket_mlm_128`, `bucket_clm1_512`, `bucket_clm2_1024`, `spillover_*`), currículo (`score_dificuldade`, `percentil_dificuldade_global`, `faixa_curriculum`) e chave `processo_id` |
| `perfil_classes.json` | `corpus_dapt/*` e `dapt_mlm_*` | Parâmetros globais (`alfa`, `beta`, `gama`, `fertilidade_mlm`, `fertilidade_clm`) e pesos inter-classe (natural, XLM, XLM-R, UniMax, Guiraud/Heaps) |
| `bert_profiling.json` / `qwen_causal{1,2}_profiling.json` | `corpus_dapt/*` e `dapt_mlm_*` | Agregados em streaming (sem ler `profiling_corpus.jsonl` em runtime de relatório) com `IEOT`, `DIUJ`, economia de packing e matriz `tier × densidade` |
| `sumario_jsonl.json` | `dapt_mlm_{250000..25000}` | Contagens exatas linha a linha (`linhas`, `invalidas: 0`, histogramas de tokens, temperatura e faixas de currículo) |
| `comparacao_agregados.json` / `comparacao_agregados_improved.json` | `dapt_mlm_*` e `tratamento_dados/sumarios/` | Fatias de classe, pares `distancia_variacao_total` (ex.: `corpus_deduplicado → dapt_mlm_150000` com `TV = 0,000403`, `0` tipos ausentes) e projeções ponderadas pelo índice de riqueza |
| `manifesto.json` | `dapt_mlm_{455953..25000}` | Trilha de reprodutibilidade (`seed=42`, `faltantes=0`, `sem_corpo=0`, `fonte_texto_efetiva: textos_limpos_total`) + **`auditoria_distribuicao.tv_por_dimensao` em 11 dimensões** (em `150k`: `tipo_documento=0,000402`, `faixa_curriculum=0,000247`, `classe_densidade=0,000509`, `tokens_estimados=0,000483`, `maior_residuo_abs=13,08`) |

##### Auditoria Visual Reprodutível (`tratamento_dados/` e `comparacao_massas.ipynb`)

A prova visual integral das 7 massas reside em [`docs/relatorio_entrega_final/tratamento_dados/comparacao_massas.ipynb`](tratamento_dados/comparacao_massas.ipynb) (24 células Plotly interativas geradas a partir de `tratamento_dados/sumarios/*.json` pelos scripts `01_sumarizar_agregados.py`, `02_sumarizar_profiling_jsonl.py`, `04_comparacao_agregados_improved.py` e `05_comparar_multidimensional.py`), cobrindo:
1. Tabela-resumo da cadeia (`corpus_total → corpus_deduplicado → 250k..25k`);
2. Barras sobrepostas das **7 massas em cores diversas** (alternando Top 12 %, Top 6 % e contagem log);
3. Projeção proporcional vs observado com menu suspenso de **21 pares** (`21` transições);
4. Dispersão contrastiva *log-log* (`Projetado × Observado`) com diagonal $y=x$ e faixa de tolerância `±10%`;
5. Desvio relativo em pontos percentuais (`±11,8 pp` na deduplicação vs `|desvio| <= 0,09 pp` nas subamostras);
6. *Bubble Chart* dos graus de riqueza textual (`Comprimento mediano (log) × Guiraud × Fatia (%) × Índice de Riqueza`);
7. Painel multidimensional + **Matriz `7 × 7` de `TV_tipo`** entre todas as massas;
8. Coordenadas paralelas (`go.Parcoords`) sobre os Top 25 tipos;
9. Sobreposição linha a linha das curvas do JSONL (`temperatura_documento`, `score_dificuldade`, `tokens_estimados`).

---

> **Documento original:** [`m2_retokenizacao_dataset/03_profiling_ieot_curriculum_e_buckets.md`](m2_retokenizacao_dataset/03_profiling_ieot_curriculum_e_buckets.md)

### M2 — Desdobramento 3: Profiling Multi-Arquitetura (`512/8k/16k`), Salto `IEOT`, Riqueza Lexical e Família de Buckets `np.memmap`

Este documento consolida o motor de profiling canônico ([`03_profiling_corpus.py`](../../experimentos/m2_dataset/dataset_creator/workspace/novos_experimentos/base_comum/dataset_creator/03_profiling_corpus.py), [`03.1_profiling_corpus.py`](../../experimentos/m2_dataset/dataset_creator/workspace/novos_experimentos/base_comum/dataset_creator/03.1_profiling_corpus.py)), a análise multi-arquitetura (`bert_profiling.json`, `qwen_causal1_profiling.json`, `qwen_causal2_profiling.json`), os graus de riqueza textual por tipo documental ([../tratamento_dados/relatorio_distribuicao.md](tratamento_dados/relatorio_distribuicao.md)), a família completa de geradores de buckets binários (`np.memmap`) e a auditoria visual em [`../tratamento_dados/comparacao_buckets.ipynb`](tratamento_dados/comparacao_buckets.ipynb).

---

#### 1. Modelagem Matemática de Profiling Lexical e Temperaturas (`03_profiling_corpus.py`)

O módulo [`03_profiling_corpus.py`](../../experimentos/m2_dataset/dataset_creator/workspace/novos_experimentos/base_comum/dataset_creator/03_profiling_corpus.py) emitiu o cache canônico (`profiling_corpus.jsonl` com **43 campos por documento**, auditável via `profiling_corpus_mini.jsonl`, e `perfil_classes.json`) para a massa integral **`corpus_total`** (`1.041.566` docs, `147` classes) e para a massa deduplicada **`corpus_deduplicado`** (`455.953` docs, `139` classes, `FATOR_FERTILIDADE = 1,35`), apoiado em quatro pilares:

1. **Filtragem Lexical e Ponderação Seccional:** contabilizam-se apenas palavras alfabéticas `> 3` letras (`palavras_gt3`), aplicando **`PESO_CORPO = 1,0`** ao `[CORPO]` e **`PESO_BORDA = 0,5`** ao `[CABECALHO]` e `[ASSINATURA_RODAPE]` para impedir que carimbos padronizados distorçam a densidade informacional.
2. **Riqueza Lexical de Guiraud com Correção de Escala pela Lei de Heaps ($\beta_H = 0,52$):** para evitar a penalização artificial que o *Type-Token Ratio* simples ($\text{TTR} = V/N$) impõe a classes volumosas, projeta-se a escala $s_i = \max(1, n_{\text{usado}, i}/n_{\text{medido}, i})$ (Guiraud, 1954; Heaps, 1978):
   $$N_{\text{proj}, i} = N_{\text{medido}, i} \cdot s_i, \qquad V_{\text{proj}, i} = V_{\text{medido}, i} \cdot s_i^{0,52}, \qquad R_i = \frac{V_{\text{proj}, i}}{\sqrt{N_{\text{proj}, i}}}$$
3. **Temperatura Inter-Classe ($P_i$):** balanceamento multinomial inspirado em XLM-R (Conneau et al., ACL 2020) combinando volume amortecido ($\alpha = 0,6$), riqueza de Guiraud ($\beta = 0,8$) e substância mediana ($\gamma = 0,4$):
   $$S_i = (n_{\text{usado}, i})^{0,6} \cdot (R_i)^{0,8} \cdot [\ln(1 + \text{mediana}_i)]^{0,4}, \qquad P_i = \frac{S_i}{\sum_j S_j}$$
   O `perfil_classes.json` também calcula pesos comparativos sob **XLM ($\alpha=0,5$)**, **XLM-R ($\alpha=0,3$)** e **UniMax com teto $N \le 4$ épocas** (Chung et al., 2023; Muennighoff et al., NeurIPS 2023).
4. **Temperatura Intra-Classe ($I_d$) e Decaimento Anti-Template:** mede o ganho informacional do documento $d$ ($c_d$ palavras ponderadas `>3` letras, $u_d$ únicas):
   $$I_d = \frac{u_d}{c_d + \epsilon} \cdot \mathrm{clamp}\left(\frac{c_d}{\max(\text{mediana}_i, 1)}, 0{,}1, 1{,}5\right)$$
   Os documentos recebem quartil `classe_densidade` (`altissimo`, `alto`, `medio`, `baixo`) e sofrem decaimento **`PENALIDADE_ASSINATURA = 0,05`** (`5%` do peso) a partir da 16ª ocorrência (`ASSINATURA_CHEIA = 15`) da mesma assinatura `(tipo_documento, c_d, u_d)`.

##### Índice Composto de Riqueza Textual e Varredura Documento a Documento

O índice em `sumarios/comparacao_agregados_improved.json` reproduz os pesos de `score_dificuldade`:

$$\text{Índice de Riqueza} = 0,45\cdot \mathrm{posto}(\text{comprimento}) + 0,40\cdot \mathrm{posto}(\text{Guiraud}) + 0,15\cdot \mathrm{posto}(\text{densidade lexical})$$

| Tipo Documental (`corpus_deduplicado`) | Comprimento Mediano (tok) | Guiraud Médio | Densidade Lexical | Índice de Riqueza | IEOT da Classe | Papel Estrutural |
|---|---:|---:|---:|---:|---:|---|
| `_acordao` | `2.234,2` | `15,70` | `0,441` | **`0,8413`** | `0,8331` | Topo de riqueza e ocupação de janela |
| `_sentenca` | `1.918,4` | `15,66` | `0,464` | **`0,8286`** | `0,8294` | Peça longa, alta diversidade vocabular |
| `_termodeaudiencia` | `469,8` | `9,67` | `0,678` | `0,7214` | `0,6968` | Complexidade intermediária-alta |
| `_decisao` | `432,0` | `10,64` | `0,585` | `0,7040` | `0,7272` | Base analítica intermediária |
| `_despacho` | `189,0` | `7,46` | `0,800` | `0,6370` | `0,4554` | Texto curto/médio |
| `_atoordinatorio` | `182,2` | `6,94` | `0,817` | `0,6159` | `0,4202` | Forte redundância na origem |
| `_certidao` | `145,8` | `5,88` | `0,777` | `0,3582` | `0,3456` | Formulário curto de cartório |
| `_certidaotransitoemjulgado` | `148,5` | `5,55` | `0,850` | `0,3339` | `0,3148` | Formulário padronizado altamente repetitivo |

Na varredura documento a documento de [relatorio_distribuicao.md](tratamento_dados/relatorio_distribuicao.md), a deduplicação alonga o acervo de forma real e preservada nas subamostras: peças curtas (`0–128` tokens) caem de **`13,20%`** (`corpus_total`) para **`9,07%`** (`corpus_deduplicado`, `9,08%` em `150k`), peças longas (`2.048+` tokens) quase dobram de **`7,60%`** para **`13,53%`** (`13,48%` em `150k`) e `elegivel_so_corpo = true` sobe de **`83,06%`** para **`89,32%`** (`89,36%` em `150k`).

---

#### 2. Profiling Multi-Arquitetura (`03.1_profiling_corpus.py`), Salto `IEOT` e Argumento $O(L^2)$

O agregador em *streaming* [`03.1_profiling_corpus.py`](../../experimentos/m2_dataset/dataset_creator/workspace/novos_experimentos/base_comum/dataset_creator/03.1_profiling_corpus.py) processa `profiling_corpus.jsonl` sem carregá-lo integralmente e emite 3 perfis independentes comparando janelas **BERT (`512`, MLM)**, **Qwen Contexto 1 (`8.192`, CLM)** e **Qwen Contexto 2 (`16.384`, CLM)**.

##### Comparativo Quantitativo Multi-Arquitetura (`corpus_total` vs. `corpus_deduplicado`)

| Arquitetura / Janela (`03.1_profiling_corpus.py`) | Massa | `IEOT` s/ Packing | Desperdício `[PAD]` | Tokens Úteis / Janela | Janelas `doc_sentences` | Janelas `full_sentences` Est. | Economia c/ Packing | Docs em `1` Janela (Tier 1) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **BERT Encoder (`512` tok)** (`bert_profiling.json`) | `corpus_total` (`1.041.566`) | `0,6619` | `33,81%` | `338,87` | `2.150.347` | `1.425.264` | `33,72%` | `55,80%` |
| **BERT Encoder (`512` tok)** (`bert_profiling.json`) | **`corpus_deduplicado`** (`455.953`) | **`0,7242`** (`+9,4%`) | **`27,58%`** | **`370,78`** (`+31,91`) | **`1.265.666`** | **`917.458`** | **`27,51%`** | `49,08%` (`12,04%` Tier 4) |
| **BERT Encoder (`512` tok)** (`dapt_mlm_150000`) | `150k` fiel | **`0,7231`** | `27,69%` | **`370,25`** | `413.649` | — | — | — |
| **Qwen Causal 1 (`8.192` tok)** (`qwen_causal1_profiling.json`) | `corpus_total` (`1.041.566`) | `0,1457` | `85,43%` | `1.193,40` | `1.082.636` | `157.845` | `85,42%` | `93,40%` |
| **Qwen Causal 1 (`8.192` tok)** (`qwen_causal1_profiling.json`) | **`corpus_deduplicado`** (`455.953`) | **`0,2079`** | **`79,21%`** | **`1.703,05`** | **`488.577`** | **`101.628`** | **`79,20%`** | `87,99%` |
| **Qwen Causal 2 (`16.384` tok)** (`qwen_causal2_profiling.json`) | `corpus_total` (`1.041.566`) | `0,0751` | `92,49%` | `1.231,02` | `1.049.548` | `78.923` | `92,48%` | `97,01%` |
| **Qwen Causal 2 (`16.384` tok)** (`qwen_causal2_profiling.json`) | **`corpus_deduplicado`** (`455.953`) | **`0,1099`** | **`89,01%`** | **`1.799,97`** | **`462.270`** | **`50.814`** | **`89,01%`** | `94,57%` |

*(No perfil BERT `512`, a deduplicação também eleva a Riqueza média de Guiraud de `8,6573` para **`9,7388`** (`+12,5%`; `9,7356` em `150k`), as palavras únicas `>3` por documento de `146,61` para `203,83`, e reduz a temperatura média de `0,8027` para `0,7581`.)*

##### Argumento de Hardware ($O(L^2)$) e *Sequence Packing* sem Contaminação Cruzada

Como a matriz de autoatenção cresce quadraticamente ($O(L^2)$) com o comprimento da janela $L$, tanto a queda de `padding` em BERT (`33,81% → 27,58%`) quanto os diagnósticos causais em `8k` (`79,21%–85,43%` *padding*) e `16k` (`89,01%–92,49%` *padding*) provam que treinar `doc_sentences` sem empacotamento desperdiça memória e FLOPs multiplicando zeros. Por isso, [`_motor_buckets_dataset.py`](../../experimentos/m2_dataset/dataset_creator/workspace/novos_experimentos/base_comum/dataset_creator/_motor_buckets_dataset.py) implementa **Sequence Packing sem Contaminação Cruzada** (Krell et al., 2021; Portes et al., NeurIPS 2023 — *MosaicBERT*, `MAX_SPANS_POR_JANELA = 24`), projetando `IEOT → 1,00` e reduzindo em **`27,51%`** o volume de janelas BERT pós-deduplicação (`1.265.666 → 917.458`) e em **`79,20%`–`89,01%`** nas arquiteturas causais.

---

#### 3. Família Completa de Geradores de Buckets Binários (`np.memmap`)

Todos os consumidores de treino em M3, M4 e M5 foram padronizados sobre a família de empacotadores de [`novos_experimentos/base_comum/dataset_creator/`](../../experimentos/m2_dataset/dataset_creator/workspace/novos_experimentos/base_comum/dataset_creator/_motor_buckets_dataset.py), gravando *shards* imutáveis (`bucket_NNN.bin`, `.len`, `.meta.json` e `receita_manifesto.json`) com **isolamento estrito por `processo_id`** (resolvendo em caráter definitivo os vazamentos observados nos JSONLs pré-bucket de [`01_montar_dataset_ner.py`](../../experimentos/m2_dataset/dataset_creator/workspace/scripts_experimentos/ner/01_montar_dataset_ner.py)):

| Módulo Gerador | Arquitetura / Tarefa | Regras Específicas de Construção de Buckets | Saídas e Contratos |
|---|---|---|---|
| **[`_motor_buckets_dataset.py`](../../experimentos/m2_dataset/dataset_creator/workspace/novos_experimentos/base_comum/dataset_creator/_motor_buckets_dataset.py)** (`2.291` linhas) | Núcleo compartilhado (`DAPT` canônico / `TAPT` `70/15/15`) | Isola splits por `processo_id`; suporta 5 estratégias (`adaptativa`, `xlm_temp`, `unimax_cap`, `guiraud_perfil`, `round_robin`), 5 organizações (`mista_adaptativa`, `curriculum_easy_to_hard`, `anti_curriculum_hard_to_easy`, `stratified_batching`, `diversidade_informacional`) e *packing* (`hibrido_equilibrado`, `best_fit`) | Shards `np.memmap` (`.bin`+`.len`+`.meta.json`) ou `.arrow` |
| **[`dataset_creator_bert_mlm.py`](../../experimentos/m2_dataset/dataset_creator/workspace/novos_experimentos/base_comum/dataset_creator/dataset_creator_bert_mlm.py)** | Encoder BERT MLM (M3 `modelo_stj`, `modelo_bert`) | Empacota janelas `[CLS] ... [SEP]` com tolerância de sobra e *spillover*; materializou os **8 buckets** de `buckets_stj_mlm_adaptativo` (`433.242` linhas) | `buckets_treino/`, `buckets_validacao/`, `buckets_teste/` |
| **[`dataset_creator_bert_ner.py`](../../experimentos/m2_dataset/dataset_creator/workspace/novos_experimentos/base_comum/dataset_creator/dataset_creator_bert_ner.py)** (`723` linhas) | NER BIOES pós-DAPT (M5 `ner_stjiris`, `ner_bert`) | **Sem *packing* entre documentos** (`doc_sentences` com janela deslizante `stride=64`); **sem descarte de *spillover* curto** (preservando `MAGISTRADO` e `DATA_HORA` no rodapé); rótulo no 1º subtoken e `-100` nos demais | Estende o shard com `labels`, `word_ids`, `doc_idx` e `win_idx` sobre splits `bioes_cnj20` |
| **[`dataset_creator_bert_cls.py`](../../experimentos/m2_dataset/dataset_creator/workspace/novos_experimentos/base_comum/dataset_creator/dataset_creator_bert_cls.py)** (`1.243` linhas) | Classificação de Peças (M5 `60` classes) | Gera uma única cópia física dos shards e **4 *schedules* virtuais leves por época** (`schedules/<nome>/epoca_E.npy`: `disperso_equilibrado`, `curriculo_ppl_suave`, `fases_clean_first` com `rank_ppl<=0,70`, `curriculo_ppl_com_cap_md5`) | Corpo limpo + cabeça/cauda por classe e quartil PPL |
| **[`dataset_creator_qwen_clm.py`](../../experimentos/m2_dataset/dataset_creator/workspace/novos_experimentos/base_comum/dataset_creator/dataset_creator_qwen_clm.py)** e **[`dataset_creator_causal.py`](../../experimentos/m2_dataset/dataset_creator/workspace/novos_experimentos/base_comum/dataset_creator/dataset_creator_causal.py)** | Decoders Causais (`Qwen` 8k/16k, `S5-nano` / SLMs) | Empacota janelas separadas por `EOS` (`<|endoftext|>`) sem `[CLS]`; produziu os buckets `buckets_s5_clm_4k` (`502.520` janelas de treino / `26.332` validação) antes da reprovação do pré-treino causal do `S5-nano` | `np.memmap` causal com detecção automática de `eos_token_id` e `pad_token_id` |

---

#### 4. Os 8 Buckets de Treino (`buckets_stj_mlm_adaptativo`) e Auditoria Visual (`comparacao_buckets.ipynb`)

##### O Paradoxo do *Curriculum Learning* Resolvido

Aplicar *Curriculum Learning* ingênuo (ordenar linearmente do exemplo mais curto ao mais longo) satura os lotes iniciais de atos ordinatórios/certidões e os lotes finais de sentenças/acórdãos — induzindo ***Distribution Shift*** e violação da premissa **I.I.D.** A organização `mista_adaptativa` em `_motor_buckets_dataset.py` (`FRACAO_WARMUP_MISTA = 0,15`) resolve esse paradoxo mantendo **`TV_tipo` entre `0,00075` e `0,00093`** em todos os 8 buckets (`433.242` linhas no total), enquanto modula a dificuldade **intra-classe**:

| Bucket | Linhas | `TV_tipo` vs Dedup | Fácil (%) | Intermediário (%) | Difícil (%) | Papel Curricular |
|---|---:|---:|---:|---:|---:|---|
| **`bucket_000`** | `78.512` | **`0,00075`** (`0,000746`) | **`44,3%`** | `30,4%` | `25,3%` | Aquecimento curricular preservando todas as classes |
| **`bucket_001`** | `78.494` | **`0,00076`** | **`44,3%`** | `30,4%` | `25,3%` | Aquecimento curricular preservando todas as classes |
| **`bucket_002`** | `46.039` | **`0,00085`** | `27,1%` | `35,0%` | **`37,9%`** | Consolidação progressiva (*Competence-based*) |
| **`bucket_003`** | `46.038` | **`0,00089`** | `27,1%` | `35,0%` | **`37,9%`** | Consolidação progressiva |
| **`bucket_004`** | `46.037` | **`0,00088`** | `27,1%` | `35,0%` | **`37,9%`** | Consolidação progressiva |
| **`bucket_005`** | `46.039` | **`0,00087`** | `27,1%` | `35,0%` | **`37,9%`** | Consolidação progressiva |
| **`bucket_006`** | `46.043` | **`0,00091`** | `27,1%` | `35,0%` | **`37,9%`** | Consolidação progressiva |
| **`bucket_007`** | `46.040` | **`0,00093`** | `27,1%` | `35,0%` | **`37,9%`** | Consolidação progressiva |
| **Total (8 Buckets)** | **`433.242`** | **`0,00075`–`0,00093`** | — | — | — | Mistura de tipos constante; progressão intra-classe |

##### Auditoria Visual no Caderno [`comparacao_buckets.ipynb`](tratamento_dados/comparacao_buckets.ipynb)

As 10 células do caderno interativo Plotly (alimentadas por [`sumarios/buckets_treino.json`](tratamento_dados/sumarios/buckets_treino.json) via `scripts/03_sumarizar_buckets.py`) validam os 8 buckets por meio de quatro painéis visuais:
1. **`TV_tipo` dos 8 Buckets vs. Subamostras Fiéis (`250k`, `200k`, `150k`, `50k`):** confirma que a divergência de qualquer bucket (`0,00075–0,00093`) situa-se abaixo da subamostra `50k` (`0,00171`) e em ordem de grandeza próxima de `150k` (`0,00040`).
2. **Barras Sobrepostas Multissérie (`Original × Dedup × 250k × 150k × bucket_000 × bucket_007`):** demonstra a sobreposição visual das fatias Top 10 entre `bucket_000` (fácil), `bucket_007` (difícil) e a deduplicada, destacando apenas o contraste legítimo contra a coleta original (`1,04M`).
3. ***Bubble Chart* Contrastivo Tipo × Bucket (`Top 12 × 8 Buckets`):** substitui mapas de calor estáticos dimensionando cada bolha por `|Δ pp|` com escala divergente centrada em zero.
4. **Composição de `faixa_curriculum` e `score_dificuldade` nos 8 Buckets:** exibe a rampa controlada frente ao corte de `1/3` (`33,33%`) da massa deduplicada, validando o modelo *Competence-based Curriculum Learning* (Bengio et al., 2009; Platanios et al., 2019; Soviany et al., 2022).

---

#### 5. Arquitetura de Persistência Binária (Pré-Tokenização Offline e Shards `np.memmap`)

Ao substituir o formato textual `.jsonl` por *shards* binários mapeados em memória, a camada `dataset_creator/` adota o paradigma de **Pré-Tokenização Offline com *Shards* Binários Mapeados em Memória** (*Offline Pre-Tokenized Sharded Binary Memory-Mapped Dataset*), com detalhamento integral em [05_pre_tokenizacao_e_shards.md](m2_retokenizacao_dataset/05_pre_tokenizacao_e_shards.md):

- **Genealogia técnica (MosaicML + Megatron-LM):** herda do **MosaicML Streaming (`MDS`)** o desacoplamento offline/online, o manifesto de índice (`receita_manifesto.json` + `<bucket>.meta.json`) e a retomada determinística por *shard*; herda do **Megatron-LM / GPT-NeoX** a camada física contígua `.bin` + `.len` em `uint16`/`int32` lida via `np.memmap` (*zero-copy*); e herda do **MosaicBERT** (Portes et al., NeurIPS 2023) o *Sequence Packing* sem atenção cruzada via matriz `<bucket>.spans` (`[n_janelas, 24, 2]`).
- **Contribuição autoral do TCC:** estende esses *shards* com invariância **`TVD` controlada (`0,00075–0,00093`)**, selagem física `zero leakage` por `processo_id`, auditoria *round-trip* pré-treino (`validar_round_trip_memmap`) e **desacoplamento físico × lógico** via *Virtual Epoch Schedules* (`.npy`) na classificação (`dataset_creator_bert_cls.py`).
- **Unidades intercambiáveis e *trade-off* explícito:** um *smoke test* usa apenas `bucket_000`, um TAPT parcial consome `k` buckets e novas ablações de hiperparâmetros reutilizam os mesmos tensores sem repagar limpeza ou tokenização. O único acoplamento — pertencer cada árvore binária a um par `(tokenizador, max_length)` — é resolvido gerando conjuntos paralelos por vocabulário (`29.794` / `67.030` / `67.212`, `int32` acima de `65.535`), enquanto o mascaramento `[MASK]` do MLM permanece dinâmico no *collator* (RoBERTa *Dynamic Masking*).

---

> **Documento original:** [`m2_retokenizacao_dataset/04_fator_curriculum_e_analise_balanceamento.md`](m2_retokenizacao_dataset/04_fator_curriculum_e_analise_balanceamento.md)

### M2 — Desdobramento 4: Fator de Curriculum e Análise de Balanceamento

Este documento apresenta de forma **isolada, matemática e aplicada** o mecanismo composto que governa tanto o **balanceamento e a ordenação curricular dos *buckets*** ([`_motor_buckets_dataset.py`](../../experimentos/m2_dataset/dataset_creator/workspace/novos_experimentos/base_comum/dataset_creator/_motor_buckets_dataset.py)) quanto os **redutores fiéis de escala** ([`subamostrar_massa_fiel.py`](../../experimentos/m2_dataset/dataset_creator/workspace/novos_experimentos/base_comum/dataset_creator/subamostrar_massa_fiel.py)) sobre os recortes gerados em [`resumo_experimentos/base_comum/dataset_creator/`](../../estatisticas/m2_dataset/dataset_creator/deduplicacao/manifesto_deduplicacao.json) (`deduplicacao`, `dapt_mlm_455953`, `250000`, `200000`, `150000`, `50000` e `25000`).

---

#### 1. Visão Executiva: Por Que o Fator de Curriculum Não é Puro

Em um corpus processual como o do PJe TRF3 (`1.041.566` documentos após segmentação V2 e `455.953` após deduplicação `Drain + TF-IDF`), ordenar ou amostrar apenas por **tamanho do texto** ou apenas por **classe documental** quebra a representatividade estatística:

- Atos ordinatórios, despachos e certidões são curtos e repetitivos; acórdãos e sentenças concentram fundamentação densa e chegam a dezenas de milhares de tokens.
- Um currículo ingênuo baseado só em comprimento empurraria todas as certidões para o início da época e todas as sentenças/acórdãos para o fim, induzindo ***Distribution Shift*** e quebra da premissa **I.I.D.**
- Uma redução de escala aleatória ou desbalanceada destruiria classes raras da cauda longa ou faria um *smoke test* / TAPT menor treinar majoritariamente em minutas fáceis, gigantescas ou repetidas.

Por isso, o módulo [`03_profiling_corpus.py`](../../experimentos/m2_dataset/dataset_creator/workspace/novos_experimentos/base_comum/dataset_creator/03_profiling_corpus.py) constrói um **sistema composto em 6 blocos independentes**, combinando comprimento, riqueza vocabular de Guiraud, densidade de conteúdo, temperatura inter-classe/intra-classe, projeção *water-filling* com Método dos Maiores Restos de Hamilton e estratificação 3D:

```mermaid
flowchart TD
    S["Sinais Brutos por Documento (tokens_estimados_mlm, guiraud_doc, razao_conteudo_gt3, processo_id)"] --> R["Bloco 1: Normalizacao por Postos [0, 1] (_ranks_normalizados)"]
    R --> F["Bloco 2: Fator Composto score_dificuldade (0,45 / 0,40 / 0,15) + faixa_curriculum"]
    S --> I["Bloco 3 e 4: Temperaturas Inter-Classe (P_i / xlm / UniMax / adaptativa) e Intra-Classe (I_d / Guiraud / Anti-Template)"]
    F --> A["Ramo A: Redutores de Escala Fieis (subamostrar_massa_fiel.py) -> 250k..25k"]
    I --> A
    F --> B["Ramo B: Buckets de Treino np.memmap (_motor_buckets_dataset.py) -> Zigue-Zague + mista_adaptativa"]
    I --> B
```

---

#### 2. Conceitos Isolados, Fórmulas Exatas e Bases Teóricas

##### Bloco 1 — Normalização por Postos Estável a Empates (`_ranks_normalizados`)

Antes de combinar grandezas em escalas incompatíveis (tokens de `10` a `>160.000`, índice de Guiraud e razão lexical em `[0, 1]`), [`_ranks_normalizados`](../../experimentos/m2_dataset/dataset_creator/workspace/novos_experimentos/base_comum/dataset_creator/03_profiling_corpus.py#L479-L496) converte cada métrica $x$ em percentil médio de empates no intervalo $[0, 1]$:

$$r(x_i) = \frac{i_{\text{ini}} + i_{\text{fim}}}{2(N - 1)} \in [0, 1]$$

onde $[i_{\text{ini}}, i_{\text{fim}}]$ é o intervalo de índices ordenados ocupados pelos documentos empatados no valor $x_i$.

- **Efeito matemático isolado:** neutraliza *outliers* extremos (como acórdãos de `161.968` palavras) e assegura distribuição uniforme de postos por variável antes da ponderação linear.

---

##### Bloco 2 — Fator Composto de Curriculum (`score_dificuldade` e `faixa_curriculum`)

Em [`anexar_curriculum_global`](../../experimentos/m2_dataset/dataset_creator/workspace/novos_experimentos/base_comum/dataset_creator/03_profiling_corpus.py#L499-L520), o fator de dificuldade é definido como a combinação convexa de três dimensões normalizadas por posto:

$$\text{score\_dificuldade}(d) = 0{,}45 \cdot r(\text{tokens\_estimados\_mlm}_d) + 0{,}40 \cdot r(\text{guiraud\_doc}_d) + 0{,}15 \cdot r(\text{razao\_conteudo\_gt3}_d)$$

Em seguida, aplica-se um segundo ranqueamento (`percentil_dificuldade_global = _ranks_normalizados(scores)`) para partir exatamente o universo em **terços** (`faixa_curriculum`): `facil` ($< 1/3$), `intermediario` ($[1/3, 2/3)$) e `dificil` ($\ge 2/3$).

| Componente do Mix | Peso | Fórmula / Definição Direta no Código | O Que Isola no Texto Jurídico |
|---|---:|---|---|
| **1. Esforço estrutural** (`tokens_estimados_mlm`) | **`0,45`** | Comprimento ponderado convertido para janela BERT (`FATOR_FERTILIDADE = 1,35`, `FATOR_MLM = 1,0`) | Demanda de contexto e encadeamento sintático de longo alcance |
| **2. Riqueza lexical** (`guiraud_doc`) | **`0,40`** | $G_d = \dfrac{u_d}{\sqrt{c_d + \epsilon}}$ (palavras únicas $u_d$ e totais $c_d$ `>3` letras, peso `1,0` corpo / `0,5` bordas) | Diversidade terminológica corrigida para o tamanho do texto (Guiraud, 1954) |
| **3. Densidade de conteúdo** (`razao_conteudo_gt3`) | **`0,15`** | Razão entre palavras `>3` letras e palavras totais do documento | Concentração de termos informativos frente a preposições, números curtos e ruído |

- **Base teórica:** *Curriculum Learning* e *Competence-based Curriculum Learning* — **Bengio et al. (ICML 2009)**, **Platanios et al. (NAACL-HLT 2019)** e **Soviany et al. (IEEE TPAMI 2022)** — onde a medida de dificuldade captura competência lexical e esforço estrutural, sem confundir comprimento bruto com complexidade isolada.

---

##### Bloco 3 — Balanceamento Inter-Classe (`03_profiling_corpus.py` e `_calcular_pesos_interclasse`)

O código isola quatro formulações complementares para definir o peso de cada classe documental $c$, registradas em `perfil_classes.json` e selecionáveis em [`_calcular_pesos_interclasse`](../../experimentos/m2_dataset/dataset_creator/workspace/novos_experimentos/base_comum/dataset_creator/_motor_buckets_dataset.py#L472-L538):

1. **Temperatura autoral Guiraud-Heaps (`probabilidades_de_classe` / estratégia `guiraud_perfil`):** projeta a riqueza da classe via **Lei de Heaps** ($\beta_H = 0,52$) e pondera volume ($\alpha = 0,6$), riqueza ($\beta = 0,8$) e substância mediana ($\gamma = 0,4$):
   $$N_{\text{proj}, c} = N_{\text{med}, c}\cdot s_c, \quad V_{\text{proj}, c} = V_{\text{med}, c}\cdot s_c^{0,52}, \quad R_c = \frac{V_{\text{proj}, c}}{\sqrt{N_{\text{proj}, c}}}$$
   $$S_c = (n_{\text{usado}, c})^{0,6} \cdot (R_c)^{0,8} \cdot [\ln(1 + \text{mediana}_c)]^{0,4}, \qquad P_c = \frac{S_c}{\sum_j S_j}$$
   *Base teórica:* **Guiraud (1954)** e **Heaps (1978)**.
2. **Temperatura multinomial em tokens (`xlm_temp`):**
   $$q_c \propto \left(\frac{T_c}{\sum_j T_j}\right)^{\alpha}$$
   *Base teórica:* **Lample & Conneau (NeurIPS 2019 — XLM, $\alpha=0,5$)** e **Conneau et al. (ACL 2020 — XLM-R, $\alpha=0,3$)**.
3. **Teto rígido de épocas (`alocar_unimax` / `unimax_cap`):** distribui orçamento uniformemente respeitando teto máximo $N \le 4$ passagens por classe sobre seus tokens únicos, redistribuindo excedentes às classes maiores.
   *Base teórica:* **Chung et al. (ICLR 2023 — UniMax)** e **Muennighoff et al. (NeurIPS 2023 — teto $\le 4$ épocas)**.
4. **Receita padrão combinada (`adaptativa` em `_motor_buckets_dataset.py`):** modula a temperatura em tokens $q_c$ pela riqueza média $\bar{G}_c$ e amortece o tamanho médio em tokens $\bar{L}_c$:
   $$w_c^{\text{adapt}} = \frac{q_c}{\sum_j q_j} \cdot \frac{\ln\big(1 + \max(0,1, \bar{G}_c)\big)}{\sqrt{\max(16, \bar{L}_c)}}$$

*(Observação chave: na **subamostragem fiel** via `subamostrar_massa_fiel.py` (`modo_distribuicao: proporcional`), o alvo de classe usa as proporções naturais pós-deduplicação $n_c / N$ para garantir paridade exata de distribuição frente à massa deduplicada; já nos **buckets de treino**, as estratégias acima podem modular épocas ou reforçar classes ricas).*

---

##### Bloco 4 — Balanceamento Intra-Classe e Decaimento Anti-Template

Dentro de cada classe documental, três mecanismos evitam selecionar "sempre o mesmo padrão":

1. **Temperatura intra-classe clássica (`pesos_intra_classe` → `classe_densidade`):**
   $$I_d = \frac{u_d}{c_d + \epsilon} \cdot \mathrm{clamp}\!\left(\frac{c_d}{\max(\text{mediana}_c, 1)}, 0{,}1, 1{,}5\right)$$
   particionando os documentos em quatro quartis (`altissimo`, `alto`, `medio`, `baixo`).
2. **Peso intra-classe por Guiraud sem viés curto (`pesos_intra_guiraud`):**
   $$s_d = G_d \cdot \ln(1 + \max(0, c_d))$$
3. **Penalidade anti-template + sorteio ponderado sem reposição (`_selecionar_por_peso_intra`):** documentos agrupados pela assinatura `(tipo_documento, palavras_gt3, unicas_gt3)` mantêm peso integral até a 15ª ocorrência (`ASSINATURA_CHEIA = 15`); a partir da 16ª, multiplicam o peso por **`PENALIDADE_ASSINATURA = 0,05`** (`5%`). Quando ativada a seleção ponderada, aplica-se amostragem sequencial sem reposição via chave $k_d = U_d^{1/w_d}$ ($U_d \sim \mathcal{U}(0,1)$ — **Efraimidis & Spirakis, 2006**).

---

##### Bloco 5 — Redução Fiel de Escala: *Water-Filling* + Hamilton + Estratificação 3D (`subamostrar_massa_fiel.py`)

Para extrair uma subamostra de tamanho arbitrário $M < N$ (como `250k`, `150k` ou `25k` a partir dos `455.953` únicos), [`subamostrar_massa_fiel.py`](../../experimentos/m2_dataset/dataset_creator/workspace/novos_experimentos/base_comum/dataset_creator/subamostrar_massa_fiel.py#L915-L1170) opera em **dois níveis em cascata**:

1. **Nível Macro — Projeção *Water-Filling* + Maiores Restos de Hamilton (`alocar_cotas_hamilton`):**
   - Impõe limite inferior $l_c = \min(n_c, 1)$ (piso unitário) e teto $u_c = n_c$ para **garantir que `100%` dos `139` tipos sobrevivam em qualquer escala**.
   - As classes cuja cota exata ficaria abaixo de `1` são travadas em `1`, e o algoritmo recalcula iterativamente as cotas das classes livres (*water-filling* exato) sem inflar artificialmente classes raras nem comprimir indevidamente as majoritárias.
   - Sobre as frações restantes dentro de $(l_c, u_c)$, distribui-se o resíduo inteiro pela maior parte fracionária (Método dos Maiores Restos de Hamilton).
2. **Nível Micro — Estratificação 3D Intra-Classe (`selecionar_intra_classe`):**
   - Dentro de cada classe $c$ (que recebeu cota $M_c$), os documentos são agrupados pela chave tridimensional:
     $$\kappa(d) = \big(\text{faixa\_curriculum}(d),\; \text{classe\_densidade}(d),\; \text{bucket\_mlm\_64}(d)\big)$$
   - Aplica-se novamente `alocar_cotas_hamilton` (com piso `0`) sobre os estratos $\kappa$, garantindo que a amostra preserve **simultaneamente** a mistura de tipos documentais, a proporção `Fácil / Intermediário / Difícil`, os quartis de densidade lexical e o histograma de comprimentos em faixas de `64` tokens.
   - *(Opcionalmente, quando `disjunto_cnj20=True`, `_selecionar_por_grupo_cnj20` agrupa e seleciona processos CNJ inteiros antes de checar os estratos, evitando vazamento entre subconjuntos).*

---

##### Bloco 6 — Particionamento em Buckets e Mistura Curricular (`_motor_buckets_dataset.py`)

Na construção dos *shards* binários (`buckets_treino/`), [`construir_buckets`](../../experimentos/m2_dataset/dataset_creator/workspace/novos_experimentos/base_comum/dataset_creator/_motor_buckets_dataset.py#L789-L915) resolve o conflito entre *Curriculum Learning* e convergência estocástica I.I.D.:

1. **Zero Data Leakage por `processo_id`:** treino e validação jamais compartilham documentos do mesmo processo.
2. **Distribuição em Zigue-Zague (*Boustrophedon*) Intra-Classe:** dentro de cada classe ordenada por `(score_dificuldade, guiraud_doc, nome_do_arquivo)`, os documentos são distribuídos pelos $K=8$ buckets alternando sentido crescente e decrescente com deslocamento por índice de classe `c_idx`. Resultado: **todos os 8 buckets mantêm `TV_tipo` entre `0,00075` e `0,00093` frente à massa deduplicada** (ninguém fica só com atos ou só com sentenças).
3. **Ordenação Interna `mista_adaptativa` (`FRACAO_WARMUP_MISTA = 0,15`):**
   - Os primeiros **`15%`** de cada bucket operam como aquecimento estratificado por classe ordenado pelos menores `score_dificuldade` (concentrando `44,3%` de faixa `facil` nos `bucket_000` e `bucket_001`).
   - Os **`85%`** restantes passam por [`_intercalar_contraste_informacional`](../../experimentos/m2_dataset/dataset_creator/workspace/novos_experimentos/base_comum/dataset_creator/_motor_buckets_dataset.py#L679-L735): alternam documentos **densos** e **leves** de tipos distintos após embaralhamento local em janelas de `8`, amortecendo a variância de gradiente entre passos.
   - *(Para o formato físico desses shards `np.memmap`, os contratos `.bin`/`.len`/`.spans`/`.meta.json`, os Virtual Epoch Schedules `.npy` e sua inspiração em MosaicML MDS / MosaicBERT / Megatron-LM, consulte [05_pre_tokenizacao_e_shards.md](m2_retokenizacao_dataset/05_pre_tokenizacao_e_shards.md)).*

---

#### 3. Auditoria Empírica das Reduções em `dataset_creator/` (`455.953 → 250k..25k`)

Os resultados abaixo provêm diretamente de `auditoria_distribuicao.tv_por_dimensao` em cada `manifesto.json` e de `bert_profiling.json` nas pastas [`dapt_mlm_250000`](../../estatisticas/m2_dataset/dataset_creator/dapt_mlm_250000/manifesto.json) a [`dapt_mlm_25000`](../../estatisticas/m2_dataset/dataset_creator/dapt_mlm_25000/manifesto.json) (geradas em `2026-12-01` com `seed=42`, `faltantes=0`, `modo_distribuicao: proporcional`, `estrategia_intra: estratificada_proporcional`).

##### 3.1. Paridade Multidimensional (`TVD` em 11 Dimensões contra `455.953`)

| Dimensão Auditada (`manifesto.json`) | `250k` (`1,82×`) | `200k` (`2,28×`) | `150k` (`3,04×`) | `50k` (`9,12×`) | `25k` (`18,24×`) |
|---|---:|---:|---:|---:|---:|
| **`tipo_documento`** (`139/139` tipos) | `0,000168` | `0,000254` | `0,000402` | `0,001710` | `0,003850` |
| **`faixa_curriculum`** (`Fácil/Int/Difícil`) | `0,000023` | `0,000107` | `0,000247` | `0,000887` | `0,002027` |
| **`classe_densidade`** (`4` quartis) | `0,000164` | `0,000291` | `0,000509` | `0,001816` | `0,003739` |
| **`tokens_estimados`** (distribuição contínua) | `0,000089` | `0,000225` | `0,000483` | `0,001424` | `0,003080` |
| **`bucket_mlm_64`** (histograma de `64` tok) | `0,000702` | `0,000969` | `0,001148` | `0,003371` | `0,005641` |
| **`score_dificuldade`** (histograma) | `0,000757` | `0,000751` | `0,001600` | `0,003198` | `0,007487` |
| **`percentil_dificuldade_global`** | `0,000780` | `0,000844` | `0,001829` | `0,002946` | `0,006136` |
| **`temperatura_documento`** | `0,000774` | `0,001747` | `0,001952` | `0,003528` | `0,005346` |
| **`peso_intra`** | `0,000161` | `0,000235` | `0,000374` | `0,001676` | `0,003756` |
| **`elegivel_so_corpo`** | `0,000321` | `0,000367` | `0,000377` | `0,000837` | `0,001077` |
| **`spillover_mlm_menor_3pct`** | `0,000114` | `0,000032` | `0,000096` | `0,000322` | `0,000558` |
| **Maior resíduo absoluto (docs/classe)** | `8,47` | `10,78` | `13,08` | `19,69` | `22,35` |
| **Tempo de geração da fatia** | `97,62 s` | `29,99 s` | `24,85 s` | `17,33 s` | `13,43 s` |

*(Nota de precisão: em `250k` e `150k`, `manifesto.json` reporta `0,000168` e `0,000402` em `tipo_documento`, enquanto `comparacao_agregados.json` reporta `0,000169` e `0,000403` pela diferença de `10^-6` no arredondamento entre leitura do contador e leitura agregada).*

##### 3.2. Preservação da Capacidade Informacional (`bert_profiling.json`)

| Massa | Docs | Tipos | `IEOT` | Tokens Úteis/Jan | Guiraud Médio | `score_dif` Médio | `Fácil / Interm. / Difícil` |
|---|---:|---:|---:|---:|---:|---:|---|
| **`dapt_mlm_455953` (`corpus_deduplicado`)** | `455.953` | `139` | `0,7242` | `370,78` | `9,7388` | `0,500000` | `33,33% / 33,33% / 33,33%` |
| **`dapt_mlm_250000`** | `250.000` | `139` | `0,7244` | `370,90` | `9,7381` | `0,499936` | `33,34% / 33,33% / 33,33%` |
| **`dapt_mlm_200000`** | `200.000` | `139` | `0,7235` | `370,46` | `9,7362` | `0,499903` | `33,34% / 33,33% / 33,32%` |
| **`dapt_mlm_150000`** | `150.000` | `139` | `0,7231` | `370,25` | `9,7356` | `0,499861` | `33,36% / 33,33% / 33,31%` |
| **`dapt_mlm_50000`** | `50.000` | `139` | `0,7215` | `369,41` | `9,7260` | `0,499516` | `33,42% / 33,32% / 33,26%` |
| **`dapt_mlm_25000`** | `25.000` | `139` | `0,7189` | `368,08` | `9,7104` | `0,498735` | `33,54% / 33,31% / 33,15%` |

---

#### 4. Benefícios Práticos para Treinos Menores (TAPT / Ablações) e *Smoke Tests*

Considere o cenário operacional típico em que a massa deduplicada completa (`~456k` documentos / `433.242` linhas nos 8 buckets) precisa ser reduzida para um **TAPT focalizado** (por exemplo, `~135k–150k` documentos, redução de `~3×`) ou para um ***smoke test* rápido** de pipeline/hiperparâmetros (`25k–50k` documentos, redução de `9×–18×`):

| Patologia Evitada | Sem o Fator Composto (Amostragem Ingênua) | Com o Mix Curriculum + Balanceamento (`subamostrar_massa_fiel.py` / `_motor_buckets_dataset.py`) |
|---|---|---|
| **1. "Só documentos de um tipo"** | Amostragem aleatória ou proporcional sem piso extingue classes raras e hiper-representa `_atoordinatorio` / `_despacho` | *Water-filling* com piso `1` + Hamilton garante **`139/139` tipos** e `TV_tipo <= 0,00040` em `150k` (`<= 0,00385` em `25k`) |
| **2. "Só enormes" ou "só curtos"** | Corte por comprimento satura lotes com acórdãos gigantes (estouro de memória/steps) ou atos de 1 parágrafo (`padding` alto) | Estrato `bucket_mlm_64` + peso `0,45` mantém `TV_tokens = 0,000483` (`150k`) e `IEOT` estável em **`0,7231` (`25k`: `0,7189`)** |
| **3. "Só documentos repetidos"** | Subamostra repete o mesmo modelo cartorário dezenas de vezes, inflamando perda enganosa no *smoke test* | Pré-filtragem `Drain + TF-IDF` + decaimento `0,05×` após `15` ocorrências da mesma assinatura preservam Guiraud (`9,74 → 9,71`) |
| **4. "Só fáceis" ou "só difíceis"** | *Smoke test* não exercita peças complexas (`_sentenca`/`_acordao`), invalidando projeção de PPL ou LR para a corrida cheia | Estrato `faixa_curriculum` trava terços exatos (**`33,3% / 33,3% / 33,3%`**) e `score_dificuldade_medio ≈ 0,500` em toda escala |
| **5. Choque de gradiente / vazamento** | Ordem sequencial fácil→difícil destrói a suposição I.I.D.; divisão por documento vaza processos entre treino e validação | Zigue-zague + `mista_adaptativa` nos buckets (`TV_tipo 0,00075`–`0,00093`) e isolamento por `processo_id` / `disjunto_cnj20` |

Em síntese, rodar um *smoke* de `25k` (`13,4 s` para extrair) ou um TAPT intermediário de `135k–150k` (`24,8 s`) sob este fator composto garante **paridade distribucional e informacional quase perfeita** com os `455.953` documentos de origem — permitindo comparar hiperparâmetros, taxas de aprendizado e perplexidade entre escalas com garantia formal contra *Covariate Shift*.

---

#### 5. Referências Bibliográficas do Desdobramento

- **Bengio, Y., Louradour, J., Collobert, R., & Weston, J. (2009).** *Curriculum Learning*. ICML, 41–48.
- **Chung, H. W., et al. (2023).** *UniMax: Fairer and more Effective Language Sampling for Large-Scale Multilingual Pretraining*. ICLR.
- **Conneau, A., et al. (2020).** *Unsupervised Cross-lingual Representation Learning at Scale (XLM-RoBERTa)*. ACL, 8440–8451.
- **Efraimidis, P. S., & Spirakis, P. G. (2006).** *Weighted random sampling with a reservoir*. Information Processing Letters, 97(5), 181–185.
- **Guiraud, P. (1954).** *Les Caractères Statistiques du Vocabulaire*. Paris: PUF.
- **Heaps, H. S. (1978).** *Information Retrieval: Computational and Theoretical Aspects*. Academic Press.
- **Lample, G., & Conneau, A. (2019).** *Cross-lingual Language Model Pretraining (XLM)*. NeurIPS.
- **Muennighoff, N., et al. (2023).** *Scaling Data-Constrained Language Models*. NeurIPS.
- **Platanios, E. A., Stretcu, O., Neubig, G., Póczos, B., & Mitchell, T. M. (2019).** *Competence-based Curriculum Learning for Neural Machine Translation*. NAACL-HLT, 1162–1172.
- **Soviany, P., Ionescu, R. T., Rota, P., & Sebe, N. (2022).** *Curriculum Learning: A Survey*. IEEE TPAMI / IJCV.

---

> **Documento original:** [`m2_retokenizacao_dataset/05_pre_tokenizacao_e_shards.md`](m2_retokenizacao_dataset/05_pre_tokenizacao_e_shards.md)

### M2 — Desdobramento 5: Pré-Tokenização Offline e Arquitetura de Shards Binários (`np.memmap`)

Este documento formaliza a arquitetura de persistência e leitura adotada em [`novos_experimentos/base_comum/dataset_creator/`](../../experimentos/m2_dataset/dataset_creator/workspace/novos_experimentos/base_comum/dataset_creator/_motor_buckets_dataset.py) e seus consumidores em M3, M4 e M5: o padrão de **Pré-Tokenização Offline com *Shards* Binários Mapeados em Memória** (*Offline Pre-Tokenized Sharded Binary Memory-Mapped Dataset*), estendido para **Unidades Intercambiáveis de Complexidade e Currículo Embarcados** e ***Virtual Epoch Schedules*** (`.npy`).

---

#### 1. Visão Executiva — Fabricação Offline vs. Consumo Online

Na esteira tradicional baseada em arquivos `.jsonl` (texto UTF-8), cada rodada ou época de treinamento obriga a CPU a reabrir milhões de linhas JSON, decodificar strings, executar o tokenizador WordPiece/BPE, gerenciar janelas deslizantes e empacotar sequências — gerando gargalo de I/O e ociosidade de GPU.

A arquitetura do projeto divide rigidamente esse ciclo em dois momentos segregados:

```mermaid
flowchart LR
    subgraph F1 ["Momento 1: Fabricacao Offline Unica (M2 - dataset_creator)"]
        IN["Corpus + profiling_corpus.jsonl + Taxonomia"] --> SPLIT["Isolamento zero leakage por processo_id + TVD"]
        SPLIT --> TOK["Tokenizacao + Packing (.spans) + Alinhamento BIOES/Chars"]
        TOK --> BIN["Shards Atomicos np.memmap (.bin, .len, .spans, .meta.json)"]
        BIN --> AUD["validar_round_trip_memmap + receita_manifesto.json + schedules (.npy)"]
    end

    subgraph F2 ["Momento 2: Consumo Online Multi-Periodo (M3 / M4 / M5)"]
        AUD --> MM["Abertura Zero-Copy via np.memmap (sem RAM residente)"]
        MM --> COLL["Collator Online (RoBERTa Dynamic Masking / Viterbi / Classificacao)"]
        COLL --> GPU["Treino DAPT, TAPT, NER, Classificacao e Segmentacao"]
    end
```

Nesse desenho, não se transportam arquivos `.jsonl` gigantescos para os laços de treino em épocas ou meses distintos: cada `bucket_NNN` funciona como uma **unidade binária fechada e intercambiável de complexidade**, já auditada e pronta para alimentar qualquer experimento subsequente.

---

#### 2. Genealogia e Inspirações Arquiteturais

A engenharia implementada no repositório sintetiza quatro pilares consolidados da literatura e da indústria de LLMs, acrescentando uma camada própria para o domínio jurídico:

| Pilar / Referência | O Que Foi Herdado no Projeto | Onde Aparece no Código |
|---|---|---|
| **1. MosaicML Streaming (`MDS` — *Mosaic Data Shard*)** | Desacoplamento offline/online; *shards* binários auto-contidos acompanhados de manifesto de índice (`index.json`); leitura sob demanda sem estourar RAM; retomada determinística no meio da época (*mid-epoch resumability*) e *data mixing* flexível entre fluxos | `receita_manifesto.json` + `<bucket>.meta.json` em [`_motor_buckets_dataset.py`](../../experimentos/m2_dataset/dataset_creator/workspace/novos_experimentos/base_comum/dataset_creator/_motor_buckets_dataset.py#L2114) |
| **2. MosaicBERT (Portes et al., NeurIPS 2023) & Krell et al. (2021)** | Eliminação do desperdício quadrático $O(L^2)$ em `[PAD]` por *Sequence Packing* sem atenção cruzada entre documentos empacotados na mesma janela (`MAX_SPANS_POR_JANELA = 24`) | Matriz `<bucket>.spans` `[n_janelas, 24, 2]` `int32` em [`_motor_buckets_dataset.py`](../../experimentos/m2_dataset/dataset_creator/workspace/novos_experimentos/base_comum/dataset_creator/_motor_buckets_dataset.py#L1337-L1445) |
| **3. Megatron-LM (Shoeybi et al., 2019; Narayanan et al., SC 2021) / GPT-NeoX** | Armazenamento contíguo de `input_ids` em binário puro (`uint16` / `int32`) e matriz de comprimentos para fatiamento *zero-copy* via `np.memmap` apoiado no *page cache* do sistema operacional | `<bucket>.bin` + `<bucket>.len` com promoção automática `uint16 -> int32` acima de `65.535` tokens ([`_motor_buckets_dataset.py`](../../experimentos/m2_dataset/dataset_creator/workspace/novos_experimentos/base_comum/dataset_creator/_motor_buckets_dataset.py#L1325-L1333)) |
| **4. PyArrow IPC & RoBERTa *Dynamic Masking* (Liu et al., 2019)** | Suporte opcional a `.arrow` colunar e preservação do mascaramento estocástico `[MASK]` **em tempo de *collator*** (nunca congelado no disco) para evitar repetição de máscaras entre épocas | Flags `--formato {bin,arrow,ambos}` e *collator* dinâmico em [`treinar_dapt_bert.py`](../../experimentos/m3_dapt/dapt_bert/workspace/novos_experimentos/base_comum/dapt_bert/treinar_dapt_bert.py) |

##### O Diferencial Autoral do TCC sobre `MDS` e `Megatron-LM`

Nem o `MDS` padrão da MosaicML nem o `.bin/.idx` do `Megatron-LM` embarcam estratificação jurídica nem currículos prontos por *shard*. A extensão autoral construída em `dataset_creator/` acrescenta cinco propriedades:

1. **Invariância `TVD` e complexidade embarcadas por *shard*:** cada `bucket_NNN` já nasce balanceado contra a massa deduplicada (`TV_tipo` entre `0,00075` e `0,00093`) e registra no `.meta.json` `score_dificuldade`, Guiraud médio, `n_warmup` e hash `sha256`.
2. **Isolamento físico `zero leakage` por `processo_id`:** o particionamento `buckets_treino/`, `buckets_validacao/` e `buckets_teste/` impede matematicamente que peças do mesmo processo CNJ cruzem splits.
3. **Desacoplamento físico × lógico com *Virtual Epoch Schedules* (`.npy`):** em [`dataset_creator_bert_cls.py`](../../experimentos/m2_dataset/dataset_creator/workspace/novos_experimentos/base_comum/dataset_creator/dataset_creator_bert_cls.py#L4-L10), os tensores pesados existem em **uma única cópia física**, enquanto 4 currículos distintos (`disperso_equilibrado`, `curriculo_ppl_suave`, `fases_clean_first`, `curriculo_ppl_com_cap_md5`) são apenas vetores leves `epoca_E.npy` (`int32`) de índices permutados.
4. **Escrita atômica + auditoria *round-trip* antes de alocar GPU:** todos os binários nascem em `.<nome>.<pid>.tmp`, trocam via `os.replace` e são reabertos por [`validar_round_trip_memmap`](../../experimentos/m2_dataset/dataset_creator/workspace/novos_experimentos/base_comum/dataset_creator/_motor_buckets_dataset.py#L1564) antes do encerramento da geração.
5. **Leitor agnóstico a *framework*:** [`base_comum/dapt_bert/nucleo.py`](../../experimentos/m3_dapt/dapt_bert/workspace/novos_experimentos/base_comum/dapt_bert/nucleo.py) lê `tokenizer.json` e `np.memmap` sem importar `torch` nem `transformers`, funcionando inclusive em ambientes leves ou heterogêneos.

---

#### 3. Anatomia dos Contratos Binários por Tarefa no Repositório

| Tarefa / Gerador | Arquivos por Shard (`bucket_NNN`) | Tipos e Dimensões Típicas | Particularidades Embarcadas e Consumidor |
|---|---|---|---|
| **MLM / CLM** ([`_motor_buckets_dataset.py`](../../experimentos/m2_dataset/dataset_creator/workspace/novos_experimentos/base_comum/dataset_creator/_motor_buckets_dataset.py), [`bert_mlm`](../../experimentos/m2_dataset/dataset_creator/workspace/novos_experimentos/base_comum/dataset_creator/dataset_creator_bert_mlm.py), [`qwen_clm`](../../experimentos/m2_dataset/dataset_creator/workspace/novos_experimentos/base_comum/dataset_creator/dataset_creator_qwen_clm.py), [`causal`](../../experimentos/m2_dataset/dataset_creator/workspace/novos_experimentos/base_comum/dataset_creator/dataset_creator_causal.py)) | `.bin`, `.len`, `.spans`, `.meta.json` + `receita_manifesto.json` | `.bin`: `uint16` (`vocab<=65.535`) ou `int32`; `.len`: `int32`; `.spans`: `int32[n, 24, 2]` | Packing `[CLS]...[SEP]` (MLM) ou `EOS` (CLM) sem atenção cruzada. Consumido por [`treinar_dapt_bert.py`](../../experimentos/m3_dapt/dapt_bert/workspace/novos_experimentos/base_comum/dapt_bert/treinar_dapt_bert.py) e [`treinar_tapt_bert.py`](../../experimentos/m4_tapt/tapt_classificacao/workspace/novos_experimentos/classificacao/tapt/treinar_tapt_bert.py) |
| **NER BIOES** ([`dataset_creator_bert_ner.py`](../../experimentos/m2_dataset/dataset_creator/workspace/novos_experimentos/base_comum/dataset_creator/dataset_creator_bert_ner.py)) | `.bin`, `.len`, `.labels`, `.word_ids`, `.doc_idx`, `.win_idx`, `.meta.json` | `.bin`/`.word_ids`/`.doc_idx`: `int32`; `.labels`/`.win_idx`: `int16` | `stride=64`, **sem *packing* inter-docs** e sem descarte de *spillover* curto; rótulo no 1º subtoken (`-100` nos demais). Consumido por [`06_treinar_avaliar_ner_bioes.py`](../../experimentos/m5_ner/finetune/workspace/novos_experimentos/ner/finetune/06_treinar_avaliar_ner_bioes.py) |
| **Classificação + *Schedules*** ([`dataset_creator_bert_cls.py`](../../experimentos/m2_dataset/dataset_creator/workspace/novos_experimentos/base_comum/dataset_creator/dataset_creator_bert_cls.py)) | `.bin`, `.len`, `.labels`, `.ppl`, `.rank_ppl`, `.flags` + `schedules/<nome>/epoca_E.npy` | `.ppl`/`.rank_ppl`: `float32`; `.flags`: `uint8[n, 4]`; `epoca_E.npy`: `int32` | 1 cópia física servindo 4 estratégias curriculares virtuais (`rank_ppl<=0,70`, *cap* MD5 etc.). Consumido por [`02_treinar_avaliar_cls_tipo_fino.py`](../../experimentos/m5_classificacao/tipo_fino/workspace/novos_experimentos/classificacao/tipo_fino/02_treinar_avaliar_cls_tipo_fino.py) |
| **Segmentação Tripartite** ([`02_gerar_buckets_segmentacao.py`](../../experimentos/m5_segmentacao/dataset_cnj20/workspace/novos_experimentos/segmentacao/dataset_segmentacao_cnj20/02_gerar_buckets_segmentacao.py)) | *Shards* `np.memmap` + `char_starts`, `char_ends`, `doc_idx`, `win_idx`, `tem_fronteira`, `docs_meta_{split}.jsonl` | Texto plano (`512`, `stride=64`); estados `0` (`CABECALHO`), `1` (`CORPO`), `2` (`ASSINATURA`), `-100` | Preserva offsets em caracteres para decodificação **Viterbi Monotônico (`0 → 1 → 2`)**. Consumido por [`05_treinar_avaliar_segmentacao.py`](../../experimentos/m5_segmentacao/finetune/workspace/novos_experimentos/segmentacao/finetune/05_treinar_avaliar_segmentacao.py) |

---

#### 4. Seis Vantagens Operacionais e Trade-offs de Engenharia

##### Vantagens para Uso Multi-Período, Treinos Menores e *Smokes*

1. **Saturação de GPU e leitura *zero-copy*:** o kernel mapeia páginas diretamente do disco (`np.memmap`) sob demanda, praticamente zerando o consumo de RAM residente e removendo o gargalo de *parsing*/tokenização na CPU.
2. **Buckets como unidades intercambiáveis de escala e currículo:** como cada bucket preserva a mistura estratificada da massa deduplicada, um *smoke test* usa apenas `bucket_000`, um treino intermediário lê 2 ou 4 buckets, e uma troca de currículo reordena os índices `000..007` ou `epoca_E.npy` **sem tocar nos textos originais**.
3. **Amortização de custo entre meses e ablações:** limpeza, `Drain + TF-IDF`, alinhamento BIOES/`char_starts` e *packing* são pagos uma única vez; ablações posteriores de *learning rate*, *LoRA*, *dropout* ou múltiplas *seeds* reutilizam exatamente os mesmos binários.
4. **Determinismo, *checksums* e retomada exata (*Resumability*):** com contagem fixa por bucket e `sha256` em `receita_manifesto.json`, interromper e retomar um treino no passo `(bucket, janela)` é imediato e reprodutível.
5. **Proteção estrutural contra *Data Leakage* e corrupção silenciosa:** a separação por `processo_id` fica selada fisicamente na geração, e `validar_round_trip_memmap` garante antes do treino que os IDs gravados decodificam corretamente.
6. **Densidade de armazenamento e desacoplamento de biblioteca:** arrays binários eliminam chaves JSON repetidas de milhões de registros e permitem inspecionar *shards* em Python puro + NumPy ([`nucleo.py`](../../experimentos/m3_dapt/dapt_bert/workspace/novos_experimentos/base_comum/dapt_bert/nucleo.py)).

##### Trade-offs Explícitos (e Como Foram Resolvidos)

- **Acoplamento `(tokenizador, max_length)`:** um conjunto de `.bin` é válido apenas para o vocabulário e a janela que o geraram. Por isso, o pipeline materializa árvores paralelas por família (`stjiris_desotimizado` `29.794`, `bertimbau_large` `67.030`, `stjiris` `67.212`), sempre sob `dtype=int32` quando `vocab_size > 65.535`.
- **Preservação do mascaramento dinâmico no MLM:** nunca se pré-calculam posições `[MASK]` nos arquivos `.bin`; o sorteio aleatório dos `15%` de tokens mascarados continua ocorrendo dinamicamente no *collator* durante o treino (RoBERTa *Dynamic Masking*).

---

#### 5. Referências Bibliográficas

- **Krell, M. M., Kosec, M., Perez, S. P., & Fitzgibbon, A. (2021).** *Efficient Sequence Packing without Cross-Contamination*. arXiv:2107.02027.
- **Liu, Y., et al. (2019).** *RoBERTa: A Robustly Optimized BERT Pretraining Approach* (Dynamic Masking, `doc-sentences` vs. `full-sentences`). arXiv:1907.11692.
- **MosaicML (2022–2024).** *MosaicML StreamingDataset (`MDS` — Mosaic Data Shard Format): Deterministic Mid-Epoch Resumability and Zero-Copy Sharded Mixing*.
- **Narayanan, D., Shoeybi, M., Casper, J., LeGresley, P., Patwary, M., Korthikanti, V., et al. (2021).** *Efficient Large-Scale Language Model Training on GPU Clusters Using Megatron-LM*. SC '21, ACM.
- **Portes, J., et al. (2023).** *MosaicBERT: A Bidirectional Encoder Optimized for Fast Pretraining*. NeurIPS, vol. 36.
- **Shoeybi, M., Patwary, M., Puri, R., LeGresley, P., Casper, J., & Catanzaro, B. (2019).** *Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism*. arXiv:1909.08053.

---

> **Documento original:** [`tratamento_dados/00_indice.md`](tratamento_dados/00_indice.md)

### Tratamento de dados da entrega final

Partição do marco **M2**. Acompanha toda a cadeia de redução e preservação da massa jurídica desde o texto limpo integral (`textos_limpos_total`) e a origem completa ([corpus_total](tratamento_dados/sumarios/jsonl_corpus_total.json), **1.041.566** documentos, **147** tipos) até a massa deduplicada ([corpus_deduplicado](tratamento_dados/sumarios/jsonl_corpus_deduplicado.json) / `dapt_mlm_455953`, **455.953** documentos, **139** tipos, fator de redução **2,28×**), as **cinco subamostragens estratificadas** em diferentes fatores de redução (**250k, 200k, 150k, 50k e 25k**, redução de **1,82×** a **18,24×** sobre a deduplicada e **4,17×** a **41,66×** sobre a origem) e os **oito buckets** de treinamento.

Snapshot dos agregados: **2026-12-01**, gerado a partir das massas oficiais em `adaptacao/corpus_dapt/{corpus_total,corpus_deduplicado}` e `dataset_creator/dapt_mlm_{250000,200000,150000,50000,25000}` via `subamostrar_massa_fiel.py` (com leitura integral de `textos_limpos_total`, `faltantes = 0`).

#### Relatórios e cadernos

| Arquivo | Escopo |
|---|---|
| [relatorio_distribuicao.md](tratamento_dados/relatorio_distribuicao.md) | Distribuição original (`corpus_total`), efeito da deduplicação (`455.953`), comparação conjunta das **7 massas lado a lado** e graus de riqueza textual (`indice_riqueza`, `Guiraud`, `comprimento`, `IEOT`, `DIUJ`) |
| [relatorio_deduplicacao.md](tratamento_dados/relatorio_deduplicacao.md) | Passos Drain + TF-IDF (`corpus_total` → `corpus_deduplicado`), protocolo de subamostragem fiel e comparação das subamostras **contra a deduplicada e entre si** (`250k ↔ 200k ↔ 150k ↔ 50k ↔ 25k`) |
| [relatorio_divisao_buckets.md](tratamento_dados/relatorio_divisao_buckets.md) | Consistência conjunta da cadeia (`Total` → `Deduplicada` → `250k..25k`) frente aos **8 buckets** de treinamento (`433.242` linhas) |
| [comparacao_massas.ipynb](tratamento_dados/comparacao_massas.ipynb) | Caderno interativo (Plotly): **barras sobrepostas das 7 massas em cores diversas**, projeções com dropdown, dispersão contrastiva log-log, desvios relativos, *Bubble Chart* de riqueza textual, matriz `7×7` de TV e coordenadas paralelas |
| [comparacao_buckets.ipynb](tratamento_dados/comparacao_buckets.ipynb) | Caderno interativo (Plotly): TV dos 8 buckets vs subamostras fiéis, barras sobrepostas em cores diversas, *Bubble Chart* contrastivo de desvios tipo × bucket, *curriculum* e `score_dificuldade` |

#### Sumários e scripts reprodutíveis

| Arquivo | Conteúdo |
|---|---|
| [sumarios/comparacao_agregados.json](tratamento_dados/sumarios/comparacao_agregados.json) | Fatias por tipo, TV em **22** pares (original, deduplicada e subamostras entre si) e métricas BERT/TF-IDF (`scripts/01_sumarizar_agregados.py`) |
| [sumarios/comparacao_agregados_improved.json](tratamento_dados/sumarios/comparacao_agregados_improved.json) | Índice de riqueza textual por tipo e **21** projeções proporcionais (`scripts/04_comparacao_agregados_improved.py`) |
| [sumarios/comparacao_multidimensional.json](tratamento_dados/sumarios/comparacao_multidimensional.json) | Resumo das **7 massas**, matriz `7×7` de TV (`tipo`, `tokens`, `temperatura`, `dificuldade`) e **16** transições entre escalas (`scripts/05_comparar_multidimensional.py`) |
| [sumarios/jsonl_corpus_total.json](tratamento_dados/sumarios/jsonl_corpus_total.json) | Varredura linha a linha da distribuição completa (`1.041.566` docs, 147 tipos) |
| [sumarios/jsonl_corpus_1042000.json](tratamento_dados/sumarios/jsonl_corpus_1042000.json) | Varredura do schema legado equivalente (`1.041.566` docs, `TV = 0,0000` vs `corpus_total`) |
| [sumarios/jsonl_corpus_deduplicado.json](tratamento_dados/sumarios/jsonl_corpus_deduplicado.json) | Varredura linha a linha da massa deduplicada (`455.953` docs, 139 tipos; equivalente a `dapt_mlm_455953`) |
| `sumarios/jsonl_corpus_{250000,200000,150000,50000,25000}.json` | Varreduras das 5 subamostras em diferentes fatores de redução (`139/139` tipos preservados) |
| [sumarios/buckets_treino.json](tratamento_dados/sumarios/buckets_treino.json) | Auditoria dos 8 buckets em `buckets_stj_mlm_adaptativo` (`433.242` linhas) |

#### Reprodução dos sumários

Regenerar todos os sumários leves desta pasta localmente (< 1 s, sem ler JSONL bruto):

```bash
python3 docs/relatorio_entrega_final/tratamento_dados/scripts/01_sumarizar_agregados.py
python3 docs/relatorio_entrega_final/tratamento_dados/scripts/04_comparacao_agregados_improved.py
python3 docs/relatorio_entrega_final/tratamento_dados/scripts/05_comparar_multidimensional.py
```

Gerar nova subamostra fiel no Neuron a partir da massa deduplicada (`profiling_corpus.jsonl`):

```bash
python3 novos_experimentos/base_comum/dataset_creator/subamostrar_massa_fiel.py subamostrar \
  --tamanho 200000 \
  --textos-limpos /datasets/dados_experimentos/textos_limpos_total \
  --saida resumo_experimentos/base_comum/dataset_creator/dapt_mlm_200000
```

---

> **Documento original:** [`tratamento_dados/relatorio_deduplicacao.md`](tratamento_dados/relatorio_deduplicacao.md)

### Deduplicação e invariância sob diferentes fatores de subamostragem

A deduplicação reduz a massa completa **`corpus_total`** (**1.041.566** documentos, **147** tipos, **114.168** processos únicos) para **`corpus_deduplicado`** / **`dapt_mlm_455953`** (**455.953** documentos, **139** tipos, **104.254** processos únicos), aplicando um fator de redução de **2,28×** (**43,77%** retidos; **585.613** documentos redundantes eliminados). A partir dessa matriz deduplicada, foram extraídas cinco subamostragens em escala progressiva (**250k, 200k, 150k, 50k e 25k**), cobrindo fatores de redução de **1,82× a 18,24×** sobre a deduplicada (**4,17× a 41,66×** sobre a origem).

#### 1. Deduplicação: Drain + TF-IDF intra-classe (`corpus_total → corpus_deduplicado`)

O módulo `novos_experimentos/base_comum/dataset_creator/06_deduplicacao_tfidf_template.py` implementa remoção de near-duplicates baseada em Lee et al. (ACL 2022) em quatro etapas:
1. Leitura direta de `profiling_corpus.jsonl` sem varrer diretórios de 1 milhão de arquivos.
2. **Template Masking estilo Drain** (He et al., 2017) sobre corpo, cabeçalho e assinatura (substituindo processo, CPF, CNPJ, OAB, valores e prazos por tokens canônicos).
3. **TF-IDF L2 de n-gramas 2–4 + *leader clustering* intra-classe** (sem agrupar tipos documentais diferentes).
4. Seleção de um representante por combinação única corpo × cabeçalho (`arquivos_unicos_permutados.txt`).

O impacto estrutural da deduplicação (`TV_tipo = 0,232433`) concentra-se no corte de templates cartorários repetitivos e na valorização proporcional de decisões, sentenças e acórdãos. Os 8 tipos excluídos representavam apenas **0,0015%** (`0,000015`) da massa original:

| Tipo documental | Fatia na origem (`1.041.566`) | Fatia na dedup (`455.953`) | Projetado (base origem) | Observado na dedup | Resíduo estrutural |
|---|---:|---:|---:|---:|---:|
| `_atoordinatorio` | 26,37% | 14,59% | 120.216,44 | 66.524 | -53.692,44 |
| `_despacho` | 16,85% | 23,85% | 76.832,95 | 108.742 | +31.909,05 |
| `_sentenca` | 9,26% | 15,05% | 42.210,30 | 68.608 | +26.397,70 |
| `_decisao` | 12,72% | 18,02% | 57.975,69 | 82.151 | +24.175,31 |
| `_despachodeinspecao` | 4,77% | 1,20% | 21.749,97 | 5.467 | -16.282,97 |
| `_acordao` | 3,70% | 7,03% | 16.884,30 | 32.038 | +15.153,70 |
| `_intimacaodepauta` | 3,73% | 0,49% | 17.000,30 | 2.231 | -14.769,30 |
| `_certidaotransitoemjulgado` | 4,16% | 1,55% | 18.971,52 | 7.058 | -11.913,52 |

Consequências na qualidade textual da massa deduplicada:
- **IEOT:** sobe de **0,6619** para **0,7242** (`+0,0623`; padding cai de `33,81%` para `27,58%`).
- **Janelas de 512 tokens:** caem de **2.150.347** para **1.265.666**, com tokens úteis médios/janela subindo de **338,87** para **370,78**.
- **Riqueza lexical (Guiraud médio):** sobe de **8,6573** para **9,7388** (`+1,0815`).
- **Temperatura média:** cai de **0,8027** para **0,7581** (menos concentração extrema em minutas curtas idênticas).

#### 2. Subamostragem fiel sob diferentes fatores de redução (`subamostrar_massa_fiel.py`)

O gerador `novos_experimentos/base_comum/dataset_creator/subamostrar_massa_fiel.py` garante que qualquer recorte de tamanho $N$ permaneça uma miniatura estatisticamente fiel da matriz deduplicada. *(Desambiguação de caminhos: os agregados com **`139/139` tipos preservados** na tabela abaixo referem-se às massas fiéis gravadas em `resumo_experimentos/base_comum/dataset_creator/dapt_mlm_{250000,200000,150000,50000,25000}`, enquanto as pastas homônimas preliminares em `adaptacao/corpus_dapt/corpus_{150000,50000,25000}` retêm os cortes exploratórios legados de `80`, `55` e `50` tipos.)*
1. **Alocação por *water-filling* com piso 1 + Largest Remainder de Hamilton:** preserva **100% dos 139 tipos**, arredondando cotas pelo maior resto sem inflar classes raras nem comprimir classes majoritárias.
2. **Estratificação multidimensional intra-classe:** dentro de cada `tipo_documento`, sorteia proporcionalmente pelos estratos `(faixa_curriculum, classe_densidade, bucket_mlm_64)`, garantindo simultaneamente equilíbrio de comprimento em tokens, densidade lexical e dificuldade.
3. **Leitura direta de `textos_limpos_total`:** extrai o campo `text` integral do arquivo limpo original (`faltantes = 0` nas cinco massas).

##### 2.1. Cada subamostra contra a massa deduplicada (`455.953` docs)

| Subamostra | Retenção (vs dedup) | Fator redução | Tipos | `TV_tipo` | `TV_tokens` | `TV_temp` | `TV_dific` | `TV_curr` | Resíduo máx. (docs) | Resíduo máx. (pp) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `corpus_250000` | 54,83% | 1,82× | 139/139 | **0,000169** | **0,000089** | 0,000774 | 0,000757 | 0,000023 | 8,47 | **0,0034 pp** |
| `corpus_200000` | 43,86% | 2,28× | 139/139 | **0,000254** | **0,000225** | 0,001747 | 0,000751 | 0,000107 | 10,78 | **0,0054 pp** |
| `corpus_150000` | 32,90% | 3,04× | 139/139 | **0,000403** | **0,000483** | 0,001952 | 0,001600 | 0,000247 | 13,08 | **0,0087 pp** |
| `corpus_50000` | 10,97% | 9,12× | 139/139 | **0,001710** | **0,001424** | 0,003528 | 0,003198 | 0,000887 | 19,69 | **0,0394 pp** |
| `corpus_25000` | 5,48% | 18,24× | 139/139 | **0,003850** | **0,003080** | 0,005346 | 0,007487 | 0,002027 | 22,35 | **0,0894 pp** |

Mesmo quando o volume é reduzido **18,24×** (`455.953 → 25.000`), o maior desvio absoluto dentre todos os 139 tipos é de apenas **22,35 documentos** (`-0,0894 ponto percentual` em `_despacho`), e a distância total em distribuição de tipos é **0,003850**.

##### 2.2. Consistência das subamostras entre si (`250k ↔ 200k ↔ 150k ↔ 50k ↔ 25k`)

Quando comparamos diretamente uma subamostra contra outra de menor escala (validando que resultados de DAPT/TAPT ou baselines entre 25k, 50k, 150k, 200k e 250k avaliam a **mesma distribuição jurídica**), todas as distâncias permanecem próximas de zero:

| Par (Origem → Destino) | Fator de redução relativo | Retenção relativa | `TV_tipo` entre si | `TV_tokens` entre si | `TV_temp` entre si | Resíduo máx. (docs) | Resíduo máx. (pp) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `250k → 200k` | 1,25× | 80,00% | **0,000125** | 0,000241 | 0,001219 | 4,00 | 0,0020 pp |
| `250k → 150k` | 1,67× | 60,00% | **0,000264** | 0,000517 | 0,001592 | 8,00 | 0,0053 pp |
| `200k → 150k` | 1,33× | 75,00% | **0,000190** | 0,000343 | 0,001613 | 5,00 | 0,0033 pp |
| `150k → 50k` | 3,00× | 33,33% | **0,001333** | 0,001073 | 0,002975 | 15,33 | 0,0307 pp |
| `50k → 25k` | 2,00× | 50,00% | **0,002200** | 0,001900 | 0,003880 | 12,50 | 0,0500 pp |
| `250k → 50k` | 5,00× | 20,00% | **0,001560** | 0,001444 | 0,003212 | 18,00 | 0,0360 pp |
| `250k → 25k` | 10,00× | 10,00% | **0,003700** | 0,003044 | 0,004780 | 21,50 | 0,0860 pp |

##### 2.3. Distância de todas as subamostras contra a origem completa (`corpus_total`)

Em relação à origem bruta (`corpus_total`, 1.041.566 docs), todas as massas pós-deduplicação exibem praticamente o **mesmo afastamento estrutural desejado** provocado pela remoção de templates (`TV_tipo` entre **0,232433** e **0,233631**; `TV_tokens` entre **0,091536** e **0,094396**), provando que nenhuma subamostra regride ao viés de minutas repetitivas da coleta bruta. Os gráficos dinâmicos completos estão em [comparacao_massas.ipynb](tratamento_dados/comparacao_massas.ipynb).

---

> **Documento original:** [`tratamento_dados/relatorio_distribuicao.md`](tratamento_dados/relatorio_distribuicao.md)

### Distribuição original, redução e preservação em subamostragens

A distribuição integral do corpus limpo e segmentado está registrada em `resumo_experimentos/base_comum/adaptacao/corpus_dapt/corpus_total` (**1.041.566** documentos, **147** tipos documentais, **114.168** processos únicos, **2.150.347** janelas de 512 tokens, **IEOT = 0,6619** e Guiraud médio do documento **8,6573**). A pasta `corpus_1042000` (entrada original do pipeline de deduplicação) representa a mesma população (`TV = 0,0000` em tipo, comprimento e temperatura), porém sem as colunas mais recentes (`guiraud_doc_medio`, `score_dificuldade`, `faixa_curriculum`, `elegivel_so_corpo`, `bucket_mlm_64`). Por isso, todas as comparações partem de **`corpus_total`**.

Na origem, os **1.041.566** documentos correspondem a **99,87%** dos **1.042.904** textos auditados na retenção estrutural do marco M1 (separação de cabeçalho, corpo e assinatura a partir de **1.045.341** HTML coletados). A extração textual utilizada nas subamostragens em `dataset_creator/dapt_mlm_*` lê integralmente `/datasets/dados_experimentos/textos_limpos_total/{stem}.txt` (**`faltantes = 0`** e `100%` `texto_limpo_integral` nas cinco subamostras), preservando quebras e semântica originais.

#### Visão unificada da cadeia de redução (7 massas)

*(Desambiguação de caminhos: na cadeia abaixo, `corpus_total` [`147` tipos] e `corpus_deduplicado` [`139` tipos] residem em `adaptacao/corpus_dapt/`, enquanto as cinco subamostras com `139/139` tipos preservados — rotuladas abreviadamente como `corpus_250000..corpus_25000` — correspondem aos diretórios **`dataset_creator/dapt_mlm_{250000,200000,150000,50000,25000}`**, distintos das pastas exploratórias antigas em `adaptacao/corpus_dapt/corpus_{150000,50000,25000}` com `80`, `55` e `50` tipos.)*

A cadeia mede dois fenômenos distintos e complementares:
1. **Redução estrutural por deduplicação (`corpus_total → corpus_deduplicado`, fator 2,28× / 43,77% retido):** remove **585.613** minutas e certidões padronizadas repetidas (`TV_tipo = 0,232433`), elevando a densidade informacional e o comprimento médio dos textos restantes.
2. **Subamostragem estratificada por múltiplos fatores (`corpus_deduplicado → 250k, 200k, 150k, 50k, 25k`, fatores de 1,82× a 18,24× sobre a deduplicada — e até 41,66× sobre a origem):** comprova que, mesmo reduzindo o volume de treino para frações menores, a mistura de tipos, a diversidade de vocabulário e o perfil de comprimentos permanecem invariantes.

| Massa | Documentos | Redução vs Total | Redução vs Dedup | Tipos | Processos únicos | Janelas (512 tok) | Tokens úteis/jan. | IEOT | DIUJ | Guiraud médio | Temp. média |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `corpus_total` | 1.041.566 | 1,00× | — | 147 | 114.168 | 2.150.347 | 338,87 | 0,6619 | 52,14 | 8,6573 | 0,8027 |
| `corpus_deduplicado` | 455.953 | 2,28× | 1,00× | 139 | 104.254 | 1.265.666 | 370,78 | 0,7242 | 49,78 | 9,7388 | 0,7581 |
| `corpus_250000` | 250.000 | 4,17× | 1,82× | 139 | 90.401 | 695.136 | 370,90 | 0,7244 | 73,33 | 9,7381 | 0,7581 |
| `corpus_200000` | 200.000 | 5,21× | 2,28× | 139 | 83.760 | 552.902 | 370,46 | 0,7235 | 73,58 | 9,7362 | 0,7582 |
| `corpus_150000` | 150.000 | 6,94× | 3,04× | 139 | 74.234 | 413.649 | 370,25 | 0,7231 | 73,70 | 9,7356 | 0,7584 |
| `corpus_50000` | 50.000 | 20,83× | 9,12× | 139 | 37.812 | 136.449 | 369,41 | 0,7215 | 74,01 | 9,7260 | 0,7589 |
| `corpus_25000` | 25.000 | 41,66× | 18,24× | 139 | 21.636 | 67.116 | 368,08 | 0,7189 | 74,42 | 9,7104 | 0,7598 |

Mesmo no maior fator de redução testado (**18,24×** sobre a deduplicada e **41,66×** sobre a origem, em `corpus_25000`), os **139 tipos documentais (100%)** permanecem presentes, o `IEOT` varia menos que **0,0053** (`0,7242 → 0,7189`), o Guiraud médio varia menos que **0,03** (`9,7388 → 9,7104`) e o aproveitamento médio das janelas de 512 tokens se mantém em torno de **368–371 tokens úteis**.

#### Proporção por tipo documental nas 7 massas lado a lado

A comparação direta das fatias dos **8 principais tipos** confirma visualmente (ver gráfico de barras sobrepostas em cores diversas em [comparacao_massas.ipynb](tratamento_dados/comparacao_massas.ipynb)) que a única transição que desloca os percentuais é a deduplicação; a partir dela, todas as cinco escalas (`250k` a `25k`) se sobrepõem praticamente ao centésimo:

| Tipo documental | `corpus_total` | `corpus_dedup` | `250k` | `200k` | `150k` | `50k` | `25k` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `_despacho` | 16,85% | 23,85% | 23,85% | 23,84% | 23,84% | 23,81% | 23,76% |
| `_decisao` | 12,72% | 18,02% | 18,01% | 18,01% | 18,01% | 17,99% | 17,95% |
| `_sentenca` | 9,26% | 15,05% | 15,04% | 15,04% | 15,04% | 15,02% | 14,99% |
| `_atoordinatorio` | 26,37% | 14,59% | 14,59% | 14,59% | 14,58% | 14,57% | 14,54% |
| `_certidao` | 14,06% | 13,08% | 13,08% | 13,08% | 13,08% | 13,06% | 13,03% |
| `_acordao` | 3,70% | 7,03% | 7,03% | 7,03% | 7,02% | 7,01% | 7,00% |
| `_termodeaudiencia` | 0,76% | 1,55% | 1,55% | 1,55% | 1,55% | 1,55% | 1,54% |
| `_certidaotransitoemjulgado` | 4,16% | 1,55% | 1,55% | 1,55% | 1,55% | 1,55% | 1,54% |

#### Graus de riqueza textual por tipo documental

O índice composto de riqueza textual em [sumarios/comparacao_agregados_improved.json](tratamento_dados/sumarios/comparacao_agregados_improved.json) reproduz os pesos de `score_dificuldade`:
$$\text{Índice de Riqueza} = 0,45\cdot \mathrm{posto}(\text{comprimento}) + 0,40\cdot \mathrm{posto}(\text{Guiraud}) + 0,15\cdot \mathrm{posto}(\text{densidade lexical})$$

Ele separa nitidamente peças jurisdicionais extensas e argumentativas de minutas repetitivas curtas (medido em `corpus_deduplicado` e preservado nas cinco subamostras):

| Tipo documental | Comprimento mediano (tok) | Guiraud médio | Densidade lexical | Índice de riqueza | IEOT da classe | Papel estrutural |
|---|---:|---:|---:|---:|---:|---|
| `_acordao` | 2.234,2 | 15,70 | 0,441 | **0,8413** | 0,8331 | Topo da escala de riqueza e ocupação de janela |
| `_sentenca` | 1.918,4 | 15,66 | 0,464 | **0,8286** | 0,8294 | Peça longa, alta diversidade vocabular |
| `_termodeaudiencia` | 469,8 | 9,67 | 0,678 | **0,7214** | 0,6968 | Complexidade intermediária-alta |
| `_decisao` | 432,0 | 10,64 | 0,585 | **0,7040** | 0,7272 | Base analítica intermediária |
| `_despacho` | 189,0 | 7,46 | 0,800 | **0,6370** | 0,4554 | Texto curto/médio, alta razão tipo/palavra local |
| `_atoordinatorio` | 182,2 | 6,94 | 0,817 | **0,6159** | 0,4202 | Forte presença de templates na origem |
| `_certidao` | 145,8 | 5,88 | 0,777 | **0,3582** | 0,3456 | Formulário curto de cartório |
| `_certidaotransitoemjulgado` | 148,5 | 5,55 | 0,850 | **0,3339** | 0,3148 | Formulário padronizado altamente repetitivo na origem |

#### Varredura documento a documento (JSONL)

Os campos discretizados por quantil interno (`percentil_dificuldade_global`, `faixa_curriculum` e `classe_densidade`) mantêm terços (~`0,333`) e quartis (~`0,250`) constantes por construção. O sinal real de transformação estrutural e preservação aparece nos campos brutos de comprimento e temperatura:

| Dimensão (`corpus_total` → `corpus_dedup` → subamostras) | `corpus_total` | `corpus_dedup` | `250k` | `200k` | `150k` | `50k` | `25k` |
|---|---:|---:|---:|---:|---:|---:|---:|
| Peças curtas (`0–128` tokens) | **13,20%** | **9,07%** | 9,07% | 9,07% | 9,08% | 9,10% | 9,15% |
| Peças longas (`2.048+` tokens) | **7,60%** | **13,53%** | 13,53% | 13,52% | 13,48% | 13,41% | 13,26% |
| `elegivel_so_corpo = true` | **83,06%** | **89,32%** | 89,36% | 89,36% | 89,36% | 89,41% | 89,43% |
| `temperatura_documento >= 1` | **25,95%** | **22,98%** | 22,99% | 23,02% | 23,03% | 22,91% | 22,91% |
| `spillover_mlm < 3%` | **1,05%** | **1,50%** | — | — | — | — | — |

Da origem completa para a deduplicada há um alongamento real do corpus (`TV_tokens = 0,094367`, `TV_temperatura = 0,076782`, `TV_bucket_mlm = 0,102088`). Da deduplicada para qualquer uma das cinco subamostragens, essas mesmas distribuições variam no máximo `TV_tokens <= 0,003080` e `TV_temperatura <= 0,005346`.

---

> **Documento original:** [`tratamento_dados/relatorio_divisao_buckets.md`](tratamento_dados/relatorio_divisao_buckets.md)

### Cadeia de subamostras fiéis e buckets de treino

A massa deduplicada de **455.953** documentos (`adaptacao/corpus_dapt/corpus_deduplicado` / `dataset_creator/dapt_mlm_455953`, **139** tipos, **104.254** processos únicos) origina tanto as **cinco subamostragens estratificadas** (`250k`, `200k`, `150k`, `50k` e `25k` em `dataset_creator/dapt_mlm_*` — mantendo `139/139` tipos, distintas dos cortes exploratórios antigos de `80`/`55`/`50` tipos em `adaptacao/corpus_dapt/corpus_{150000,50000,25000}`) quanto os **oito buckets** de treinamento em `buckets_stj_mlm_adaptativo`. A massa parcial `corpos_125000` guarda apenas o campo `corpos.jsonl` sem `profiling_corpus.jsonl` completo e não integra este comparativo.

#### Consistência da cadeia completa (`Total → Deduplicada → Subamostras`)

| Massa | Fator redução (vs Total) | Fator redução (vs Dedup) | Documentos | Tipos | Processos únicos | `TV_tipo` vs Dedup | `TV_tipo` vs Total | IEOT | Guiraud médio |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `corpus_total` | 1,00× | — | 1.041.566 | 147 | 114.168 | 0,232433 | 0,000000 | 0,6619 | 8,6573 |
| `corpus_deduplicado` | 2,28× | 1,00× | 455.953 | 139 | 104.254 | 0,000000 | 0,232433 | 0,7242 | 9,7388 |
| `corpus_250000` | 4,17× | 1,82× | 250.000 | 139 | 90.401 | **0,000169** | 0,232485 | 0,7244 | 9,7381 |
| `corpus_200000` | 5,21× | 2,28× | 200.000 | 139 | 83.760 | **0,000254** | 0,232505 | 0,7235 | 9,7362 |
| `corpus_150000` | 6,94× | 3,04× | 150.000 | 139 | 74.234 | **0,000403** | 0,232547 | 0,7231 | 9,7356 |
| `corpus_50000` | 20,83× | 9,12× | 50.000 | 139 | 37.812 | **0,001710** | 0,232951 | 0,7215 | 9,7260 |
| `corpus_25000` | 41,66× | 18,24× | 25.000 | 139 | 21.636 | **0,003850** | 0,233631 | 0,7189 | 9,7104 |

A preservação observada atinge tanto a proporção das classes (`TV_tipo <= 0,00385` em todas as escalas) quanto a cobertura de processos únicos: em `250k` e `150k` estão presentes **86,7%** (`90.401 / 104.254`) e **71,2%** (`74.234 / 104.254`) de todos os processos da massa deduplicada, evitando sobre-amostragem de um subconjunto pequeno de processos.

#### Particionamento em buckets de treino

Os oito índices em `resumo_experimentos/base_comum/dataset_creator/buckets_stj_mlm_adaptativo/indices/buckets_treino/` (`bucket_000.jsonl` a `bucket_007.jsonl`) somam **433.242** linhas. O motor `_motor_buckets_dataset.py` isola splits por `processo_id` (vazamento zero entre treino e validação) e organiza *curriculum learning* com *packing* sem contaminação cruzada entre documentos (Liu et al., 2019; Krell et al., 2021; Portes et al., NeurIPS 2023).

| Bucket | Linhas | `TV_tipo` vs Dedup | Fácil (%) | Intermediário (%) | Difícil (%) |
|---|---:|---:|---:|---:|---:|
| `bucket_000` | 78.512 | **0,00075** | 44,3% | 30,4% | 25,3% |
| `bucket_001` | 78.494 | **0,00076** | 44,3% | 30,4% | 25,3% |
| `bucket_002` | 46.039 | **0,00085** | 27,1% | 35,0% | 37,9% |
| `bucket_003` | 46.038 | **0,00089** | 27,1% | 35,0% | 37,9% |
| `bucket_004` | 46.037 | **0,00088** | 27,1% | 35,0% | 37,9% |
| `bucket_005` | 46.039 | **0,00087** | 27,1% | 35,0% | 37,9% |
| `bucket_006` | 46.043 | **0,00091** | 27,1% | 35,0% | 37,9% |
| `bucket_007` | 46.040 | **0,00093** | 27,1% | 35,0% | 37,9% |

Tanto as subamostragens fiéis (`250k`, `200k` e `150k` com `TV` de **0,00017 a 0,00040**) quanto cada um dos oito buckets (`TV` de **0,00075 a 0,00093**) operam com fidelidade praticamente exata em `tipo_documento`. Nos buckets, a variação intencional restringe-se à dificuldade curricular: os dois primeiros concentram **44,3%** de exemplos fáceis para aquecimento, enquanto os seis seguintes elevam a parcela difícil para **37,9%**. A visualização interativa dessa comparação está em [comparacao_buckets.ipynb](tratamento_dados/comparacao_buckets.ipynb).

---

## Parte 3 — M3: DAPT e Artefato Fundação


> **Documento original:** [`m3_dapt_fundacao/relatorio.md`](m3_dapt_fundacao/relatorio.md)

### M3 — Relatório Consolidado de DAPT e Modelos Fundação

**Estado do Marco:** **Satisfeito e Fechado** (concluído em GPU em `2026-11-26`..`2026-11-29`; telemetria validada em `dapt_bert/relatorio.md`; consolidação documental integral em `2026-12-07`).

Este relatório consolida o **Milestone 3** — a transformação dos vocabulários *cased* estendidos e dos *buckets* deduplicados do [M2](m2_retokenizacao_dataset/relatorio.md) em **modelos fundação jurídicos pré-treinados via Masked Language Modeling (`MLM 15%`)** (`modelo_stj` e `modelo_bert`), em confronto com o controle pré-deduplicação (`modelo_stj_desotimizado` / `BC-05`). Os pesos completos (`model.safetensors`), tokenizadores, receitas e curvas residem em [`resumo_experimentos/base_comum/dapt_bert/`](../../estatisticas/m3_dapt/dapt_bert/modelo_stj/relatorio_treino.md).

---

#### Mapa da Documentação do M3

| Documento | Papel e Conteúdo |
|---|---|
| **[relatorio.md](m3_dapt_fundacao/relatorio.md)** *(este arquivo)* | Síntese executiva, comparativo dos 3 modelos (`~20,2–21,0 h` em 2 épocas vs `40,7 h` em 1 época), efetividade, modelos fundação, `S5-nano` e síntese IEEE |
| **[01_arquitetura_dapt_mlm_e_inicializacao_embeddings.md](m3_dapt_fundacao/01_arquitetura_dapt_mlm_e_inicializacao_embeddings.md)** | Efeito da fertilidade no DAPT (`-47.097` janelas), inicialização dos subtokens de origem + `tie_weights`, MLM dinâmico `15%` WWM, máscara de bloco 4D e híbrido curricular |
| **[02_comparativo_modelos_dinamica_2_epocas_e_efetividade.md](m3_dapt_fundacao/02_comparativo_modelos_dinamica_2_epocas_e_efetividade.md)** | Matriz completa dos 3 modelos, aceleração `~4×` por época, esclarecimento `accum = 2` vs `16`, análise quartil a quartil da 1ª para a 2ª época e abandono do `S5-nano` |
| **[03_artefatos_fundacao_e_reuso_em_cascata.md](m3_dapt_fundacao/03_artefatos_fundacao_e_reuso_em_cascata.md)** | Salvamento por fase (`model.safetensors`), inventário completo dos arquivos, reuso em cascata (`M3 → M4/M5`) em 11/6 scripts e lacunas `null` |
| **[objetivo.md](m3_dapt_fundacao/objetivo.md)** · **[evidencias.md](m3_dapt_fundacao/evidencias.md)** · **[gate.md](m3_dapt_fundacao/gate.md)** · **[status.md](m3_dapt_fundacao/status.md)** · **[destaques.md](m3_dapt_fundacao/destaques.md)** | Governança, matriz de evidências verificadas, gate satisfeito, destaques e histórico |

---

#### Fluxo Ponta a Ponta do Milestone 3

```mermaid
flowchart LR
    M2V["M2 Vocab Cased: 67.212 STJ-IRIS e 67.030 BERTimbau-L"] --> INIT["_aplicar_expansao: Media dos Subtokens + tie_weights"]
    M2B["M2 8 Buckets Deduplicados (455.953 docs / .spans)"] --> TRAIN["treinar_dapt_bert.py (MLM 15% WWM Dinamico + Mascara 4D, 2 Epocas)"]
    INIT --> TRAIN
    TRAIN --> STJ["modelo_stj (372,78M | 20,22h | PPL 1,6708)"]
    TRAIN --> BERT["modelo_bert (372,60M | 20,95h | PPL 1,6389)"]
    CTRL["Controle BC-05: 888.301 docs pre-dedup (29.794 vocab)"] --> DESOT["modelo_stj_desotimizado (334,43M | 1 epoca / 40,70h)"]
    STJ --> NEXT["Modelos Fundacao para M4 (TAPT) e M5 (NER, CLS, Seg, Resumo)"]
    BERT --> NEXT
    DESOT -. "Baseline de ablacao" .-> NEXT
```

---

#### 1. Inicialização dos Subtokens, MLM 15% WWM e Atenção em Bloco 4D

Conforme detalhado em [01_arquitetura_dapt_mlm_e_inicializacao_embeddings.md](m3_dapt_fundacao/01_arquitetura_dapt_mlm_e_inicializacao_embeddings.md), [`treinar_dapt_bert.py`](../../experimentos/m3_dapt/dapt_bert/workspace/novos_experimentos/base_comum/dapt_bert/treinar_dapt_bert.py) evitou qualquer choque destrutivo ao expandir os dois `BERT-large` de `29.794` para `67.212` e `67.030` peças:

- **Inicialização pela média dos subtokens de origem (`vetor_token_novo`):** preservando os `29.794` IDs base intactos (`prefixo_de_ids_estavel: true`), **`37.402`** linhas novas do `modelo_stj` (`+16` pela média global com $\sigma = 0,01$) e **`37.220`** do `modelo_bert` (`+16` com $\sigma = 0,01$) nasceram da média das subpalavras do tokenizador original, com viés de saída zerado, `tie_weights()` ativo e `mult_embeddings = 1,0`.
- **Empacotamento `hibrido_equilibrado` + Máscara 4D (`[B, 1, L, L]`) inspirada no *MosaicBERT*:** ao contrário do `full_sentences` contínuo do controle `BC-05`, os dois modelos balanceados usaram **`packing = "hibrido_equilibrado"`** (`tolerancia_sobra = 0,15`, `stride = 64`, `tolerancia_spillover = 0,03`), que agrupa documentos curtos **inteiros em ordem FIFO** (fechando com `[PAD]` se não couberem, sem furar fila nem cortar atos ao meio) e fatia apenas peças `> 512` tokens. No treino, [`CollatorMlBlocos`](../../experimentos/m3_dapt/dapt_bert/workspace/novos_experimentos/base_comum/dapt_bert/treinar_dapt_bert.py#L120-L239) combina **MLM dinâmico 15% WWM** com a **máscara de atenção em bloco diagonal 4D booleana (`[B, 1, L, L]`)** herdada do **MosaicBERT (Portes et al., NeurIPS 2023)** e de **Krell et al. (2021)**, isolando documentos empacotados sem contaminação cruzada entre processos.
- **Ordenação estrita por bucket sem *shuffle* na Época 1 (`AmostradorEpocas`):** o `_get_train_sampler` foi sobrescrito para **desligar o *shuffle* na Época 1**, percorrendo sequencialmente `bucket_000 → ... → bucket_007` conforme o currículo de M2, e ativar embaralhamento global reprodutível apenas na **Época 2** (`mistura_apos_primeira_epoca: true`; Gururangan et al., ACL 2020), sob `bf16`, `batch = 32 × accum = 2 = 64`, `lr = 2,5e-5` (`warmup = 1.000`, `cosine → 0`, `weight_decay = 0,01`).

---

#### 2. Comparativo dos Três Modelos e Ganho de Tempo Entre Regimes Distintos (`40,7 h` → `~10,1–10,5 h/época`)

Os três `experiment_report.json` validados por `python3 -m telemetria validar` (relatorio.md (dapt_bert) (a fonte ficou no repositório de laboratório)) resumem a execução integral:

| Métrica | `modelo_stj` (Dedup + Buckets) | `modelo_bert` (Dedup + Buckets) | `modelo_stj_desotimizado` (`BC-05`, Pré-Dedup) |
|---|---:|---:|---:|
| **Vocabulário / Parâmetros** | `67.212` / `372.781.708` (`1.422,09 MB`) | `67.030` / `372.595.158` (`1.421,38 MB`) | `29.794` / `334.428.258` (`1.275,79 MB`) |
| **Janelas (Treino / Validação)** | **`1.407.677`** (`-47.097` vs BERT) / `75.184` | `1.454.774` / `77.999` | `1.938.635` (`888.301` textos) / `102.033` |
| **Épocas / Passos** | **`2,0`** / **`43.990`** | **`2,0`** / **`45.462`** | `1,0` / `121.165` |
| **Lote (`batch × accum`) / LR** | `32 × 2 = 64` / `2,5e-5` (`cosine`) | `32 × 2 = 64` / `2,5e-5` (`cosine`) | `1 × 16 = 16` / `5,0e-5` (`linear`) |
| **Tempo Total / Por Época** | **`20,22 h`** (`~10,11 h/época`) | **`20,95 h`** (`~10,48 h/época`) | **`40,70 h`** (`40,70 h/época`) |
| **Vazão / Pico VRAM** | `18.747,54 tok/s` / `19,774 GiB` | `18.702,45 tok/s` / `19,730 GiB` | `13,232 samples/s` / `null` |
| **`eval_loss` (Ép. 1 `trainer_state` → Ép. 2 `relatorio_treino`)** | `0,5579 →` **`0,5133`** (`-8,00%`) | `0,5361 →` **`0,4940`** (`-7,85%`) | `0,2531` *(escala distinta; cabeça e vocab originais)* |
| **Perplexidade Validação** | `1,7470 →` **`1,6708`** (`-4,36%`) | `1,7093 →` **`1,6389`** (`-4,12%`) | `null` |
| **Loss Final Treino (`accum`)** | `1,1391` (`~0,5696` / micro-batch) | `1,1102` (`~0,5551` / micro-batch) | `4,3585` (`~0,2724` / micro-batch) |

- **Proveniência exata das avaliações em validação:** o `trainer_state.json` (gravado antes da última avaliação) registra apenas a Época `1,0` (`0,5579` / `PPL 1,7470` em `modelo_stj`; `0,5361` / `1,7093` em `modelo_bert`), ao passo que a avaliação ao término da Época `2,0` (`0,5133` / `1,6708`, `472,24 s` no passo `43.990`; `0,4940` / `1,6389`, `487,24 s` no passo `45.462`) foi gravada em `relatorio_treino.json` (e propagada para `receita_treino.json` e `experiment_report.json`).
- **Razão de tempo de parede por época (`~4×`) entre regimes distintos:** a redução *Drain + TF-IDF* (`455.953` únicos vs. `888.301` brutos), a economia de `47.097` janelas pela menor fertilidade do `STJ-IRIS` (`-10,99%`), os *shards* `np.memmap` com máscara `4D`, o host dedicado distinto e o lote efetivo `64` (`32×2` vs. `1×16`) permitiram **completar `2` épocas inteiras em metade do tempo de parede de `1` única época do controle `BC-05`** (`20,2–21,0 h` vs `40,7 h`). Por envolverem variáveis conjuntas de massa, lote, vocabulário e hardware, essa razão representa eficiência comparada de infraestrutura/pipeline, não ablação isolada de um único mecanismo.
- **Esclarecimento `0,253` vs `0,513` / `0,494`:** o `0,2531` de `BC-05` avalia cabeça MLM pré-existente do hub sobre `29.794` tokens num conjunto não deduplicado (`888.301` docs com forte repetição cartorária), não sendo comparável diretamente na mesma régua de perda; a efetividade comparativa é aferida *downstream* (M5).

---

#### 3. Consistência e Efetividade das 2 Épocas

A inspeção por quartis pós-*warmup* em [02_comparativo_modelos_dinamica_2_epocas_e_efetividade.md](m3_dapt_fundacao/02_comparativo_modelos_dinamica_2_epocas_e_efetividade.md) comprova que **as 2 épocas atingiram efetividade plena sem *overfitting***:

- **`modelo_stj`:** colapso rápido no *warmup* (`22,02 → 3,46` no passo `1.000`), evolução na Época 1 (`Q1: 2,1216 → Q4: 1,2568`; `eval_loss = 0,5579` em `trainer_state.json`), seguida de queda monotônica na Época 2 embaralhada (`Q1: 1,1804 → Q2: 1,1437 → Q3: 1,1200 → Q4: 1,1128`, mínimo `1,0775`) com `grad_norm` estabilizado entre `2,61` e `2,65` e **`eval_loss` final de `0,5133` (`-8,00%`, `PPL = 1,6708` em `relatorio_treino.json`)**.
- **`modelo_bert`:** comportamento paralelo e limpo (`22,70 → 3,43` no *warmup*; Época 1 `Q1: 2,0581 → Q4: 1,2144`, `eval_loss = 0,5361` em `trainer_state.json`), Época 2 (`Q1: 1,1418 → Q2: 1,1016 → Q3: 1,0794 → Q4: 1,0741`, mínimo `1,0376`, `grad_norm` em `2,56–2,70`) e **`eval_loss` final de `0,4940` (`-7,85%`, `PPL = 1,6389` em `relatorio_treino.json`)**.
- **Ponto ótimo de parada:** como o ganho marginal da perda média de treino (`train_loss`) entre `Q3` e `Q4` da Época 2 converge assintoticamente para `-0,64%` (`1,1200 → 1,1128`, `modelo_stj`) e `-0,49%` (`1,0794 → 1,0741`, `modelo_bert`) — sem avaliações intermediárias por quartil em validação — com LR tendendo a zero (`~5×10⁻¹¹`), encerrar em `2` épocas captura a segunda passagem embaralhada sem desperdiçar computação nem memorizar o corpus (Muennighoff et al., NeurIPS 2023).

---

#### 4. Salvamento por Fase, Modelos Fundação em Cascata e `S5-nano`

Conforme mapeado em [03_artefatos_fundacao_e_reuso_em_cascata.md](m3_dapt_fundacao/03_artefatos_fundacao_e_reuso_em_cascata.md):
- **Modelos fundação auto-contidos:** os pesos completos das 24 camadas + embeddings expandidos foram gravados em `model.safetensors` junto a `config.json`, `tokenizer.json`, `receita_treino.json` (`concluido: true`) e `experiment_report.json`. Hoje, **`modelo_stj` alimenta `11` scripts downstream** (TAPT em M4, geradores `dataset_creator_bert_{ner,cls}`, segmentação tripartite, NER BIOES, classificação `60` classes e destilação de resumo) e **`modelo_bert` / `modelo_stj_desotimizado` alimentam `6` scripts**, permitindo ablações limpas em três colunas sem repetir o pré-treino de ~20 horas.
- **Abandono do DAPT causal (`S5-nano`):** [`dapt_s5_clm/treinar_dapt_s5_clm.py`](../../experimentos/m3_dapt/dapt_s5_clm/workspace/novos_experimentos/base_comum/dapt_s5_clm/treinar_dapt_s5_clm.py) (`LoRA bf16` + ReLoRA) foi abortado após ReLoRA (`~40 GB`) degradar o modelo base e QLoRA não trazer ganho, redirecionando o `S5-nano` para TAPT e *fine-tuning*.
- **Telemetria ausente:** `stage_2_finetuning`, latência de inferência, TFLOPs e kWh ficam `null` no M3 (sendo aferidos no M5); `seed` e hash SHA-256 do dataset ficam fora de `receita_treino.json`, com linhagem assegurada pelo caminho do dataset e contagem de janelas.

---

#### 5. Síntese para Redação IEEE / Monografia (Seção de Pré-Treino Adaptativo — DAPT)

> "Sobre o corpus deduplicado e estruturado em oito buckets de currículo (455.953 documentos), executou-se o pré-treino adaptativo de domínio (DAPT) integral de duas arquiteturas BERT-large (`modelo_stj` com 67.212 tokens e 372,78M parâmetros; `modelo_bert` com 67.030 tokens e 372,60M parâmetros) via *Masked Language Modeling* dinâmico com taxa de mascaramento de 15%, *Whole-Word Masking* e máscara de atenção em bloco 4D sem contaminação cruzada entre peças empacotadas. Para estabilizar a expansão lexical *cased*, 37.402 e 37.220 novos embeddings foram inicializados pela média dos subtokens originais (e 16 pela média global com ruído $\sigma = 0,01$), preservando o prefixo de IDs e amarrando os pesos de saída. Em virtude da deduplicação, da redução de fertilidade do vocabulário (`STJ-IRIS` exigiu 47.097 janelas a menos que `BERTimbau-large`), dos *shards* binários `np.memmap`, do lote efetivo 64 e do host dedicado, os modelos completaram 2 épocas completas em 20,22 h (~10,11 h/época) e 20,95 h (~10,48 h/época) — razão de tempo de parede de ~4× por época frente ao regime não deduplicado `BC-05` (40,70 h para 1 época em 888.301 textos, lote 16, vocabulário 29.794). A adoção do regime híbrido (ordem curricular na Época 1 e embaralhamento global na Época 2) reduziu a perda de validação registrada entre a Época 1 (`trainer_state.json`) e o término da Época 2 (`relatorio_treino.json`) em ~8% (`0,5579 → 0,5133`, PPL `1,7470 → 1,6708` no `modelo_stj`; `0,5361 → 0,4940`, PPL `1,7093 → 1,6389` no `modelo_bert`), entregando modelos fundação auto-contidos reutilizados em cascata nos ramos TAPT e de ajuste fino supervisionado."

---

#### 6. Referências Bibliográficas Consolidadas do Milestone 3

- **Gururangan, S., Marasović, A., Swayamdipta, S., Lo, K., Beltagy, I., Downey, D., & Smith, N. A. (2020).** *Don't Stop Pretraining: Adapt Language Models to Domains and Tasks*. ACL, 8342–8360.
- **Hewitt, J. (2021).** *Initializing New Word Embeddings for Pretrained Language Models*. Stanford NLP Technical Notes.
- **Krell, M. M., Kosec, M., Perez, S. P., & Fitzgibbon, A. (2021).** *Efficient Sequence Packing without Cross-Contamination*. arXiv:2107.02027.
- **Liu, Y., et al. (2019).** *RoBERTa: A Robustly Optimized BERT Pretraining Approach* (Dynamic Masking). arXiv:1907.11692.
- **Minixhofer, B., Paischer, F., & Rekabsaz, N. (2022).** *WECHSEL: Effective initialization of subword embeddings for cross-lingual transfer*. NAACL, 3992–4006.
- **Muennighoff, N., et al. (2023).** *Scaling Data-Constrained Language Models*. NeurIPS.
- **Portes, J., et al. (2023).** *MosaicBERT: A Bidirectional Encoder Optimized for Fast Pretraining*. NeurIPS, vol. 36.
- **Tai, W., et al. (2020).** *exBERT: Extending Pre-trained Models with Domain-Specific Vocabulary Under Constrained Training Resources*. Findings of EMNLP, 1433–1439.

---

> **Documento original:** [`m3_dapt_fundacao/objetivo.md`](m3_dapt_fundacao/objetivo.md)

### M3 — Objetivo

Executar e validar o **Domain-Adaptive Pre-Training (DAPT)** via *Masked Language Modeling* (`MLM 15%` dinâmico com *Whole-Word Masking* e máscara de atenção em bloco 4D) sobre a massa deduplicada de M2 (`455.953` documentos em `8` buckets `np.memmap`), com vocabulário *cased* estendido e embeddings inicializados pela média dos subtokens originais, produzindo **modelos fundação auto-contidos** (`model.safetensors`) reutilizáveis em cascata para TAPT (M4) e ajuste fino supervisionado (M5).

#### O que este marco entrega como fechado

- **Dois encoders `BERT-large` fundação adaptados integralmente em `2` épocas (`100%` dos pesos treináveis, `bf16`):**
  - `modelo_stj`: `STJ-IRIS` (`67.212` tokens, `372.781.708` parâmetros, `1.407.677` janelas/época, `20,22 h`, `eval_loss` Ép. 1 `0,5579` [`trainer_state.json`] → Ép. 2 `0,5133` / `PPL = 1,6708` [`relatorio_treino.json`]).
  - `modelo_bert`: `BERTimbau-large` (`67.030` tokens, `372.595.158` parâmetros, `1.454.774` janelas/época, `20,95 h`, `eval_loss` Ép. 1 `0,5361` [`trainer_state.json`] → Ép. 2 `0,4940` / `PPL = 1,6389` [`relatorio_treino.json`]).
- **Controle histórico `BC-05` (`modelo_stj_desotimizado`):** `888.301` textos pré-deduplicação, vocabulário `29.794`, `1` época em `40,70 h`, preservado apenas como linha de base de ablação.
- **Encerramento documentado do DAPT causal (`S5-nano`):** ReLoRA/QLoRA abortados por degradação e custo; `S5-nano` direcionado diretamente para TAPT/fine-tuning.

#### Documentação Relacionada

- Relatório principal: [relatorio.md](m3_dapt_fundacao/relatorio.md)
- Desdobramento 1 (Arquitetura MLM e Embeddings): [01_arquitetura_dapt_mlm_e_inicializacao_embeddings.md](m3_dapt_fundacao/01_arquitetura_dapt_mlm_e_inicializacao_embeddings.md)
- Desdobramento 2 (Comparativo, 2 Épocas e Efetividade): [02_comparativo_modelos_dinamica_2_epocas_e_efetividade.md](m3_dapt_fundacao/02_comparativo_modelos_dinamica_2_epocas_e_efetividade.md)
- Desdobramento 3 (Modelos Fundação e Reuso em Cascata): [03_artefatos_fundacao_e_reuso_em_cascata.md](m3_dapt_fundacao/03_artefatos_fundacao_e_reuso_em_cascata.md)

---

> **Documento original:** [`m3_dapt_fundacao/status.md`](m3_dapt_fundacao/status.md)

### M3 — Status

#### Atualização — `2026-12-07` (Revisão 2 — Destaque `hibrido_equilibrado`, Máscara 4D *MosaicBERT* e Ordem sem *Shuffle* na Época 1)

- Detalhado em [01_arquitetura_dapt_mlm_e_inicializacao_embeddings.md](m3_dapt_fundacao/01_arquitetura_dapt_mlm_e_inicializacao_embeddings.md), [relatorio.md](m3_dapt_fundacao/relatorio.md) e [evidencias.md](m3_dapt_fundacao/evidencias.md) o uso efetivo do modo **`hibrido_equilibrado`** (`receita_manifesto.json`) em contraste com `full_sentences` (`BC-05`) e `doc_sentences`, a explicação matemática e prática da **máscara de atenção em bloco diagonal 4D (`[B, 1, L, L]` `bool`)** inspirada no **MosaicBERT (Portes et al., NeurIPS 2023)** e em **Krell et al. (2021)**, e o desligamento deliberado do *shuffle* na Época 1 via `AmostradorEpocas` (`bucket_000 → ... → bucket_007`) com embaralhamento apenas na Época 2.

---

#### Atualização — `2026-12-07`

**Consolidado e auditado em profundidade.** A documentação do marco M3 foi expandida com os números completos de execução, dinâmica por quartis das duas épocas, detalhes de implementação e mapa de reuso downstream:

- Relatório principal reestruturado em [relatorio.md](m3_dapt_fundacao/relatorio.md), consolidando a comparação quantitativa entre `modelo_stj` (`20,22 h`, `PPL` Ép. 1 `1,7470` em `trainer_state.json` → Ép. 2 `1,6708` em `relatorio_treino.json`), `modelo_bert` (`20,95 h`, `PPL` `1,7093 → 1,6389`) e o controle em regime distinto pré-deduplicação `modelo_stj_desotimizado` (`40,70 h` em 1 época), além da síntese para o relatório IEEE/TCC.
- Desdobramentos criados: [01_arquitetura_dapt_mlm_e_inicializacao_embeddings.md](m3_dapt_fundacao/01_arquitetura_dapt_mlm_e_inicializacao_embeddings.md), [02_comparativo_modelos_dinamica_2_epocas_e_efetividade.md](m3_dapt_fundacao/02_comparativo_modelos_dinamica_2_epocas_e_efetividade.md) e [03_artefatos_fundacao_e_reuso_em_cascata.md](m3_dapt_fundacao/03_artefatos_fundacao_e_reuso_em_cascata.md).
- Governança atualizada em [objetivo.md](m3_dapt_fundacao/objetivo.md), [evidencias.md](m3_dapt_fundacao/evidencias.md), [gate.md](m3_dapt_fundacao/gate.md) e [destaques.md](m3_dapt_fundacao/destaques.md).

---

**Concluído nos dois encoders balanceados** em 2026-11-29. O artefato que o marco 4 herda são `modelo_bert` e `modelo_stj`, com `model.safetensors` e receita `concluido: true`.

`modelo_stj_desotimizado` também tem peso, e permanece o controle BC-05: vocabulário original, amostra de 888.301 do corpus antes da deduplicação, sem buckets. Não é o pai dos TAPTs.

O S5-nano não tem curva neste depósito. O passe foi abandonado (ReLoRA abortado, QLoRA sem ganho, subamostra causal desaconselhada). Segue para TAPT e fine-tuning.

Ainda fora da receita dos balanceados: semente e hash do corpus. A linhagem nomeia o caminho do dataset e a contagem de janelas, não um hash.

---

> **Documento original:** [`m3_dapt_fundacao/gate.md`](m3_dapt_fundacao/gate.md)

### M3 — Gate

Estado: **satisfeito para abrir todos os ramos de TAPT (M4) e ajuste fino supervisionado (M5) sobre os dois encoders fundação balanceados.**

Cada um de `modelo_stj` e `modelo_bert` em `resumo_experimentos/base_comum/dapt_bert/` atende integralmente aos requisitos operacionais do marco:

1. **Pesos completos e auto-contidos:** **Atendido.** `model.safetensors` gravado com 100% dos parâmetros treináveis (`372.781.708` em `modelo_stj` e `372.595.158` em `modelo_bert`), pronto para reuso em cascata ([03_artefatos_fundacao_e_reuso_em_cascata.md](m3_dapt_fundacao/03_artefatos_fundacao_e_reuso_em_cascata.md)).
2. **Coerência vocabulário × inicialização × `config.json`:** **Atendido.** Vocabulários *cased* coincidentes (`67.212` e `67.030`), `prefixo_de_ids_estavel = true`, `37.402` / `37.220` linhas inicializadas pela média dos subtokens de origem (+ `16` por média global com $\sigma=0,01$) e `tie_weights()` aplicado.
3. **Treino integral de 2 épocas com telemetria validada:** **Atendido.** `receita_treino.json` marca `concluido: true` após `43.990` e `45.462` passos (`20,22 h` e `20,95 h`), queda consistente de `eval_loss` e perplexidade entre Época 1 e Época 2 (`1,747 → 1,671` e `1,709 → 1,639`) e `experiment_report.json` validado em `python3 -m telemetria validar` ([02_comparativo_modelos_dinamica_2_epocas_e_efetividade.md](m3_dapt_fundacao/02_comparativo_modelos_dinamica_2_epocas_e_efetividade.md)).
4. **Restrições e exceções registradas conforme [00_protocolo.md](00_protocolo.md):**
   - `receita_treino.json` registra o caminho completo do dataset de buckets e as contagens de janelas (`1.407.677` e `1.454.774`), mas **não contém `seed` nem hash SHA-256 do corpus**; a rastreabilidade é mantida pelo diretório exato do manifesto de origem.
   - `modelo_stj_desotimizado` (`BC-05`, pré-deduplicação) **não abre ramo de derivação**, permanecendo exclusivamente como baseline de ablação em M5.
   - O `S5-nano` **não possui artefato DAPT** (passe causal abortado), seguindo diretamente para M4/M5.

**O que este gate libera:** alimenta o TAPT de classificação em [../m4_taps/relatorio.md](m4_taps/relatorio.md) (`modelo_tapt_stj`) e os ajustes finos de NER BIOES, Classificação (60 classes), Segmentação Tripartite e Sumarização em [../m5_finetune_testes/relatorio.md](m5_finetune_testes/relatorio.md).

---

> **Documento original:** [`m3_dapt_fundacao/evidencias.md`](m3_dapt_fundacao/evidencias.md)

### M3 — Evidências

Todas as métricas abaixo são rastreadas por universo, arquitetura e arquivo-fonte verificado no repositório em conformidade com [00_protocolo.md](00_protocolo.md).

| Afirmação | Universo | Fonte Verificada |
|---|---|---|
| **`modelo_bert` (`dapt_bert_modelo_bert`):** `BERTimbau-large`, vocab `67.030` (`372.595.158` params, `1.421,38 MB`), `1.454.774` janelas treino/época / `77.999` val, `45.462` passos (`2` épocas, `1.410.620.510` tokens úteis totais), `75.420,58 s` (`20,95 h` / `~10,48 h/época`), loss passo 1 `22,696` → passo final `1,1102`, `eval_loss` Ép. 1 `0,5361` (`trainer_state`) → Ép. 2 `0,4940` (`relatorio_treino`, `-7,85%`), `PPL` `1,7093 → 1,6389`, `18.702,45 tok/s`, `19,730 GiB`, `2,712×10¹⁸` FLOs | Corpus deduplicado (`455.953` docs) em 8 buckets + máscara 4D | [`modelo_bert/receita_treino.json`](../../estatisticas/m3_dapt/dapt_bert/modelo_bert/receita_treino.json), [`modelo_bert/relatorio_treino.json`](../../estatisticas/m3_dapt/dapt_bert/modelo_bert/relatorio_treino.json), [`modelo_bert/experiment_report.json`](../../estatisticas/m3_dapt/dapt_bert/modelo_bert/experiment_report.json) e `relatorio.md (dapt_bert)` (a fonte ficou no repositório de laboratório) |
| **`modelo_stj` (`dapt_bert_modelo_stj`):** `STJ-IRIS large`, vocab `67.212` (`372.781.708` params, `1.422,09 MB`), `1.407.677` janelas treino/época / `75.184` val (`-47.097` janelas vs `BERTimbau-L`), `43.990` passos (`2` épocas, `1.364.973.226` tokens úteis totais), `72.804,46 s` (`20,22 h` / `~10,11 h/época`), loss passo 1 `22,016` → passo final `1,1391`, `eval_loss` Ép. 1 `0,5579` (`trainer_state`) → Ép. 2 `0,5133` (`relatorio_treino`, `-8,00%`), `PPL` `1,7470 → 1,6708`, `18.747,54 tok/s`, `19,774 GiB`, `2,624×10¹⁸` FLOs | Corpus deduplicado (`455.953` docs) em 8 buckets + máscara 4D | [`modelo_stj/receita_treino.json`](../../estatisticas/m3_dapt/dapt_bert/modelo_stj/receita_treino.json), [`modelo_stj/relatorio_treino.json`](../../estatisticas/m3_dapt/dapt_bert/modelo_stj/relatorio_treino.json), [`modelo_stj/experiment_report.json`](../../estatisticas/m3_dapt/dapt_bert/modelo_stj/experiment_report.json) e `relatorio.md (dapt_bert)` (a fonte ficou no repositório de laboratório) |
| **Inicialização por subtokens + `hibrido_equilibrado` + máscara 4D MosaicBERT + Época 1 sem *shuffle*:** `37.402` (`STJ`) e `37.220` (`BERT`) linhas pela média dos subtokens originais (`+16` média global $\sigma=0,01$); `packing = hibrido_equilibrado` (`tolerancia_sobra=0,15`, `stride=64`, `tolerancia_spillover=0,03`); máscara 4D `[B, 1, L, L]` `bool` sobre `.spans`; `AmostradorEpocas` mantendo ordem estrita dos 8 buckets na Época 1 (`mistura_apos_primeira_epoca=true` só na Época 2) | `treinar_dapt_bert.py`, `nucleo.py` e `receita_manifesto.json` | [`treinar_dapt_bert.py`](../../experimentos/m3_dapt/dapt_bert/workspace/novos_experimentos/base_comum/dapt_bert/treinar_dapt_bert.py), [`nucleo.py`](../../experimentos/m3_dapt/dapt_bert/workspace/novos_experimentos/base_comum/dapt_bert/nucleo.py), [`buckets_stj_mlm_adaptativo/receita_manifesto.json`](../../estatisticas/m2_dataset/dataset_creator/buckets_stj_mlm_adaptativo/receita_manifesto.json) e [`FLUXO_TREINO.md`](../../experimentos/m3_dapt/dapt_bert/workspace/novos_experimentos/base_comum/dapt_bert/FLUXO_TREINO.md) |
| **Controle `BC-05` (`modelo_stj_desotimizado`):** hub `stjiris/...-legal-mlm`, vocab `29.794` (`334.428.258` params, `1.275,79 MB`), `888.301` textos (`1.938.635` pacotes / `102.033` val), `batch 1 × 16 = 16`, `lr = 5e-5` linear, `121.165` passos (`1` época), `146.510,45 s` (`40,70 h`), loss `20,32 → 4,3585`, `eval_loss = 0,2531`, `13,232 samples/s`, `1,807×10¹⁸` FLOs | Amostra estratificada pré-deduplicação, sem buckets | [`modelo_stj_desotimizado/protocolo.json`](../../estatisticas/m3_dapt/dapt_bert/modelo_stj_desotimizado/protocolo.json), [`modelo_stj_desotimizado/experiment_report.json`](../../estatisticas/m3_dapt/dapt_bert/modelo_stj_desotimizado/experiment_report.json) e [`05_dapt_mlm.py`](../../experimentos/m3_dapt/adaptacao/workspace/novos_experimentos/base_comum/adaptacao/05_dapt_mlm.py) |
| **Reuso em cascata como modelos fundação:** `modelo_stj` referenciado em **11 scripts** e `modelo_bert` / `modelo_stj_desotimizado` em **6 scripts** (TAPT, buckets NER/CLS/Seg, fine-tuning NER/CLS/Seg e resumo) | Tronco `novos_experimentos/` (M4 e M5) | [03_artefatos_fundacao_e_reuso_em_cascata.md](m3_dapt_fundacao/03_artefatos_fundacao_e_reuso_em_cascata.md), [`06_treinar_avaliar_ner_bioes.py`](../../experimentos/m5_ner/finetune/workspace/novos_experimentos/ner/finetune/06_treinar_avaliar_ner_bioes.py) e [`treinar_tapt_bert.py`](../../experimentos/m4_tapt/tapt_classificacao/workspace/novos_experimentos/classificacao/tapt/treinar_tapt_bert.py) |
| **`S5-nano` causal:** plano `LoRA bf16` + ReLoRA (`qlora_4bit=false`); passe abortado por falta de ganho e degradação, sem pasta em `resumo_experimentos/base_comum/` | DAPT causal descartado | [`treinar_dapt_s5_clm.py`](../../experimentos/m3_dapt/dapt_s5_clm/workspace/novos_experimentos/base_comum/dapt_s5_clm/treinar_dapt_s5_clm.py) e [relatorio.md](m3_dapt_fundacao/relatorio.md) |
| **Telemetria não aplicável ao M3 (`null`):** F1 de span, ECE/Brier, latência de inferência, `total_tflops_estimated` e kWh | `stage_2_finetuning` ausente no M3 | `relatorio.md (dapt_bert)` (a fonte ficou no repositório de laboratório) |

---

> **Documento original:** [`m3_dapt_fundacao/destaques.md`](m3_dapt_fundacao/destaques.md)

### M3 — Destaques

- BERTimbau-large e STJ-Iris, vocabulário estendido, buckets da massa deduplicada, duas épocas, perda de treino de cerca de 22 no passo 1 (cabeça nova) até cerca de 1,11–1,14 no fim. VRAM de pico 19,7 GiB.
- O STJ sem deduplicação e sem buckets é o BC-05, outra célula: 888.301 textos, vocabulário 29.794, uma época. A perda dele não se compara à dos dois balanceados.
- S5-nano: ReLoRA abortado, QLoRA sem ganho, subamostra causal deixada de lado. Sem curva neste depósito. O caminho passa a ser TAPT e fine-tuning.

---

> **Documento original:** [`m3_dapt_fundacao/01_arquitetura_dapt_mlm_e_inicializacao_embeddings.md`](m3_dapt_fundacao/01_arquitetura_dapt_mlm_e_inicializacao_embeddings.md)

### M3 — Desdobramento 1: Arquitetura do DAPT MLM, Inicialização pelos Subtokens e Atenção em Bloco 4D

Este documento detalha os mecanismos internos implementados em [`treinar_dapt_bert.py`](../../experimentos/m3_dapt/dapt_bert/workspace/novos_experimentos/base_comum/dapt_bert/treinar_dapt_bert.py) e [`nucleo.py`](../../experimentos/m3_dapt/dapt_bert/workspace/novos_experimentos/base_comum/dapt_bert/nucleo.py) para o pré-treino adaptativo de domínio (**DAPT**) sobre os *buckets* deduplicados e os vocabulários *cased* estendidos oriundos do [M2](m2_retokenizacao_dataset/relatorio.md), em contraste com o controle pré-deduplicação [`05_dapt_mlm.py`](../../experimentos/m3_dapt/adaptacao/workspace/novos_experimentos/base_comum/adaptacao/05_dapt_mlm.py) / [`mlm.py`](../../experimentos/m2_dataset/dataset_creator/workspace/novos_experimentos/base_comum/mlm.py) (`BC-05`).

---

#### 1. Conexão M2 → M3: Efeito Direto da Fertilidade nos Pacotes do DAPT

A redução de fertilidade lexical medida no [M2](m2_retokenizacao_dataset/01_retokenizacao_e_expansao_vocabulario.md) sobre `resumo_experimentos/base_comum/tokenizer/` produziu impacto mensurável diretamente na entrada tensorial do M3:

| Família | Vocabulário Base → Estendido | Fertilidade *Cased* (`1.042.000` docs) | Palavras / `512` tok | Janelas de Treino Geradas (M3) | Tokens Úteis em `2` Épocas (`relatorio_treino.json`) |
|---|---|---:|---:|---:|---:|
| **`STJ-IRIS` (`modelo_stj`)** | `29.794 → 67.212` (`+37.418`) | `2,0566 → 1,8305` (**`-10,99%`**) | `249,0 → 280,0` | **`1.407.677`** (`75.184` val) | **`1.364.973.226`** |
| **`BERTimbau-large` (`modelo_bert`)** | `29.794 → 67.030` (`+37.236`) | `2,0566 → 1,9008` (**`-7,58%`**) | `249,0 → 269,0` | **`1.454.774`** (`77.999` val) | **`1.410.620.510`** |
| **Ganho `STJ-IRIS` vs `BERTimbau-L`** | `+182` peças exclusivas *cased* | `-3,41 pp` mais compacto | `+11,0` pal./janela | **`-47.097` janelas (`-3,24%`)** | **`-45.647.284` tokens (`1.472` passos a menos)** |

Sobre a **mesma massa deduplicada**, o vocabulário estendido do `STJ-IRIS` exigiu **`47.097` janelas de treino a menos** (`21.995` passos/época contra `22.731` do `BERTimbau-large`), processando `~45,6 milhões` de subwords a menos nas 2 épocas com cobertura lexical superior por janela.

---

#### 2. Inicialização dos Subtokens de Origem e *Weight Tying* (`_aplicar_expansao`)

O estágio `vocab_stjiris` e `vocab_bertimbau_large` gravado no M2 continha pesos apenas do encoder base (`AutoModel` / `BertModel`), sem a cabeça de projeção MLM (`checkpoint_tem_cabeca_mlm: false`, `origem_pesos: encoder_bertmodel_cabeca_mlm_nova`). A preparação executada por [`_carregar_bert_mlm`](../../experimentos/m3_dapt/dapt_bert/workspace/novos_experimentos/base_comum/dapt_bert/treinar_dapt_bert.py#L241-L257) e [`_aplicar_expansao`](../../experimentos/m3_dapt/dapt_bert/workspace/novos_experimentos/base_comum/dapt_bert/treinar_dapt_bert.py#L260-L316) seguiu cinco etapas estritas:

1. **Preservação do Prefixo de IDs (`prefixo_de_ids_estavel = true`):** valida que todos os `29.794` índices originais ocupam exatamente as mesmas posições no vocabulário expandido (`tokens_conhecidos_realinhados = 0`), garantindo compatibilidade bit-a-bit com os pesos pré-treinados originais do encoder.
2. **Redimensionamento sem Sobrescrita Espúria (`_resize_embeddings`):** expande a matriz de entrada para `67.212` ou `67.030` linhas passando `mean_resizing=False`, evitando recálculo descartável antes da inicialização informada.
3. **Inicialização pela Média dos Subtokens de Origem ([`vetor_token_novo`](../../experimentos/m3_dapt/dapt_bert/workspace/novos_experimentos/base_comum/dapt_bert/nucleo.py#L243-L264)):** cada novo token $t$ acrescentado é re-tokenizado pelo tokenizador base original (`stj_iris/original` ou `bertimbau_large/original`, ignorando `unk_token`).
   - Quando $S_{\text{base}}(t) \neq \emptyset$ (caso majoritário): $\mathbf{e}_{\text{novo}}(t) = \frac{1}{|S_{\text{base}}(t)|} \sum_{s \in S_{\text{base}}(t)} \mathbf{e}_{\text{base}}(s)$ (Tai et al., 2020; Hewitt, 2021; Minixhofer et al., 2022).
   - Quando $S_{\text{base}}(t) = \emptyset$: inicializa pela média global da matriz base acrescida de ruído gaussiano regulador $\mathcal{N}(0, (\sigma_{\text{frac}} \cdot \text{std}(\mathbf{E}_{\text{base}}))^2)$, com `SIGMA_RUIDO = 0,01`.
4. **Contagens Auditadas nas Receitas Oficiais (`receita_treino.json`):**
   - **`modelo_stj` (`67.212` linhas):** **`37.402`** tokens por média de subtokens + **`16`** por média global com ruído ($\sigma = 0,01$).
   - **`modelo_bert` (`67.030` linhas):** **`37.220`** tokens por média de subtokens + **`16`** por média global com ruído ($\sigma = 0,01$).
5. **Amarração de Pesos (`tie_weights`), Bias Zero e `mult_embeddings = 1,0`:** o viés de saída `cls.predictions.bias` nos novos índices é zerado (`vies.bias[indice] = 0`) e [`modelo.tie_weights()`](../../experimentos/m3_dapt/dapt_bert/workspace/novos_experimentos/base_comum/dapt_bert/treinar_dapt_bert.py#L307-L308) amarra os pesos de saída do MLM diretamente à matriz de embeddings de entrada. O multiplicador de taxa dos embeddings permanece em **`1,0`** (`lr_embeddings = 2,5e-5`), impedindo perturbação excessiva sobre os `29.794` vetores originais já convergidos.

> **Explicação do pico no Passo 1 (`loss = 22,02` / `22,70`):** como a projeção intermediária e o decodificador da cabeça `BertForMaskedLM` (`cls.predictions.transform` + `cls.predictions.bias`) nascem aleatórios quando `checkpoint_tem_cabeca_mlm = false`, o passo 1 reflete apenas a cabeça MLM recém-nascida diante de `~67k` classes (a entropia inicial $\approx \ln(67.212) \approx 11,1$ multiplicada por `accum = 2` resulta em $\approx 22,2$). Já no fim do *warmup* (passo `1.000`), a `loss` colapsa para **`3,46` (`modelo_stj`)** e **`3,43` (`modelo_bert`)**.

---

#### 3. MLM Dinâmico com Máscara de 15%, *Whole-Word Masking* e Atenção em Bloco 4D

O [`CollatorMlBlocos`](../../experimentos/m3_dapt/dapt_bert/workspace/novos_experimentos/base_comum/dapt_bert/treinar_dapt_bert.py#L120-L239) executa três otimizações simultâneas sobre os *buckets* `np.memmap`:

```mermaid
flowchart LR
    SHARD["Shard Bucket (.bin + .len + .spans)"] --> WWM["grupos_palavra: agrupa subwords ## intra-span"]
    WWM --> DYN["Mascara Dinamica 15% por Epoca (semente_lote 32-bit)"]
    DYN --> R8010["Regra 80% [MASK] / 10% aleatorio / 10% original (labels = -100 fora)"]
    SHARD --> BLK["mascara_blocos_e_posicoes: Matriz [L, L] por documento (.spans)"]
    R8010 --> BATCH["Lote GPU: input_ids, attention_mask (4D bool), position_ids, labels"]
    BLK --> BATCH
```

1. **Máscara Dinâmica de `15%` por Época (`Liu et al., 2019` — RoBERTa):** em [`semente_lote`](../../experimentos/m3_dapt/dapt_bert/workspace/novos_experimentos/base_comum/dapt_bert/nucleo.py#L293-L303), uma mistura hash 32-bit de `(semente, worker, epoca, chamadas)` alimenta o gerador NumPy por lote. Mesmo usando `dataloader_persistent_workers=True`, os workers leem o relógio compartilhado `epoca = mp.Value("i", 0)` atualizado pelo callback `_SincronizaEpoca`, garantindo que a Época 2 sorteie máscaras totalmente inéditas em relação à Época 1.
2. ***Whole-Word Masking* (`grupos_palavra`):** verifica `continua[tok]` para subpalavras WordPiece prefixadas por `##`, mascarando palavras jurídicas inteiras (ex.: `previdenci` + `##aria`) sem nunca cruzar fronteiras de documentos empacotados (`spans`), seguindo a proporção clássica **80% `[MASK]` / 10% token aleatório do vocabulário / 10% inalterado** (`prob_mascara = 0,15`).
3. **Empacotamento `hibrido_equilibrado` (`receita_manifesto.json` + `_motor_buckets_dataset.py`):** ao contrário do que se costuma assumir como `full_sentences` puro, ambos os DAPTs balanceados ([`buckets_stj_mlm_adaptativo/receita_manifesto.json`](../../estatisticas/m2_dataset/dataset_creator/buckets_stj_mlm_adaptativo/receita_manifesto.json#L51) e [`buckets_bert_mlm_adaptativo/receita_manifesto.json`](../../estatisticas/m2_dataset/dataset_creator/buckets_bert_mlm_adaptativo/receita_manifesto.json#L51)) usaram **`packing = "hibrido_equilibrado"`** (`tolerancia_sobra = 0,15`, `stride = 64`, `tolerancia_spillover = 0,03`, `min_spillover_tokens = 16`). O cursor olha estritamente o próximo documento da fila (`pendentes[0]`, preservando 100% a ordem FIFO do bucket):
   - Se o documento cabe inteiro na janela restante (`<= 511` tokens úteis de miolo + `[CLS]` e até `24` documentos), entra completo e registra seus limites em `.spans`;
   - Se não cabe (ou a sobra cai abaixo de `15%`), a janela fecha com `[PAD]` sem cortar o documento no meio e sem deixar um documento posterior "furar a fila";
   - Apenas peças longas (`> 512` tokens, como sentenças e acórdãos) são fatiadas com `stride = 64` e descarte de *spillover* residual (`< 3%` ou `< 16` tokens).

| Modo de *Packing* | Mistura múltiplos docs curtos na janela? | Corta doc curto/médio entre janelas? | Preserva ordem FIFO do bucket? | Tratamento de docs `> 512` tok | Onde foi usado |
|---|---|---|---|---|---|
| **`doc_sentences`** | Não (desperdiça GPU com `[PAD]`) | Não | Sim | `stride = 64` | NER BIOES, `S5-nano` (`DeltaNet`) |
| **`full_sentences`** | Sim | **Sim** (doc continua na janela seguinte) | Sim | Contínuo (sem `stride`) | Controle `BC-05` ([`mlm.py`](../../experimentos/m2_dataset/dataset_creator/workspace/novos_experimentos/base_comum/mlm.py)) |
| **`hibrido_equilibrado`** | **Sim** (isolado via `.spans` 4D) | **Não** (fecha janela com `[PAD]`) | **Sim (100% estrito)** | **`stride = 64` + filtro *spillover*** | **`modelo_stj` e `modelo_bert`** |

4. **Máscara de Atenção em Bloco 4D Booleana (`[B, 1, L, L]` — inspirada no *MosaicBERT* e em *Krell et al., 2021*):**
   - No Transformer, os scores de atenção $QK^\top / \sqrt{d_k}$ possuem 4 dimensões: `[Batch, Heads, Query_Len, Key_Len]`. Enquanto a máscara 2D tradicional (`[B, L]`) só separa tokens reais de `[PAD]` — deixando um Despacho do processo A enxergar o réu de uma Certidão do processo B dentro da mesma janela empacotada (**contaminação cruzada**) —, a **máscara 4D em bloco diagonal (`[B, 1, L, L]`)** herdada do **MosaicBERT (Portes et al., NeurIPS 2023)** e de **Krell et al. (2021)** isola quadrados disjuntos na diagonal da matriz `512 × 512`, fazendo *broadcast* pela dimensão `1` para todas as `16` cabeças do `BERT-large`:
     ```text
                    Doc A (0..149)  Doc B (150..319)  Doc C (320..449)  [PAD] (450..511)
     Doc A (0..149)    [ 1 1 1 ]        0 0 0             0 0 0             0 0 0
     Doc B (150..319)    0 0 0        [ 1 1 1 ]           0 0 0             0 0 0
     Doc C (320..449)    0 0 0          0 0 0           [ 1 1 1 ]           0 0 0
     [PAD] (450..511)    0 0 0          0 0 0             0 0 0             0 0 0
     ```
   - Em [`mascara_blocos_e_posicoes`](../../experimentos/m3_dapt/dapt_bert/workspace/novos_experimentos/base_comum/dapt_bert/nucleo.py#L217-L240), cada bloco `(a, b)` de `.spans` preenche `mascara[a:b, a:b] = 1.0` mantendo posições absolutas contínuas `0..L-1` (sem injetar `[CLS]` intermediários). Em [`_mascara_atencao`](../../experimentos/m3_dapt/dapt_bert/workspace/novos_experimentos/base_comum/dapt_bert/treinar_dapt_bert.py#L226-L238), o lote é convertido para `torch.tensor(pilha > 0, dtype=torch.bool).unsqueeze(1)` (**`[B, 1, L, L]` `bool`**) porque no `transformers >= 5` matrizes 3D em `float` disparam `bitwise_and_cuda` e falham na GPU, enquanto 4D `bool` entra direto no núcleo SDPA sem cópia extra.

---

#### 4. Hiperparâmetros Compilados, Ordenação sem *Shuffle* na Época 1 e Resiliência Operacional

Em [`compilar_hiperparametros`](../../experimentos/m3_dapt/dapt_bert/workspace/novos_experimentos/base_comum/dapt_bert/nucleo.py#L347-L445):

- **Escalonamento de Taxa pelo Lote Efetivo:** para `BERT-large` (`hidden_size = 1024`), o referencial é **`2,5e-5`** em `batch_efetivo = 64` (escalando por $\sqrt{B/64}$ até teto `4e-5`). Ambos os modelos balanceados rodaram com **`batch = 32`, `accum = 2` (`batch_efetivo = 64`)**, **`warmup_steps = 1.000`**, **`lr_scheduler_type = "cosine"`** até `0,0`, **`weight_decay = 0,01`**, **`max_grad_norm = 1,0`**, **`bf16 = True`**, **`TF32` ativo**, **`adamw_torch_fused`** e **`gradient_checkpointing` (`use_reentrant=False`)**.
- **Desligamento Deliberado do *Shuffle* na Época 1 (`AmostradorEpocas` + `indices_epoca`):**
  - Para impedir que o `Trainer` do HuggingFace embaralhasse aleatoriamente os dados e destruísse a ordem curricular criada no M2, [`_Treinador._get_train_sampler`](../../experimentos/m3_dapt/dapt_bert/workspace/novos_experimentos/base_comum/dapt_bert/treinar_dapt_bert.py#L796-L800) substituiu o amostrador padrão pelo [`AmostradorEpocas`](../../experimentos/m3_dapt/dapt_bert/workspace/novos_experimentos/base_comum/dapt_bert/treinar_dapt_bert.py#L784-L795) apoiado em [`indices_epoca`](../../experimentos/m3_dapt/dapt_bert/workspace/novos_experimentos/base_comum/dapt_bert/nucleo.py#L172-L185).
  - **Época 1 — SEM *shuffle* (`epoca == 0` → `list(range(n))`):** a GPU percorre sequencialmente `bucket_000` completo → `bucket_001` → ... → `bucket_007`, respeitando integralmente o aquecimento curricular, o contraste informacional e a fila FIFO do `hibrido_equilibrado`.
  - **Época 2 — *shuffle* global reprodutível (`mistura_apos_primeira_epoca: true`):** a partir da 2ª passagem, `random.Random(seed + epoca).shuffle(ordem)` embaralha as janelas para evitar repetir o mesmo percurso curricular e prevenir esquecimento do início do corpus (**Gururangan et al., ACL 2020**; manter `--sem-mistura` desligaria também o embaralhamento da Época 2).
- **Resiliência e Rastreabilidade:** bloqueio explícito em `Demiurgo-dev` (`6 GB`, permitindo apenas `--conferir`), checkpoints atômicos a cada `500` passos (`save_total_limit = 2`), captura segura de `SIGTERM`/`SIGINT` preservando `SIGHUP` sob `nohup` e validação integral posterior via `python3 -m telemetria validar` (`relatorio.md` (a fonte ficou no repositório de laboratório)).

---

> **Documento original:** [`m3_dapt_fundacao/02_comparativo_modelos_dinamica_2_epocas_e_efetividade.md`](m3_dapt_fundacao/02_comparativo_modelos_dinamica_2_epocas_e_efetividade.md)

### M3 — Desdobramento 2: Comparativo dos Modelos DAPT, Dinâmica das 2 Épocas e Análise de Efetividade

Este documento consolida a telemetria comparativa dos três checkpoints gravados em [`resumo_experimentos/base_comum/dapt_bert/`](../../estatisticas/m3_dapt/dapt_bert/modelo_stj/relatorio_treino.md) (`modelo_stj`, `modelo_bert` e o controle `modelo_stj_desotimizado` / `BC-05`), analisando a aceleração de tempo de treino por época (`40,7 h` → `~10,1–10,5 h`), a compatibilização de escalas entre `train_loss` e `eval_loss`, a dinâmica quartil a quartil da 1ª para a 2ª época e a efetividade matemática do pré-treino antes dos estágios M4 e M5.

---

#### 1. Matriz Comparativa Completa dos Três Modelos DAPT

Todos os números abaixo foram reconstruídos e validados por `python3 -m telemetria validar` (relatorio.md (a fonte ficou no repositório de laboratório)) a partir de `experiment_report.json`, `trainer_state.json`, `receita_treino.json` e `relatorio_treino.json`:

| Dimensão Auditada | `modelo_stj` (`dapt_bert_modelo_stj`) | `modelo_bert` (`dapt_bert_modelo_bert`) | `modelo_stj_desotimizado` (`BC-05`) |
|---|---|---|---|
| **Modelo Base / Origem** | `STJ-IRIS large` estendido (`BertModel` + cabeça MLM nova) | `BERTimbau large` estendido (`BertModel` + cabeça MLM nova) | `stjiris/...-legal-mlm` do hub (cabeça MLM pré-existente) |
| **Vocabulário (`vocab_size`)** | **`67.212`** (`+37.418` peças *cased*) | **`67.030`** (`+37.236` peças *cased*) | `29.794` (original) |
| **Parâmetros (`100%` treináveis)** | `372.781.708` (`1.422,09 MB`) | `372.595.158` (`1.421,38 MB`) | `334.428.258` (`1.275,79 MB`) |
| **Massa e Empacotamento** | Corpus deduplicado (`455.953`) em **8 buckets** + `.spans` 4D | Corpus deduplicado (`455.953`) em **8 buckets** + `.spans` 4D | `amostra_estratificada` (`888.301` docs pré-dedup), sem buckets |
| **Janelas (Treino / Validação)** | **`1.407.677`** / `75.184` | `1.454.774` / `77.999` | `1.938.635` / `102.033` |
| **Épocas / Passos Totais** | **`2,0`** épocas / **`43.990`** passos | **`2,0`** épocas / **`45.462`** passos | `1,0` época / `121.165` passos |
| **Lote (`batch × accum = efetivo`)** | `32 × 2 = 64` | `32 × 2 = 64` | `1 × 16 = 16` |
| **Taxa de Pico / Scheduler** | `2,5e-5` / `cosine` (`warmup=1.000`, `wd=0,01`) | `2,5e-5` / `cosine` (`warmup=1.000`, `wd=0,01`) | `5,0e-5` / `linear` (`warmup=7.269`, `wd=0,0`) |
| **Tempo Total (`wall time`)** | **`72.804,46 s` (`20,22 h`)** | **`75.420,58 s` (`20,95 h`)** | **`146.510,45 s` (`40,70 h`)** |
| **Tempo Médio por Época** | **`~10,11 h / época`** | **`~10,48 h / época`** | **`40,70 h / época`** |
| **Vazão e Hardware** | `18.747,54 tok/s` (`19,774 GiB` VRAM) | `18.702,45 tok/s` (`19,730 GiB` VRAM) | `13,232 samples/s` (VRAM `null`) |
| **Tokens Úteis Processados** | `1.364.973.226` (2 ép.; `≤0,721B/ép.`) | `1.410.620.510` (2 ép.; `≤0,745B/ép.`) | `null` (`total_flos = 1,807×10¹⁸`) |
| **FLOs Totais (`trainer_state`)** | `2,624 × 10¹⁸` | `2,712 × 10¹⁸` | `1,807 × 10¹⁸` |
| **Época 1 (`eval_loss` / `PPL`, `trainer_state`)** | `0,5579` / `1,7470` (passo `21.995`) | `0,5361` / `1,7093` (passo `22.731`) | `0,2531` / `null` (passo `121.165`) |
| **Época 2 (`eval_loss` / `PPL`, `relatorio_treino`)** | **`0,5133` / `1,6708`** (passo `43.990`; `472,24 s`) | **`0,4940` / `1,6389`** (passo `45.462`; `487,24 s`) | *(não executada)* |
| **Loss Final de Treino (logada)** | `1,1391` (`~0,5696` / micro-batch) | `1,1102` (`~0,5551` / micro-batch) | `4,3585` (`~0,2724` / micro-batch) |

*(Diferença de `~38,3M` parâmetros nos dois balanceados decorre exatamente das `+37.418` e `+37.236` linhas na matriz de embeddings de dimensão `1.024` amarrada à cabeça MLM).*

---

#### 2. Ganho de Tempo de Parede por Época Entre Regimes Distintos (`40,7 h` → `~10,1–10,5 h/época`)

Na prática operacional do laboratório (referida coloquialmente como *"~48 h no DAPT total contra ~12 h por época no deduplicado"*), os cronômetros exatos registrados em `experiment_report.json` revelam uma **razão de tempo de parede de `3,9×` a `4,0×` por época** entre dois regimes experimentais distintos (portanto, não se trata de ablação isolada de uma única técnica, nem de equivalência direta de perda):

- **`modelo_stj_desotimizado` (`BC-05`):** consumiu **`40,70 h` (`146.510,45 s`)** em host dedicado distinto para percorrer apenas **`1` época** de `888.301` documentos não deduplicados (`1.938.635` pacotes, `batch=1`, `accum=16`, `121.165` passos de gradiente, vocabulário `29.794` e cabeça MLM pré-existente).
- **`modelo_stj` e `modelo_bert`:** percorreram **`2` épocas inteiras** em **`20,22 h`** (`10,11 h/época`) e **`20,95 h`** (`10,48 h/época`) — ou seja, **duas passagens completas em metade do tempo de parede de uma única passagem do controle**, combinando quatro fatores empilhados de M2 + M3 (sem ablação isolada entre si):
  1. **Deduplicação `Drain + TF-IDF`:** eliminou `~56%` de redundância antes da GPU, elevando o `IEOT` para `0,7242`.
  2. **Expansão *cased* do vocabulário:** reduziu em mais `47.097` janelas (`modelo_stj` vs `modelo_bert`) e liberou espaço real por janela (`249 → 280` palavras).
  3. **Shards `np.memmap` + máscara 4D booleana + `adamw_torch_fused`:** zerou o overhead de *parsing*/tokenização em CPU mantendo `18,7k tokens úteis/s` constantes dentro de `~19,8 GiB` de VRAM.
  4. **Lote efetivo `64` (`32 × 2`):** reduziu os passos por época de `121.165` para `21.995`–`22.731`.

---

#### 3. Esclarecimento Metodológico: Escala de `train_loss`, `eval_loss` e Por Que `0,253` Não Se Compara Diretamente

Ao inspecionar as curvas do HuggingFace `Trainer`, dois cuidados evitam conclusões equivocadas:

1. **Multiplicador de `gradient_accumulation_steps` na `train_loss`:** no logging do `Trainer`, a perda acumulada ao longo da janela é somada pelos micro-lotes antes de reportar. Normalizando pelo `accum` respectivo:
   - `modelo_stj` (`accum = 2`): `1,1391 / 2 = 0,5696` (muito próxima de `eval_loss = 0,5133`).
   - `modelo_bert` (`accum = 2`): `1,1102 / 2 = 0,5551` (muito próxima de `eval_loss = 0,4940`).
   - `modelo_stj_desotimizado` (`accum = 16`): `4,3585 / 16 = 0,2724` (coerente com `eval_loss = 0,2531`).
2. **Incomparabilidade intrínseca de `0,253` vs `0,494`/`0,513`:** como registrado em [relatorio.md](m3_dapt_fundacao/relatorio.md) e relatorio.md (dapt_bert) (a fonte ficou no repositório de laboratório), a `eval_loss` de MLM mede entropia cruzada em condições distintas entre si:
   - O desotimizado parte de cabeça MLM já treinada no STJ, prediz sobre **apenas `29.794` classes** de vocabulário (`2,25×` menor) e avalia validação extraída de **`888.301` textos sem deduplicação** (repleta de minutas cartorárias idênticas e fáceis de prever).
   - Os balanceados avaliam cabeça MLM recém-criada (`checkpoint_tem_cabeca_mlm = false`) sobre **mais de `67.000` classes**, em textos **deduplicados (`Guiraud = 9,74`)** com densidade informacional muito mais alta e validação também deduplicada. A efetividade real entre eles só pode ser julgada *downstream* em M5: no teste cego de **NER** (`n = 28.012`) e **Segmentação** (`n = 25.002`), `ner_stjiris` e `seg_stjiris` **empatam estatisticamente no teto de qualidade** com os controles `29,8k` (`ner_stjiris`: `Strict Macro = 0,9526` vs. `0,9528` desotimizado e `f1_cauda = 0,9486` vs. `0,9506`, superando na fatia deduplicada `0,9788` vs. `0,9776`; `seg_stjiris`: McNemar `p = 0,2912`), reduzindo o tempo de treino em **`-8,77%` a `-9,63%`** ([comparativo NER](comparativos/comparacao_sondagem_zero_shot_finetuning.md)); na **Classificação** sob orçamento fixo de `512` tokens, `stjiris_tapt` converte a adaptação em ganho qualitativo real (`+0,64 pp` global e `+5,15 pp` em peças `>512` tokens).

---

#### 4. Dinâmica de Convergência nas 2 Épocas (Análise por Quartil de Passos e `grad_norm`)

A evolução de `relatorio_treino.json` por quartis pós-*warmup* (`step >= 1.000`) permite auditar diretamente se a **2ª época trouxe ganho real ou risco de *overfitting***:

| Fase / Quartil | `modelo_stj` (Passos) | `modelo_stj` Loss Média (`grad_norm`) | `modelo_bert` (Passos) | `modelo_bert` Loss Média (`grad_norm`) |
|---|---|---|---|---|
| **Passo 1 (Cabeça nova)** | `1` | `22,0156` (`33,78`) | `1` | `22,6962` (`43,17`) |
| **Fim do *Warmup*** | `1.000` | `3,4644` | `1.000` | `3,4340` |
| **Época 1 — Q1** | `1.000..6.200` | `2,1216` (`3,38`) | `1.000..6.350` | `2,0581` (`4,87`) |
| **Época 1 — Q2** | `6.250..11.450` | `1,5621` (`11,75` — pico local transiente) | `6.400..11.750` | `1,5071` (`3,12`) |
| **Época 1 — Q3** | `11.500..16.700` | `1,3597` (`2,82`) | `11.800..17.150` | `1,3123` (`2,80`) |
| **Época 1 — Q4** | `16.750..21.950` | **`1,2568`** (`2,68`) | `17.200..22.700` | **`1,2144`** (`2,66`) |
| **Validação Fim Época 1 (`trainer_state.json`)** | `21.995` | **`eval_loss = 0,5579` \| `PPL = 1,7470`** | `22.731` | **`eval_loss = 0,5361` \| `PPL = 1,7093`** |
| **Época 2 — Q1** *(início mistura)* | `22.000..27.450` | `1,1804` (`2,61`) | `22.750..28.350` | `1,1418` (`2,67`) |
| **Época 2 — Q2** | `27.500..32.950` | `1,1437` (`2,64`) | `28.400..34.000` | `1,1016` (`2,56`) |
| **Época 2 — Q3** | `33.000..38.450` | `1,1200` (`2,65`) | `34.050..39.650` | `1,0794` (`2,62`) |
| **Época 2 — Q4** | `38.500..43.950` | **`1,1128`** (`2,61` — mínimo `1,0775`) | `39.700..45.450` | **`1,0741`** (`2,70` — mínimo `1,0376`) |
| **Validação Fim Época 2 (`relatorio_treino.json`)** | `43.990` | **`eval_loss = 0,5133` (`-8,00%`) \| `PPL = 1,6708` (`-4,36%`)** | `45.462` | **`eval_loss = 0,4940` (`-7,85%`) \| `PPL = 1,6389` (`-4,12%`)** |

##### Diagnóstico de Efetividade das 2 Épocas

Os dados confirmam **efetividade completa e ponto ótimo de parada em `2` épocas**:

1. **Absorção imediata dos `~37,4k` tokens novos:** a queda de `22,02 → 3,46` durante os primeiros `1.000` passos (com `grad_norm` assentando em `~2,6–2,8` logo após o Q2 da Época 1) comprova que a **inicialização pela média dos subtokens** eliminou o choque prolongado de gradiente mesmo com uma cabeça MLM inteiramente nova.
2. **A 2ª época com embaralhamento global foi produtiva e sem *overfitting*:**
   - Entre o fim da Época 1 (`trainer_state.json`) e o fim da Época 2 (`relatorio_treino.json`), a `eval_loss` em validação **caiu `-8,00%` no `modelo_stj`** (`0,5579 → 0,5133`, `PPL 1,7470 → 1,6708`) e **`-7,85%` no `modelo_bert`** (`0,5361 → 0,4940`, `PPL 1,7093 → 1,6389`).
   - A perda média trimestral de treino continuou caindo monotonicamente ao longo de todos os 4 quartis da Época 2, com **`grad_norm` virtualmente invariante (`2,61–2,65` e `2,56–2,70`)** — sinal clássico de estabilização limpa no decaimento cosseno.
3. **Justificativa empírica para parar em 2 épocas:** a taxa marginal de melhoria da **perda média de treino (`train_loss`)** desacelerou exatamente em `Q3 → Q4` da Época 2 para **`-0,64%` (`1,1200 → 1,1128`, `modelo_stj`)** e **`-0,49%` (`1,0794 → 1,0741`, `modelo_bert`)** (não há avaliações intermediárias de validação por quartil no log) com a *learning rate* tendendo a zero (`5,6×10⁻¹¹` e `5,3×10⁻¹²`), alinhando-se ao regime recomendado por **Muennighoff et al. (NeurIPS 2023)** (máximo retorno com 1–4 passagens em corpus adaptado antes da saturação). Rodar 1 época teria perdido a segunda passagem embaralhada; rodar 3 ou 4 épocas teria ganho marginal desprezível com risco de memorização.

---

#### 5. Registro do DAPT Causal (`S5-nano` / `dapt_s5_clm/`)

O plano de pré-treino causal para o modelo de estado seletivo `maritaca-ai/S5-nano` está implementado em [`novos_experimentos/base_comum/dapt_s5_clm/treinar_dapt_s5_clm.py`](../../experimentos/m3_dapt/dapt_s5_clm/workspace/novos_experimentos/base_comum/dapt_s5_clm/treinar_dapt_s5_clm.py) e [`nucleo.py`](../../experimentos/m3_dapt/dapt_s5_clm/workspace/novos_experimentos/base_comum/dapt_s5_clm/nucleo.py) (`LoRA bf16` com merges periódicos de ReLoRA e `qlora_4bit: false`, exigindo `doc_sentences` porque o módulo DeltaNet não reseta estado oculto com máscara de atenção). Contudo, os ensaios registraram que:
- ReLoRA (mesmo consumindo `~40 GB` de VRAM) não convergiu para perda útil e degradou o modelo base;
- QLoRA mostrou igual ineficiência para pré-treino contínuo; e
- Alterar a distribuição de pré-treino por subamostragem desalinhava a curadoria prévia da Maritaca AI no `S5-nano`.

Por decisão documentada em [relatorio.md](m3_dapt_fundacao/relatorio.md) e [status.md](m3_dapt_fundacao/status.md), não existem pesos nem curvas em `resumo_experimentos/base_comum/dapt_s5_clm/`, e o `S5-nano` seguiu diretamente para os testes de TAPT e *fine-tuning* sem estágio DAPT intermediário.

---

> **Documento original:** [`m3_dapt_fundacao/03_artefatos_fundacao_e_reuso_em_cascata.md`](m3_dapt_fundacao/03_artefatos_fundacao_e_reuso_em_cascata.md)

### M3 — Desdobramento 3: Modelos Fundação Jurídicos, Salvamento por Fase e Reuso em Cascata

Este documento detalha o padrão arquitetural de **salvamento por fase com modelos fundação auto-contidos** (*Phase-Checkpoint Foundation Pipeline*) adotado em [`resumo_experimentos/base_comum/dapt_bert/`](../../estatisticas/m3_dapt/dapt_bert/modelo_stj/receita_treino.json) e mapeia todos os ramos downstream em M4 e M5 que reaproveitam `modelo_stj`, `modelo_bert` e o controle `modelo_stj_desotimizado` diretamente pelo diretório em disco.

---

#### 1. Estratégia de Modelos Fundação por Fase (*Model Registry* em Disco)

Em contraste com ajustes por adaptador isolado (LoRA), os modelos balanceados do M3 executaram **pré-treino integral sobre 100% dos parâmetros** (`trainable_parameters = total_parameters`: `372.781.708` em `modelo_stj` e `372.595.158` em `modelo_bert`), gravando em [`--saida`](../../experimentos/m3_dapt/dapt_bert/workspace/novos_experimentos/base_comum/dapt_bert/treinar_dapt_bert.py#L922-L934) todos os encoders das 24 camadas *Transformer*, a matriz expandida de embeddings e o tokenizador final no mesmo pacote auto-contido.

Conforme [00_protocolo.md](00_protocolo.md), cada pasta de modelo fundação cumpre o contrato de *Model Registry* físico para os marcos seguintes:

| Artefato na Pasta do Modelo (`resumo_experimentos/base_comum/dapt_bert/`) | `modelo_stj/` | `modelo_bert/` | `modelo_stj_desotimizado/` | Papel Arquitetural |
|---|---|---|---|---|
| `model.safetensors` | `1.422,09 MB` | `1.421,38 MB` | `1.275,79 MB` | Pesos completos das 24 camadas + embeddings + cabeça MLM |
| `config.json` | ✅ (`vocab=67.212`) | ✅ (`vocab=67.030`) | ✅ (`vocab=29.794`) | Arquitetura `BertForMaskedLM`, `hidden_size=1024`, `max_pos=512` |
| `tokenizer.json` + `tokenizer_config.json` | ✅ (`7,24 MB`) | ✅ (`7,21 MB`) | ✅ (`662 KB`) | Vocabulário exato pareado aos pesos (`do_lower_case=False`) |
| `receita_treino.json` | ✅ (`concluido: true`) | ✅ (`concluido: true`) | ❌ *(usa `protocolo.json`)* | Contrato de linhagem: tokens novos, LR, janelas e métricas |
| `experiment_report.json` | ✅ | ✅ | ✅ | Esquema padronizado validado por `python3 -m telemetria validar` |
| `relatorio_treino.{json,md}` + `curvas_treino.{csv,jsonl,png}` | ✅ | ✅ | ❌ | Séries passo a passo (`loss`, `lr`, `grad_norm`), AUC e PPL |
| `trainer_state.json` + `training_args.bin` | ✅ | ✅ | ✅ | Auditoria original do HuggingFace `Trainer` |

---

#### 2. Reuso em Cascata (`M2 → M3 DAPT → M4 TAPT → M5 Fine-Tuning`)

Seguindo o paradigma **DAPT → TAPT → Fine-Tuning** (**Gururangan et al., ACL 2020**), o investimento de ~`20,2–21,0 h` no M3 é **pago uma única vez por família** e funciona como tronco comum tanto para geração de *buckets* específicos por tarefa (`dataset_creator_bert_{ner,cls}`, `02_gerar_buckets_segmentacao.py`) quanto para TAPTs especializados (M4) e ajustes supervisionados multi-tarefa (M5):

```mermaid
flowchart LR
    BASE["Checkpoints Base: STJ-IRIS e BERTimbau-large (29.794)"] --> M2V["M2 Vocabularios Cased (67.212 / 67.030)"]
    M2B["M2 Buckets Deduplicados (455.953 / 8 buckets)"] --> M3["M3 DAPT Fundacao (2 epocas, ~20h cada)"]
    M2V --> M3
    M3 --> F1["modelo_stj (372,78M / PPL 1,671)"]
    M3 --> F2["modelo_bert (372,60M / PPL 1,639)"]
    CTRL["BC-05 Pre-Dedup (888k / 40,7h / 29.794)"] --> F3["modelo_stj_desotimizado (334,43M)"]
    F1 --> M4["M4 TAPT Classificacao (workspace_tapt_l40 / modelo_tapt_stj)"]
    F1 --> M5NER["M5 NER BIOES (ner_stjiris)"]
    F1 --> M5SEG["M5 Segmentacao 3-Estados (Viterbi)"]
    F1 --> M5RES["M5 Destilacao de Resumo"]
    F2 --> M5NER
    F2 --> M5CLS["M5 Classificacao 60 Classes"]
    F2 --> M5SEG
    M4 --> M5CLS
    F3 -. "Controle de ablacao" .-> M5NER
    F3 -. "Controle de ablacao" .-> M5CLS
    F3 -. "Controle de ablacao" .-> M5SEG
```

##### Rastreabilidade Direta nos Scripts Downstream (`novos_experimentos/`)

Uma varredura estática sobre `novos_experimentos/` confirma que os diretórios de M3 são consumidos diretamente como presets em **11 scripts downstream** para `modelo_stj` e **6 scripts** para `modelo_bert` e `modelo_stj_desotimizado`:

| Marco Consumidor | Tarefa / Papel | Script Consumidor Verificado | Modelos Fundação Consumidos |
|---|---|---|---|
| **M2/M5 (Empacotamento)** | Gerador de *buckets* NER BIOES (`stride=64`) | [`dataset_creator_bert_ner.py`](../../experimentos/m2_dataset/dataset_creator/workspace/novos_experimentos/base_comum/dataset_creator/dataset_creator_bert_ner.py) | `modelo_stj`, `modelo_bert`, `modelo_stj_desotimizado` |
| **M2/M5 (Empacotamento)** | Gerador de *buckets* Classificação (`4` *schedules* `.npy`) | [`dataset_creator_bert_cls.py`](../../experimentos/m2_dataset/dataset_creator/workspace/novos_experimentos/base_comum/dataset_creator/dataset_creator_bert_cls.py) | `modelo_tapt_stj` *(filho do M3)*, `modelo_bert`, `modelo_stj_desotimizado` |
| **M2/M5 (Empacotamento)** | Gerador de *buckets* Segmentação (`0 → 1 → 2` chars) | [`02_gerar_buckets_segmentacao.py`](../../experimentos/m5_segmentacao/dataset_cnj20/workspace/novos_experimentos/segmentacao/dataset_segmentacao_cnj20/02_gerar_buckets_segmentacao.py) | `modelo_stj`, `modelo_bert`, `modelo_stj_desotimizado` |
| **M4 (TAPT Especializado)** | Continual MLM no domínio específico de classificação | [`montar_workspace_tapt.py`](../../experimentos/m4_tapt/tapt_classificacao/workspace/novos_experimentos/classificacao/tapt/montar_workspace_tapt.py), [`treinar_tapt_bert.py`](../../experimentos/m4_tapt/tapt_classificacao/workspace/novos_experimentos/classificacao/tapt/treinar_tapt_bert.py), [`smoke_tapt_5060.py`](../../experimentos/m4_tapt/tapt_classificacao/workspace/novos_experimentos/classificacao/tapt/smoke_tapt_5060.py) | `modelo_stj` *(pai de `modelo_tapt_stj`)* |
| **M5 (Fine-Tuning NER)** | Extração BIOES `11` classes | [`06_treinar_avaliar_ner_bioes.py`](../../experimentos/m5_ner/finetune/workspace/novos_experimentos/ner/finetune/06_treinar_avaliar_ner_bioes.py) | `modelo_stj`, `modelo_bert`, `modelo_stj_desotimizado` |
| **M5 (Fine-Tuning CLS)** | Classificação de tipos finos (`60` classes) | [`02_treinar_avaliar_cls_tipo_fino.py`](../../experimentos/m5_classificacao/tipo_fino/workspace/novos_experimentos/classificacao/tipo_fino/02_treinar_avaliar_cls_tipo_fino.py), [`perfil_etiquetas_finetuning.py`](../../experimentos/m5_classificacao/tipo_fino/workspace/novos_experimentos/classificacao/tipo_fino/perfil_etiquetas_finetuning.py) | `modelo_stj` / `modelo_tapt_stj`, `modelo_bert`, `modelo_stj_desotimizado` |
| **M5 (Fine-Tuning Seg)** | Fronteiras `[CABECALHO] / [CORPO] / [ASSINATURA]` | [`05_treinar_avaliar_segmentacao.py`](../../experimentos/m5_segmentacao/finetune/workspace/novos_experimentos/segmentacao/finetune/05_treinar_avaliar_segmentacao.py) | `modelo_stj`, `modelo_bert`, `modelo_stj_desotimizado` |
| **M5 (Sumarização)** | Destilação de resumo para `STJ-IRIS` | [`04_treinar_avaliar_stjiris_resumo.py`](../../experimentos/m5_resumo/destilacao/workspace/novos_experimentos/resumo/destilacao/04_treinar_avaliar_stjiris_resumo.py) | `modelo_stj` |

---

#### 3. Vantagens Metodológicas dessa Estratégia no TCC

1. **Ablação em Três Colunas Sem Viés de Coleta:** mantendo exatamente os mesmos *buckets* de downstream em M5, torna-se possível isolar (i) o efeito do DAPT otimizado (`modelo_stj` vs `modelo_stj_desotimizado`) e (ii) o efeito do backbone jurídico prévio vs geral (`modelo_stj` vs `modelo_bert`).
2. **Testes Modulares de TAPT e *Fine-Tuning* em Baixo Custo:** como todos os 24 blocos *Transformer* e os embeddings *cased* já incorporam o vocabulário e a sintaxe do PJe-TRF3, os ramos em M4/M5 convergem em poucas épocas sem repetir o pré-treino de 20 horas.
3. **Intercambiabilidade Total com Shards `np.memmap`:** cada modelo fundação gera e consome sua árvore binária dedicada em `dataset_creator_bert_*`, mantendo paridade exata de vocabulário (`67.212`, `67.030`, `29.794`).

---

#### 4. Transparência e Lacunas Registradas em `experiment_report.json`

Em conformidade com `relatorio.md (dapt_bert)` (a fonte ficou no repositório de laboratório) e [00_protocolo.md](00_protocolo.md), ficam registradas explicitamente as informações ausentes nesta etapa:

- **Campos `stage_2_finetuning` e latência de inferência:** permanecem `null` dentro dos relatórios do M3 porque pertencem exclusivamente ao M5.
- **TFLOPs estimados, `peak_vram_reserved_mb` e kWh:** permaneceram `null` nos logs originais (`peak_vram_allocated_mb` foi gravado para `modelo_stj` e `modelo_bert`, junto ao `total_flos` de `trainer_state.json`).
- **Semente e SHA-256 do dataset em `receita_treino.json`:** os dois balanceados gravam o caminho lógico do dataset e o total de janelas (`1.407.677` e `1.454.774`), mas não registram internamente o campo `seed` nem o hash SHA-256 dos *buckets*; essa lacuna foi rastreada e documentada em [gate.md](m3_dapt_fundacao/gate.md) e [status.md](m3_dapt_fundacao/status.md).

---

## Parte 4 — M4: TAPTs Isolados e Dispensas Formais


> **Documento original:** [`m4_taps/relatorio.md`](m4_taps/relatorio.md)

### M4 — Relatório Consolidado de TAPT (`Classificação Funcional`) e Dispensas (`NER` / `Segmentação`)

**Estado do Marco:** **Concluído no Ramo de Classificação Funcional (`modelo_tapt_stj`) com Dispensas Formais Documentadas para `NER` e `Segmentação`** (consolidação documental em `2026-12-07`; execução em GPU em `2026-12-03`).

Este relatório consolida o **Milestone 4** — a derivação controlada de pré-treino adaptativo de tarefa (**TAPT — Task-Adaptive Pretraining**) a partir do modelo fundação congelado de [M3 (`modelo_stj`)](m3_dapt_fundacao/relatorio.md) — com foco na **classificação funcional em `60` classes (`secoes.corpo`)**, na explicação técnica de como os **templates agressivos (`md5`) governam a curadoria enquanto o treino lê texto real**, na mudança arquitetural de **`hibrido_equilibrado` → `doc_sentences` + `cabeca_cauda`** e nos fundamentos empíricos e teóricos da **dispensa formal de TAPT em NER e Segmentação**.

> **Resumo-chave:** **O TAPT não é treinado sobre textos mascarados com placeholders** (`<NOME_PROPRIO>`, `<NUM>`). Os templates agressivos (`122.087` MD5s) atuam apenas como camada de deduplicação, rotulagem econômica e controle de variedade para selecionar **`50.000` documentos** (`48.154` MD5s únicos = `96,31%`, *zero leakage* absoluto frente a validação e teste); a tokenização de `tapt_stj_mlm/` extrai e pré-treina diretamente sobre o texto jurídico original de **`secoes.corpo`**.

---

#### Mapa da Documentação do M4

| Documento | Papel e Conteúdo |
| --- | --- |
| **[relatorio.md](m4_taps/relatorio.md)** *(este arquivo)* | Síntese executiva, fluxo ponta a ponta, esclarecimento template vs. texto real, resumo de métricas e texto-síntese para o TCC/IEEE |
| **[01_curadoria_template_agressivo_e_mistura_tapt.md](m4_taps/01_curadoria_template_agressivo_e_mistura_tapt.md)** | Prova no código/round-trip, anatomia do `TemplateMaskerAgressivo`, base teórica de generalização e métricas de `relatorio_mistura_tapt.json` |
| **[02_mudanca_doc_sentences_treino_tapt_e_impacto_cls.md](m4_taps/02_mudanca_doc_sentences_treino_tapt_e_impacto_cls.md)** | Migração `hibrido_equilibrado → doc_sentences + cabeca_cauda`, shards `tapt_stj_mlm`, treino RTX 5060 Ti (`PPL 2,18 → 1,97`) e impacto no `stjiris_tapt` (`F1 = 0,8115`) |
| **[03_dispensa_tapt_ner_segmentacao_e_matriz_ramos.md](m4_taps/03_dispensa_tapt_ner_segmentacao_e_matriz_ramos.md)** | Os 4 pilares da dispensa de TAPT em NER e Segmentação + matriz de reconciliação de todos os ramos do memorial (`25/11`) |
| **[objetivo.md](m4_taps/objetivo.md)** · **[evidencias.md](m4_taps/evidencias.md)** · **[gate.md](m4_taps/gate.md)** · **[status.md](m4_taps/status.md)** · **[destaques.md](m4_taps/destaques.md)** | Governança, matriz de evidências auditadas, gate satisfeito para o ramo entregue, destaques e histórico |

---

#### Fluxo Ponta a Ponta do Milestone 4

```mermaid
flowchart LR
    M3["M3 Congelado: modelo_stj (67.212 vocab, DAPT hibrido_equilibrado)"] --> BIF{"Decisao de Ramo M4"}
    BIF -->|"Format shift (so corpo + 512 tok)"| TPL["prepara_template_classificador.py: Template Agressivo (122.087 MD5s)"]
    BIF -->|"Texto completo + sliding window 512/64"| DIR["Dispensa Formal TAPT: NER (f1_cauda 0,9486) e Seg (Span F1 0,9936)"]
    TPL --> ROT["prospecta_api + gerar_split_processo.py: 60 classes + processos_val_teste.txt"]
    ROT --> MIX["misturador_tapt.py: 50.000 docs (alpha=0,50, max_md5=10, 48.154 MD5s, zero leakage)"]
    MIX --> BIN["dataset_creator_mlm.py: texto REAL secoes.corpo (doc_sentences + cabeca_cauda)"]
    BIN --> TRE["treinar_tapt_bert.py: modelo_tapt_stj (2 ep., 83,4m, PPL 2,1831 -> 1,9735)"]
    TRE --> M5["M5 Classificador: stjiris_tapt (F1-Macro 0,8115, +5,15 pp em >512 tok)"]
```

---

#### 1. Curadoria via Template Agressivo sobre Texto Real (`secoes.corpo`)

Conforme demonstrado em [01_curadoria_template_agressivo_e_mistura_tapt.md](m4_taps/01_curadoria_template_agressivo_e_mistura_tapt.md), o pipeline combinou [`prepara_template_classificador.py`](../../experimentos/m5_classificacao/preparacao/workspace/novos_experimentos/classificacao/prepara_template_classificador.py), [`gerar_split_processo.py`](../../experimentos/m5_classificacao/preparacao/workspace/novos_experimentos/classificacao/gerar_split_processo.py) e [`misturador_tapt.py`](../../experimentos/m4_tapt/tapt_classificacao/workspace/novos_experimentos/classificacao/tapt/misturador_tapt.py):

- **Papel do Template Agressivo:** comprimiu `250.000` peças de `dapt_mlm_250000` em **`122.087` moldes únicos (`51,17%` de compressão)** mascarando dados pessoais/variáveis (`<COD_PREV>`, `<NOME_PROPRIO>`, `<NUM>` fora de citações normativas) com proteção de **36 expressões institucionais/previdenciárias**, viabilizando rotulagem integral em `DeepSeek-V4-Flash` (\$7,83) + reconvergência da cauda longa (`taxonomia_v1`, `60` classes).
- **Por que não treinar sobre strings mascaradas:** nos binários gravados por [`dataset_creator_mlm.py`](../../experimentos/m4_tapt/tapt_classificacao/workspace/novos_experimentos/classificacao/tapt/dataset_creator_mlm.py), **o texto alimentado ao BERT é o `secoes.corpo` autêntico do documento**, preservando 100% da sintaxe e do vocabulário que o classificador encontrará no fine-tuning e em produção. O template (`md5`) serve para **cobertura e regularização**:
  1. **Duplo *zero leakage*:** descarta **`49.983` documentos** pertencentes aos `17.963` processos de validação/teste do classificador (`processos_val_teste.txt`), mais `854` textos com `< 10` palavras, restando `199.163` elegíveis; na validação interna do TAPT, remove ainda `135` docs com `md5` repetido (`md5_em_comum = 0`).
  2. **Teto anti-*boilerplate* (`max_docs_por_md5 = 10`):** poda `33.798` clones de cartório (`199.163 → 165.365`), garantindo **`48.154` MD5s distintos em `50.000` documentos (`96,31%`)**, priorizando internamente exemplares com maior riqueza lexical de Guiraud.
  3. **Cobertura de variantes e cauda longa (`long_tail_equilibrada`, $\alpha = 0{,}50$):** mantém **`76/76` classes ativas** (`63` etiquetas consolidadas + `13` fallbacks `tipo_documento_agrupado` para `template_invalido`), quase triplica o peso das `19` classes raras (`0,99% → 2,82%`), eleva peças extensas `> 512` tokens (`33,22% → 37,07%`) e aumenta a entropia normalizada (`0,8666 → 0,9298`).

---

#### 2. Mudança para `doc_sentences`, Treino TAPT e Impacto no Classificador

Conforme detalhado em [02_mudanca_doc_sentences_treino_tapt_e_impacto_cls.md](m4_taps/02_mudanca_doc_sentences_treino_tapt_e_impacto_cls.md):

- **Mudança deliberada de empacotamento (`hibrido_equilibrado` → `doc_sentences` + `cabeca_cauda`):** enquanto o DAPT (M3) usou texto completo em janelas multi-documento `hibrido_equilibrado` (`89,87%` preenchimento, `stride=64`), o TAPT adotou **`doc_sentences` estrito (`1` doc/janela, `janelas_multidoc_total = 0`, `57,35%` preenchimento)** exclusivamente sobre `secoes.corpo`, aplicando truncamento **`cabeca_cauda` (`255 + 255` tokens úteis)** aos `17.843` documentos `> 512` tokens. Com isso, o MLM ensina o token `[CLS]` e a máscara 4D (`[B, 1, L, L]` `bool`) a integrar exórdio e dispositivo **sem *train–test shift*** frente ao classificador (`02_treinar_avaliar_cls_tipo_fino.py` e [`testa_classificador_stjiris_colab.ipynb`](../../experimentos/m5_classificacao/tipo_fino/workspace/novos_experimentos/classificacao/testa_classificador_stjiris_colab.ipynb)).
- **Execução na RTX 5060 Ti (`15,48 GiB`) — [`modelo_tapt_stj`](../../estatisticas/m4_tapt/tapt_classificacao/workspace_tapt/saida/modelo_tapt_stj/receita_treino.json):**
  - Materializados **`47.538` janelas de treino** (`4` shards estratificados, `13.958.001` tokens úteis/época) + **`2.327` janelas de validação** (`2` shards, `686.306` tokens).
  - Treinado por **`2` épocas (`1.486` passos)** em **`5.002,58 s` (`83,4 min`)**, `batch 8 × accum 8 = 64`, `lr = 1e-5` (cosine, `warmup = 148`), `prob_mascara = 0,15` WWM, `bf16`, pico de **`9,274 GiB` VRAM** (`5.587` tok/s), mantendo Época 1 ordenada nos buckets e *shuffle* na Época 2.
  - Perplexidade de validação caiu de **`2,1831` (`step 0`) → `1,8857` (`ép. 1.0`, `-13,62%`) → `1,9735` (`ép. 2.0`, `-9,60%`)**, com `train_loss/8` caindo monotonicamente nos 4 quartis (`0,7633 → 0,7185`).
- **Reflexo na Classificação (M5, teste cego `n = 24.851`):** `stjiris_tapt` liderou a Sondagem 1 curta (**`0,3983`**, `+5,04 pp` sobre o controle desotimizado), a Validação XL (`0,7334`, `27` vitórias por classe) e venceu o treino completo com **`F1-Macro = 0,8115`** (`+0,64 pp` global vs. `0,8051`; `45 × 14` classes), **`md5_inedito = 0,7213`**, **`cauda_reconvergida = 0,6905`** (`+1,52 pp`) e **`truncado_cabeca_cauda (> 512) = 0,7004`** (**`+5,15 pp`**).

---

#### 3. Dispensa em NER e Segmentação e Status dos Demais Ramos

Conforme consolidado em [03_dispensa_tapt_ner_segmentacao_e_matriz_ramos.md](m4_taps/03_dispensa_tapt_ner_segmentacao_e_matriz_ramos.md):

- **Por que NÃO houve TAPT em NER (nem em Segmentação):** (1) **ausência de *format shift*** (ambas consomem texto completo com *sliding window* `512/64`, idêntico ao DAPT); (2) **supervisão densa por token** (`205,12M` tokens no NER e `238,92M` na Segmentação, contra `1` rótulo escalar global na classificação); (3) **regime *high-resource* no mesmo domínio já coberto pelo DAPT** (`ner_stjiris` `f1_cauda = 0,9486`, `dedup = 0,9788`; `seg_stjiris` `Span F1 = 0,99363`, ambos em empate estatístico no teto); e (4) **incompatibilidade do Template Agressivo**, pois NER extrai exatamente nomes, datas, valores e bordas de cabeçalho/assinatura removidos na classificação. A dispensa formal consta em `docs/experimentos/ner/finetune/objetivo.md` (a fonte ficou no repositório de laboratório), preservando intactos os `128.243` docs de `ids_cnj20_livres.jsonl`.
- **Demais ramos do memorial de 25/11:** o ramo **Sequencial (`cadeias CNJ`, `10–15%`)** e o ramo **Contrastivo explícito** permanecem não materializados como escopo futuro (com [`09_montar_corpus_tapt.py`](../../experimentos/m3_dapt/adaptacao/workspace/novos_experimentos/base_comum/adaptacao/09_montar_corpus_tapt.py) e `06_tapt_mlm.py` registrados no protocolo).

---

#### Síntese para o Relatório Final (TCC / IEEE)

> O Milestone 4 implementou uma arquitetura seletiva de Task-Adaptive Pretraining (TAPT): o pré-treino de tarefa foi concentrado na **Classificação Funcional (`60` classes sobre `secoes.corpo`)**, única trilha com mudança geométrica severa frente ao DAPT (`512` tokens sem janela deslizante e supressão de cabeçalho/assinatura), e **formalmente dispensado no NER e na Segmentação** por operarem diretamente sobre texto integral em regime *high-resource* com supervisão densa por token. Para maximizar a diversidade redacional sem memorização de modelos repetitivos de cartório, aplicou-se curadoria guiada por **Template Agressivo** (`TemplateMaskerAgressivo` + TF-IDF `0,60`, comprimindo `250.000` peças para `122.087` moldes `md5`), impondo teto `max_docs_por_md5 = 10`, reponderação sublinear de cauda longa ($\alpha = 0{,}50$) e exclusão rigorosa dos `17.963` processos de validação e teste (`49.983` docs descartados; *zero leakage*). Crucialmente, os templates orientaram apenas a seleção da amostra (`50.000` peças com `48.154` MD5s distintos = `96,31%`), enquanto o BERT MLM foi pré-treinado sobre o **texto natural original de `secoes.corpo`** em modo `doc_sentences` estrito com truncamento `cabeca_cauda` (`255 + 255` tokens), espelhando o formato exato da inferência. Partindo de `modelo_stj`, o TAPT (`47.538` janelas de treino, `2` épocas em `bf16` na RTX 5060 Ti, `83,4 min`) reduziu a perplexidade de validação de `2,1831` para `1,8857` (ép. 1) e `1,9735` (ép. 2), sustentando o desempenho do classificador final `stjiris_tapt` (`F1-Macro = 0,8115`, `cauda = 0,6905`, `> 512 tok = 0,7004`).

---

> **Documento original:** [`m4_taps/objetivo.md`](m4_taps/objetivo.md)

### M4 — Objetivo

Derivar os pré-treinos adaptativos de tarefa (TAPT) a partir do checkpoint congelado de [M3 (`modelo_stj`)](m3_dapt_fundacao/relatorio.md), sem reabrir o DAPT nem permitir vazamento de processos ou templates entre splits de avaliação. Tarefa em regime *high-resource* sem desvio estrutural dispensa TAPT por escrito e aponta o fine-tuning diretamente para o DAPT.

| Ramo | Massa / Estratégia Real | Pai M3 / Destino | Estado em `2026-12-07` |
| --- | --- | --- | --- |
| **Classificação Funcional (`secoes.corpo`)** | `50.000` docs selecionados de `dapt_mlm_250000` via Template Agressivo (`max_md5=10`, $\alpha=0{,}50$), treinados sobre **texto real** em `doc_sentences` + `cabeca_cauda`, excluindo `17.963` processos (`val+teste`) | Pai `modelo_stj` (`67.212` vocab) → `modelo_tapt_stj` → M5 `stjiris_tapt` | **Concluído e Validado** |
| **Funcional — NER (`BIOES`)** | Dispensa formal: texto completo em janela deslizante `512/64` + `109.007` docs com perda densa por token (precedente `BC-06`); `ids_cnj20_livres.jsonl` (`128.243` docs) preservados intactos | Direto no DAPT `modelo_stj` → M5 `ner_stjiris` | **Dispensado Formalmente** |
| **Estrutural — Segmentação (`3-Estados`)** | Dispensa formal: texto completo em janela deslizante `512/64` + `199.996` docs em teto estrutural (`Span F1 = 0,99363`) | Direto no DAPT `modelo_stj` → M5 `seg_stjiris` | **Dispensado Formalmente** |
| **Funcional — Resumo Abstrativo** | Sem TAPT BERT (*encoder-only*); trilha generativa dedicada em M5 | M5 (modelos generativos / QLoRA) | **Não aplicável em BERT** |
| **Sequencial (`cadeias CNJ`, `10–15%`)** | Cadeias temporais do mesmo processo no corpus deduplicado (receitas `extrategia1..9` em `09_montar_corpus_tapt.py`) | Opcional sobre `modelo_stj` / `modelo_bert` | **Escopo futuro** *(não executado)* |
| **Contrastivo explícito** | Pares formais/efeito; na entrega atual substituído por curadoria `agressivo`, `long_tail_equilibrada` e currículo PPL em M5 | Coberto via `stjiris_tapt` + currículo PPL | **Escopo futuro** *(não executado)* |

Detalhamento técnico nos desdobramentos [01_curadoria_template_agressivo_e_mistura_tapt.md](m4_taps/01_curadoria_template_agressivo_e_mistura_tapt.md), [02_mudanca_doc_sentences_treino_tapt_e_impacto_cls.md](m4_taps/02_mudanca_doc_sentences_treino_tapt_e_impacto_cls.md) e [03_dispensa_tapt_ner_segmentacao_e_matriz_ramos.md](m4_taps/03_dispensa_tapt_ner_segmentacao_e_matriz_ramos.md).

---

> **Documento original:** [`m4_taps/status.md`](m4_taps/status.md)

### M4 — Status

#### Atualização — `2026-12-07`

**Concluído no Ramo de Classificação Funcional e Fechado com Dispensas Formais (`NER` / `Segmentação`).** O marco M4 agora possui implementação, artefatos binários, checkpoint TAPT treinado e documentação técnica completa:

- **Relatório principal e desdobramentos criados:** [relatorio.md](m4_taps/relatorio.md), [01_curadoria_template_agressivo_e_mistura_tapt.md](m4_taps/01_curadoria_template_agressivo_e_mistura_tapt.md), [02_mudanca_doc_sentences_treino_tapt_e_impacto_cls.md](m4_taps/02_mudanca_doc_sentences_treino_tapt_e_impacto_cls.md) e [03_dispensa_tapt_ner_segmentacao_e_matriz_ramos.md](m4_taps/03_dispensa_tapt_ner_segmentacao_e_matriz_ramos.md).
- **Ramo entregue (`modelo_tapt_stj`):** curadoria via Template Agressivo (`122.087` MD5s → `50.000` docs / `48.154` MD5s únicos, excluindo `17.963` processos `val+teste`), tokenização sobre **texto real de `secoes.corpo`** em `doc_sentences` + `cabeca_cauda` (`47.538` janelas treino / `2.327` val, `zero_leakage = true`), treino `2` épocas em RTX 5060 Ti (`5.002,58 s`, `9,274 GiB`, `PPL 2,1831 → 1,8857 → 1,9735`), sustentando `stjiris_tapt` (`F1-Macro = 0,8115`, `+5,15 pp` em `>512` tokens).
- **Dispensas formais:** `NER` e `Segmentação` seguem diretamente do DAPT de M3 por ausência de *format shift*, supervisão densa por token e empate no teto estatístico em regime *high-resource*. Ramos Sequencial (`10–15%` cadeias CNJ) e Contrastivo explícito permanecem documentados como escopo futuro.
- **Governança atualizada:** [objetivo.md](m4_taps/objetivo.md), [evidencias.md](m4_taps/evidencias.md), [gate.md](m4_taps/gate.md) e [destaques.md](m4_taps/destaques.md).

---

> **Registro Histórico Arquivado (`2026-11-28`, superado pelo fechamento de `2026-12-07` acima):** antes da materialização de `modelo_tapt_stj` (`50k` em `secoes.corpo`) e da emissão das dispensas formais de `NER`/`Segmentação`, apenas o plano preliminar constava no repositório (com os ramos Sequencial e Contrastivo explícito permanecendo reservados para trabalho futuro pós-TCC).

---

> **Documento original:** [`m4_taps/gate.md`](m4_taps/gate.md)

### M4 — Gate

Estado: **Satisfeito no Ramo de Classificação Funcional e Fechado com Dispensas Formais para NER e Segmentação** (`2026-12-07`; ramos Sequencial/Contrastivo ficam registrados fora do escopo executado como pesquisa futura).

##### Verificação dos 4 critérios de gate no ramo entregue (`Classificação Funcional`)

| Critério original do Gate | Entrega Verificada (`modelo_tapt_stj`) | Status |
| --- | --- | :---: |
| **Caminho do checkpoint distinto do DAPT** | [`resumo_experimentos/classificacao/workspace_tapt_l40/saida/modelo_tapt_stj/`](../../estatisticas/m4_tapt/tapt_classificacao/workspace_tapt/saida/modelo_tapt_stj/receita_treino.json) *(separado de `base_comum/dapt_bert/modelo_stj`)* | **OK** |
| **Identificador do artefato pai (M3 congelado)** | `modelo_stj` (`STJ-IRIS Large`, `vocab = 67.212`, `BertForMaskedLM`, sem reabertura do DAPT nem expansão adicional de vocab) | **OK** |
| **Identificador completo da fatia e critério anti-vazamento** | `50.000` docs misturados (`dapt_mlm_250000`, `long_tail_equilibrada`, $\alpha=0{,}50$, `max_md5=10`, `48.154` MD5s); exclusão de `17.963` processos de `processos_val_teste.txt` (`49.983` descartados) + `135` removidos por colisão de `md5` na val interna (`49.865` materializados, `zero_leakage = true` em processo/arquivo/md5); texto real `secoes.corpo` em `doc_sentences` + `cabeca_cauda` | **OK** |
| **Semente e reprodutibilidade** | `seed = 42`, SHA-256 gravado em [`receita_manifesto.json`](../../estatisticas/m4_tapt/tapt_classificacao/receita_manifesto.json), `integridade_bytes_ok = true`, `spans_round_trip_ok = true`, `concluido = true` | **OK** |

##### Dispensas e ramos fora do escopo executado

- **NER (`BIOES`) e Segmentação (`3-Estados`):** formalmente **dispensados** de TAPT em M4 e direcionados ao DAPT congelado de M3 (`modelo_stj` / `modelo_bert`), conforme registrado em `docs/experimentos/ner/finetune/objetivo.md` (a fonte ficou no repositório de laboratório) e [03_dispensa_tapt_ner_segmentacao_e_matriz_ramos.md](m4_taps/03_dispensa_tapt_ner_segmentacao_e_matriz_ramos.md).
- **Ramo Sequencial (`cadeias CNJ`, `10–15%`) e Contrastivo explícito:** permanecem sem checkpoint materializado (`09_montar_corpus_tapt.py` apenas como receita de código), sem bloquear M5 ou M6.

---

> **Documento original:** [`m4_taps/evidencias.md`](m4_taps/evidencias.md)

### M4 — Evidências

| Afirmação | Estatuto | Fonte |
| --- | --- | --- |
| Compressão de `250.000` peças (`secoes.corpo`) em `122.087` moldes únicos (`51,17%`) via `TemplateMaskerAgressivo` + TF-IDF `(1,2)` `0,60` | **Medido** em JSON e código | [`prepara_template_classificador.py`](../../experimentos/m5_classificacao/preparacao/workspace/novos_experimentos/classificacao/prepara_template_classificador.py); [`agressivo/manifesto.json`](../../estatisticas/m5_classificacao/preparacao/template_250000/agressivo/manifesto.json) |
| Rotulagem de `122.087` templates (\$7,83) + reconvergência da cauda (`53.366` templates → `60` classes `taxonomia_v1`) | **Medido** em JSON | [`rotulos/resumo_execucao.json`](../../estatisticas/m5_classificacao/prospecta_api/template_250000/agressivo/rotulos/resumo_execucao.json); [`resumo_reclassificacao.json`](../../estatisticas/m5_classificacao/prospecta_api/template_250000/agressivo/taxonomia_v1/reclassificacao_cauda/resumo_reclassificacao.json) |
| Split `80/10/10` (`248.641` docs / `90.338` processos) e lista de exclusão `processos_val_teste.txt` (`17.963` processos, `zero_leakage = true`) | **Medido** em JSON e código | [`gerar_split_processo.py`](../../experimentos/m5_classificacao/preparacao/workspace/novos_experimentos/classificacao/gerar_split_processo.py); [`resumo_splits.json`](../../estatisticas/m5_classificacao/preparacao/template_250000/agressivo/taxonomia_v1/splits/resumo_splits.json) |
| Mistura `long_tail_equilibrada` (`250k → 199.163 → 50.000`, `49.983` excluídos, `48.154` MD5s únicos, máx. `10`/MD5, raras `0,99% → 2,82%`, entropia `0,8666 → 0,9298`) | **Medido** em JSON e código | [`misturador_tapt.py`](../../experimentos/m4_tapt/tapt_classificacao/workspace/novos_experimentos/classificacao/tapt/misturador_tapt.py); [`relatorio_mistura_tapt.json`](../../estatisticas/m4_tapt/tapt_classificacao/profiling_tapt/relatorio_mistura_tapt.json); `perfil_classes.json` |
| TAPT lê **texto real de `secoes.corpo`** (não template mascarado), em `doc_sentences` estrito (`0` multidoc) + `cabeca_cauda` (`50%/50%`) | **Verificado** no código e *round-trip* binário | [`dataset_creator_mlm.py`](../../experimentos/m4_tapt/tapt_classificacao/workspace/novos_experimentos/classificacao/tapt/dataset_creator_mlm.py#L244-L294); [`tapt_stj_mlm/receita_manifesto.json`](../../estatisticas/m4_tapt/tapt_classificacao/receita_manifesto.json#L753-L810) |
| `4` shards treino (`47.538` jan. / `13,96M` tok) + `2` val (`2.327` jan. / `686k` tok), `135` removidos por `md5`, `zero_leakage_processos/arquivos/md5 = true` | **Medido** em JSON | [`tapt_stj_mlm/receita_manifesto.json`](../../estatisticas/m4_tapt/tapt_classificacao/receita_manifesto.json) |
| Treino `modelo_tapt_stj` (`2` ép., `1.486` passos, RTX 5060 Ti, `5.002,58 s`, `9,274 GiB`), pai `modelo_stj`, `PPL 2,1831 → 1,8857 → 1,9735` | **Medido** em JSON, log e curvas | [`treinar_tapt_bert.py`](../../experimentos/m4_tapt/tapt_classificacao/workspace/novos_experimentos/classificacao/tapt/treinar_tapt_bert.py); [`receita_treino.json`](../../estatisticas/m4_tapt/tapt_classificacao/workspace_tapt/saida/modelo_tapt_stj/receita_treino.json); [`relatorio_treino.md`](../../estatisticas/m4_tapt/tapt_classificacao/workspace_tapt/saida/modelo_tapt_stj/relatorio_treino.md); [`smoke_5060_relatorio.md`](../../estatisticas/m4_tapt/tapt_classificacao/workspace_tapt/saida/smoke_5060/smoke_5060_relatorio.md) |
| Ganho no classificador M5 (`stjiris_tapt` `F1-Macro = 0,8115`, `cauda = 0,6905`, `> 512 = 0,7004`) e notebook de inferência Colab | **Medido** em M5 e notebook | `relatorio_final_classificacao_tipo_fino.md` (a fonte ficou no repositório de laboratório); `comparacao_modelos_sondagem.md` (a fonte ficou no repositório de laboratório); [`testa_classificador_stjiris_colab.ipynb`](../../experimentos/m5_classificacao/tipo_fino/workspace/novos_experimentos/classificacao/testa_classificador_stjiris_colab.ipynb) |
| Dispensa formal do TAPT funcional em NER (`f1_cauda = 0,9486`) e Segmentação (`Span F1 = 0,99363`), precedente `BC-06` e `128.243` docs livres preservados | **Registrado** em governança e relatórios | `docs/experimentos/ner/finetune/objetivo.md` (a fonte ficou no repositório de laboratório); `relatorio_final_ner_finetune.md` (a fonte ficou no repositório de laboratório); `relatorio_final_segmentacao_finetune.md` (a fonte ficou no repositório de laboratório); [`06_tapt_mlm.py`](../../experimentos/m3_dapt/adaptacao/workspace/novos_experimentos/base_comum/adaptacao/06_tapt_mlm.py) |
| Série temporal do Draft 4 / receitas `extrategia1..9` (`09_montar_corpus_tapt.py`) | **Esboço histórico não executado** | [`09_montar_corpus_tapt.py`](../../experimentos/m3_dapt/adaptacao/workspace/novos_experimentos/base_comum/adaptacao/09_montar_corpus_tapt.py); `docs/relatorio_incremental_2_ieee.tex` (a fonte ficou no repositório de laboratório) |

---

> **Documento original:** [`m4_taps/destaques.md`](m4_taps/destaques.md)

### M4 — Destaques

- Curadoria via `TemplateMaskerAgressivo` comprimiu `250.000` peças em `122.087` moldes únicos (`51,17%`), selecionando `50.000` documentos (`48.154` MD5s) para **`modelo_tapt_stj`** com exclusão estrita dos `17.963` processos de validação/teste (`zero_leakage = true`, `seed = 42`).
- Mudança deliberada para **texto real de `secoes.corpo`** (nunca o texto mascarado), empacotamento `doc_sentences` estrito e corte `cabeca_cauda` (`50%/50%`), reduzindo a perplexidade de validação de `2,1831` para `1,8857` (Ép. 1) e `1,9735` (Ép. 2) em `83,38 min` na `RTX 5060 Ti`.
- Dispensas formais documentadas para `NER` e `Segmentação`: ausência de *format shift* entre DAPT e SFT, supervisão densa por token em janelas deslizantes e empate estatístico no teto em regime *high-resource*.
- Ramos Sequencial (`cadeias CNJ`) e Contrastivo explícito permanecem delimitados para o ciclo futuro pós-TCC.

---

> **Documento original:** [`m4_taps/01_curadoria_template_agressivo_e_mistura_tapt.md`](m4_taps/01_curadoria_template_agressivo_e_mistura_tapt.md)

### Desdobramento 1 — Curadoria por Template Agressivo, Base Teórica e Mistura do TAPT (`secoes.corpo`)

Este desdobramento documenta **como a massa de Task-Adaptive Pretraining (TAPT) do classificador funcional foi construída**, esclarecendo a distinção arquitetural entre **governança por template agressivo (`md5`)** e **texto real de pré-treino (`secoes.corpo`)**, a base teórica dessa separação para maximizar cobertura de variantes e generalização sem *data leakage*, e os números completos medidos em [`relatorio_mistura_tapt.json`](../../estatisticas/m4_tapt/tapt_classificacao/profiling_tapt/relatorio_mistura_tapt.json).

---

#### 1. Esclarecimento Central: Governança via Template vs. Treino sobre Texto Real

> [!IMPORTANT]
> **O TAPT não lê textos mascarados com `<NOME_PROPRIO>` ou `<NUM>`.** Os templates agressivos e seus hashes `md5` operam **exclusivamente como camada de indexação, desduplicação estrutural, ponte de rótulos e trava anti-vazamento** antes da tokenização. As janelas gravadas nos *shards* binários (`tapt_stj_mlm/`) contêm o texto jurídico **real e original** extraído de `secoes.corpo`.

A comprovação direta está em dois artefatos auditados do repositório:

1. **Extração na fonte real ([`dataset_creator_mlm.py`](../../experimentos/m4_tapt/tapt_classificacao/workspace/novos_experimentos/classificacao/tapt/dataset_creator_mlm.py#L244-L259)):** ao materializar cada documento selecionado pelo misturador, o iterador `iter_janelas_tapt_doc` abre o JSON original do corpus (`/datasets/dados_experimentos/json_deduplicado/<nome_do_arquivo>`), extrai `dados["secoes"]["corpo"]` (removendo apenas marcadores residuais `[CABECALHO]`, `[CORPO]` e `[ASSINATURA_RODAPE]`) e o tokeniza diretamente com `vocab_stjiris` (`67.212` tokens).
2. **Inspeção *round-trip* dos binários ([`receita_manifesto.json`](../../estatisticas/m4_tapt/tapt_classificacao/receita_manifesto.json#L753-L810)):** as 5 amostras decodificadas diretamente dos arquivos `.bin` exibem conteúdo autêntico integral — por exemplo, `"prazo de 15 ( quinze ) dias. LINS, 14 de novembro de 2025."`, `"petição de Id 370797281"` e nomes reais de partes (`"FLAVIO F AZOL I"`), sem nenhum token substituto.

Treinar o MLM sobre o texto real (e não sobre placeholders sintéticos) garante **consistência exata de distribuição de entrada** entre DAPT (M3), TAPT (M4), cálculo de pseudo-perplexidade e fine-tuning/inferência supervisionada em M5 (`stjiris_tapt`).

---

#### 2. Anatomia do Template Agressivo (`prepara_template_classificador.py`)

A camada de templates nasceu em [`prepara_template_classificador.py`](../../experimentos/m5_classificacao/preparacao/workspace/novos_experimentos/classificacao/prepara_template_classificador.py) ao cruzar o recorte M2 `dapt_mlm_250000/profiling_corpus.jsonl` (`250.000` documentos, `100%` de cobertura, `0` sem *match*) com `mapa_completo_subcategorias.json` em modo *streaming*.

Enquanto a versão **`base`** aplica apenas a assinatura canônica TF-IDF `0,80` + MD5 (`faz_md5`: NFKD sem acentos, minúsculas, sem pontuação/espaços), a versão **`agressivo`** executa duas etapas adicionais desenhadas especificamente para peças judiciais do PJe/TRF3:

1. **Normalização semântica (`TemplateMaskerAgressivo`):**
   - **Colapso de títulos espaçados:** normaliza cabeçalhos tipográficos internos como `"A T O O R D I N A T Ó R I O"` → `"ATO ORDINATÓRIO"`, `"S E N T E N Ç A"` → `"SENTENÇA"`, `"D E C I S Ã O"` → `"DECISÃO"`.
   - **Mascaramento de slots variáveis de caso:** substitui `<URL>`, `<EMAIL>`, `<TELEFONE>`, `<HORA>`, `<PERCENTUAL>`, códigos previdenciários/financeiros (`<COD_PREV>` para `NB`, `NIT`, `PIS/PASEP`, `DER`, `DIB`, `DCB`, `RMI`, `RPV`, `PRECATÓRIO`), assinaturas de comarca/data (`<LOCAL_DATA>`) e nomes próprios em caixa alta (`<NOME_PROPRIO>`).
   - **Proteção vocabular jurídica (`_TERMOS_PROTEGIDOS_CAPS`):** preserva intactos **36 termos e instituições jurídicas** em caixa alta (`INSTITUTO NACIONAL DO SEGURO SOCIAL`, `UNIAO FEDERAL`, `FAZENDA NACIONAL`, `TRIBUNAL REGIONAL FEDERAL`, `JUIZADO ESPECIAL FEDERAL`, `ATO ORDINATORIO`, `TUTELA ANTECIPADA`, `PENSAO POR MORTE`, `APOSENTADORIA POR INCAPACIDADE PERMANENTE`, entre outros), evitando que o mascaramento apague o núcleo jurídico da peça.
   - **Mascaramento seletivo de números (`<NUM>`):** substitui numerais soltos (datas, valores monetários, protocolos), **preservando números imediatamente após prefixos normativos** (`art.`, `lei`, `lei complementar`, `resolução`, `portaria`, `súmula`, `tema`, `inciso`, `§`, `decreto`, `medida provisória`).
2. **Clusterização TF-IDF `(1,2)` intra-classe (*Leader Clustering*, limiar `0,60`):** reagrupa variações redacionais mínimas de um mesmo modelo cartorário sob um único representante `md5`.

##### Compressão estrutural e viabilização da rotulagem taxonômica (`resumo_cruzamento.json`)

| Versão sobre `dapt_mlm_250000` | Docs cobertos | Templates únicos (`md5`) | Taxa de compressão | Cobertura Top `25.000` templates | Custo estimado API (`4.000` chars) | Artefato-fonte |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| **`base`** (TF-IDF `0,80` + MD5) | `250.000` (`100%`) | `201.102` | `19,56%` | `29,56%` (`73.898` docs) | \$8,15 | [`base/manifesto.json`](../../estatisticas/m5_classificacao/preparacao/template_250000/base/manifesto.json) |
| **`agressivo`** (`TemplateMaskerAgressivo` + TF-IDF `0,60`) | `250.000` (`100%`) | **`122.087`** | **`51,17%`** | **`60,38%` (`150.952` docs)** | **\$4,75** *(estim.)* | [`agressivo/manifesto.json`](../../estatisticas/m5_classificacao/preparacao/template_250000/agressivo/manifesto.json) |

A redução de `250.000` textos para **`122.087` templates únicos** entregou **dois benefícios diretos ao consumir tokens pagos na API** ([`criar_label_corpo.py`](../../experimentos/m5_classificacao/prospecta_api/workspace/novos_experimentos/classificacao/prospecta_api/criar_label_corpo.py) + [`PROMPT_LABEL_CORPO.txt`](../../experimentos/m5_classificacao/prospecta_api/workspace/novos_experimentos/classificacao/prospecta_api/PROMPT_LABEL_CORPO.txt), `DeepSeek-V4-Flash-0731`, `0` falhas, custo real \$7,83): **(i) corte de `51,17%` nas chamadas** por eliminar a maior massa de peças repetidas (somado a `71,9%` de *prefix cache*), e **(ii) ofuscação prévia de nomes de partes, códigos previdenciários, contatos e valores** antes do envio externo (privacidade *by design*). Em seguida ocorreu a homologação de `126` rótulos frequentes em **`57` classes canônicas** (`80` aliases, `65,1%` dos docs válidos) e a reconvergência da cauda longa ([`reclassificar_cauda_longa.py`](../../experimentos/m5_classificacao/prospecta_api/workspace/novos_experimentos/classificacao/prospecta_api/reclassificar_cauda_longa.py), `53.366` templates via `DeepSeek-V4.1-Flash`: **`81,34%`** absorvidos nas `57` classes e **`18,62%`** enquadrados nos `3` fallbacks `*_outros`, formando a **`taxonomia_v1` de `60` classes**).

---

#### 3. Base Teórica do Uso de Templates Agressivos e Rebalanceamento no TAPT

A combinação de **template agressivo na seleção (`md5`) + texto natural no treino MLM** fundamenta-se em cinco princípios estabelecidos na literatura de pré-treinamento adaptativo e generalização de modelos de linguagem:

1. **Adaptação à Subdistribuição da Tarefa (*Domain vs. Task Shift*, Gururangan et al., ACL 2020; Chronopoulou et al., 2022):**
   - Enquanto o DAPT (M3) otimizou o espaço de representação para a linguagem judicial ampla sobre texto completo, o classificador fino decide exclusivamente sobre **`secoes.corpo`** (sem cabeçalhos nem assinaturas) e sob uma taxonomia funcional de `60` atos. O TAPT concentra `100%` dos gradientes nessa subdistribuição semântica específica, reduzindo a distância distribucional antes do fine-tuning supervisionado.
2. **Desacoplamento entre Redação Estrutural e Entidades de Caso (*Boilerplate Memorization*, Lee et al., ACL 2022; Carlini et al., ICLR 2023):**
   - Documentos judiciais massivos (p. ex. atos ordinatórios de vista, certidões de decurso de prazo e intimações de cálculos) compartilham a mesma estrutura sintática variando apenas em `CPF/NB/RPV`, datas e nomes das partes. Sem um teto estrutural por `md5`, uma amostra aleatória ou proporcional de `50k` documentos preencheria grande parte do orçamento com milhares de cópias quase idênticas, induzindo memorização de modelos cartorários majoritários e superajuste (*overfitting*) no MLM.
   - O **template agressivo** neutraliza nomes, números de benefícios e valores para enxergar o **esqueleto funcional subjacente**, permitindo impor o teto rígido **`max_docs_por_md5 = 10`** e selecionar, dentre os até `10` exemplares retidos, aqueles de **maior riqueza lexical** (índice composto por `peso_intra_guiraud` e `guiraud_doc`, Eq. $\text{riqueza}(d) = w_{\text{intra}}(d) \cdot [1 + 0{,}15 \min(10, G(d))]$). Na entrega real, isso elevou a diversidade estrutural para **`48.154` assinaturas `md5` únicas em `50.000` documentos (`96,31%`)**.
3. **Cobertura de Variantes e Regularização da Cauda Longa via Amostragem por Temperatura (Conneau & Lample, NeurIPS 2019; Arivazhagan et al., 2019):**
   - Distribuições jurídicas seguem lei de potência severa (Zipf). Uma amostragem puramente proporcional deixaria classes processuais raras (p. ex. `acordao_remessa_necessaria`, `decisao_embargos_declaracao`) com dezenas de exemplos insuficientes para adaptar os cabeçotes de atenção do BERT antes do ajuste fino.
   - A estratégia **`long_tail_equilibrada`** empregada por [`misturador_tapt.py`](../../experimentos/m4_tapt/tapt_classificacao/workspace/novos_experimentos/classificacao/tapt/misturador_tapt.py) aplica reponderação sublinear por temperatura $\alpha = 0{,}50$:
     $$w_c = N_c^{\alpha}, \qquad \alpha = 0{,}50 \implies w_c = \sqrt{N_c}$$
     alocando cotas inteiras pelo **Método de Hamilton (maiores restos)** com piso mínimo de `1` documento por classe, seguido por **seleção intraclasse *round-robin* por `md5`** (alternando assinaturas distintas dentro da classe antes de repetir um mesmo molde) e **intercalação suave por *min-heap*** ao longo do corpus. O efeito prático é **forçar o encoder MLM a percorrer o maior espectro possível de variantes redacionais raras e longas** dentro do orçamento de `50.000` documentos.
4. **Prevenção Estrita de Vazamento Estrutural (*Target & Structural Leakage*, Kaufman et al., TKDD 2012):**
   - Em bases jurídicas, o vazamento não ocorre apenas pelo mesmo documento, mas por **atos irmãos do mesmo processo** (mesmas partes, matéria e número CNJ) ou por **modelos cartorários exclusivos** de uma vara. Por isso, o pipeline impôs duas barreiras físicas antes da geração dos shards TAPT:
     - Exclusão integral dos processos de validação e teste do classificador (`processos_val_teste.txt` gerado por [`gerar_split_processo.py`](../../experimentos/m5_classificacao/preparacao/workspace/novos_experimentos/classificacao/gerar_split_processo.py));
     - Remoção ativa de qualquer `tapt_md5` compartilhado entre treino e validação internos do próprio TAPT (`dataset_creator_mlm.py`).
5. **Generalização para Casos Inéditos (*Unseen Templates*, `md5_inedito`):**
   - Ao limitar a redundância dos moldes dominantes e enriquecer a cauda longa e as peças extensas (`> 512` tokens), o modelo TAPT recebe menor incentivo para decorar frases fixas de alta frequência e maior exposição a transições argumentativas raras — exatamente o que sustenta ganhos em templates estruturais nunca vistos no treino supervisionado (`md5_inedito = 0,7213` e `cauda_reconvergida = 0,6905`, conforme comprovado em M5).

---

#### 4. Fluxo Quantitativo da Mistura Real (`dapt_mlm_250000` → `tapt_stj_mlm`)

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

Os indicadores exatos extraídos de [`relatorio_mistura_tapt.json`](../../estatisticas/m4_tapt/tapt_classificacao/profiling_tapt/relatorio_mistura_tapt.json) comprovam o ganho simultâneo em cobertura rara, extensão documental, diversidade estrutural e entropia:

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

##### Nota forense sobre as `76` classes ativas no TAPT vs. `60` classes no Classificador

Embora a taxonomia final supervisionada de M5 utilize **`60` classes** (`57` canônicas + `3` fallbacks `despacho_outros`, `certidao_outros`, `decisao_outros`), o relatório do misturador TAPT contabiliza **`76` classes ativas** (`perfil_classes.json`). A verificação direta em [`misturador_tapt.py`](../../experimentos/m4_tapt/tapt_classificacao/workspace/novos_experimentos/classificacao/tapt/misturador_tapt.py#L562-L573) explica exatamente o motivo:

- O TAPT consumiu `templates_labels_final_consolidado.json`, que possui `63` etiquetas válidas (`60` principais + `3` fallbacks de menor volume: `intimacao_outros` [`87` sel.], `sentenca_outros` [`34` sel.], `outros` [`9` sel.]);
- Para documentos cujo template estava marcado como `template_invalido`, o misturador aplicou *fallback* controlado para `tipo_documento_agrupado` (`13` categorias originais do PJe com prefixo `_`, como `_despachodeinspecao` [`226` sel.], `_certidao` [`170` sel.], `_certidaodecorreicao` [`30` sel.]).

Como o TAPT é **pré-treino autossupervisionado (MLM sem rótulo na perda)**, esse *fallback* permite aproveitar redações jurídicas legítimas mesmo quando o template estrutural bruto falhou na API, mantendo zero impacto ou contaminação na matriz de `60` rótulos do classificador supervisionado.

---

> **Documento original:** [`m4_taps/02_mudanca_doc_sentences_treino_tapt_e_impacto_cls.md`](m4_taps/02_mudanca_doc_sentences_treino_tapt_e_impacto_cls.md)

### Desdobramento 2 — Transição para `doc_sentences`, Treino do TAPT e Impacto na Classificação

Este desdobramento detalha a **mudança de empacotamento entre o DAPT (M3) e o TAPT (M4)** — abandonando `hibrido_equilibrado` em favor de **`doc_sentences` estrito + recorte `cabeca_cauda`** —, apresenta a telemetria completa dos *shards* binários (`tapt_stj_mlm/`) e do treinamento MLM (`modelo_tapt_stj`), e documenta o ganho efetivo medido na cascata downstream até o classificador completo (`stjiris_tapt`, `F1-Macro = 0,8115`).

---

#### 1. Mudança Arquitetural: `hibrido_equilibrado` (M3) → `doc_sentences` + `cabeca_cauda` (M4)

No M3 (`modelo_stj`), o objetivo era maximizar a densidade de tokens por janela (`~89,87%` de preenchimento sobre texto completo) via `packing = "hibrido_equilibrado"` com máscara em bloco diagonal 4D (`[B, 1, L, L]` booleana). Já no TAPT do classificador ([`dataset_creator_mlm.py`](../../experimentos/m4_tapt/tapt_classificacao/workspace/novos_experimentos/classificacao/tapt/dataset_creator_mlm.py#L147-L294)), o projeto **alterou deliberadamente o contrato de empacotamento e truncamento** para alinhar o MLM 1:1 com a geometria do classificador de 60 classes:

| Dimensão Arquitetural | M3 — DAPT (`buckets_stj_mlm_adaptativo`) | M4 — TAPT Classificação (`tapt_stj_mlm`) | Justificativa Técnica da Mudança |
| --- | --- | --- | --- |
| **Seção de entrada** | Texto completo (`cabeçalho + corpo + assinatura`) | **Exclusivamente `secoes.corpo`** *(sem tags)* | Classificador lê só `secoes.corpo`; remove ruído de cabeçalhos de vara e assinaturas |
| **Modo de empacotamento (`packing`)** | **`hibrido_equilibrado`** *(FIFO multi-doc + `stride=64`)* | **`doc_sentences` estrito** *(`1` doc por janela)* | **`janelas_multidoc_total = 0`**: elimina atenção próxima a outros documentos na janela |
| **Tratamento de peças `> 512` tokens** | Janelas deslizantes (`stride = 64`) cobrindo todo o texto | **`cabeca_cauda`** (`50%` início + `50%` fim: `255 + 255` tok) | Elimina *format shift*: simula exatamente o truncamento Head+Tail de treino e inferência |
| **Preenchimento médio (treino)** | **`89,87%`** (`1.407.677` janelas) | **`57,35%`** (`47.538` janelas) | Reflexo natural de 1 peça/janela sem concatenação; `[PAD]` ignorado por rótulo `-100` e máscara |
| **Máscara 4D (`CollatorMlBlocos`)** | `[B, 1, L, L]` `bool` multi-span (*MosaicBERT*) | `[B, 1, L, L]` `bool` com **`spans = [[0, comp]]`** | Preserva exatamente o mesmo *collator* MLM 15% WWM e protege contra vazamento para `[PAD]` |
| **Ordem das épocas (`treinar_tapt_bert.py`)** | Época 1 ordenada nos `8` buckets → Época 2 *shuffle* | Época 1 ordenada nos `4` buckets → Época 2 *shuffle* | Mantém `AmostradorEpocas` (`mistura_apos_primeira_epoca = true`) herdado do `nucleo.py` |
| **Tokens de `[CLS]` e `[SEP]`** | Presentes por span no pacote | **`[CLS] + fatia(<=510) + [SEP]`** por janela | Prepara a representação `[CLS]` de topo de janela exatamente como no `BertForSequenceClassification` |

##### Por que essa mudança é decisiva para peças longas (`cabeca_cauda`)

Sem `doc_sentences` + `cabeca_cauda`, um acórdão ou sentença longa de `2.000` tokens apareceria ao BERT no pré-treino em fatias contínuas (`stride=64`), onde `[CLS]` raramente vê a junção artificial entre o **exórdio (argumentação inicial)** e o **dispositivo conclusivo**. Quando [`_fatiar_tapt_doc_longo`](../../experimentos/m4_tapt/tapt_classificacao/workspace/novos_experimentos/classificacao/tapt/dataset_creator_mlm.py#L147-L170) aplica `cabeca_cauda` (`proporcao_cabeca = 0,50`, `max_length = 512`, `capacidade_miolo = 510`) sobre os **`17.012` documentos longos do treino** (`831` na validação), o encoder aprende **durante o próprio MLM** a construir dependências semânticas através do ponto de junção `[cabeça_255 | cauda_255]`, preparando o `[CLS]` para a mesma janela consumida tanto em [`02_treinar_avaliar_cls_tipo_fino.py`](../../experimentos/m5_classificacao/tipo_fino/workspace/novos_experimentos/classificacao/tipo_fino/02_treinar_avaliar_cls_tipo_fino.py) quanto no notebook [`testa_classificador_stjiris_colab.ipynb`](../../experimentos/m5_classificacao/tipo_fino/workspace/novos_experimentos/classificacao/testa_classificador_stjiris_colab.ipynb).

Adicionalmente, embora `hibrido_equilibrado` não tenha sido usado, o script preserva `CollatorMlBlocos` e a **máscara booleana 4D `[B, 1, L, L]`** (com `spans = [[0, comp]]` e `dynamic padding` até `max(length)` do lote), assegurando compatibilidade binária integral com `CorpusBuckets` de M3 e bloqueando qualquer atenção sobre tokens `[PAD]`.

---

#### 2. Materialização Binária e Portões *Zero Leakage* (`tapt_stj_mlm`)

Executado em `2026-12-03T12:21:33Z` em `109,7 s` sobre `vocab_stjiris` (`67.212` tokens, `dtype = int32`, `pad = 0`, `cls = 101`, `sep = 102`), o pacote [`tapt_stj_mlm/receita_manifesto.json`](../../estatisticas/m4_tapt/tapt_classificacao/receita_manifesto.json) fechou todos os portões de integridade sem nenhuma perda de leitura:

- **Split interno TAPT (`val_ratio = 0,05`) com dupla trava de vazamento:**
  1. Separação por `processo_id` (`dividir_treino_validacao_por_processo`): **`31.239` processos** no treino vs. **`1.577` processos** na validação (`0` processos em comum, `0` arquivos em comum);
  2. Remoção ativa de **`135` documentos da validação** cujo `tapt_md5` já aparecia no treino do TAPT (`val_removidos_por_md5 = 135`), zerando qualquer repetição de template (`md5_em_comum = 0`).
- **Contagem por shard (`agrupamento_buckets = "estratificados"`, `organizacao = "mista_adaptativa"`):**

| Split / Shard (`tapt_stj_mlm`) | `docs_lidos` | Faltantes / Sem corpo | Docs longos fatiados | Janelas (`n_janelas`) | Janelas multi-doc | Preenchimento médio | Tokens úteis totais |
| --- | ---: | :---: | ---: | ---: | ---: | ---: | ---: |
| `buckets_treino / bucket_000` | `11.891` | `0 / 0` | `4.285` | `11.891` | `0` | `57,47%` | `3.498.667` |
| `buckets_treino / bucket_001` | `11.885` | `0 / 0` | `4.251` | `11.885` | `0` | `57,35%` | `3.489.831` |
| `buckets_treino / bucket_002` | `11.878` | `0 / 0` | `4.250` | `11.878` | `0` | `57,32%` | `3.486.002` |
| `buckets_treino / bucket_003` | `11.884` | `0 / 0` | `4.226` | `11.884` | `0` | `57,25%` | `3.483.501` |
| **Total Treino (`4` shards)** | **`47.538`** | `0 / 0` | **`17.012`** | **`47.538`** | **`0`** | **`57,35%`** | **`13.958.001`** |
| `buckets_validacao / bucket_val_000` | `1.161` | `0 / 0` | `406` | `1.161` | `0` | `57,54%` | `342.054` |
| `buckets_validacao / bucket_val_001` | `1.166` | `0 / 0` | `425` | `1.166` | `0` | `57,66%` | `344.252` |
| **Total Validação (`2` shards)** | **`2.327`** | `0 / 0` | **`831`** | **`2.327`** | **`0`** | `57,60%` | **`686.306`** |
| **Total Materializado TAPT** | **`49.865`** | **`0 / 0`** | **`17.843`** | **`49.865`** | **`0`** | — | **`14.644.307`** |

*(Nota: os `135` documentos retirados da validação por colisão de `md5` somados aos `49.865` materializados fecham exatamente os `50.000` documentos de `profiling_tapt.jsonl`, com `integridade_bytes_ok = true` e `spans_round_trip_ok = true`.)*

---

#### 3. Execução do Treino TAPT (`modelo_tapt_stj`) e Dinâmica de Convergência

O treino foi empacotado via [`montar_workspace_tapt.py`](../../experimentos/m4_tapt/tapt_classificacao/workspace/novos_experimentos/classificacao/tapt/montar_workspace_tapt.py) em `workspace_tapt_l40/`, herdando o checkpoint congelado **`modelo_stj`** (`BertForMaskedLM`, `vocab = 67.212`, cabeça `cls.predictions.*` preservada, `vocab_estendido = false`, sem reinicialização de embeddings).

- **Sonda de hardware vs. execução efetiva:** o relatório preliminar [`smoke_5060_relatorio.md`](../../estatisticas/m4_tapt/tapt_classificacao/workspace_tapt/saida/smoke_5060/smoke_5060_relatorio.md) (`128` janelas com `b8_a8_adamw`, `7,37 GiB` VRAM, `2.174 tok/s`, ETA projetado `214,0 min`) havia recomendado `USAR_L40`; entretanto, o treino completo de **2 épocas (`1.486` passos)** foi executado integralmente na própria **`NVIDIA GeForce RTX 5060 Ti` (`15,478 GiB`)** a **`5.587,2 tok/s`** (mais de `2,5×` mais rápida que a sonda curta), encerrando em **`5.002,58 s` (`83,38 min`)** com pico de **`9,274 GiB` VRAM** ([`receita_treino.json`](../../estatisticas/m4_tapt/tapt_classificacao/workspace_tapt/saida/modelo_tapt_stj/receita_treino.json)).
- **Hiperparâmetros reais:** `epocas = 2`, `batch = 8 × accum = 8 = 64` (`743` passos/época), `optim = adamw_torch_fused`, `lr = 1e-5` (pico; `embeddings = 1e-5`), `warmup = 148` passos, scheduler `cosine → 0,0`, `weight_decay = 0,01`, `prob_mascara = 0,15` (WWM dinâmico), `bf16 = true`, `gradient_checkpointing = true`, `mistura_apos_primeira_epoca = true`, checkpoints salvos a cada `250` passos (`checkpoint-1250`, `checkpoint-1486`) e modelo final em `saida/modelo_tapt_stj/`.

##### Evolução de Perplexidade e Perda (`curvas_treino.jsonl`)

| Ponto de Avaliação (`validacao`, `2.327` janelas) | Passo (`epoch`) | `eval_loss` | Perplexidade (`PPL`) | Variação vs. Início (`step 0`) |
| --- | ---: | ---: | ---: | ---: |
| **Antes do TAPT** *(pós-DAPT `modelo_stj` direto)* | `0` (`0,0`) | `0,78076` | **`2,1831`** | — |
| **Fim da Época 1** *(ordem dos 4 buckets)* | `743` (`1,0`) | **`0,63432`** | **`1,8857`** | **`-13,62%`** *(`-0,2974` PPL)* |
| **Fim da Época 2** *(após shuffle global)* | `1.486` (`2,0`) | `0,67981` | **`1,9735`** | **`-9,60%`** *(`-0,2096` PPL)* |

- **Esclarecimento sobre `loss` de treino em [`relatorio_treino.md`](../../estatisticas/m4_tapt/tapt_classificacao/workspace_tapt/saida/modelo_tapt_stj/relatorio_treino.md):** conforme o padrão do `Trainer` com `gradient_accumulation_steps = 8`, a série `loss` registrada nos logs está somada ao longo dos `8` micro-lotes (`AUC = 8.659,78`, média bruta `5,8750`). Dividindo por `accum = 8`, a perda média por token cai monotonicamente nos `4` quartis da série (`Q1 [1..350]: 0,7633` → `Q2 [375..725]: 0,7345` → `Q3 [750..1100]: 0,7255` → `Q4 [1125..1475]: 0,7185`), partindo de `0,8910` no passo `1` até `0,6951` no passo `1.475`.
- **Leitura técnica do leve repique `1,8857 → 1,9735`:** como `tapt_stj_mlm` possui `13,96M` tokens úteis e `100%` dos templates da validação são disjuntos por `md5` dos do treino, uma 2ª passada completa sobre as mesmas `47.538` peças produz leve especialização às idiossincrasias do subconjunto de treino sem degradar a representação base (`PPL` final permanece **`0,2096` abaixo do pós-DAPT**). Isso confirma empiricamente o contrato de `receita_manifesto.json` (`epocas_recomendadas = "1-2"`, com a Época 1 já capturando o máximo de generalização em perplexidade).

---

#### 4. Prova de Impacto Downstream na Classificação (M5) e Inferência Interativa

O impacto do `modelo_tapt_stj` foi auditado ao longo de toda a escada experimental de `relatorio_final_classificacao_tipo_fino.md` (a fonte ficou no repositório de laboratório) e `comparacao_modelos_sondagem.md` (a fonte ficou no repositório de laboratório), sobre os splits congelados de `60` classes com *zero leakage* (`198.755` treino / `24.845` val / `24.851` teste cego):

1. **Sondagem 1 (`smoke_5060`, `15k × 1` ép., `235` passos):** em regime de baixo orçamento amostral, **`stjiris_tapt`** liderou com folga (**`F1-Macro = 0,3983` / `0,5139` com Logit Adjustment**), superando `stjiris_dapt` (`0,3920`), `bertimbau_dapt` (`0,3778`) e `stjiris_desotimizado` (`0,3479`, **`+5,04 pp`**).
2. **Sondagem XL (`smoke_xl_duelo_5060`, `40k × 2` ép., `val = 6k`, `test = 6k`):** `stjiris_tapt` manteve a liderança na validação (**`F1-Macro = 0,7334`**, `ROC-AUC = 0,9836`, `PR-AUC = 0,7799`, `27` vitórias por classe) e no `ROC-AUC` / `Top-3` do teste (`0,9823` / `0,9258`), em empate técnico (`0,7194–0,7240` na média Val+Teste) com `stjiris_dapt` (`0,7240`).
3. **Treino Integral (`treino_completo_5060`, `198.755` treino, `n = 24.851` teste cego):** no duelo completo controlado, **`stjiris_tapt`** entregou vitória prática acima do limiar $\Delta > 0{,}005$:
   - **`F1-Macro` global:** **`0,8115`** vs. `0,8051` (`stjiris_desotimizado`) → **`+0,64 pp`** (`+0,89 pp` no ponto pareado da época `3.0`: `0,8223` vs. `0,8134`, `45 × 14` classes);
   - **`Accuracy` / `Top-3 Accuracy` / `NLL`:** **`84,09%` / `95,75%` / `0,5757`** vs. `83,50%` / `95,56%` / `0,5811`;
   - **Fatias críticas de generalização:** **`md5_visto = 0,8618`** (`+1,36 pp`), **`md5_inedito = 0,7213`** (`+0,42 pp`), **`cauda_reconvergida = 0,6905`** (`+1,52 pp`) e **`truncado_cabeca_cauda (> 512) = 0,7004`** (`+5,15 pp`).
4. **Validação interativa em notebook:** [`testa_classificador_stjiris_colab.ipynb`](../../experimentos/m5_classificacao/tipo_fino/workspace/novos_experimentos/classificacao/testa_classificador_stjiris_colab.ipynb) reproduz fielmente em Colab/Gradio o contrato criado neste M4 (`BertForSequenceClassification`, `secoes.corpo`, truncamento 50%/50% Head+Tail em `512` tokens) sobre `750` peças divididas em *Enormes* (`0..249`), *Diversos* (`250..499`) e *Aleatórios* (`500..749`).

*(Nota metodológica registrada no protocolo: no treino completo final `198.755` docs, o comparativo pareado foi executado entre `stjiris_tapt` [pipeline otimizado completo: vocab `67,2k` + DAPT + TAPT + currículo PPL] e `stjiris_desotimizado` [controle `29,8k` sem expansão/ordenação]; a ablação isolada `stjiris_dapt` vs. `stjiris_tapt` em `198.755` docs não chegou a rodar em full após os smokes, tendo sido medida diretamente até a escala `40k × 2` épocas.)*

---

> **Documento original:** [`m4_taps/03_dispensa_tapt_ner_segmentacao_e_matriz_ramos.md`](m4_taps/03_dispensa_tapt_ner_segmentacao_e_matriz_ramos.md)

### Desdobramento 3 — Dispensa de TAPT em NER e Segmentação e Matriz dos Ramos

Este desdobramento consolida a **justificativa técnica, empírica e teórica de por que o TAPT não foi executado em NER** (nem em Segmentação Estrutural) e reconcilia o desenho conceitual original do Milestone 4 (três ramos no memorial de `25/11`) com os artefatos realmente entregues e validados no repositório.

---

#### 1. Por que NÃO Foi Feito TAPT em NER (e em Segmentação)?

No desenho experimental do TCC, os ramos funcionais de **NER (`BIOES`, 11 classes)** e de **Segmentação Estrutural (`3-Estados Denso`)** foram avaliados diretamente sobre o **DAPT congelado de M3** (`modelo_stj` e `modelo_bert`), dispensando um estágio intermediário de TAPT. A decisão baseia-se em **quatro fundamentos convergentes**:

##### 1.1 Ausência de desvio geométrico (*No Format Shift*)
- **Classificação Funcional** precisou de TAPT porque mudou simultaneamente o **escopo textual** (`secoes.corpo` isolado) e o **enquadramento estrutural** (`doc_sentences` + truncamento `cabeca_cauda` em `512` tokens).
- **NER** ([`06_treinar_avaliar_ner_bioes.py`](../../experimentos/m5_ner/finetune/workspace/novos_experimentos/ner/finetune/06_treinar_avaliar_ner_bioes.py)) e **Segmentação** ([`05_treinar_avaliar_segmentacao.py`](../../experimentos/m5_segmentacao/finetune/workspace/novos_experimentos/segmentacao/finetune/05_treinar_avaliar_segmentacao.py)) consomem o **documento integral** (`cabeçalho + corpo + assinatura`) com **janela deslizante (`max_length = 512`, `stride = 64`, sem descarte de cauda)** — exatamente a mesma estrutura contínua já pré-treinada no DAPT `hibrido_equilibrado` de M3. Não há lacuna de formato a corrigir.

##### 1.2 Densidade de sinal supervisionado (*Token-level* vs. *Sequence-level*)
- Na **Classificação (`60` classes)**, cada janela de até `512` tokens entrega **apenas 1 único rótulo escalar global** sobre `[CLS]` para ajustar `372,8M` de parâmetros — sinal esparso que se beneficia fortemente de um aquecimento MLM focado na subdistribuição (`secoes.corpo`).
- No **NER (`109.007` documentos / `332.550` janelas de treino; `205,12M` tokens)** e na **Segmentação (`199.996` documentos / `~566k` janelas totais; `238,92M` tokens)**, a perda `CrossEntropyLoss` atua **subtoken a subtoken** em dezenas de milhares de posições por lote, fornecendo gradiente denso e imediato suficiente para alinhar o encoder pós-DAPT sem precisar de pré-treino de tarefa adicional.

##### 1.3 Regime *High-Resource*, teto estatístico e precedente `BC-06`
- A literatura de adaptação em estágios (Gururangan et al., *Don't Stop Pretraining*, ACL 2020) estabelece que o ganho marginal do TAPT sobre o DAPT reduz drasticamente quando há **alta disponibilidade de dados rotulados (*high-resource*)** no mesmo subdomínio já coberto pelo DAPT (`modelo_stj PPL = 1,6708`, `modelo_bert PPL = 1,6389`, treinados exatamente sobre o PJe/TRF3).
- Esse princípio já estava codificado como hipótese experimental no protocolo [`06_tapt_mlm.py` (`BC-06`)](../../experimentos/m3_dapt/adaptacao/workspace/novos_experimentos/base_comum/adaptacao/06_tapt_mlm.py) *(ablação sobre vistas de NER inspirada no HAREM/UFPE)* e foi formalmente validado pela dispensa registrada em `docs/experimentos/ner/finetune/objetivo.md` (a fonte ficou no repositório de laboratório):
  - **NER completo (`n = 28.012` teste cego):** sem nenhum TAPT, `ner_stjiris` atingiu **`f1_cauda = 0,9486`**, `strict_micro_f1 = 0,9499`, `strict_macro_f1 = 0,9526`, `f1_macro_raros = 0,9575` e `f1_cauda = 0,9788` no subconjunto `deduplicado`, com **empate técnico** entre os três backbones ($\Delta f_{1,\text{cauda}} = 0,25\text{ pp} < 0,50\text{ pp}$), segundo `relatorio_final_ner_finetune.md` (a fonte ficou no repositório de laboratório). Além disso, o particionamento `bioes_cnj20` manteve `ids_cnj20_livres.jsonl` (`128.243` docs / `34.235` CNJ-20) intactos para eventual experimento futuro sem vazamento.
  - **Segmentação completa (`n = 25.002` teste cego):** sem nenhum TAPT, `seg_stjiris` atingiu **`CORPO ±80 = 0,99656`**, **`ASSINATURA ±80 = 1,00000` (`0` chars de erro)**, **`Span Exato F1 = 0,993627`**, `IoU Macro = 0,998824` e `ECE = 0,000435`, com `56` dos `78–98` erros residuais concentrados em documentos estruturalmente ambíguos compartilhados por todos os backbones (teto da base), conforme `relatorio_final_segmentacao_finetune.md` (a fonte ficou no repositório de laboratório).

##### 1.4 Conflito ontológico com a curadoria por Template Agressivo
- Na Classificação, o `TemplateMaskerAgressivo` abstrai nomes próprios, datas, valores e códigos previdenciários para isolar a *estrutura funcional* do ato, e descarta `CABECALHO` e `ASSINATURA_RODAPE`.
- No **NER**, esses mesmos elementos removidos ou mascarados (`POLO_ATIVO`, `POLO_PASSIVO`, `ADVOGADO`, `OAB`, `MAGISTRADO`, `ORGAO_JULGADOR`, `DATA_HORA`, `VALOR_CAUSA`, `NUMERO_PROCESSO`) **são justamente as entidades-alvo**, muitas delas localizadas exatamente nas bordas de cabeçalho e assinatura. Aplicar a mesma receita de curadoria do TAPT de classificação ao NER seria metodologicamente incompatível; portanto, manter o NER ancorado diretamente no DAPT integral (M3) preservou tanto a integridade de contexto quanto os índices de ouro.

---

#### 2. Comparativo Direto Entre as Três Trilhas Pós-DAPT

| Trilha M5 | Entrada & Contexto | Supervisão Disponível | Fez TAPT em M4? | Modelo Selecionado | Resultado Final no Teste Cego |
| --- | --- | --- | :---: | --- | --- |
| **Classificação (`60` classes)** | Só `secoes.corpo`, truncamento `cabeca_cauda` (`512` tok) | `1` rótulo global por doc (`198.755` docs treino) | **Sim (`modelo_tapt_stj`)** | **`stjiris_tapt`** | **`F1-Macro = 0,8115` (`+0,64 pp` global; `+5,15 pp` `>512`)** |
| **NER (`11` classes `BIOES`)** | Texto completo, *sliding window* `512 / stride=64` | Densa por token (`109.007` docs / `332.550` win) | **Dispensado** *(direto M3)* | **`ner_stjiris`** | **`f1_cauda = 0,9486` (`dedup 0,9788`, `-9,6%` tempo L40)** |
| **Segmentação (`3-Estados`)** | Texto completo, *sliding window* `512 / stride=64` | Densa por token (`199.996` docs / `~566k` win) | **Dispensado** *(direto M3)* | **`seg_stjiris`** | **`Span F1 = 0,99363` / `CORPO ±80 = 0,99656` / `ASSIN = 1,0000`** |

---

#### 3. Matriz de Reconciliação dos Ramos do Milestone 4

A tabela abaixo reconcilia os ramos originalmente previstos em [objetivo.md](m4_taps/objetivo.md) e no memorial de `25/11` com o estado verificado no repositório em `2026-12-07`:

| Ramo / Sub-ramo M4 | Pai Congelado (M3) | Estado Real em `2026-12-07` | Artefato / Evidência no Repositório | Destino em M5 |
| --- | --- | --- | --- | --- |
| **Classificação Funcional (`secoes.corpo`)** | `modelo_stj` (`67.212` vocab) | **Concluído e Validado** (`47.538` treino / `2.327` val, `PPL 2,1831 → 1,9735`) | [`workspace_tapt_l40/saida/modelo_tapt_stj/`](../../estatisticas/m4_tapt/tapt_classificacao/workspace_tapt/saida/modelo_tapt_stj/receita_treino.json) e [`tapt_stj_mlm/receita_manifesto.json`](../../estatisticas/m4_tapt/tapt_classificacao/receita_manifesto.json) | Alimentou `stjiris_tapt` (`F1-Macro = 0,8115`) |
| **Funcional — NER (`BIOES`)** | `modelo_stj` / `modelo_bert` | **Dispensado Formalmente** *(high-resource + `sliding window` + empate no teto)* | `docs/experimentos/ner/finetune/objetivo.md` (a fonte ficou no repositório de laboratório); [`06_tapt_mlm.py`](../../experimentos/m3_dapt/adaptacao/workspace/novos_experimentos/base_comum/adaptacao/06_tapt_mlm.py) | Seguiu direto do DAPT (`ner_stjiris`) |
| **Estrutural — Segmentação (`3-Estados`)** | `modelo_stj` / `modelo_bert` | **Dispensado Formalmente** *(teto estrutural já em `99,36%–100%` direto do DAPT)* | `relatorio_final_segmentacao_finetune.md` (a fonte ficou no repositório de laboratório) | Seguiu direto do DAPT (`seg_stjiris`) |
| **Funcional — Resumo Abstrativo** | Não aplicável *(encoder-only BERT)* | **Não aplicável a TAPT BERT** *(trilha generativa própria em M5 via QLoRA/LongT5)* | — | Tratado em modelos generativos em M5 |
| **Ramo Sequencial (`cadeias CNJ`, `10–15%`)** | `modelo_stj` / `modelo_bert` | **Escopo Futuro / Não Materializado** *(receitas `extrategia1..9` em `09_montar_corpus_tapt.py` sem execução)* | [`09_montar_corpus_tapt.py`](../../experimentos/m3_dapt/adaptacao/workspace/novos_experimentos/base_comum/adaptacao/09_montar_corpus_tapt.py) | Permanece opcional para pesquisa posterior (transição temporal de fases) |
| **Ramo Contrastivo explícito (pares similares/distintos)** | `modelo_stj` | **Não Materializado isoladamente** *(substituído na prática por curadoria `agressivo`, `long_tail_equilibrada` e currículo por PPL + Logit Adjustment em M5)* | `relatorio_final_classificacao_tipo_fino.md` (a fonte ficou no repositório de laboratório) | Fronteiras finas cobertas por `stjiris_tapt` |

---

## Parte 5 — M5: Fine-Tuning Especializado, Proêmio de Rótulos e Comparativos


> **Documento original:** [`m5_finetune_testes/relatorio.md`](m5_finetune_testes/relatorio.md)

### M5 — Relatório Consolidado de Fine-Tuning, Proêmio de Rótulos e Validação dos 4 Micro-Modelos

**Estado do Marco:** **Satisfeito e Fechado** (concluído em GPU entre `2026-11-30` e `2026-12-05`; consolidação documental integral em `2026-12-07`).

Este relatório consolida o **Milestone 5** — a transformação dos modelos fundação de [M3 (`modelo_stj`)](m3_dapt_fundacao/relatorio.md) e do TAPT de [M4 (`modelo_tapt_stj`)](m4_taps/relatorio.md) nos **quatro micro-modelos especializados do TCC** pronto-produção para [M6 (`orquestração e artefato`)](m6_orquestracao_artefato/relatorio.md): **`seg_stjiris` (Segmentação)**, **`ner_stjiris` (NER)**, **`stjiris_tapt` (Classificação de Tipo Fino)** e **`s5-nano-pje-resumo` (Resumo Abstrativo)**.

> **Estrutura do relato:** primeiro documenta-se o **Proêmio de Obtenção e Saneamento dos Rótulos nas 4 Trilhas** (incluindo os algoritmos legados de segmentação e o pipeline multi-estágio de NER via Base64 em `~1/4` dos docs, regex e sondagem `LeNER`), seguido pelos placares integrais de fine-tuning em teste cego disjunto por `CNJ-20`.

---

#### Mapa da Documentação do M5

| Documento | Papel e Conteúdo |
| --- | --- |
| **[relatorio.md](m5_finetune_testes/relatorio.md)** *(este arquivo)* | Síntese executiva, fluxo ponta a ponta, painel unificado dos 4 micro-modelos campeões, reconciliação de desvios e texto-síntese para o TCC/IEEE |
| **[00_proemio_obtencao_rotulos_4_trilhas.md](m5_finetune_testes/00_proemio_obtencao_rotulos_4_trilhas.md)** | Inventário completo de códigos `.py` e correções em código para obtenção de rótulos nas 4 trilhas (`Segmentação V1→V2`, `NER Base64 + Regex + LeNER`, `Classificação Template+LLM` e `Resumo Teacher–Student`) |
| **[01_finetune_segmentacao_e_ner.md](m5_finetune_testes/01_finetune_segmentacao_e_ner.md)** | Resultados completos na L40 (`n=25.002` Seg e `n=28.012` NER), extrapolação `Smoke → Full` (`35×` / `22,2×`), McNemar, curvas ROC/PR/ECE e escolha de `seg_stjiris` e `ner_stjiris` |
| **[04_analise_profunda_segmentacao_viterbi_buckets_e_ablacoes.md](m5_finetune_testes/04_analise_profunda_segmentacao_viterbi_buckets_e_ablacoes.md)** | Aprofundamento de Segmentação (`3-Estados Denso`): formato `np.memmap`, reacerto de buckets `v1 → v2`, DP Viterbi Monotônico $0 \to 1 \to 2$, confronto `SEG-01` / `Smokes` / `Fulls`, box plots, McNemar e 6 figuras em `figuras_seg/` |
| **[analise_segmentacao_finetune_colab.ipynb](notebooks/analise_segmentacao_finetune_colab.ipynb)** | Notebook Colab autocontido de Segmentação com metadados `buckets_cnj20`, predições `n=25.002` e código reprodutível |
| **[03_analise_profunda_ner_finetune_ablacoes_e_smokes.md](m5_finetune_testes/03_analise_profunda_ner_finetune_ablacoes_e_smokes.md)** | Confronto completo NER: ablações zero-shot (`NER-10`, `NER-11`, `NER-01`), `ner_stjiris` vs. `ner_bert` vs. `ner_stjiris_desotimizado`, pares `Smoke → Full`, box plots (11 entidades / 8 fatias / tok/s), curvas de treino e 6 figuras em `figuras_ner/` |
| **[analise_ner_finetune_colab.ipynb](notebooks/analise_ner_finetune_colab.ipynb)** | Notebook Colab autocontido com os dados reais extraídos de `resumo_experimentos/ner/` e código Python/matplotlib reprodutível para gráficos, box plots e tabelas |
| **[02_finetune_classificacao_e_resumo.md](m5_finetune_testes/02_finetune_classificacao_e_resumo.md)** | Duelo `stjiris_tapt` vs. controle na RTX 5060 Ti (`n=24.851`, `+5,15 pp` em `>512`), currículo PPL e destilação `S5-nano` LoRA BF16 (`RES-01..RES-05`, GGUF `Q4_K_M`) |
| **[06_analise_profunda_classificacao_ppl_tapt_e_60_classes.md](m5_finetune_testes/06_analise_profunda_classificacao_ppl_tapt_e_60_classes.md)** | Aprofundamento de Classificação (`60` classes): PPL determinística (`k=4`), `cls_buckets` + `curriculo_ppl_suave` + *Mega-Batch* (`97,59%` pad), escada `15k → 40k → 198,8k`, duelo `45 × 14`, box plots, LA $\tau^*=0,25$ e 6 figuras em `figuras_cls/` |
| **[analise_classificacao_finetune_colab.ipynb](notebooks/analise_classificacao_finetune_colab.ipynb)** | Notebook Colab autocontido de Classificação com perfis das 60 classes, decis PPL, curvas, confusões e gráficos reprodutíveis |
| **[05_analise_profunda_resumo_destilacao_lora_fusao_e_gguf.md](m5_finetune_testes/05_analise_profunda_resumo_destilacao_lora_fusao_e_gguf.md)** | Aprofundamento de Resumo: destilação *black-box* Teacher–Student com LoRA BF16 (`30k`), otimização de *smokes* (`b2 → b4 [OOM] → b4+GC`), fusão `res_03_s5_fundido_bf16`, GGUF `Q4_K_M` (`1/3`), box plots, Bootstrap e 6 figuras em `figuras_resumo/` |
| **[analise_resumo_finetune_colab.ipynb](notebooks/analise_resumo_finetune_colab.ipynb)** | Notebook Colab autocontido de Resumo com dados pareados (`N=2.500`), auditoria binária `safetensors`/`GGUF` e gráficos reprodutíveis |
| **[objetivo.md](m5_finetune_testes/objetivo.md)** · **[evidencias.md](m5_finetune_testes/evidencias.md)** · **[gate.md](m5_finetune_testes/gate.md)** · **[status.md](m5_finetune_testes/status.md)** · **[destaques.md](m5_finetune_testes/destaques.md)** | Governança, matriz de evidências auditadas, gate satisfeito, destaques e histórico |

---

#### Fluxo Ponta a Ponta do Milestone 5

```mermaid
flowchart LR
    P1["Proemio Seg: V1 DOM -> V2 Retencao (1.041.566) -> 250k CNJ-20"] --> F1["L40 Full SFT: 3-Estados + Viterbi Monotonico"]
    P2["Proemio NER: Base64 ~1/4 + Regex + Sondagem LeNER -> 279k BIOES"] --> F2["L40 Full SFT: 40 tags BIOES + ViterbiBIOES"]
    P3["Proemio CLS: Template Agressivo + LLM -> 60 classes (248,6k)"] --> F3["5060 Ti Full SFT: TAPT M4 + Curriculo PPL + LLRD"]
    P4["Proemio Resumo: Teacher 107,1k -> Filtros SHA-1/CNJ-20 (93,1k)"] --> F4["L40 SFT LoRA BF16: maritaca-ai/S5-nano (30k)"]
    F1 --> C1["Campeao M6: seg_stjiris (Span F1 0,99363)"]
    F2 --> C2["Campeao M6: ner_stjiris (f1_cauda 0,9486)"]
    F3 --> C3["Campeao M6: stjiris_tapt (F1-Macro 0,8115)"]
    F4 --> C4["Campeao M6: s5-nano-pje-resumo (ROUGE-L 0,6866 / GGUF 2,55 GiB)"]
```

---

#### 1. Síntese do Proêmio: Como Nasceram os Rótulos nas 4 Trilhas

Conforme detalhado no código-fonte inventariado em [00_proemio_obtencao_rotulos_4_trilhas.md](m5_finetune_testes/00_proemio_obtencao_rotulos_4_trilhas.md):

1. **Segmentação (Algoritmo Legado DOM → Motor V2 de Alta Retenção → `CNJ-20`):** o parser V1 (`segmenta_documento.py`) ancorado em `div.folha`, brasão e `"Assinado eletronicamente por:"` acertava `~95%` dos documentos, mas falhou em `55.410` casos de cabeçalho longo (`> 15` linhas). O motor V2 (`pipeline_segmentador.py` + `04_run_tratador_retencao_edge_cases.py`) isolou `10` submotivos forenses (títulos espaçados `1C`, vazamentos de *Tópico síntese* `2B`, falso `RE_POLOS` no corpo `2A`, páginas de login `3A`), recuperando **`99,87%`** (`1.041.566` docs). Em seguida, [`01_preparar_dataset_segmentacao_cnj20.py`](../../experimentos/m5_segmentacao/dataset_cnj20/workspace/novos_experimentos/segmentacao/dataset_segmentacao_cnj20/01_preparar_dataset_segmentacao_cnj20.py) e [`02_gerar_buckets_segmentacao.py`](../../experimentos/m5_segmentacao/dataset_cnj20/workspace/novos_experimentos/segmentacao/dataset_segmentacao_cnj20/02_gerar_buckets_segmentacao.py) converteram `250.000` documentos para texto plano puro (zero tags sintéticas) com trava `--min-cobertura-assinatura 0.98`, elevando a detecção de assinatura nos buckets `v2` de `57,2%–61,0%` (`v1`) para `100,00%`.
2. **NER (Base64 em `~1/4` dos Processos + Batimento Regex + Sondagem Zero-Shot `LeNER` → `BIOES`):** em `1.045.341` HTMLs, **`279.326` (`26,72%`)** continham atributos Base64 `data-polo`/`data-mostrar`, decodificados com higienização URL-safe e recomposição de *padding* (`extrai_pseudo_ner.py`). O batimento em múltiplas fases (`03_run`, `03_1_run`, `04_run` + `pipeline_ner_consolidado.py`) resolveu polimorfismo `dict` vs. `list`, promoveu `21.150` dos `26.510` parciais, tratou aditivamente `81.278` docs sem `data-polo`, extraiu 6 entidades acessórias limpas sem *boilerplate* e resolveu colisões por `(start, -(end - start))`. Na etapa zero-shot (`RELATORIO_PERFORMANCE_NER.md`), **`LeNER-large` (`24` camadas)** confirmou alta cobertura de menções (`recall = 0,8398`), mas exibiu **`f1_papel = 0,0000`** e `4,90M` predições fora do esquema — razão pela qual o dataset `BIOES` final (`279.323` docs → `109.007` treino balanceado `CNJ-20`) preservou exclusivamente os rótulos ratificados por **Base64 + Regex em código** sem contaminá-los com falsos positivos do LeNER.
3. **Classificação (`taxonomia_v1` `60` classes) e Resumo (`RES-D01` `93.120` pares):** na classificação, a suíte [`prospecta_api/`](../../experimentos/m5_classificacao/prospecta_api/workspace/novos_experimentos/classificacao/prospecta_api/README.md) consumiu os `122.087` moldes `agressivo` (`-51,17%` de chamadas pagas frente a `250k` docs + **ofuscação prévia de nomes/dados sensíveis via placeholders `<NOME_PROPRIO>`, `<COD_PREV>`, `<NUM>`**), rotulou e reconvergiu a cauda via API (\$7,83 na Rodada 1, `248.641` docs em `60` classes); já no resumo, o corpus `resumo_maior/` (`107.183` peças) foi produzido via API Runcrate com `deepseek-ai/DeepSeek-V4-Flash-0731` (script externo dedicado de geração de resumos, `--reasoning-effort none`, preferência pelo dispositivo em `PROMPT.txt`) e filtrado por SHA-1, comprimento e `RX_META_RECUSA` para `93.120` pares disjuntos por `61.605` `CNJ-20`.

---

#### 2. Placar Unificado dos 4 Micro-Modelos Campeões Entregues para M6

| Tarefa | Modelo Campeão (Artefato Final) | Base M3 / M4 (Vocab) | Massa & Split (`CNJ-20` disjunto) | Métrica Primária no Teste Cego | Ganho vs. Piso / Controle | Calibração / Confiabilidade | Hardware & Tempo |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **1. Segmentação Estrutural** | [`seg_stjiris`](../../estatisticas/m5_segmentacao/finetune/modelos_treinados/seg_stjiris/) *(3-Estados + Viterbi)* | `modelo_stj` (`67.212`) | `199.996` / `25.002` / `25.002` (`90.401` proc.) | **`Span F1 = 0,99363`**, `CORPO ±80 = 0,99656`, `ASSIN = 1,00000` | vs. `SEG-01` (`Span F1 = 0,1490` / `CORPO = 0,3220`); empate `p=0,2912` vs. `desot` com **`-8,77%` tempo** | **`ECE = 0,000435`**, `ROC-AUC = 0,99995`, **`0`** violações | L40 (`339,9 min`), `39,24 docs/s` |
| **2. NER Jurídico (`BIOES`)** | [`ner_stjiris`](../../estatisticas/m5_ner/finetune/modelos_treinados/ner_stjiris/) *(40 tags + ViterbiBIOES)* | `modelo_stj` (`67.212`) | `109.007` bal. / `27.824` / `28.012` (`75.310` proc.) | **`f1_cauda = 0,9486`**, `strict_macro = 0,9526`, **`dedup = 0,9788`** | vs. Zero-Shot **`0,0000`**; empate no teto vs. `desot` com **`-9,63%` tempo**, **`-13,5%` violações cruas** e liderança em `dedup` | `ECE = 0,00279`, `ROC-AUC Macro Ent. = 0,99994` (`OvR = 0,99992`), **`0`** violações | L40 (`312,3 min` wall; `302,9 min` tr.+eval), `52,13 docs/s` |
| **3. Classificação (`60` classes)** | [`stjiris_tapt`](../../estatisticas/m5_classificacao/tipo_fino/treino_completo_5060/stjiris_tapt/) *(so corpo Head+Tail)* | `modelo_tapt_stj` (`67.212`) | `198.755` / `24.845` / `24.851` (`90.338` proc.) | **`F1-Macro = 0,8115`**, `Acc = 84,09%`, `Top-3 = 95,75%` | **`+0,64 pp` global**, **`+1,52 pp` cauda**, **`+5,15 pp` `>512` tok** vs. `desot` | `ECE = 0,0327` (`0,0283` c/ LA), `0/60` F1=0 | 5060 Ti (`251,2m` 4 ép.), `53,24 docs/s`, `14,44 GiB` |
| **4. Resumo Abstrativo** | [`res_03_s5_fundido_bf16`](../../estatisticas/m5_resumo/destilacao/finetune/res_03_s5_fundido_bf16/) + `GGUF Q4_K_M` | `maritaca-ai/S5-nano` (`LoRA r=32`) | `30.000` / `1.000` (`N=2.500` pareado em BF16 de `93.120`) | **`ROUGE-L = 0,6866`**, `ROUGE-1/2 = 0,7607 / 0,6127` *(em BF16)* | **`+0,4192 ROUGE-L`** vs. extrativo (`p=0,0000`), **`+0,2456`** vs. zero-shot | **`Ancoragem Num. = 98,41%`** *(docs c/ núm.; `98,97%` global)*, **`Dispositivo Acc = 89,54%`**, `0%` `<think>` *(em BF16)* | L40S (`16,29 h`, `38,32 GiB` aloc. / `39.235,6 MB`), GGUF **`2,55 GiB`** |

---

#### 3. Tese Unificadora e Reconciliação com o Memorial de `25/11`

1. **Coerência mecanística nos três encoders `BERT-Large`:** quando há janela deslizante (`Segmentação` e `NER`), o modelo de vocabulário menor compensa a fragmentação gerando `+7,6%` a `+10,8%` mais tokens/janelas e empata no teto estatístico ao custo direto de **`~9%–10%` mais horas de GPU**. Quando há **orçamento rígido de `512` tokens** (`Classificação` com corte cabeça–cauda), a compressão vocabular de `67,2k` + DAPT + TAPT + currículo PPL retém mais conteúdo substantivo e converte-se em **ganho qualitativo real (`+0,64 pp` global e `+5,15 pp` em peças `> 512`)**.
2. **Desvios documentados frente ao esboço inicial de `25/11`:**
   - **DataJud `< 150k` e MCR:** a classificação de objetivo via DataJud foi abortada pelo *kill-switch*; em seu lugar nasceu a **`taxonomia_v1` (`60` classes)** sobre `secoes.corpo`, dispensando módulo MCR separado via TAPT + currículo PPL + Logit Adjustment.
   - **Qwen QLoRA → `maritaca-ai/S5-nano` LoRA BF16:** substituído por modelo híbrido *Attention + Gated DeltaNet* nativo para o português jurídico (`RES-03`), fundido em BF16 e quantizado em `Q4_K_M` (`2,55 GiB`) para caber confortavelmente em produção.
   - **Model Soup (`07_soup_tres_sementes.py`):** mantido opcional fora do gate após os vencedores com `seed = 42` superarem isoladamente todas as metas.

---

#### Síntese para o Relatório Final (TCC / IEEE)

> No Milestone 5, a obtenção em larga escala dos rótulos *silver* (gerados deterministicamente ou destilados sem auditoria humana estratificada em escala) dependeu de engenharia dedicada em código nas quatro frentes: evolução do segmentador DOM legado (`V1`) para o motor tripartite `V2` de retenção `99,87%` com remoção de tags sintéticas e trava de cobertura da assinatura (`100,00%`); consolidação do NER por decodificação Base64 URL-safe em `26,7%` do acervo, resolução polimórfica `dict/list`, parser limpo de 6 entidades acessórias e sondagem zero-shot com `LeNER-large` (`recall = 0,8398`, `f1_papel = 0,0000`, ratificando os rótulos puramente no pipeline Base64+regex em `BIOES`); rotulagem taxonômica via `prospecta_api/` sobre `122.087` templates agressivos (combinando redução de `51,17%` em tokens pagos com ofuscação prévia de nomes e identificadores pessoais) para `60` classes; e geração Teacher do resumo via API Runcrate (`deepseek-ai/DeepSeek-V4-Flash-0731` sem raciocínio explícito) seguida de curadoria para `93.120` pares livres de meta-recusas e duplicatas SHA-1. Em avaliação cega com isolamento estrito de processo (`CNJ-20` / `processo_id`), a linhagem unificada `STJ-IRIS (67,2k)` combinou **empate estatístico no teto de qualidade + ganho operacional de `~9%–10%` de velocidade** em Segmentação (`seg_stjiris`, `Span F1 = 0,99363`, `-8,77%` tempo L40) e NER (`ner_stjiris`, `f1_cauda = 0,9486`, liderança na fatia `dedup = 0,9788`, `-9,63%` tempo L40) com **ganho qualitativo real** na Classificação sob orçamento fixo de `512` tokens (`stjiris_tapt`, `F1-Macro = 0,8115`, `+0,64 pp` global e `+5,15 pp` em textos truncados `> 512`), enquanto a destilação em BF16 do `maritaca-ai/S5-nano` alcançou `ROUGE-L = 0,6866` (`+0,4192` sobre o piso extrativo, `p = 0,0000`), `98,41%` de ancoragem numérica (`98,97%` global) e `89,54%` de acurácia de dispositivo (em BF16, acompanhada do artefato `GGUF Q4_K_M` de `2,55 GiB` para *serving*).

---

> **Documento original:** [`m5_finetune_testes/objetivo.md`](m5_finetune_testes/objetivo.md)

### M5 — Objetivo

Concluir o proêmio de obtenção e saneamento de rótulos, executar o ajuste fino supervisionado (*fine-tuning*) de cada tarefa sobre o ramo correto de M3/M4 com isolamento estrito por processo (`CNJ-20` / `processo_id`), publicar a bateria comparativa em teste cego e entregar os quatro micro-modelos campeões prontos para orquestração e inferência em [M6](m6_orquestracao_artefato/relatorio.md).

- **Segmentação Estrutural (`seg_stjiris`):** sobre o DAPT congelado de M3 (`modelo_stj`), rotulagem densa em `3` estados contíguos (`CABECALHO / CORPO / ASSINATURA`) em texto plano sem marcas sintéticas `[CABECALHO]`/`[CORPO]`/`[ASSINATURA_RODAPE]` + decodificação **Viterbi Monotônica ($0 \to 1 \to 2$)**.
- **NER Jurídico (`ner_stjiris`):** sobre o DAPT congelado de M3 (`modelo_stj`), classificação `BIOES` (`40` tags, `11` classes PJe incluindo `POLO_ATIVO`, `POLO_PASSIVO`, `ADVOGADO`, `MAGISTRADO`) + **ViterbiBIOES** com pesos mestres `fp32` + `autocast bf16`, superando o `F1-pje = 0,0000` do zero-shot.
- **Classificação de Tipo Fino (`stjiris_tapt`):** sobre o TAPT de M4 (`modelo_tapt_stj`, `secoes.corpo`), classificação funcional em **`60` classes (`taxonomia_v1`)** após *kill-switch* do recorte DataJud (`< 150k`), com currículo por Pseudo-Perplexidade (`curriculo_ppl_suave`), *Mega-Batch Length Bucketing*, `LLRD = 0,95` e calibração *Logit Adjustment* (sem camada MCR isolada).
- **Resumo Abstrativo (`s5-nano-pje-resumo`):** destilação *Teacher–Student* em LoRA BF16 (`maritaca-ai/S5-nano`) sobre `secoes.corpo` pareado de `resumo_maior/`, fusão BF16 e quantização `GGUF Q4_K_M`, comparada ao piso extrativo *Head+Tail* e ao zero-shot com significância por *bootstrap* pareado.

Detalhamento técnico nos desdobramentos [00_proemio_obtencao_rotulos_4_trilhas.md](m5_finetune_testes/00_proemio_obtencao_rotulos_4_trilhas.md), [01_finetune_segmentacao_e_ner.md](m5_finetune_testes/01_finetune_segmentacao_e_ner.md) e [02_finetune_classificacao_e_resumo.md](m5_finetune_testes/02_finetune_classificacao_e_resumo.md).

---

> **Documento original:** [`m5_finetune_testes/status.md`](m5_finetune_testes/status.md)

### M5 — Status

#### Atualização — `2026-12-07` (Revisão 6 — Análise Profunda de Classificação: PPL `K=4`, `curriculo_ppl_suave`, `stjiris_tapt` vs. `desotimizado` e Notebook Colab)

- Criados o sub-relatório **[06_analise_profunda_classificacao_ppl_tapt_e_60_classes.md](m5_finetune_testes/06_analise_profunda_classificacao_ppl_tapt_e_60_classes.md)**, 6 figuras de alta resolução em `figuras_cls/` (`01` a `06`) e o notebook autocontido **[analise_classificacao_finetune_colab.ipynb](notebooks/analise_classificacao_finetune_colab.ipynb)** (todas as células executadas sem erros), cobrindo o perfil `121.735` MD5s (`k=4`), o rebalanceamento em dois níveis (`8` shards + `curriculo_ppl_suave` + *Mega-Batch* `97,59%` econ. `[PAD]`), a escada `smoke_5060 → smoke_xl → treino_completo_5060`, o duelo **`stjiris_tapt` (`0,8115`, `45 × 14`, `+5,15 pp` `>512`)** vs. `stjiris_desotimizado` (`0,8051`), *Logit Adjustment* (`τ*=0,25`), confusões e box plots.
- Atualizados [relatorio.md](m5_finetune_testes/relatorio.md), [02_finetune_classificacao_e_resumo.md](m5_finetune_testes/02_finetune_classificacao_e_resumo.md) e [evidencias.md](m5_finetune_testes/evidencias.md), fechando todas as 4 frentes de aprofundamento técnico e notebooks Colab do M5.

---

#### Atualização — `2026-12-07` (Revisão 5 — Análise Profunda de Resumo: Destilação *Black-Box Teacher–Student* em LoRA BF16 `30k`, Fusão, `GGUF Q4_K_M` e Notebook Colab)

- Criados o sub-relatório **[05_analise_profunda_resumo_destilacao_lora_fusao_e_gguf.md](m5_finetune_testes/05_analise_profunda_resumo_destilacao_lora_fusao_e_gguf.md)**, 6 figuras de alta resolução em `figuras_resumo/` (`01` a `06`) e o notebook autocontido **[analise_resumo_finetune_colab.ipynb](notebooks/analise_resumo_finetune_colab.ipynb)** (todas as células executadas sem erros), detalhando a destilação *black-box Teacher–Student* (`DeepSeek-V4-Flash-0731 → S5-nano` em LoRA BF16 `r=32`, `1,54%` treinável sobre `30.000` peças), a engenharia de *smokes* (`b=2` `120m` → `b=4` OOM → `b=4+GC` `40,3m`, `2,98×`), a fusão `res_03_s5_fundido_bf16` (`7,83 GiB`, `tie_word_embeddings=true`), a compressão `GGUF Q4_K_M` (`2,55 GiB` = `32,54%` / `3,073×` ≈ `1/3`), box plots por Top-8 tipos e `99,08%` de vitórias pareadas no `RES-05` (`N = 2.500`).
- Atualizados [relatorio.md](m5_finetune_testes/relatorio.md), [02_finetune_classificacao_e_resumo.md](m5_finetune_testes/02_finetune_classificacao_e_resumo.md) e [evidencias.md](m5_finetune_testes/evidencias.md).

---

#### Atualização — `2026-12-07` (Revisão 4 — Análise Profunda de Segmentação: `np.memmap`, Reacerto de *Buckets* `v1 → v2`, Viterbi Monotônico $0 \to 1 \to 2$ e Notebook Colab)

- Criados o sub-relatório **[04_analise_profunda_segmentacao_viterbi_buckets_e_ablacoes.md](m5_finetune_testes/04_analise_profunda_segmentacao_viterbi_buckets_e_ablacoes.md)**, 6 figuras de alta resolução em `figuras_seg/` (`01` a `06`) e o notebook autocontido **[analise_segmentacao_finetune_colab.ipynb](notebooks/analise_segmentacao_finetune_colab.ipynb)** (todas as células executadas sem erros), detalhando o formato binário `np.memmap` (`8` vetores por shard), o diagnóstico e correção do truncamento silencioso nos *buckets* (`v1 old/ → v2` com `--min-cobertura-assinatura 0.98`, economia `-9,83%` em tokens no `stjiris`), a recorrência $O(T)$ do **Viterbi Monotônico ($0 \to 1 \to 2$)** (`287–327 → 0` violações), testes de McNemar exatos (`n = 25.002`), `56` erros consensuais e box plots (`Top-15 tipos`, `7` fatias e `tok/s`).
- Atualizados [relatorio.md](m5_finetune_testes/relatorio.md), [01_finetune_segmentacao_e_ner.md](m5_finetune_testes/01_finetune_segmentacao_e_ner.md) e [evidencias.md](m5_finetune_testes/evidencias.md).

---

#### Atualização — `2026-12-07` (Revisão 3 — Análise Profunda NER: Zero-Shot como Decalque Ontológico, Ablações Full, Smokes e Notebook Colab)

- Criados o sub-relatório **[03_analise_profunda_ner_finetune_ablacoes_e_smokes.md](m5_finetune_testes/03_analise_profunda_ner_finetune_ablacoes_e_smokes.md)**, 6 figuras de alta resolução em `figuras_ner/` (`01` a `06`) e o notebook autocontido **[analise_ner_finetune_colab.ipynb](notebooks/analise_ner_finetune_colab.ipynb)** (testado integralmente com todas as 9 células de código executando sem erros), confrontando `NER-10` / `NER-11` / `NER-01` (decalques zero-shot LeNER com `F1 Papel PJe = 0,0`), os 3 modelos SFT Full (`ner_stjiris`, `ner_bert`, `ner_stjiris_desotimizado`) e seus pares `Smoke` (`smoke_stjiris`, `smoke_bertimbau`, `smoke_stjiris_desotimizado`) por entidade, fatia, calibração (`ECE`), ROC/PR, curvas de treino e box plots (`IQR`).
- Atualizados [relatorio.md](m5_finetune_testes/relatorio.md), [01_finetune_segmentacao_e_ner.md](m5_finetune_testes/01_finetune_segmentacao_e_ner.md) e [evidencias.md](m5_finetune_testes/evidencias.md) com referências cruzadas e matriz de artefatos verificada.

---

#### Atualização — `2026-12-07` (Revisão 2 — Precisões sobre `prospecta_api/` e Pipeline Externo de Resumo `DeepSeek-V4-Flash-0731`)

- Explicitado em [00_proemio_obtencao_rotulos_4_trilhas.md](m5_finetune_testes/00_proemio_obtencao_rotulos_4_trilhas.md), [relatorio.md](m5_finetune_testes/relatorio.md) e [evidencias.md](m5_finetune_testes/evidencias.md) que a rotulagem via [`novos_experimentos/classificacao/prospecta_api/`](../../experimentos/m5_classificacao/prospecta_api/workspace/novos_experimentos/classificacao/prospecta_api/README.md) obteve duplo ganho com os templates validados (redução de `51,17%` nas chamadas pagas + ofuscação prévia de nomes e dados sensíveis antes do envio à API), e retificado que a massa Teacher de resumo (`resumo_maior/`, `107.183` arquivos) foi produzida por pipeline externo dedicado (`resumir_pecas.py` + `PROMPT.txt`, `deepseek-ai/DeepSeek-V4-Flash-0731`, `--reasoning-effort none`).

---

#### Atualização — `2026-12-07`

**Fechado nos 4 Micro-Modelos de Produção.** A documentação de M5 foi consolidada com o mapeamento integral dos pipelines de obtenção de rótulos (`.py`) e os resultados completos de fine-tuning em teste cego:

- **Relatório e desdobramentos criados:** [relatorio.md](m5_finetune_testes/relatorio.md), [00_proemio_obtencao_rotulos_4_trilhas.md](m5_finetune_testes/00_proemio_obtencao_rotulos_4_trilhas.md), [01_finetune_segmentacao_e_ner.md](m5_finetune_testes/01_finetune_segmentacao_e_ner.md) e [02_finetune_classificacao_e_resumo.md](m5_finetune_testes/02_finetune_classificacao_e_resumo.md).
- **Proêmio documentado nas 4 frentes:** algoritmos legados de segmentação (`V1 → V2` com retenção `99,87%` e trava de assinatura `v2`), pipeline multi-fase de NER (`Base64` em `279.326` docs, resolução `dict/list`, regex acessórias limpas, resolução de colisões e diagnóstico zero-shot `LeNER` `recall=0,8398` / `f1_papel=0`), rotulagem por Template Agressivo (`60` classes `taxonomia_v1`) e curadoria Teacher–Student de resumo (`107.183 → 93.120` pares).
- **Campeões validados para M6:** `seg_stjiris` (`Span F1 = 0,99363`), `ner_stjiris` (`f1_cauda = 0,9486`), `stjiris_tapt` (`F1-Macro = 0,8115`) e `s5-nano-pje-resumo` (`ROUGE-L = 0,6866`, `Dispositivo = 89,54%` em BF16; `GGUF Q4_K_M` `2,55 GiB`).
- **Governança atualizada:** [objetivo.md](m5_finetune_testes/objetivo.md), [evidencias.md](m5_finetune_testes/evidencias.md), [gate.md](m5_finetune_testes/gate.md) e [destaques.md](m5_finetune_testes/destaques.md).

---

> **Registro Histórico Arquivado (`2026-11-28`, superado pelo fechamento de `2026-12-07` acima):** naquela data apenas o diagnóstico zero-shot estava concluído e restavam em aberto cabeças treinadas, QLoRA/LoRA do resumo, batimento e bateria com VRAM — todos encerrados nas revisões acima (com exceção da camada MCR isolada, formalmente dispensada, e do re-teste `N=2.500` em `Q4_K_M`, listado como limitação).

---

> **Documento original:** [`m5_finetune_testes/gate.md`](m5_finetune_testes/gate.md)

### M5 — Gate

Estado: **Satisfeito e Fechado** em **2026-12-07**. Todos os requisitos exigidos para liberar a abertura de **M6** foram medidos, auditados e gravados em disco com isolamento estrito de processo (`CNJ-20` / `processo_id`).

| Critério do Gate | Resultado Entregue e Medido | Status |
| --- | --- | :---: |
| **Métrica em val/teste + semente + pai M3/M4** | Todas as `4` tarefas gravaram `seed = 42`, identificação explícita de pai (`modelo_stj` para Seg/NER, `modelo_tapt_stj` para CLS, `maritaca-ai/S5-nano` para Resumo) e curvas em validação e teste cego disjunto | **OK** |
| **Segmentação acima da âncora sem tags** | `seg_stjiris`: `CORPO ±80 = 0,99656`, `ASSINATURA = 1,00000` (`0` chars erro), `Span F1 = 0,99363` em texto plano sem marcas `[CABECALHO]`/`[CORPO]`/`[ASSINATURA_RODAPE]`, superando o piso `SEG-01` (`CORPO ±80 = 0,3220`; `Span F1 = 0,1490`) | **OK** |
| **NER acima do zero-shot (`0,0000`)** | `ner_stjiris` (`BIOES` + `ViterbiBIOES`): `f1_cauda = 0,9486`, `MAGISTRADO = 1,0000`, `ADVOGADO = 0,9270`, `POLO_ATIVO = 0,9189`, `dedup = 0,9788` contra `0,0000` de papel no zero-shot | **OK** |
| **Classificação e regra DataJud / MCR** | Antiga subtarefa DataJud (`< 150k`) abortada pelo *kill-switch*; substituída pela `taxonomia_v1` (`60` classes, `248.641` docs). `stjiris_tapt` entregou `F1-Macro = 0,8115` (`+0,64 pp` global e `+5,15 pp` `> 512` tok vs. `desotimizado`), sem necessidade de camada MCR isolada (e com dispensa documentada no gate) | **OK** |
| **Resumo aluno vs. piso extrativo e zero-shot** | `s5_lora_30k`: `ROUGE-L = 0,6866` (`+0,4192` vs. extrativo *Head+Tail* `0,2674`, *bootstrap* `p = 0,0000`; `+0,2456` vs. zero-shot `0,4410`), `Ancoragem Num. = 98,41%` (`98,97%` global), `Dispositivo Acc = 89,54%` (medidos em BF16), fusão BF16 + `GGUF Q4_K_M` (`2,55 GiB`) | **OK** |
| **VRAM e eficiência medidos na bateria** | RTX 5060 Ti medida em Classificação (`14,44 GiB`, `53,24 docs/s`); NVIDIA L40 medida em Segmentação (`339,9 min`, `39,24 docs/s`), NER (`312,3 min` wall, `52,13 docs/s`, `21,26 GiB` / `21,77 GB`); NVIDIA L40S em Resumo (`16,29 h`, `38,32 GiB` aloc. / `39.235,6 MB`), com regressão contra controles (`desotimizado` e zero-shot) | **OK** |
| **Model Soup (`07_soup_tres_sementes.py`)** | Opcional pós-bateria; dispensado no ciclo atual por superação direta das metas com `seed = 42` | **Dispensado** |

---

> **Documento original:** [`m5_finetune_testes/evidencias.md`](m5_finetune_testes/evidencias.md)

### M5 — Evidências

| Afirmação | Estatuto | Fonte |
| --- | --- | --- |
| **Proêmio Segmentação:** V1 DOM → motor V2 (`10` submotivos em `55.410` *edge cases*, `99,87%` retenção) → `250.000` docs `CNJ-20` sem tags sintéticas e trava `ASSINATURA >= 0,98` | **Verificado** em código e JSON | `segmenta_documento.py`; `pipeline_segmentador.py`; `04_run_tratador_retencao_edge_cases.py`; [`01_preparar_dataset_segmentacao_cnj20.py`](../../experimentos/m5_segmentacao/dataset_cnj20/workspace/novos_experimentos/segmentacao/dataset_segmentacao_cnj20/01_preparar_dataset_segmentacao_cnj20.py); [`manifesto_segmentacao_cnj20.json`](../../estatisticas/m5_segmentacao/dataset_cnj20/manifesto_segmentacao_cnj20.json) |
| **Proêmio NER:** Base64 (`279.326 / 1.045.341` ≈ 1/4), sanitização URL-safe, batimento (`198.048` + `81.278`), revalidação (`21.150 / 26.510`), `RE_*` limpas, resolução de colisões, `LeNER` (`f1_papel=0`, `recall=0,8398`), `279.323 BIOES` (`109.007` treino) | **Verificado** em código, JSON e relatório | `extrai_pseudo_ner.py`; `03_run_validacao_batimento.py`; `03_1_run_validacao_batimento.py`; `pipeline_ner_consolidado.py`; `RELATORIO_PERFORMANCE_NER.md`; [`01_reorganizar_bioes_cnj20.py`](../../experimentos/m5_ner/finetune/workspace/novos_experimentos/ner/finetune/01_reorganizar_bioes_cnj20.py); [`manifesto_bioes_cnj20.json`](../../estatisticas/m5_ner/dataset_bioes_cnj20/bioes_cnj20/manifesto_bioes_cnj20.json) |
| **Proêmio Classificação & Resumo:** `prospecta_api/` sobre `122.087` moldes ofuscados/desduplicados (`-51,17%` chamadas pagas + LGPD) → `60` classes (`248.641` docs) + PPL `k=4`; resumo Teacher em `DeepSeek-V4-Flash-0731` (`--reasoning-effort none`, `104.482` ok nos 3 logs, \$18,78 + \$4,06 nos lotes pagos) → `93.120` pares (`61.605` `CNJ-20`) | **Medido** em código, logs e JSON | [`prepara_template_classificador.py`](../../experimentos/m5_classificacao/preparacao/workspace/novos_experimentos/classificacao/prepara_template_classificador.py); [`criar_label_corpo.py`](../../experimentos/m5_classificacao/prospecta_api/workspace/novos_experimentos/classificacao/prospecta_api/criar_label_corpo.py); [`PROMPT_LABEL_CORPO.txt`](../../experimentos/m5_classificacao/prospecta_api/workspace/novos_experimentos/classificacao/prospecta_api/PROMPT_LABEL_CORPO.txt); [`PROMPT_CAUDA_LONGA.txt`](../../experimentos/m5_classificacao/prospecta_api/workspace/novos_experimentos/classificacao/prospecta_api/PROMPT_CAUDA_LONGA.txt); [`gerar_split_processo.py`](../../experimentos/m5_classificacao/preparacao/workspace/novos_experimentos/classificacao/gerar_split_processo.py); [`perfil_etiquetas_finetuning.py`](../../experimentos/m5_classificacao/tipo_fino/workspace/novos_experimentos/classificacao/tipo_fino/perfil_etiquetas_finetuning.py); pipeline externo `resumo_receita_deepseek_script/{resumir_pecas.py,PROMPT.txt,lote_metrics*.jsonl}`; [`01_preparar_dataset_resumo_cnj20.py`](../../experimentos/m5_resumo/destilacao/workspace/novos_experimentos/resumo/destilacao/01_preparar_dataset_resumo_cnj20.py); [`relatorio_curadoria.json`](../../estatisticas/m5_resumo/destilacao/dataset_cnj20/relatorio_curadoria.json) |
| **Campeão Segmentação (`seg_stjiris`), *Buckets* `v2` e Ablações (`seg_bert`, `seg_stjiris_desotimizado`, `seg_smoke_*`):** `CORPO ±80 = 0,99656`, `CORPO 0 ch = 0,99044` (McNemar `p=0,0314` vs. `bert`), `ASSINATURA = 1,00000`, `Span F1 = 0,99363`, `ECE = 0,000435`, `-8,77%` tempo L40 vs. `desot`, Viterbi `287 → 0`, extrapolação `35×` (`-1,20%`), `-9,83%` tokens nos *buckets* `v2` vs. piso `SEG-01` (`Span F1 = 0,1490`; `CORPO ±80 = 0,3220`); 6 PNGs + notebook Colab | **Medido** em `buckets_cnj20`, teste cego (`n = 25.002`) e telemetria | [`02_gerar_buckets_segmentacao.py`](../../experimentos/m5_segmentacao/dataset_cnj20/workspace/novos_experimentos/segmentacao/dataset_segmentacao_cnj20/02_gerar_buckets_segmentacao.py); [`05_treinar_avaliar_segmentacao.py`](../../experimentos/m5_segmentacao/finetune/workspace/novos_experimentos/segmentacao/finetune/05_treinar_avaliar_segmentacao.py); [`telemetria_segmentacao.py`](../../experimentos/m5_segmentacao/finetune/workspace/novos_experimentos/segmentacao/finetune/telemetria_segmentacao.py); [`01_baseline_ancoras.py`](../../experimentos/m5_segmentacao/fronteira/workspace/novos_experimentos/segmentacao/fronteira/01_baseline_ancoras.py); [`receita_manifesto.json` (`stjiris`)](../../estatisticas/m5_segmentacao/dataset_cnj20/buckets_cnj20/stjiris/receita_manifesto.json); [`seg_stjiris`](../../estatisticas/m5_segmentacao/finetune/modelos_treinados/seg_stjiris/relatorio_avaliacao_test.json); [`seg_bert`](../../estatisticas/m5_segmentacao/finetune/modelos_treinados/seg_bert/relatorio_avaliacao_test.json); [`seg_stjiris_desotimizado`](../../estatisticas/m5_segmentacao/finetune/modelos_treinados/seg_stjiris_desotimizado/relatorio_avaliacao_test.json); [`seg_smoke_stjiris`](../../estatisticas/m5_segmentacao/finetune/modelos_treinados/seg_smoke_stjiris/relatorio_avaliacao_test.json); [`seg_smoke_bert`](../../estatisticas/m5_segmentacao/finetune/modelos_treinados/seg_smoke_bert/relatorio_avaliacao_test.json); [`seg_smoke_stjiris_desotimizado`](../../estatisticas/m5_segmentacao/finetune/modelos_treinados/seg_smoke_stjiris_desotimizado/relatorio_avaliacao_test.json); `relatorio_final_segmentacao_finetune.md` (a fonte ficou no repositório de laboratório); [`analise_segmentacao_finetune_colab.ipynb`](notebooks/analise_segmentacao_finetune_colab.ipynb); [`04_analise_profunda_segmentacao_viterbi_buckets_e_ablacoes.md`](m5_finetune_testes/04_analise_profunda_segmentacao_viterbi_buckets_e_ablacoes.md) |
| **Campeão NER (`ner_stjiris`) e Ablações (`ner_bert`, `ner_stjiris_desotimizado`, `smoke_*`, `NER-10/11`):** `f1_cauda = 0,9486`, `strict_macro = 0,9526`, `dedup = 0,9788`, `MAGISTRADO = 1,0000`, `ADVOGADO = 0,9270`, `POLO_ATIVO = 0,9189`, `ECE = 0,00279`, `-9,63%` tempo L40; zero-shots `NER-10` (`F1_pje=0,0`, `R=0,6663`) e `NER-11` (`F1_pje=0,0`, `R=0,7997`); 6 figuras PNG e notebook Colab reproduzível | **Medido** em teste cego (`n = 28.012`), telemetria e sondas zero-shot | [`06_treinar_avaliar_ner_bioes.py`](../../experimentos/m5_ner/finetune/workspace/novos_experimentos/ner/finetune/06_treinar_avaliar_ner_bioes.py); `relatorio_final_ner_finetune.md` (a fonte ficou no repositório de laboratório); [`ner_stjiris`](../../estatisticas/m5_ner/finetune/modelos_treinados/ner_stjiris/relatorio_avaliacao_test.json); [`ner_bert`](../../estatisticas/m5_ner/finetune/modelos_treinados/ner_bert/relatorio_avaliacao_test.json); [`ner_stjiris_desotimizado`](../../estatisticas/m5_ner/finetune/modelos_treinados/ner_stjiris_desotimizado/relatorio_avaliacao_test.json); [`smoke_stjiris`](../../estatisticas/m5_ner/finetune/modelos_treinados/smoke_stjiris/relatorio_avaliacao_test.json); [`smoke_bertimbau`](../../estatisticas/m5_ner/finetune/modelos_treinados/smoke_bertimbau/relatorio_avaliacao_test.json); [`smoke_stjiris_desotimizado`](../../estatisticas/m5_ner/finetune/modelos_treinados/smoke_stjiris_desotimizado/relatorio_avaliacao_test.json); `NER-10`; `NER-11`; [`analise_ner_finetune_colab.ipynb`](notebooks/analise_ner_finetune_colab.ipynb); [`03_analise_profunda_ner_finetune_ablacoes_e_smokes.md`](m5_finetune_testes/03_analise_profunda_ner_finetune_ablacoes_e_smokes.md) |
| **Campeão Classificação (`stjiris_tapt`), PPL (`K=4`), *Buckets* e Duelo `45 × 14`:** `F1-Macro = 0,8115` (`+0,64 pp` vs. `0,8051`; `+0,89 pp` pareado na ép. `3.0`), `cauda = 0,6905` (`+1,52 pp`), `>512 = 0,7004` (`+5,15 pp`), `121.735` MD5s (`k=4`), `97,59%` econ. padding, `14,44 GiB` RTX 5060 Ti, `53,24 docs/s`; 6 PNGs + notebook Colab | **Medido** em teste cego (`n = 24.851`), *schedules* PPL e sondagens `smoke_5060` / `smoke_xl` | [`02_treinar_avaliar_cls_tipo_fino.py`](../../experimentos/m5_classificacao/tipo_fino/workspace/novos_experimentos/classificacao/tipo_fino/02_treinar_avaliar_cls_tipo_fino.py); `perfil_etiquetas_finetuning.json`; [`receita_manifesto.json` (`cls_buckets`)](../../estatisticas/m5_classificacao/tipo_fino/cls_buckets/stjiris/receita_manifesto.json); [`comparativo_modelos.json`](../../estatisticas/m5_classificacao/tipo_fino/treino_completo_5060/comparativo_modelos.json); [`stjiris_tapt/relatorio_experimento.json`](../../estatisticas/m5_classificacao/tipo_fino/treino_completo_5060/stjiris_tapt/relatorio_experimento.json); [`stjiris_desotimizado/relatorio_experimento.json`](../../estatisticas/m5_classificacao/tipo_fino/treino_completo_5060/stjiris_desotimizado/relatorio_experimento.json); [`protocolo.json`](../../estatisticas/m5_classificacao/tipo_fino/protocolo.json); `relatorio_final_classificacao_tipo_fino.md` (a fonte ficou no repositório de laboratório); [`analise_classificacao_finetune_colab.ipynb`](notebooks/analise_classificacao_finetune_colab.ipynb); [`06_analise_profunda_classificacao_ppl_tapt_e_60_classes.md`](m5_finetune_testes/06_analise_profunda_classificacao_ppl_tapt_e_60_classes.md) |
| **Campeão Resumo (`s5-nano` LoRA BF16 `30k`), Fusão e `GGUF Q4_K_M`:** `ROUGE-L = 0,6866` (`+0,4192` vs. extrativo, `p=0,0000`, `99,08%` vitórias pareadas), `Ancoragem = 98,41%` (`98,97%` global), `Dispositivo = 89,54%` (medidos em BF16), LoRA `r=32` (`64,93M` = `1,54%`), *smokes* `b2` → `b4+GC` (`2,98×`), fusão BF16 (`7,83 GiB`, `tie_word_embeddings=true`), `GGUF Q4_K_M` (`2,55 GiB` = `32,54%` / `3,073×` menor; validado em M6); 6 PNGs + notebook Colab | **Medido** em teste pareado (`N = 2.500`), *smokes* e cabeçalhos binários `safetensors`/`GGUF` | [`03_treinar_avaliar_s5_nano.py`](../../experimentos/m5_resumo/destilacao/workspace/novos_experimentos/resumo/destilacao/03_treinar_avaliar_s5_nano.py); [`05_comparar_resumos.py`](../../experimentos/m5_resumo/destilacao/workspace/novos_experimentos/resumo/destilacao/05_comparar_resumos.py); [`06_inferencia_resumo_s5.py`](../../experimentos/m5_resumo/destilacao/workspace/novos_experimentos/resumo/destilacao/06_inferencia_resumo_s5.py); [`comparativo.json`](../../estatisticas/m5_resumo/destilacao/finetune/comparativo_final/comparativo.json); [`relatorio_treino.json` (`30k`)](../../estatisticas/m5_resumo/destilacao/finetune/res_03_s5_lora_bf16_30k/relatorio_treino.json); [`relatorio_treino.json` (`b4+GC`)](../../estatisticas/m5_resumo/destilacao/finetune/res_03_smoke_fast_b4_gc/relatorio_treino.json); [`relatorio_treino.json` (`smoke b2`)](../../estatisticas/m5_resumo/destilacao/finetune/res_03_smoke_s5_lora/relatorio_treino.json); [`relatorio_fusao.json`](../../estatisticas/m5_resumo/destilacao/finetune/res_03_s5_fundido_bf16/relatorio_fusao.json); `s5-nano-pje-resumo-bf16.gguf`; `s5-nano-pje-resumo-Q4_K_M.gguf`; [`analise_resumo_finetune_colab.ipynb`](notebooks/analise_resumo_finetune_colab.ipynb); [`05_analise_profunda_resumo_destilacao_lora_fusao_e_gguf.md`](m5_finetune_testes/05_analise_profunda_resumo_destilacao_lora_fusao_e_gguf.md) |
| **DataJud objetivo (`<150k`), MCR isolada e Model Soup (`07_soup`)** | **Abortado / Dispensado** formalmente | `01_consolidado.md` (a fonte ficou no repositório de laboratório); [`07_soup_tres_sementes.py`](../../experimentos/m5_ner/avaliacao/workspace/novos_experimentos/ner/avaliacao/07_soup_tres_sementes.py) |

---

> **Documento original:** [`m5_finetune_testes/destaques.md`](m5_finetune_testes/destaques.md)

### M5 — Destaques

- **Segmentação (`seg_stjiris`):** salto do piso heurístico `SEG-01` (`Span F1 = 0,1490`; `CORPO ±80 = 0,3220`) para `Span F1 = 0,99363`, `CORPO ±80 = 0,99656`, `ASSINATURA = 1,00000` e `0` violações pós-Viterbi (`287 → 0`), empatando no teto estatístico com o controle `29,8k` (`p = 0,2912`) em `-8,77%` de tempo na `L40`.
- **NER (`ner_stjiris`):** salto de `F1-PJe = 0,0000` (zero-shot) para `f1_cauda = 0,9486`, `strict_macro = 0,9526` e `dedup = 0,9788` (`0` violações pós-ViterbiBIOES, `ECE = 0,00279`), empatando no teto com `desotimizado` (`0,9506`) em `-9,63%` de tempo e com `-13,5%` violações pré-Viterbi.
- **Classificação (`stjiris_tapt`, `60` classes):** `F1-Macro = 0,8115`, `Acc = 84,09%`, liderança em `45` de `60` classes vs. `14` do controle e `+5,15 pp` (`0,7004` vs. `0,6489`) em peças longas truncadas `> 512` tokens na `RTX 5060 Ti`.
- **Resumo (`S5-nano` LoRA BF16 `30k`):** `ROUGE-L = 0,6866` (`+0,4192` sobre extrativo, `p = 0,0000`), `Dispositivo Acc = 89,54%` e `Ancoragem = 98,41%` (`98,97%` global) medidos em `BF16` (`N = 2.500`), com artefato `GGUF Q4_K_M` (`2,55 GiB`) para *serving*.
- **Limites documentados:** rótulos *silver* sem auditoria humana estratificada em escala e reavaliação pareada `N = 2.500` em `Q4_K_M` pendente.

---

> **Documento original:** [`m5_finetune_testes/00_proemio_obtencao_rotulos_4_trilhas.md`](m5_finetune_testes/00_proemio_obtencao_rotulos_4_trilhas.md)

### Desdobramento 0 — Proêmio: Obtenção e Saneamento dos Rótulos nas 4 Trilhas (`Segmentação`, `NER`, `Classificação` e `Resumo`)

Antes do ajuste fino supervisionado (*fine-tuning*), o Milestone 5 dependeu de **quatro pipelines independentes de geração, auditoria e saneamento de rótulos** — nenhum deles proveniente de anotação manual direta sobre o milhão de peças do PJe/TRF3. Este proêmio cataloga os **scripts `.py` exatos**, os **problemas reais encontrados durante a extração** e as **soluções implementadas em código** em cada trilha.

---

#### Visão Geral dos Quatro Proêmios de Rotulagem

| Trilha | Origem do Sinal de Rótulo | Principais Códigos `.py` Envolvidos | Problema Crítico Resolvido em Código | Massa Canônica Entregue a M5 |
| --- | --- | --- | --- | --- |
| **1. Segmentação** | Algoritmo DOM legado (V1) → Motor V2 + Data Quality | `segmenta_documento.py` → `pipeline_segmentador.py` + `04_run_tratador_retencao_edge_cases.py` → `01_preparar_dataset_segmentacao_cnj20.py` + `02_gerar_buckets_segmentacao.py` | `55.410` falsos cabeçalhos longos (`>15` linhas), páginas de login `3A`, remoção das tags `[CABECALHO]`/`[CORPO]`/`[ASSINATURA_RODAPE]` e truncamento silencioso de assinatura | `1.041.566` segmentados (`99,87%`) → `250.000` `CNJ-20` (`90.401` proc., `0` colisões) |
| **2. NER** | Metadado Base64 (`~1/4` dos docs) + Regex acessórias + Sondagem Zero-Shot (`LeNER`) + Consolidação | `checa_perfil.py`, `extrai_pseudo_ner.py`, `03_run_validacao_batimento.py`, `pipeline_ner_consolidado.py`, `01_zeroshot_lener.py`, `02_exportar_formatos_ner.py`, `01_reorganizar_bioes_cnj20.py` | Base64 URL-safe/padding, schema `dict` vs. `list` em `data-polo`, `26.510` parciais, `81.278` sem `data-polo`, *boilerplate* em acessórias, colisão de spans e *mismatch* ontológico com `LeNER` (`f1_papel=0`) | `279.323` `BIOES` (`40` tags, `75.310` `CNJ-20`) → `109.007` treino balanceado |
| **3. Classificação** | Templates Agressivos `md5` (`secoes.corpo`) + API `prospecta_api/` + Homologação | `prepara_template_classificador.py`, `prospecta_api/{criar_label_corpo,reclassificar_cauda_longa,auditar_e_propagar_rotulos}.py`, `PROMPT_LABEL_CORPO.txt`, `PROMPT_CAUDA_LONGA.txt`, `gerar_split_processo.py`, `perfil_etiquetas_finetuning.py` | **Duplo ganho do template antes da API paga:** deduplicação `250k → 122.087` moldes (`-51,17%` chamadas, *prefix cache* `71,9%`, \$7,83) **+ ofuscação prévia de nomes/dados pessoais (LGPD)**; fechamento em `60` classes (`taxonomia_v1`), *kill-switch* DataJud `<150k` e PPL `k=4` | `248.641` docs (`90.338` proc., `60` classes) → `198.755 / 24.845 / 24.851` |
| **4. Resumo** | API Runcrate `DeepSeek-V4-Flash-0731` (pipeline externo dedicado) → `resumo_maior/` → Filtros SHA-1/`CNJ-20` | Pipeline externo (`resumir_pecas.py`, `PROMPT.txt`) → `01_preparar_dataset_resumo_cnj20.py` + `telemetria_resumo.py` | `--reasoning-effort none` (zerando `thinking` na API Runcrate), `temperature=0`, `max_tokens=300`, preferência pelo dispositivo sobre ementa (`PROMPT.txt`), deduplicação SHA-1 e bloqueio de `<think>` (`RX_META_RECUSA`) | `107.183` brutos (`104.482` ok nos 3 logs principais) → `93.120` pares (`86,88%`) em `61.605` `CNJ-20` |

---

#### 1. Segmentação Estrutural: Algoritmo Legado V1 DOM → Motor V2 de Alta Retenção → Texto Plano `CNJ-20`

A rotulagem estrutural em 3 estados (`CABECALHO` / `CORPO` / `ASSINATURA`) nasceu de um **algoritmo determinístico sobre a árvore DOM HTML** (V1), evoluiu para um **motor tripartite de 2 estágios** (V2) para recuperar dezenas de milhares de anomalias e só então foi convertida para **texto plano com offsets exatos sem tags HTML nem marcadores sintéticos**.

##### Cadeia completa em `.py`
1. **Algoritmo Legado V1 (DOM HTML):** `segmenta_documento.py` — localiza `div.folha` / `#j_id26`, detecta a 1ª imagem `data:image/` antes da assinatura (brasão de cabeçalho), busca `imgSign.png` ou `"Assinado eletronicamente por:"` (assinatura), separa rodapés de UI (`"Imprimir"`, `"Gerar PDF"`) e usa `TEOR_INICIO_RE` + `POLO_ROTULO_RE` para delimitar o início do corpo.
2. **Motor V2 Tripartite e Auditoria Forense dos *Edge Cases*:**
   - `pipeline_segmentador.py` (`detectar_cortes_segmentacao` V1 + `consertar_corte_cabecalho_v2`);
   - `01_run_gerar_massa_segmentacao.py` e `02_run_data_quality_cabecalho.py`;
   - `03_analisar_edge_cases_cabecalho.py` e `04_run_tratador_retencao_edge_cases.py`.
3. **Dataset Canônico e Buckets `np.memmap` sem Tags Sintéticas:**
   - [`01_preparar_dataset_segmentacao_cnj20.py`](../../experimentos/m5_segmentacao/dataset_cnj20/workspace/novos_experimentos/segmentacao/dataset_segmentacao_cnj20/01_preparar_dataset_segmentacao_cnj20.py) e [`02_gerar_buckets_segmentacao.py`](../../experimentos/m5_segmentacao/dataset_cnj20/workspace/novos_experimentos/segmentacao/dataset_segmentacao_cnj20/02_gerar_buckets_segmentacao.py).

##### Problemas concretos encontrados e corrigidos nos arquivos `.py`

| Problema Diagnóstico no Corpus | Onde Foi Resolvido em Código | Correção Implementada | Efeito Medido |
| --- | --- | --- | --- |
| **`55.410` documentos com cabeçalho `> 15` linhas (`delimitado_correcao/`)** | `03_analisar_edge_cases_cabecalho.py` e `04_run_tratador_retencao_edge_cases.py` | Taxonomia em `10` submotivos: preservou `1A/1B` (cabeçalhos duplos JEF/TR/CPE e litisconsórcios reais), reparou `1C` (título espaçado `C E R T I D Ã O` preso ao fim do cabeçalho) e `2A–2E` (*Tópico síntese do julgado* e falso `RE_POLOS` no meio da sentença puxando o corte para o fim, cabeçalho repetido em acórdãos) via `compactar_titulo_estrito` + `TITULOS_COMPACTOS_V2` | Retenção final de **`1.041.566 / 1.042.904` (`99,87%`)** no corpus segmentado |
| **Lixo de coleta (`3A` página de login PJe / `3C` fundidos)** | `pipeline_segmentador.py` (`RE_PAGINA_LOGIN_PJE`) + `04_run_tratador_retencao_edge_cases.py` | Segregação estrita de sessões expiradas e outliers em `falha_segmento/` fora da massa de treino | Expurgo automático de `~1.338` arquivos corrompidos |
| **Risco de vazamento de tags `[CABECALHO]` / `[CORPO]` / `[ASSINATURA_RODAPE]`** | `01_preparar_dataset_segmentacao_cnj20.py` | Reconstrói texto plano puro usando apenas `posicoes/` e `dapt_mlm_250000`, validando `desalinhamentos_posicoes = 0` e `diff_tamanho_chars = 0` | `250.000` docs válidos em `90.401` `CNJ-20` disjuntos (`TV = 0,001065`) |
| **Truncamento silencioso de cauda nos buckets `v1` (`old/`)** | `02_gerar_buckets_segmentacao.py` | Adição da trava `--min-cobertura-assinatura 0.98` na regeneração `v2`, garantindo janela final para o rótulo `2` (`ASSINATURA`) | `ASSINATURA ±80` subiu de `57,2%–61,0%` (`v1`) para **`100,0000%` (`0` chars de erro)** em `v2` |

---

#### 2. NER Jurídico: Base64 Nativo (`~1/4` dos Docs) + Sondagem Zero-Shot `LeNER` + Ratificação por Regex e Código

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

##### Parte 1 — Descoberta e Decodificação Base64 (`~26,7%` do acervo bruto)
- **Códigos `.py`:** `checa_perfil.py`, `extrai_pseudo_ner.py`, `01_run_descoberta_base64.py` e `02_run_extracao_pseudo_label.py`.
- **Problemas resolvidos em código:**
  - Dos `1.045.341` HTMLs coletados, apenas **`279.326` (`26,72%`, ~1/4 dos processos/documentos)** traziam atributos `data-polo` ou `data-mostrar` codificados em Base64 dentro de elementos DOM (`div[data-polo], div[data-mostrar]`).
  - `extrai_pseudo_ner.py` (L46–57) corrige quebras `\n`/`\r`/espaços, converte variante **URL-safe (`-`/`_`) para padrão (`+`/`/`)**, recompõe o *padding* múltiplo de `4` (`'=' * padding`) e decodifica UTF-8 para JSON.

##### Parte 2 — Batimento `Parser × Base64`, Revalidação e Enriquecimento por Regex e Código
- **Códigos `.py`:** `checa_label.py`, `checa_match.py`, `revalidador.py`, `03_run_validacao_batimento.py`, `03_1_run_validacao_batimento.py`, `04_run_revalidacao_ataque.py`, os scripts exploratórios de schema `testa_revalida_batimento_ataque.py`, `testa_revalida_batimento_ataque_list.py`, `testa_revalida_batimento_dict.py` e o consolidador final `pipeline_ner_consolidado.py` / `05_run_pipeline_consolidado_limpo.py`.
- **Problemas concretos resolvidos em código:**
  1. **Polimorfismo de schema em `data-polo`:** nos JSONs extraídos do Base64, `polo_ativo` e `polo_passivo` variam entre `list` de dicionários e `dict` único, enquanto representantes (`ADVOGADO`, `PROCURADOR`, `DEFENSOR`) vêm como strings concatenadas com papel e OAB. `decodificar_descoberta_tem` (`pipeline_ner_consolidado.py`, L147–260) e os scripts `testa_revalida_*` normalizam ambos os esquemas e separam `nome` limpo, `oab`, `oab_uf` e `oab_numero` via `RE_REPRESENTANTE`.
  2. **Revalidação dos `26.510` casos `MATCH_PARCIAL`:** no 1º batimento (`135.774` docs), divergências de acento, pontuação e abreviação causavam falsas falhas (`19,53%`). `checa_match.py` + `04_run_revalidacao_ataque.py` promoveram **`21.150 / 26.510` (`79,8%`)** para `MATCH_TOTAL`; na varredura integral (`279.326` docs), ficaram **`191.924` Match Total**, **`6.110` Parcial** e **`14` Sem Match** (`198.048` em `consolidado/`).
  3. **Tratamento aditivo dos `81.278` documentos sem `data-polo`:** `99,8%` deles possuíam apenas `data-mostrar` (dados do documento sem metadado de polos). O script `03_1_run_validacao_batimento.py` extraiu exclusivamente as entidades acessórias estruturais para `DIR_VALIDA_FALHA` sem contaminar `DIR_VALIDA_CONSOLIDADO`.
  4. **Captura limpa sem *boilerplate* e resolução de colisões de spans (`pipeline_ner_consolidado.py`):** enquanto versões iniciais incluíam prefixos como `"Assinado eletronicamente por:"` ou `"Prazo: "` nos spans, `extrair_acessorias_refinadas` (L266–384) usa **Grupos de captura 1** estritos (`RE_ASSINANTE` → `MAGISTRADO` puro, `RE_PRAZO`, `RE_ORGAO_JULGADOR`, `RE_CNJ`, `RE_DATA_HORA`, `RE_VALOR_CAUSA`). A seguir, `alinhar_e_resolver_spans` (L409–466) ordena os candidatos por `(start, -(end - start))` (priorizando spans mais longos em empates de início), elimina sobreposições parciais (`start >= ultimo_end`) e impõe verificação literal `texto_limpo[start:end] == s["text"]`.

##### Parte 3 — Papel Exato da Sondagem Zero-Shot (`LeNER-Br` / `legal-BERT-NER`)
- **Códigos `.py`:** `cli.py`, `e_1.py`, `e_2.py`, `e_5.py`, `avaliacao.py`, `inferencia_token.py`, e em `novos_experimentos/ner/zeroshot/`: [`01_zeroshot_lener.py`](../../experimentos/m5_ner/zeroshot/workspace/novos_experimentos/ner/zeroshot/01_zeroshot_lener.py), [`02_zeroshot_legal_bert.py`](../../experimentos/m5_ner/zeroshot/workspace/novos_experimentos/ner/zeroshot/02_zeroshot_legal_bert.py), [`02.1_zeroshot_legal_bert.py`](../../experimentos/m5_ner/zeroshot/workspace/novos_experimentos/ner/zeroshot/02.1_zeroshot_legal_bert.py) e [`03_realinhar_mencao.py`](../../experimentos/m5_ner/zeroshot/workspace/novos_experimentos/ner/zeroshot/03_realinhar_mencao.py).
- **Achados e efeito no pipeline (`RELATORIO_PERFORMANCE_NER.md`):**
  - Avaliados sobre todo o universo `consolidado/` (**`198.048` docs, `1.725.971` entidades silver**): `LeNER-large` recuperou **`0,8398`** das menções por *overlap* (`0,7057` no mapeamento grosso `lener`), provando que os spans Base64+regex cobriam entidades legítimas e justificando a adoção da arquitetura **BERT Large (`24` camadas)** em detrimento dos modelos Base (`12` camadas).
  - Contudo, **todas as três cabeças zero-shot (`LeNER-base`, `LeNER-large`, `legal-BERT-NER`) obtiveram `F1-pje = 0,0000`**, e o `LeNER-large` emitiu **`4.898.740` predições (`2,84×` o conjunto *silver*)** com precisão de menção de apenas `0,2959` devido a entidades fora do esquema PJe (pessoas citadas em jurisprudência, legislação, locais). Por isso, os códigos de exportação (`02_exportar_formatos_ner.py` e `01_reorganizar_bioes_cnj20.py`) **não fundiram predições brutas do LeNER nos rótulos de treino**: mantiveram o padrão **Base64 (`data-polo`) + Regex de Acessórias + Ratificação em Código** como ground truth *silver* limpo, deixando que o próprio modelo `ner_stjiris` pós-SFT aprendesse a generalizar além dos rótulos incompletos do cabeçalho (como depois se comprovou no teste: `Recall = 98,25%` vs. `Precision = 91,94%`).

##### Parte 4 — Exportação `BIOES` e Balanceamento `CNJ-20`
- `02_exportar_formatos_ner.py` converteu os spans em `bio`, `bioes`, `chatml`, `inline` e `span` sobre os **`279.323` documentos** (`consolidado + falha`).
- [`01_reorganizar_bioes_cnj20.py`](../../experimentos/m5_ner/finetune/workspace/novos_experimentos/ner/finetune/01_reorganizar_bioes_cnj20.py) indexou em *streaming* (`file_idx, offset`) os **`279.323` documentos** (`75.310` `CNJ-20`, **`0` quebras `BIOES`**, `40` tags válidas), gerando split `80/10/10` com **`0` colisões de `CNJ-20`** e balanceando o treino para **`109.007` docs** (`cap_cnj_treino = 3`, `alpha_tipo = 0,5`, deduplicação assistida preservando `ENTIDADES_RARAS`: `VALOR_CAUSA`, `ORGAO_JULGADOR`, `TERCEIRO`, `PRAZO`) + **`128.243` docs** reservados em `ids_cnj20_livres.jsonl`.

---

#### 3. Classificação de Tipo Fino (`60` Classes): Template Agressivo (`prospecta_api/`) + Economia/Ofuscação em API Paga + Fechamento Taxonômico

Ao contrário de Segmentação e NER, o corpus de classificação não trazia `taxonomia_v1` pronta nos metadados brutos: além do *kill-switch* sobre a antiga subtarefa DataJud (`< 150.000` documentos), os rótulos funcionais sobre `secoes.corpo` foram obtidos por meio da suíte assíncrona **[`novos_experimentos/classificacao/prospecta_api/`](../../experimentos/m5_classificacao/prospecta_api/workspace/novos_experimentos/classificacao/prospecta_api/README.md)** consumindo exclusivamente **templates validados e anonimizados**:

1. **Duplo benefício do template agressivo aliado ao consumo de tokens pagos ([`prepara_template_classificador.py`](../../experimentos/m5_classificacao/preparacao/workspace/novos_experimentos/classificacao/prepara_template_classificador.py)):**
   - **Corte drástico de repetições antes de pagar por token:** `TemplateMaskerAgressivo` + TF-IDF `(1,2)` (`0,60`) colapsou textos repetitivos de cartório, comprimindo `250.000` peças de `dapt_mlm_250000` (`201.102` templates na versão `base`) para **`122.087` moldes únicos (`agressivo`, `-51,17%` de chamadas pagas)**, onde os `25.000` templates mais frequentes já cobrem `60,38%` de todo o corpus.
   - **Ofuscação de nomes e dados sensíveis *by design* (Privacidade / LGPD):** antes do envio de qualquer caractere à API paga, `TemplateMaskerAgressivo` substitui nomes de partes/pessoas (`<NOME_PROPRIO>`), benefícios e identificadores (`<COD_PREV>`), comarcas/datas (`<LOCAL_DATA>`), valores, contatos e números não normativos (`<NUM>`), preservando intactos os **36 termos/instituições jurídicas protegidas** (`_TERMOS_PROTEGIDOS_CAPS`) e referências normativas (`art.`, `lei`, `súmula`, `tema`). Os prompts [`PROMPT_LABEL_CORPO.txt`](../../experimentos/m5_classificacao/prospecta_api/workspace/novos_experimentos/classificacao/prospecta_api/PROMPT_LABEL_CORPO.txt) e [`PROMPT_CAUDA_LONGA.txt`](../../experimentos/m5_classificacao/prospecta_api/workspace/novos_experimentos/classificacao/prospecta_api/PROMPT_CAUDA_LONGA.txt) instruem explicitamente o modelo a ignorar placeholders como `<NOME_PROPRIO>`, `<CPF>`, `<COD_PREV>` e `[...texto_omitido...]` e focar unicamente no ato jurídico `<ato>_<objeto>`.
2. **Rotulagem paralela em 2 rodadas + *Prefix Cache* + Homologação (`prospecta_api/`):**
   - **Rodada 1 ([`criar_label_corpo.py`](../../experimentos/m5_classificacao/prospecta_api/workspace/novos_experimentos/classificacao/prospecta_api/criar_label_corpo.py)):** cliente `asyncio`/`aiohttp` com controlador adaptativo **AIMD**, WAL *append-only* (`labels_stream.jsonl`) e aquecimento de *prefix cache* (`188.098.560` de `261.507.224` tokens de prompt cacheados = **`71,9%` de acerto**) sobre `DeepSeek-V4-Flash-0731` via API Runcrate (`--max-input-chars 4000`). Rotulou todos os **`122.087` templates** (`0` falhas, `148` retentativas automáticas de formato) por apenas **\$7,83**, gerando inicialmente **`15.099` rótulos brutos**.
   - **Homologação e Rodada 2 ([`reclassificar_cauda_longa.py`](../../experimentos/m5_classificacao/prospecta_api/workspace/novos_experimentos/classificacao/prospecta_api/reclassificar_cauda_longa.py)):** `126` classes de cabeça foram consolidadas em **`57` classes canônicas** (`80` aliases); em seguida, os **`53.366` templates** da cauda longa foram reconvergidos na lista fechada via `DeepSeek-V4.1-Flash-1017` (`81,34%` absorvidos nas `57` principais + `18,62%` nos fallbacks `despacho_outros`, `certidao_outros`, `decisao_outros`) e propagados por [`auditar_e_propagar_rotulos.py`](../../experimentos/m5_classificacao/prospecta_api/workspace/novos_experimentos/classificacao/prospecta_api/auditar_e_propagar_rotulos.py) para **`248.641` documentos válidos (`100%` cobertura)**.
3. **Particionamento sem vazamento + PPL imparcial:** [`gerar_split_processo.py`](../../experimentos/m5_classificacao/preparacao/workspace/novos_experimentos/classificacao/gerar_split_processo.py) separou `198.755 / 24.845 / 24.851` docs (`90.338` processos, `0` vazamentos, `41,19%` de `md5_inedito` no teste) e emitiu `processos_val_teste.txt` (`17.963` processos) para isolar o TAPT (M4); [`perfil_etiquetas_finetuning.py`](../../experimentos/m5_classificacao/tipo_fino/workspace/novos_experimentos/classificacao/tipo_fino/perfil_etiquetas_finetuning.py) calculou Pseudo-Perplexidade determinística ($K=4$ passes, *Salazar et al., 2020*) sobre `121.735` MD5s usando `modelo_stj` pós-DAPT (imparcial frente ao TAPT) para alimentar o currículo `curriculo_ppl_suave` em [`dataset_creator_bert_cls.py`](../../experimentos/m2_dataset/dataset_creator/workspace/novos_experimentos/base_comum/dataset_creator/dataset_creator_bert_cls.py).

---

#### 4. Resumo Abstrativo: Geração via API Runcrate (`DeepSeek-V4-Flash-0731`) → Curadoria `RES-D01` (`CNJ-20`)

Ao contrário do que indicava o histórico preliminar de `17/11` (quando experimentos iniciais descartaram um protótipo DeepSeek anterior e testaram Grok 4.7 / Gemini Argon em `18k` peças), **a produção em escala do corpus Teacher de resumo (`resumo_maior/`, `107.183` arquivos) foi executada via API Runcrate com `deepseek-ai/DeepSeek-V4-Flash-0731`**, utilizando um pipeline dedicado externo ao repositório:

1. **Pipeline gerador do Teacher (diretório externo `resumo_receita_deepseek_script/`):**
   - **Script e prompt:** `resumir_pecas.py` + `PROMPT.txt` (referência histórica inicial para ementa em [`scripts_experimentos/resumo/01_montar_dataset_resumo.py`](../../experimentos/m2_dataset/dataset_creator/workspace/scripts_experimentos/resumo/01_montar_dataset_resumo.py)).
   - **Contrato estrito de prompt (`PROMPT.txt`):** exige resumo de **1 a 3 frases (`≤ ~80` palavras)**, sem interpretação aberta, captando (i) **tipo real da peça** (mesmo quando divergente do rótulo do arquivo), (ii) **objeto/benefício ou ato administrativo**, (iii) **o que foi decidido/determinado** e (iv) **`NB`, `DIB`/`DER`, períodos e tutela** exclusivamente quando presentes no texto; impõe ainda preferência pelo **dispositivo e caso concreto sobre a ementa**, proibição de copiar jurisprudência, inventar dados ou emitir títulos/markdown.
   - **Controles de API e resiliência (`resumir_pecas.py`):** usa `temperature = 0`, `max_tokens = 300` e **`--reasoning-effort none`** (contornando o fato de a API Runcrate ignorar `thinking.type=disabled`, mantendo **`0` tokens de raciocínio** e nunca usando `reasoning_content`/`thinking` como resumo); implementa retomada idempotente (`size > 0`), escrita atômica (`.tmp`) e *backoff* exponencial até `6` tentativas para `HTTP 408/409/425/429/5xx` (além de tratar `HTTP 529` *Free capacity is full*).
   - **Lotes auditados nos logs (`lote_metrics*.jsonl`):**
     - `lote_metrics40k.jsonl`: **`39.982` ok**, `0` erros (`245,95M` prompt tokens, `12,22M` cacheados, `4,63M` completion, custo **\$18,78**);
     - `lote_metrics65k.jsonl`: **`24.978` ok**, `0` erros (`95,99M` prompt tokens, `6,03M` cacheados, `2,69M` completion, custo **\$4,06**);
     - `lote_metrics.jsonl`: **`39.522` ok** (execuções em faixa gratuita/retomadas, `10,55M` cacheados; os `10.391` erros registrados referem-se sobretudo a picos `HTTP 529` antes de retomada idempotente), totalizando **`104.482` conclusões ok nos 3 logs principais** somadas ao piloto (`50`) e complementos que compõem os **`107.183` arquivos** em `resumo_experimentos/resumo/resumo_maior/`.
2. **Saneamento rigoroso em [`01_preparar_dataset_resumo_cnj20.py`](../../experimentos/m5_resumo/destilacao/workspace/novos_experimentos/resumo/destilacao/01_preparar_dataset_resumo_cnj20.py) (`relatorio_curadoria.json`):** sobre os `107.183` arquivos pareados com `segmentados/json/<id>.json` (`secoes.corpo`), o código aplicou 6 filtros automáticos:
   - Descartou **`11.108`** corpos menores que `200` caracteres (`corpo_menor_minimo`);
   - Descartou **`2.834`** duplicatas exatas via **SHA-1 de `secoes.corpo` normalizado** (`duplicado_corpo`);
   - Descartou **`119`** casos em que o resumo ficou maior ou igual ao próprio corpo (`resumo_maior_ou_igual_corpo`);
   - Descartou **`2`** resumos abaixo de `40` caracteres e bloqueou meta-recusas / vazamento `<think>` via `RX_META_RECUSA`.
3. **Resultado limpo (`RES-D01`):** reteve **`93.120` pares (`86,88%`)** particionados com **`0` interseções de `CNJ-20`** entre os splits (`61.605` processos únicos): **`74.438` treino** (`49.273` `CNJ-20`) / **`9.359` validação** (`6.167` `CNJ-20`) / **`9.323` teste** (`6.165` `CNJ-20`), com média de `~12.306–12.418` caracteres no corpo para `~338–340` caracteres no resumo alvo.

---

> **Documento original:** [`m5_finetune_testes/01_finetune_segmentacao_e_ner.md`](m5_finetune_testes/01_finetune_segmentacao_e_ner.md)

### Desdobramento 1 — Fine-Tuning de Segmentação Estrutural (`3-Estados Denso`) e NER Jurídico (`BIOES`)

Este desdobramento consolida os **resultados experimentais completos de M5** para os dois micro-modelos baseados em classificação densa de sequência sobre o **DAPT congelado de M3 (`modelo_stj` e `modelo_bert`)** com *sliding window* (`512` tokens, `stride = 64`), confrontados contra o controle pré-expansão (`modelo_stj_desotimizado` `29,8k`), os pisos determinísticos/zero-shot e os estudos de extrapolação `Smoke → Full` na **NVIDIA L40 (`48 GB`)**.

---

#### 1. Segmentação Estrutural (`3-Estados Denso` + Viterbi Monotônico $0 \to 1 \to 2$)

Fontes primárias: [`05_treinar_avaliar_segmentacao.py`](../../experimentos/m5_segmentacao/finetune/workspace/novos_experimentos/segmentacao/finetune/05_treinar_avaliar_segmentacao.py), [`telemetria_segmentacao.py`](../../experimentos/m5_segmentacao/finetune/workspace/novos_experimentos/segmentacao/finetune/telemetria_segmentacao.py), [`01_baseline_ancoras.py`](../../experimentos/m5_segmentacao/fronteira/workspace/novos_experimentos/segmentacao/fronteira/01_baseline_ancoras.py) e `relatorio_final_segmentacao_finetune.md` (a fonte ficou no repositório de laboratório).

##### 1.1 Formulação, Piso `SEG-01` e Salto Diagnóstico `Smoke v1 → v2`
- **Formulação vencedora:** classificação densa subtoken a subtoken nos 3 estados contíguos `0: CABECALHO`, `1: CORPO`, `2: ASSINATURA`, com reconciliação triangular das janelas (`stride = 64`) e **programação dinâmica Viterbi Monotônica ($0 \to 1 \to 2$)** em tempo $O(T)$, proibindo saltos (`0→2`) e regressões (`1→0`, `2→1`, `2→0`).
- **Superação do piso heurístico `SEG-01` (`n = 25.002` teste):** `01_baseline_ancoras.py` cobriu apenas **`35,30%`** do teste (`8.825 / 25.002`; `16.177` caíram em `fallback`), rendendo **`0,3220`** incondicional em `CORPO ±80` e **`0,1490`** de *match* exato de spans.
- **Extrapolação `Smoke v2 → Full` (`35×` tokens vistos):** os *smokes* (`15k × 1` ép.) previram o tempo líquido da L40 com desvio de **`-1,21%` a `+2,00%`** (`seg_stjiris`: `282,34m` proj. vs. `285,80m` real), invariância de VRAM (`0,0 MB` de variação no `stjiris`) e contração de `92%–98%` no erro p99 e violações pré-Viterbi.

##### 1.2 Placar Completo no Teste Cego Integral (`n = 25.002` documentos, `199.996 × 3` ép., L40)

| Dimensão / Métrica | `seg_stjiris` (`SEG-05`) | `seg_bert` (`SEG-06`) | `seg_stjiris_desotimizado` (`SEG-07`) | Leitura / Veredito |
| --- | ---: | ---: | ---: | --- |
| **Vocabulário / Parâmetros** | `67.212` · `371,67M` (`1,43 GB`) | `67.030` · `371,48M` (`1,42 GB`) | **`29.794`** · **`333,35M`** (`1,27 GB`) | `-7,56%` janelas (`-9,83%` tok) no `stjiris` |
| **Tokens Avaliados / `OOV [UNK]`** | **`33,24M`** · `0,1857%` | `34,32M` · `0,2925%` | `36,99M` · **`0,0341%`** | `-3,75M` tokens no `stjiris` vs. `desot` |
| **`CORPO ±80 chars` (Val / Teste)** | `0,99644` / `0,99656` | `0,99648` / `0,99608` | `0,99652` / **`0,99688`** | **Empate McNemar (`p = 0,2912`)** |
| **`ASSINATURA ±80 chars` (`0 chars` = `100%`)** | **`1,00000`** | **`1,00000`** | **`1,00000`** | **`25.002 / 25.002` exatos nos 3** |
| **`CORPO` Exato `0 chars` / `Span Exato F1`** | **`99,0441%` / `0,993627`** | `98,9441%` / `0,992961` | `99,0081%` / `0,993387` | **`seg_stjiris` líder absoluto** *(McNemar `p=0,0314` vs `bert`)* |
| **`IoU Macro` / `Macro F1 Token`** | `0,998824` / `0,999025` | `0,998801` / `0,998993` | **`0,998929` / `0,999078`** | Empate na 4ª casa |
| **`NLL` / `ECE` / `Brier Score` (Teste)** | `0,00349` / **`0,000435` / `0,001192`** | **`0,00329`** / `0,000437` / `0,001197` | `0,00424` / `0,000454` / `0,001282` | `seg_stjiris` melhor ECE; `desot` degrada NLL na ép. 3 |
| **`ROC-AUC Macro OvR` / `PR-AUC Macro`** | **`0,999951`** / `0,999901` | `0,999933` / **`0,999912`** | `0,999919` / `0,999874` | **`seg_stjiris` lidera ROC** |
| **Violações `argmax` cru → pós-Viterbi** | **`287 → 0`** | `327 → 0` | `308 → 0` | Menor ruído estrutural cru no `stjiris` |
| **Tempo Total L40 / Vazão Inferência** | **`339,94 min`** / **`39,24 docs/s`** | `351,57 min` / `38,55 docs/s` | `372,61 min` / `35,81 docs/s` | **`-8,77%` tempo (`-32,7m`) e `+9,58% docs/s`** |

- **Anatomia residual e seleção (`seg_stjiris`):** `0` erros em `2.125.664` tokens de `ASSINATURA`; dos `78–98` erros `> 80 chars` em `CORPO`, **`56` falham simultaneamente nos três backbones** (teto de ambiguidade em `_termodeaudiencia` e `_certidao`), dispensando a ablação `SEG-08` (*Label Shift*). O modelo selecionado para M6 é **[`seg_stjiris`](../../estatisticas/m5_segmentacao/finetune/modelos_treinados/seg_stjiris/)**.

> **Aprofundamento e Notebook Colab Segmentação:** Para detalhamento do formato binário `np.memmap`, correção do truncamento nos *buckets* (`v1 old/ → v2`), recorrência do **Viterbi Monotônico ($0 \to 1 \to 2$)**, box plots e figuras 300 DPI em `figuras_seg/`, consulte **[04_analise_profunda_segmentacao_viterbi_buckets_e_ablacoes.md](m5_finetune_testes/04_analise_profunda_segmentacao_viterbi_buckets_e_ablacoes.md)** e execute **[analise_segmentacao_finetune_colab.ipynb](notebooks/analise_segmentacao_finetune_colab.ipynb)**.

---

#### 2. NER Jurídico (`BIOES`, `11` Classes, `40` Tags + `ViterbiBIOES`)

Fontes primárias: [`06_treinar_avaliar_ner_bioes.py`](../../experimentos/m5_ner/finetune/workspace/novos_experimentos/ner/finetune/06_treinar_avaliar_ner_bioes.py), [`telemetria_ner.py`](../../experimentos/m5_ner/finetune/workspace/novos_experimentos/ner/finetune/telemetria_ner.py) e `relatorio_final_ner_finetune.md` (a fonte ficou no repositório de laboratório).

##### 2.1 Superação do Zero-Shot (`0,0000` → `~0,95`), Diagnóstico `fp32+bf16` e Extrapolação (`22,2×`)
- **Zero de papel superado:** contra o **`F1-pje = 0,0000`** das cabeças públicas (`LeNER-large` `recall menção = 0,8398`), o ajuste fino em `BIOES` + matriz de transição **`40 × 40` (`ViterbiBIOES`)** eliminou `100%` das transições inválidas (`5.099–5.895` nos fulls → `0`).
- **Correção numérica de *smoke* (`NER-14`):** o *smoke* inicial em `bf16` puro sofreu *underflow* nos gradientes da cabeça CRF/linear (`f1 = 0,7883`), destravado ao manter **pesos mestres e momentos do AdamW em `fp32` com `autocast bf16`** (`0,8804`).
- **Extrapolação `Smoke → Full` (`22,2×` tokens):** tempo líquido previsto com erro conservador de `+3,73%` a `+4,64%` (`ner_stjiris`: `255,01m` proj. vs. `245,83m` real), VRAM invariante (`21.766,6 → 21.767,9 MB`, $\Delta \le 1,3\text{ MB}$) e contração do *spread* entre backbones de `47%` a `97%`.

##### 2.2 Placar Completo no Teste Cego Integral (`n = 28.012` documentos, `109.007 × 3` ép., L40)

| Dimensão / Métrica | `ner_stjiris` (`NER-16`) | `ner_bert` (`NER-15`) | `ner_stjiris_desotimizado` (`NER-17`) | Melhor / Veredito |
| --- | ---: | ---: | ---: | --- |
| **Vocabulário / Parâmetros** | `67.212` · `371,70M` | `67.030` · `371,52M` | **`29.794`** · **`333,39M`** | `-9,07%` janelas (`-10,82%` tok) no `stjiris` |
| **OOV `[UNK]` no teste** | `0,1719%` | `0,2637%` | **`0,0145%`** | Subtokens menores reduzem `[UNK]` |
| **`f1_cauda`** *(métrica primária PJe)* | `0,9486` | `0,9480` | **`0,9506`** | **Empate técnico** ($\Delta = 0,25\text{ pp} < 0,5$) |
| **`strict_micro_f1`** (`P / R`) | `0,9499` (`0,9194 / 0,9825`) | `0,9497` (`0,9175 /` **`0,9843`**) | **`0,9514`** (**`0,9230`** `/ 0,9817`) | **Empate técnico** ($\Delta = 0,17\text{ pp}$) |
| **`strict_macro_f1`** (`11` classes) | `0,9526` | **`0,9531`** | `0,9528` | **Empate técnico** ($\Delta = 0,05\text{ pp}$) |
| **`f1_macro_raros`** (`4` raras) | `0,9575` | **`0,9587`** | `0,9549` | `ner_bert` / `ner_stjiris` (`+0,38 pp` vs `desot`) |
| **Fatia `deduplicado` (`f1_cauda`)** | **`0,9788`** | `0,9784` | `0,9776` | **`ner_stjiris` líder** |
| **`ROC-AUC Macro Ent.` / `ECE`** | **`0,999942`** / `0,00279` | `0,999931` / `0,00268` | `0,999939` / **`0,00196`** | **`ner_stjiris` lidera ROC**; todos `ECE < 0,003` |
| **Violações `argmax` cru → pós-Viterbi** | **`5.099 → 0`** | `5.517 → 0` | `5.895 → 0` | **`ner_stjiris` (`-13,5%` vs `desot`)** |
| **Melhor Checkpoint (`época`)** | `2,5` (`step 25.995`) | `2,5` (`step 26.700`) | `2,0` (*early stop*) | `desot` satura mais cedo |
| **Wall Time L40 / Inferência** | **`312,31 min`** / **`52,13 docs/s`** | `321,59 min` / `51,76 docs/s` | `345,59 min` / `48,49 docs/s` | **`-9,63%` tempo (`-33,3m`) e `+7,51% docs/s`** |

##### 2.3 Desempenho por Entidade no Campeão `ner_stjiris` (`n = 28.012` teste cego)

| Entidade (`11` classes) | Suporte Spans | `F1` (`ner_stjiris`) | `PR-AUC` | `Boundary Error` |
| --- | ---: | ---: | ---: | ---: |
| `MAGISTRADO` ★ *(cauda primária)* | `27.555` | **`1,0000`** | `1,0000` | `0,00%` |
| `NUMERO_PROCESSO` | `28.012` | **`1,0000`** | `1,0000` | `0,00%` |
| `PRAZO` *(rara)* | `8.247` | `0,9869` | `0,9964` | `0,01%` |
| `ORGAO_JULGADOR` *(rara)* | `5.111` | `0,9778` | `0,9954` | `0,43%` |
| `DATA_HORA` | `18.768` | `0,9549` | `0,9955` | `0,00%` |
| `TERCEIRO` *(rara)* | `5.081` | **`0,9360`** | `0,9737` | `0,06%` |
| `VALOR_CAUSA` *(rara)* | `2.583` | `0,9293` | **`0,9877`** | `0,15%` |
| `ADVOGADO` ★ *(cauda primária)* | `30.546` | `0,9270` | `0,9820` | `0,01%` |
| `POLO_PASSIVO` | `25.555` | `0,9243` | `0,9793` | `0,05%` |
| `OAB` | `29.619` | `0,9240` | `0,9798` | `0,00%` |
| `POLO_ATIVO` ★ *(cauda primária)* | `28.755` | `0,9189` | `0,9791` | `0,04%` |

Assim como na Segmentação, o *sliding window* `stride = 64` anulou qualquer penalidade em peças longas (`> 512` tokens: `0,9556`), levando à seleção inequívoca de **[`ner_stjiris`](../../estatisticas/m5_ner/finetune/modelos_treinados/ner_stjiris/)** pela liderança em eficiência (`-9,63%` tempo L40, `+7,51% docs/s`), menor ruído sintático (`-13,5%`) e melhor generalização em peças deduplicadas (`0,9788`).

> **Aprofundamento e Notebook Colab NER:** Para análise granular completa incluindo os baselines zero-shot (`NER-10` `legal-BERT-NER`, `NER-11` `LeNER-base`, `NER-01` `LeNER-large`), pares `Smoke ↔ Full`, box plots em `11` entidades / `8` fatias / vazão e figuras 300 DPI em `figuras_ner/`, consulte **[03_analise_profunda_ner_finetune_ablacoes_e_smokes.md](m5_finetune_testes/03_analise_profunda_ner_finetune_ablacoes_e_smokes.md)** e execute **[analise_ner_finetune_colab.ipynb](notebooks/analise_ner_finetune_colab.ipynb)**.

---

> **Documento original:** [`m5_finetune_testes/02_finetune_classificacao_e_resumo.md`](m5_finetune_testes/02_finetune_classificacao_e_resumo.md)

### Desdobramento 2 — Fine-Tuning de Classificação (`60` Classes) e Resumo Abstrativo (`S5-nano`)

Este desdobramento consolida os **resultados completos de M5** nas duas tarefas de contexto inteiro/compressão documental: a **Classificação de Tipo Fino Funcional** (sobre o checkpoint TAPT de M4 com currículo por pseudo-perplexidade na **RTX 5060 Ti**) e a **Destilação de Resumo Abstrativo Jurídico** com `maritaca-ai/S5-nano` (**LoRA BF16** na **L40**, fusão e quantização GGUF).

---

#### 1. Classificação de Tipo Fino Funcional (`taxonomia_v1`, `60` Classes, `secoes.corpo`)

Fontes primárias: [`02_treinar_avaliar_cls_tipo_fino.py`](../../experimentos/m5_classificacao/tipo_fino/workspace/novos_experimentos/classificacao/tipo_fino/02_treinar_avaliar_cls_tipo_fino.py), [`ordenador_buckets_cls.py`](../../experimentos/m5_classificacao/tipo_fino/workspace/novos_experimentos/classificacao/tipo_fino/ordenador_buckets_cls.py), [`telemetria_cls.py`](../../experimentos/m5_classificacao/tipo_fino/workspace/novos_experimentos/classificacao/tipo_fino/telemetria_cls.py) e `relatorio_final_classificacao_tipo_fino.md` (a fonte ficou no repositório de laboratório).

##### 1.1 Engenharia de Treino e Desvios Explicados (`DataJud`, `MCR` e `Soup`)
- **Entrada única (`512` tokens, `cabeca_cauda` 50%/50%):** diferente de Segmentação e NER, a classificação toma decisão global sobre `secoes.corpo` com `[CLS]` único. Sob esse teto rígido, a compressão vocabular de `67.212` tokens (`STJ-IRIS` + TAPT) retém mais cláusulas substantivas antes do corte.
- **Rebalanceamento Macro × Micro (`cls_buckets` + `curriculo_ppl_suave`):**
  - *Macro:* `8` shards estratificados (`52,78M` tok treino no `stjiris`, `-4,14%` vs. `desotimizado`); Época 1 ordena *easy → hard* por `rank_ppl_intraclasse` garantindo `60/60` classes já no 1º decil (`ppl_med 1,5132 → 6,3828`); Épocas `2..4` dispersam `240` estratos (`60 classes × 4 quartis de PPL`) uniformemente.
  - *Micro:* *Mega-Batch Length Bucketing* (`BatchSamplerOrdenadoPorEpoca`, janela `64 × batch`, *dynamic padding* múltiplo de `8`) entrega **`97,59%` de economia de `[PAD]`**; otimizador com **LLRD (`0,95`)** e pós-calibração via **Logit Adjustment ($\tau^* = 0,25$)**.
- **Decisões de protocolo vs. esboço de `25/11`:**
  1. A antiga classificação de objetivo via DataJud foi formalmente abortada por não atingir o piso de `150.000` docs, dando lugar à `taxonomia_v1` funcional de `60` classes (`248.641` docs / `90.338` processos).
  2. A camada **MCR** separada não foi instanciada como módulo independente; a separação de fronteiras finas foi resolvida no espaço latente pela cadeia `DAPT + TAPT (secoes.corpo) + currículo PPL + LLRD`.
  3. **Model Soup** não foi aplicado após a bateria: `stjiris_tapt` em `seed = 42` superou diretamente o limiar prático ($\Delta > 0,50\text{ pp}$).

##### 1.2 Escada de Sondagens e Placar do Duelo Completo (`198.755` treino / `24.851` teste cego, RTX 5060 Ti)
- **Sondagem 1 (`smoke_5060`, `15k × 1` ép., `235` passos):** `stjiris_tapt` liderou com **`F1-Macro = 0,3983`** (`0,5139` c/ LA) contra `stjiris_dapt` (`0,3920`), `bertimbau_dapt` (`0,3778`) e `stjiris_desotimizado` (`0,3479`, **`+5,04 pp`**).
- **Sondagem XL (`smoke_xl_duelo_5060`, `40k × 2` ép.):** desligar `gradient_checkpointing` com `--auto-batch-vram` acelerou o throughput em **`+39,0%`** (`37,69 → 52,40 docs/s`, `14,44 GiB` VRAM), com empate técnico na média Val+Teste (`0,7194–0,7240`, `stjiris_tapt` líder em Val `0,7334`).

| Dimensão / Métrica (`Teste Cego n = 24.851`) | `stjiris_tapt` (`67,2k`, `4` ép.) | `stjiris_desotimizado` (`29,8k`, `3` ép.) | Diferença (`tapt − desot`) |
| --- | ---: | ---: | --- |
| **Vocabulário / Parâmetros** | `67.212` · `372,8M` (`1.429 MB`) | **`29.794`** · **`334,5M`** (`1.276 MB`) | `-38,3M` params no `desot` |
| **OOV `[UNK]` no teste** | `0,298%` | **`0,130%`** | Subtokens menores reduzem `[UNK]` |
| **Validação (`n=24.845`) — `F1-Macro` (melhor / ep 3.0)** | **`0,8227`** *(`0,8223`)* | `0,8134` | **`+0,93 pp`** *(`+0,89 pp` pareado na ép. 3)* |
| **Teste (`n=24.851`) — `F1-Macro`** ★ | **`0,8115`** | `0,8051` | **`+0,64 pp`** *($\Delta > 0,005$)* |
| **Teste — `F1-Macro` (+Logit Adj. `τ*=0,25`)** | **`0,8104`** | `0,8056` | **`+0,48 pp`** |
| **Teste — `F1-Weighted` / `Accuracy` / `Top-3`** | **`0,8396` / `0,8409` / `0,9575`** | `0,8337` / `0,8350` / `0,9556` | **`+0,59` / `+0,59` / `+0,19 pp`** |
| **Teste — `PR-AUC` / `ROC-AUC` macro** | **`0,8617`** / `0,9851` | `0,8574` / **`0,9857`** | `+0,43 pp` / `-0,06 pp` |
| **Teste — `ECE` (sem LA / com LA) / `NLL`** | `0,0327` / `0,0283` / **`0,5757`** | **`0,0294` / `0,0238`** / `0,5811` | Melhor NLL no `tapt` (`-0,0054`) |
| **Teste — `md5_visto` / `md5_inedito` F1** | **`0,8618` / `0,7213`** | `0,8482` / `0,7171` | **`+1,36 pp` / `+0,42 pp`** |
| **Teste — Origem `cabeca` / `cauda_reconvergida`** | **`0,8594` / `0,6905`** | `0,8538` / `0,6753` | **`+0,56 pp` / `+1,52 pp`** |
| **Teste — `completo_ate_512` / `truncado_cabeca_cauda`** | **`0,7862` / `0,7004`** | `0,7819` / `0,6489` | **`+0,43 pp` / `+5,15 pp`** *(decisivo)* |
| **Teste — Vitórias por classe (`60`) / Classes `F1 = 0`** | **`45`** / **`0`** | `14` *(1 emp.)* / **`0`** | **`+31` vitórias**, zero classes mortas |
| **Throughput / VRAM / Latência `bs=1 p50`** | **`53,24 docs/s`** · `14,44 GiB` · `13,08 ms` | `51,65 docs/s` · **`13,87 GiB`** · `13,07 ms` | **`+3,08%` mais rápido**, `~13,1 ms/peça` |

O campeão **[`stjiris_tapt`](../../estatisticas/m5_classificacao/tipo_fino/treino_completo_5060/stjiris_tapt/)** comprova empiricamente a hipótese central sob orçamento rígido de `512` tokens: a expansão vocabular + DAPT + TAPT (`secoes.corpo` + `cabeca_cauda`) entrega **`+5,15 pp`** nas peças longas truncadas, **`+1,52 pp`** na cauda reconvergida e **`+0,64 pp` global** no teste cego completo.

> **Aprofundamento e Notebook Colab Classificação:** Para detalhamento da Pseudo-Perplexidade (`k=4`, `121.735` MD5s), rampa decil-a-decil do `curriculo_ppl_suave` (`D01 → D10`), economia de `97,59%` no *Mega-Batch Length Bucketing*, duelo `45 × 14` nas 60 classes, box plots e figuras 300 DPI em `figuras_cls/`, consulte **[06_analise_profunda_classificacao_ppl_tapt_e_60_classes.md](m5_finetune_testes/06_analise_profunda_classificacao_ppl_tapt_e_60_classes.md)** e execute **[analise_classificacao_finetune_colab.ipynb](notebooks/analise_classificacao_finetune_colab.ipynb)**.

---

#### 2. Resumo Abstrativo Jurídico (`RES-01`..`RES-05`, Destilação `S5-nano` LoRA BF16)

Fontes primárias: [`02_pisos_resumo.py`](../../experimentos/m5_resumo/destilacao/workspace/novos_experimentos/resumo/destilacao/02_pisos_resumo.py), [`03_treinar_avaliar_s5_nano.py`](../../experimentos/m5_resumo/destilacao/workspace/novos_experimentos/resumo/destilacao/03_treinar_avaliar_s5_nano.py), [`05_comparar_resumos.py`](../../experimentos/m5_resumo/destilacao/workspace/novos_experimentos/resumo/destilacao/05_comparar_resumos.py), [`telemetria_resumo.py`](../../experimentos/m5_resumo/destilacao/workspace/novos_experimentos/resumo/destilacao/telemetria_resumo.py) e [`comparativo.json`](../../estatisticas/m5_resumo/destilacao/finetune/comparativo_final/comparativo.json).

##### 2.1 Evolução Arquitetural (`Qwen2.5-1.5B` QLoRA → `maritaca-ai/S5-nano` LoRA BF16)
- O memorial inicial previa QLoRA 4-bit sobre `Qwen2.5-1.5B-Instruct` (`02_finetune_qwen_1_5b.py`) e também cogitou `S5-nano` no ramo causal M3 (`RES-04` permanece como ablação comparativa opcional não executada no pacote final). Na execução efetiva de M5, o aluno consolidado foi o **`maritaca-ai/S5-nano`** (base `Qwen3.5-4B` híbrida Attention + Gated DeltaNet pré-treinada para português/direito), treinado em **BF16 puro (`sem QLoRA 4-bit`)**:
  - **LoRA seletivo text-only (`res_03_s5_lora_bf16_30k`):** `r = 32`, `lora_alpha = 64`, `lora_dropout = 0,05` (`use_dora = false`), aplicado em **`248` camadas** das **12 projeções textuais** (`q/k/v/o_proj`, `gate/up/down_proj`, `in_proj_qkv/z/a/b`, `out_proj`), com **torre de visão congelada na CPU**, **`embed_tokens` e `lm_head` congelados** e fora do LoRA;
  - **Contrato anti-vazamento e anti-OOM:** `ZERO packing` multi-documento (`1` peça/sequência com *bucketing* por tamanho e truncamento *Head+Tail* até `4.096` tokens), perda mascarada (`-100`) sobre prompt, corpo e bloco `<think>\n\n</think>\n\n`, e cálculo de perda fatiado em blocos para evitar pico `fp32` nos `248.320` logits.
- **Execução (`RES-03`, [`relatorio_treino.json`](../../estatisticas/m5_resumo/destilacao/finetune/res_03_s5_lora_bf16_30k/relatorio_treino.json)):** `30.000` documentos de treino (`1.000` val), `1` época (`938` passos), **`58.631,83 s` (`16,29 h`)**, pico **`38,32 GiB` (`39.235,55 MB`) VRAM** alocada (`43,85 GiB` reservada na L40S), `eval_loss = 0,2134`, `score_selecao = 0,7696`, seguido por **fusão BF16** ([`res_03_s5_fundido_bf16/`](../../estatisticas/m5_resumo/destilacao/finetune/res_03_s5_fundido_bf16/relatorio_fusao.json), `tie_word_embeddings_pos_fusao = true`) e exportação em **GGUF** (`s5-nano-pje-resumo-bf16.gguf` `7,85 GiB` e **`s5-nano-pje-resumo-Q4_K_M.gguf` `2,55 GiB`**).

##### 2.2 Comparativo Pareado Oficial `RES-05` (`N = 2.500` documentos comuns do teste cego, em `BF16`)

| Sistema (`RES-05`, `N = 2.500`) | `ROUGE-1` | `ROUGE-2` | `ROUGE-L` | `Cosseno TF-IDF` | `Ancoragem Num.` | `Alucinação Num.` | `Dispositivo Acc` (`F1`) | `Parágrafo Único` | `Vazamento <think>` | `Corte Abrupto` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`RES-01` Piso Extrativo (`Head+Tail`)** | `0,3801` | `0,1753` | `0,2674` | `0,2100` | **`1,0000`** | **`0,0000`** | `0,2300` (`0,3004`) | `1,0000` | `0,0000` | `0,3956` |
| **`RES-02` `S5-nano` Zero-Shot** | `0,5880` | `0,3763` | `0,4410` | `0,4032` | `0,9743` | `0,0257` | `0,4231` (`0,4955`) | `1,0000` | `0,0000` | `0,2928` |
| **`RES-03` `s5_lora_30k` (Destilado)** | **`0,7607`** | **`0,6127`** | **`0,6866`** | **`0,6073`** | `0,9841` | `0,0159` | **`0,8954`** (**`0,9042`**) | **`1,0000`** | **`0,0000`** | **`0,0592`** |

- **Significância estatística (*Bootstrap* pareado, `1.000` reamostragens vs. `extrativo`):**
  - `s5_lora_30k` vs. `extrativo`: **$\Delta\text{ROUGE-L} = +0{,}4192$** (`IC 95% [+0,4123, +0,4261]`, **`p = 0,0000`**); $\Delta\text{ROUGE-L}$ sobre `s5_zeroshot` = **`+0,2456`**; `Dispositivo Acc` salta de `23,00% → 89,54%` (preservando corretamente se o pedido foi procedente, improcedente, deferido ou indeferido), `corte_abrupto` despenca de `39,56% → 5,92%`, e `alucinação_numérica` cai de `2,57%` (zero-shot) para **`1,59%`** com `98,41%` de ancoragem.
- **Eficiência operacional (`s5_lora_30k` em `RES-03` eval `n = 2.500`):** `len_chars_pred = 323,7` (vs. `339,4` ref.), `0,0%` *markdown*, `0,0%` repetição de trigrama, `62,94 tok/s` (`0,63 docs/s`, latência `p50 = 1.656,3 ms` em BF16 sem quantização), pronto para inferência acelerada em `vLLM FP8` ou `llama.cpp` com o artefato **`s5-nano-pje-resumo-Q4_K_M.gguf` (`2,55 GiB`)**.

> **Aprofundamento e Notebook Colab Resumo:** Para detalhamento da destilação *black-box Teacher–Student* em LoRA BF16 (`1,54%` treinável em `30k` docs), otimização de *smokes* (`b2 → b4 OOM → b4+GC` `2,98×` mais rápido), fusão `W' = W₀ + (α/r)BA`, quantização `GGUF Q4_K_M` (`32,54%` = `~1/3` do BF16), box plots por tipo documental e figuras 300 DPI em `figuras_resumo/`, consulte **[05_analise_profunda_resumo_destilacao_lora_fusao_e_gguf.md](m5_finetune_testes/05_analise_profunda_resumo_destilacao_lora_fusao_e_gguf.md)** e execute **[analise_resumo_finetune_colab.ipynb](notebooks/analise_resumo_finetune_colab.ipynb)**.

---

> **Documento original:** [`m5_finetune_testes/03_analise_profunda_ner_finetune_ablacoes_e_smokes.md`](m5_finetune_testes/03_analise_profunda_ner_finetune_ablacoes_e_smokes.md)

### M5.3 — Análise Profunda de Fine-Tuning NER (40 Tags BIOES): Zero-Shot como Decalque Ontológico, Ablações Arquiteturais e Salto Pareado Smoke → Full

Este documento aprofunda a frente **NER (Named Entity Recognition)** do módulo **M5 (`Fine-Tuning e Testes`)**, consolidando em um único estudo quantitativo todos os artefactos experimentais de `resumo_experimentos/ner/finetune/modelos_treinados/`, dos sondagens zero-shot em `resumo_experimentos/ner/ner10_zeroshot_legal_resultado/`, `resumo_experimentos/ner/ner11_zeroshot_lener_base/` e `novos_experimentos/ner/zeroshot/`, além da especificação e trilha de código em `docs/experimentos/ner/finetune/` e `novos_experimentos/ner/finetune/`.

Para reprodução interativa, ordenação das tabelas e re-renderização dinâmica de todos os box plots, curvas sobrepostas e extrapolações no Google Colab, abra o notebook autocontido [`analise_ner_finetune_colab.ipynb`](notebooks/analise_ner_finetune_colab.ipynb).

---

#### 1. Taxonomia Experimental: O que Mede o Quê

```mermaid
flowchart LR
    ZS["Baselines Zero-Shot (Decalque LeNER-Br)\nNER-10: legal-BERT-NER\nNER-11: LeNER-base\nNER-01: LeNER-large"]
    SM["Corridas Smoke SFT (15.000 docs | 20M–22M tok)\nsmoke_stjiris | smoke_bertimbau | smoke_stjiris_desotimizado"]
    FT["Corridas Full SFT (109.007 docs | 446M–499M tok)\nner_stjiris | ner_bert | ner_stjiris_desotimizado"]
    TE["Teste Cego Unificado (n = 28.012 docs | 40 tags BIOES)\nAvaliação estrita + pós-Viterbi + ECE + 8 fatias"]

    ZS -->|"Ablação ontológica\n(F1 Papel PJe = 0.0)"| TE
    SM -->|"Diagnóstico rápido de convergência\ne entidades raras"| TE
    FT -->|"Confronto real de vocabulário,\npré-treino (DAPT) e escala"| TE
```

1. **Baselines Zero-Shot (Apenas Ablação / Decalque Ontológico do LeNER-Br):** Modelos pré-treinados genéricos ou jurídicos no esquema **LeNER-Br** (`PESSOA`, `ORGANIZACAO`, `TEMPO`, `LOCAL`, `LEGISLACAO`, `JURISPRUDENCIA`) desconhecem a taxonomia processual de **11 entidades / 40 tags BIOES** do PJe (`POLO_ATIVO`, `POLO_PASSIVO`, `ADVOGADO`, `OAB`, `MAGISTRADO`, `TERCEIRO`, `NUMERO_PROCESSO`, `VALOR_CAUSA`, `PRAZO`, `ORGAO_JULGADOR`, `DATA_HORA`). Portanto, entram exclusivamente para provar o limite da transferência zero-shot (**`F1 Papel PJe = 0,0`** e alta super-geração de falsos positivos fora do esquema).
2. **Corridas Smoke SFT (`15.000` documentos de treino):** Execuções rápidas (~24–27 min) sob **mesmo protocolo de hardware e hiperparâmetros** de perda/decaimento que os modelos Full, permitindo calibrar vocabulário, validar estabilidade e medir com precisão a inclinação do ganho em classes raras antes do treino completo.
3. **Corridas Full SFT (`109.007` documentos de treino / `157.887` sequências `chunk_512`):** Os três modelos reais de produção e ablação final:
   - **`ner_stjiris` (Principal Otimizado):** Base `stjiris/bert-large-portuguese-cased-legal-mlm` + **vocabulário expandido/adaptado PJe (`67.212` tokens)**.
   - **`ner_bert` (Ablação de Base Pré-Treinada):** Base `neuralmind/bert-large-portuguese-cased` (BERTimbau Large, sem DAPT jurídico prévio do STJ-IRIS) + **vocabulário expandido (`67.030` tokens)**. Isola o efeito exclusivo do DAPT jurídico quando o tokenizador expandido é mantido.
   - **`ner_stjiris_desotimizado` (Ablação de Tokenizador/Vocabulário):** Mesma base jurídica `STJ-IRIS`, porém **sem expansão vocabular (`29.794` tokens)** — o vocabulário original fragmenta siglas, termos forenses e códigos em subpalavras extras, inflando o volume de treinamento de **`446,31M`** para **`498,89M` tokens (`+11,8%`)**.

---

#### 2. Desempenho Global: Zero-Shot (Decalque) vs. Smoke vs. Full

##### 2.1 Limite Zero-Shot nos Conjuntos de Teste e Consolidado

| Experimento | Modelo Base | Universo Avaliado | `F1 Papel PJe` | `Recall (Overlap)` | `Precisão (Overlap)` | `F1 Menção (Overlap)` | `F1 Menção (Exact)` | `F1 LeNER` | Predições Totais | Fonte Primária |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **`NER-10`** | `legal-BERT-NER` | `27.932` docs (`BIOES test`) | **`0,0000`** | `0,6663` | `0,2933` | `0,4073` | `0,1258` | `0,0363` | `2.234.983` | `ner10_zeroshot_legal_resultado/sonda.json` |
| **`NER-11`** | `LeNER-base` | `27.932` docs (`BIOES test`) | **`0,0000`** | `0,7997` | `0,3661` | `0,5023` | `0,1243` | `0,0348` | `2.707.797` | `ner11_zeroshot_lener_base/sonda.json` |
| **`NER-01`** | `LeNER-large` (Full) | `198.048` docs (`consolidado`) | **`0,0000`** | `0,8398` | `0,2959` | `0,4376` | `0,2124` | `0,3677` | `4.898.740` | `RELATORIO_PERFORMANCE_NER.md` |

Os números demonstram por que nenhum modelo zero-shot do ecossistema LeNER substitui o SFT: mesmo atingindo `83,98%` de recall textual parcial (`LeNER-large`), a precisão despenca para `29,59%–36,61%` e **a distinção funcional processual (`POLO_ATIVO` vs. `POLO_PASSIVO` vs. `ADVOGADO` vs. `TERCEIRO` vs. `MAGISTRADO`) é estritamente nula (`0,0`)**.

##### 2.2 Confronto Consolidado dos 6 Modelos SFT no Teste Cego (`n = 28.012` documentos)

| Modelo SFT | Escopo | Vocab (`tokens`) | Docs Treino | Tokens Treino (`M`) | `F1 Cauda` (Pós-Viterbi) | `Strict Micro F1` | `Strict Macro F1` | `F1 Raros` | `ECE` ↓ | `ROC-AUC Ent.` | `PR-AUC Macro` | Violações BIOES Cru | Wall Time (`min`) | Vazão (`docs/s`) | Pico VRAM (`GB`) | Melhor Época / Step |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **`ner_stjiris`** | **Full** | `67.212` | `109.007` | `446,31` | `0,948639` | `0,949888` | `0,952644` | `0,957507` | `0,002788` | **`0,999942`** | `0,9881` | **`5.099`** (`0` pós-Viterbi) | **`312,31`** (`18.738,8 s`) | **`52,13`** | `21,26` | `ep 2.5` (`25.995`) |
| **`ner_bert`** | Full (Abl. base) | `67.030` | `109.007` | `461,56` | `0,948010` | `0,949721` | **`0,953117`** | **`0,958664`** | `0,002679` | `0,999931` | `0,9881` | `5.517` (`0` pós-Viterbi) | `321,59` (`19.295,1 s`) | `51,76` | `21,26` | `ep 2.5` (`25.995`) |
| **`ner_stjiris_desotimizado`** | Full (Abl. vocab) | `29.794` | `109.007` | `498,89` | **`0,950555`** | **`0,951424`** | `0,952788` | `0,954923` | **`0,001959`** | `0,999939` | **`0,9890`** | `5.895` (`0` pós-Viterbi) | `345,59` (`20.735,6 s`) | `48,49` | **`20,83`** | `ep 2.0` (`21.660`) |
| **`smoke_stjiris`** | Smoke | `67.212` | `15.000` | `20,07` | `0,895084` | `0,890812` | **`0,876297`** | **`0,832620`** | `0,006522` | **`0,999452`** | **`0,9284`** | **`20.649`** (`0` pós-Viterbi) | **`24,27`** | **`53,36`** | `21,26` | — |
| **`smoke_bertimbau`** | Smoke | `67.030` | `15.000` | `20,76` | `0,893077` | `0,886588` | `0,864832` | `0,804027` | `0,006586` | `0,999167` | `0,9178` | `25.112` (`0` pós-Viterbi) | `25,02` | `51,69` | `21,26` | — |
| **`smoke_stjiris_desotimizado`** | Smoke | `29.794` | `15.000` | `22,45` | **`0,897879`** | **`0,890929`** | `0,868422` | `0,808140` | **`0,005526`** | `0,999304` | `0,9282` | `22.246` (`0` pós-Viterbi) | `26,57` | `49,36` | **`20,83`** | — |

![Comparativo Zero-Shot vs Smoke vs Full NER](m5_finetune_testes/figuras_ner/01_zeroshot_vs_smoke_vs_full_ner.png)

##### Leituras Principais do Painel Global
- **Salto de Regime (Zero-Shot → Smoke → Full):** O regime zero-shot para em `0,0000` no papel PJe (`0,3677` apenas no esquema LeNER original). Com apenas `15k` documentos (`Smoke`), `smoke_stjiris` já alcança **`0,8763` de Macro F1** e **`0,8951` de F1 Cauda** (`+2,86 pp` em `F1 Raros` sobre `smoke_bertimbau`). Ao escalar para `109.007` documentos (`Full`), os ganhos consolidam em **`0,9486–0,9506` (`F1 Cauda`)**, **`0,9526–0,9531` (`Strict Macro F1`)** e **`0,9549–0,9587` (`F1 Raros`)**.
- **Empate Estatístico no Topo com Trade-off de Eficiência:** No Full (`109k` docs), a diferença em `Strict Macro F1` entre `ner_stjiris` (`0,9526`), `ner_bert` (`0,9531`) e `ner_stjiris_desotimizado` (`0,9528`) é inferior a `0,05 pp`, enquanto a variante desotimizada atinge `0,9514` (`Strict Micro F1`, `+0,15 pp` à frente) e `ECE = 0,001959` em razão da segmentação mais fina em subpalavras para fronteiras de strings curtas, pagando o preço de **`+52,58M` tokens extras (`+11,8%`)** e **`+33,28 min` de parede (`+10,7%` de tempo total)**.
- **Consistência Estrutural BIOES:** `ner_stjiris` apresenta o menor número absoluto de violações cruas de transição antes do decodificador Viterbi nos dois regimes (**`20.649`** no Smoke vs. `25.112` no BERTimbau; **`5.099`** no Full vs. `5.517` no BERTimbau e `5.895` no Desotimizado), reduzindo a dependência da camada de pós-processamento (`0` violações após Viterbi em todos os modelos).

---

#### 3. Box Plots de Dispersão e Estabilidade (11 Entidades, 8 Fatias e Vazão)

![Box Plots de Dispersão NER](m5_finetune_testes/figuras_ner/02_boxplots_distribuicao_entidades_e_fatias_ner.png)

| Modelo SFT | Entidades (`n=11`) Mediana | Entidades `Q1` | Entidades `Q3` | Entidades `IQR` ↓ | Entidades `Min / Max` | Fatias (`n=8`) Mediana | Fatias `Q1` | Fatias `Q3` | Fatias `IQR` ↓ | Fatias `Min / Max` | Vazão Steady-State (`tok/s` Mediana) |
| :--- | ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: | :---: | ---: |
| **`ner_stjiris`** | `0,9360` | `0,9256` | `0,9824` | `0,0567` | `0,9189` / `1,0000` | `0,9511` | `0,9379` | `0,9675` | `0,0296` | `0,8941` / `0,9788` | `30.315,8` |
| **`ner_bert`** | **`0,9389`** | `0,9251` | `0,9830` | `0,0579` | `0,9185` / `1,0000` | `0,9481` | `0,9369` | `0,9690` | `0,0321` | `0,8934` / `0,9784` | **`30.413,8`** |
| **`ner_stjiris_desotimizado`** | `0,9305` | `0,9276` | `0,9809` | **`0,0533`** | **`0,9239`** / `1,0000` | **`0,9525`** | **`0,9405`** | `0,9688` | **`0,0283`** | **`0,9013`** / `0,9776` | `30.348,4` |
| **`smoke_stjiris`** | `0,8488` | `0,8427` | `0,9332` | **`0,0906`** | **`0,7333`** / `0,9999` | `0,8984` | `0,8705` | `0,9331` | `0,0626` | `0,8064` / `0,9520` | **`29.703,8`** |
| **`smoke_bertimbau`** | `0,8450` | `0,8177` | `0,9239` | `0,1062` | `0,7055` / `0,9999` | `0,8969` | `0,8687` | `0,9289` | `0,0602` | `0,8033` / `0,9512` | `29.591,6` |
| **`smoke_stjiris_desotimizado`** | **`0,8520`** | `0,8327` | `0,9267` | `0,0940` | `0,6995` / `0,9999` | **`0,8991`** | `0,8751` | `0,9349` | **`0,0598`** | **`0,8115`** / `0,9524` | `29.282,2` |

##### Interpretação dos Box Plots
1. **Compressão Drástica da Cauda Inferior (`Smoke → Full`):** No Smoke, a distância interquartil (`IQR`) entre entidades varia de **`0,0906` a `0,1062`**, com pisos em `0,6995–0,7333` (`VALOR_CAUSA`). No Full, o `IQR` cai quase pela metade (**`0,0533–0,0579`**) e **nenhuma das 11 entidades fica abaixo de `0,9185`**.
2. **Estabilidade em Fatias Heterogêneas (Painel B):** Entre os 8 recortes de documento (`comprimento`, `densidade de entidades`, `presença de truncamento` e `subtipos`), todos os modelos Full comprimem o `IQR` para **`0,0283–0,0321`**, elevando o piso (pior fatia: documentos truncados/densos) de `~0,80–0,81` no Smoke para **`0,8934–0,9013`** no Full.
3. **Vazão por Passo vs. Vazão Documental (Painel C):** Em tokens/segundo de GPU (`30.316–30.414 tok/s` no Full e `29.282–29.704 tok/s` no Smoke), o hardware satura no mesmo patamar em regime permanente (`showfliers=False`, pois passos finais parciais de época chegam a `~650k–810k tok/s` por artefato de fim de lote). Contudo, como o tokenizador otimizado precisa de menos tokens por peça processual, `ner_stjiris` processa **`52,13 docs/s` contra `48,49 docs/s`** do desotimizado (**`+7,5%` de ganho efetivo de documentos por segundo**).

---

#### 4. Dinâmica de Treino Sobreposta e Desempenho nas 11 Entidades

![Sobreposição de Curvas de Treino e Validação](m5_finetune_testes/figuras_ner/03_sobreposicao_curvas_treino_e_validacao_ner.png)

- **Convergência e Sobreajuste:** No painel A/B de validação (`curvas_treino.jsonl`), `ner_stjiris` e `ner_bert` continuam melhorando até a **época `2,5` (`step 25.995`)**, enquanto `ner_stjiris_desotimizado` atinge seu melhor ponto já na **época `2,0` (`step 21.660`)**, com leve deterioração de `val_loss` após a metade da época `2`.
- **Vantagem no Regime de Dados Escassos (Painel C):** Nos Smokes (`15.000` docs), `smoke_stjiris` abre vantagem consistente em `F1 Cauda` e sobretudo em `F1 Macro` (`0,8763` vs. `0,8648` do `smoke_bertimbau` e `0,8684` do `smoke_desotimizado`) ao longo de todas as épocas `0,5 → 3,0`, demonstrando maior eficiência amostral combinada (**DAPT STJ-IRIS + tokenizador expandido**).

![Comparativo nas 11 Entidades PJe Smoke vs Full](m5_finetune_testes/figuras_ner/04_comparativo_11_entidades_smoke_vs_full_ner.png)

| Entidade PJe | Suporte (`Teste Cego`) | `smoke_stjiris` | `ner_stjiris` | Salto STJ (`pp`) | `smoke_bertimbau` | `ner_bert` | Salto BERT (`pp`) | `smoke_desot` | `ner_stjiris_desotimizado` | Salto Desot (`pp`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `MAGISTRADO` | `27.555` | `0,9999` | **`1,0000`** | `+0,01` | `0,9999` | **`1,0000`** | `+0,01` | `0,9999` | **`1,0000`** | `+0,01` |
| `NUMERO_PROCESSO` | `28.012` | `0,9998` | **`1,0000`** | `+0,02` | `0,9995` | **`1,0000`** | `+0,05` | `0,9997` | **`1,0000`** | `+0,03` |
| `PRAZO` | `8.247` | `0,9397` | `0,9869` | `+4,72` | `0,9256` | **`0,9874`** | `+6,18` | `0,9309` | `0,9846` | `+5,37` |
| `ORGAO_JULGADOR` | `5.111` | `0,8488` | `0,9778` | `+12,90` | `0,8010` | **`0,9786`** | `+17,76` | `0,8238` | `0,9771` | `+15,33` |
| `DATA_HORA` | `18.768` | `0,9267` | `0,9549` | `+2,82` | `0,9221` | **`0,9595`** | `+3,74` | `0,9225` | `0,9538` | `+3,13` |
| `TERCEIRO` | `5.081` | `0,8087` | **`0,9360`** | `+12,73` | `0,7840` | `0,9298` | `+14,58` | `0,7783` | `0,9305` | `+15,22` |
| `VALOR_CAUSA` | `2.583` | `0,7333` | `0,9293` | `+19,60` | `0,7055` | **`0,9389`** | **`+23,34`** | `0,6995` | `0,9275` | `+22,80` |
| `ADVOGADO` | `30.546` | `0,8447` | `0,9270` | `+8,23` | `0,8450` | `0,9256` | `+8,06` | `0,8520` | **`0,9277`** | `+7,57` |
| `OAB` | `29.619` | `0,8466` | `0,9240` | `+7,74` | `0,8447` | `0,9247` | `+8,00` | `0,8540` | **`0,9274`** | `+7,34` |
| `POLO_PASSIVO` | `25.555` | `0,8504` | `0,9243` | `+7,39` | `0,8515` | `0,9214` | `+6,99` | `0,8503` | **`0,9281`** | `+7,78` |
| `POLO_ATIVO` | `28.755` | `0,8407` | `0,9189` | `+7,82` | `0,8343` | `0,9185` | `+8,42` | `0,8417` | **`0,9239`** | `+8,22` |

##### Destaques por Classe
- **Entidades Estruturadas de Cabeçalho (`MAGISTRADO`, `NUMERO_PROCESSO`):** Já saturam no Smoke (`0,9995–0,9999`) e atingem **`1,0000`** nos três modelos Full.
- **Onde o Smoke Mais Diferencia (Classes Raras):** Em `VALOR_CAUSA` (`2.583` ocorrências), `ORGAO_JULGADOR` (`5.111`) e `TERCEIRO` (`5.081`), o `smoke_stjiris` lidera com clareza sobre `smoke_bertimbau` (`+2,78 pp`, `+4,78 pp` e `+2,47 pp`, respectivamente). Com `109.007` documentos no Full, a diferença entre os três backbones fecha (ex.: `ORGAO_JULGADOR` reduz sua amplitude entre modelos de **`4,78 pp` para apenas `0,15 pp`**, entre `0,9771` e `0,9786`).
- **Teto Semântico nos Papéis Humanos (`ADVOGADO`, `OAB`, `POLO_PASSIVO`, `POLO_ATIVO`):** Mesmo no Full, essas quatro classes permanecem entre `0,9185` e `0,9281` devido à ambiguidade contextual inerente a litígios com múltiplos procuradores, litisconsórcio e inversão/substituição de papéis no texto jurídico corrido. Nota-se ainda leve superioridade (`+0,34` a `+0,50 pp`) do tokenizador sem expansão vocabular nos papéis humanos, possivelmente porque a decomposição em subpalavras conhecidas evita sobreajuste de embeddings novos para nomes próprios raros.

---

#### 5. Calibração, Curvas ROC/PR, Eficiência e Extrapolações

![Sobreposição ROC PR Calibração e Confusão NER](m5_finetune_testes/figuras_ner/05_sobreposicao_roc_pr_calibracao_e_confusao_ner.png)

![Extrapolação Eficiência VRAM e Comprimento NER](m5_finetune_testes/figuras_ner/06_extrapolacao_eficiencia_vram_e_comprimento_ner.png)

1. **Discriminação e Calibração (Figura 05):**
   - **PR-AUC Macro** salta de `0,9178–0,9284` (Smokes) para **`0,9881–0,9890`** (Fulls), com sobreposição quase perfeita das curvas no canto superior direito e **ROC-AUC Entidade de `0,999942`** em `ner_stjiris`.
   - O **diagrama de calibração (`ECE`)** revela que os modelos Full permanecem aderentes à diagonal ideal ao longo de todo o intervalo `[0,1]`, com erro esperado de calibração inferior a `0,0028` (`0,001959` no Desotimizado, `0,002679` no BERTimbau e `0,002788` no STJ-IRIS).
   - O **confronto de confusões pós-Viterbi (Painel D)** confirma que o erro residual concentra-se na perda de fronteira `Ent → O` (`falsos negativos` entre tokens do texto) e não em trocas de papel entre entidades processuais distintas.
2. **Trade-off Computacional de Tokenização e Comprimento (Figura 06):**
   - **Economia de Tokens vs. Consumo de VRAM:** Expandir o vocabulário de `29.794` para `67.212` tokens adiciona apenas **`+0,43 GB` de pico de VRAM (`20,83 → 21,26 GB`, `+2,06%`)**, mas encolhe a carga total de treinamento em **`-52,58M` tokens (`-10,54%`)**, reduz o wall time em **`-33,28 min` (`-9,63%`)** e acelera a inferência/treino efetivo em **`+7,5%` docs/s (`52,13` vs. `48,49 docs/s`)**.
   - **Estabilidade por Comprimento e Presença de Truncamento:** Na degradação por faixas de comprimento/truncamento (Painel C), `ner_stjiris` e `ner_stjiris_desotimizado` exibem a menor perda relativa ao cruzar para textos longos/truncados (`0,8941` e `0,9013`), enquanto a **curva de extrapolação log-linear em regime de dados (`15k → 109k`)** mostra o fechamento natural da lacuna em direção ao teto assintótico de `F1 Macro ~0,953`.

---

#### 6. Síntese para Decisão Técnica

- **Para o pipeline de produção (`ner_stjiris`):** Recomendado como modelo principal por combinar a **maior velocidade (`52,13 docs/s`)**, o **menor custo em tokens (`446,31M`)**, o **menor índice de violações BIOES cruas (`5.099`)**, a **melhor convergência em baixo volume (`smoke_stjiris`: `0,8763` Macro F1)** e empate estatístico no topo do teste cego (`0,9526` Macro F1, `0,999942` ROC-AUC).
- **Para cenários com prioridade exclusiva de `Micro F1` / `ECE` sem restrição de latência (`ner_stjiris_desotimizado`):** Alternativa válida quando `+10,7%` de tempo de processamento por documento e `+11,8%` de tokenização forem aceitáveis para ganhar `+0,15 pp` em `Strict Micro F1` (`0,9514` vs. `0,9499`) e reduzir o `ECE` de `0,0028` para `0,0020`.
- **Sobre `ner_bert` (BERTimbau + Vocab PJe):** Confirma que, com **`109.007` documentos rotulados no domínio**, o SFT denso compensa a ausência de DAPT prévio no topo global (`0,9531` Macro F1), mas no regime intermediário/escasso (`15k` docs, `smoke`) o DAPT jurídico do `STJ-IRIS` preserva vantagem clara em entidades raras (`+2,86 pp` em `F1 Raros`).
- **Sobre os Zero-Shots (`NER-10`, `NER-11`, `NER-01`):** Permanecem documentados estritamente como referência de incompatibilidade ontológica (`F1 Papel PJe = 0,0`) e super-disparo lexical, justificando empiricamente toda a engenharia de pseudo-rotulação e o fine-tuning BIOES de 40 tags do projeto.

---

> **Documento original:** [`m5_finetune_testes/04_analise_profunda_segmentacao_viterbi_buckets_e_ablacoes.md`](m5_finetune_testes/04_analise_profunda_segmentacao_viterbi_buckets_e_ablacoes.md)

### M5.4 — Análise Profunda de Segmentação Estrutural (`3-Estados Denso`): Formato `np.memmap`, Reacerto de *Buckets* (`v1 → v2`), Viterbi Monotônico ($0 \to 1 \to 2$) e Confronto de Ablações

Este documento consolida e aprofunda a frente de **Segmentação Estrutural de Peças Processuais** no módulo **M5 (`Fine-Tuning e Testes`)**, reunindo as especificações de `docs/experimentos/segmentacao/finetune/` (a fonte ficou no repositório de laboratório), os metadados físicos dos *shards* em [`resumo_experimentos/segmentacao/buckets_cnj20/`](../../estatisticas/m5_segmentacao/dataset_cnj20/buckets_cnj20/) e toda a telemetria e predições de teste cego (`n = 25.002` documentos) de [`resumo_experimentos/segmentacao/finetune/modelos_treinados/`](../../estatisticas/m5_segmentacao/finetune/modelos_treinados/).

Para execução interativa no Google Colab com geração dinâmica de tabelas `pandas`, box plots, curvas de tolerância, testes exatos de McNemar e todas as figuras, abra o notebook autocontido [`analise_segmentacao_finetune_colab.ipynb`](notebooks/analise_segmentacao_finetune_colab.ipynb).

---

#### 1. Arquitetura do Fluxo de Dados e Formato de Treinamento (`SEG-D01` → `SEG-D02`)

```mermaid
flowchart LR
    D01["SEG-D01: dataset_cnj20\n250.000 docs | 90.401 CNJ-20\n0 colisoes | TV <= 0,0011"] --> V1["Buckets v1 (old/)\ntruncation=True transformers 5.x\nASS +-80 = 57,2%-61,0%"]
    V1 -->|"Diagnostico Smoke v1 (5,5 min)\nTruncamento silencioso de cauda"| V2["Buckets v2 (SEG-D02)\nFatiamento explicito 512/stride=64\n--min-cobertura-assinatura 0.98"]
    V2 -->|"8 arrays binarios np.memmap\n0=CAB / 1=CORPO / 2=ASS / -100"| TR["Treino CrossEntropy (L40 BF16)\nseg_stjiris | seg_bert | seg_desot."]
    TR --> VIT["Inferencia: Reconciliacao Triangular\n+ Viterbi Monotonico (0->1->2) O(T)\n0 violacoes | ASS = 100,000%"]
```

##### 1.1 Contrato do Dataset `dataset_cnj20` (`SEG-D01`)
Conforme registrado em [`manifesto_segmentacao_cnj20.json`](../../estatisticas/m5_segmentacao/dataset_cnj20/manifesto_segmentacao_cnj20.json):
- **Particionamento disjunto estrito por `CNJ-20`:** `250.000` documentos válidos provenientes de `90.401` processos únicos (`199.996` treino / `72.319` CNJ-20; `25.002` validação / `9.041` CNJ-20; `25.002` teste / `9.041` CNJ-20), com **`0` colisões de processo** entre splits e Distância de Variação Total ($TV$) `0,001065` em `tipo_documento` (`train` vs `test`).
- **Texto plano limpo (`sem_marcas_no_texto: true`):** nenhuma tag artificial (`[CABECALHO]`, `[CORPO]`, `[ASSINATURA_RODAPE]`) é inserida no texto; o modelo aprende exclusivamente a partir de fronteiras contínuas em caracteres (`fronteiras_char = {"corpo": c1, "assinatura": c2}`) alinhadas com `0` desalinhamentos e `0` lacunas residuais.

##### 1.2 Formato Binário `np.memmap` por Shard (`02_gerar_buckets_segmentacao.py`)
Para evitar gargalo de CPU/RAM durante 3 épocas sobre centenas de milhões de tokens, [`02_gerar_buckets_segmentacao.py`](../../experimentos/m5_segmentacao/dataset_cnj20/workspace/novos_experimentos/segmentacao/dataset_segmentacao_cnj20/02_gerar_buckets_segmentacao.py) converte o texto e as fronteiras em **8 vetores binários mapeados em disco (`np.memmap`)** sincronizados por índice de janela dentro de cada shard `bucket_NNN`:

| Arquivo no Shard (`bucket_NNN.*`) | `dtype` / Shape | Conteúdo e Função Operacional |
| :--- | :---: | :--- |
| **`bucket_NNN.bin`** | `int32` `(N_jan, 512)` | `input_ids` alinhados (`[CLS]` + subtokens úteis + `[SEP]` + `[PAD]`). |
| **`bucket_NNN.labels`** | `int16` `(N_jan, 512)` | Rótulo por subtoken derivado diretamente dos offsets: **`0`** (`CABECALHO`, se `char_start < corpo_ini`), **`1`** (`CORPO`, se `corpo_ini <= char_start < ass_ini`), **`2`** (`ASSINATURA`, se `char_start >= ass_ini`) e **`-100`** (`[CLS]`, `[SEP]`, `[PAD]`, ignorados na `CrossEntropyLoss`). |
| **`bucket_NNN.char_starts`** / **`.char_ends`** | `int32` `(N_jan, 512)` | Offsets exatos em caracteres no documento original (`-1` nos especiais/padding); permitem reconciliar múltiplas janelas sobrepostas na mesma posição textual e devolver offsets exatos sem re-tokenizar na pós-edição. |
| **`bucket_NNN.len`** | `int32` `(N_jan,)` | Comprimento útil real de cada janela (`67..512`), usado para agrupamento **`por_comprimento`** e geração da `attention_mask`. |
| **`bucket_NNN.doc_idx`** / **`.win_idx`** | `int32` / `int16` `(N_jan,)` | Chave `(doc_idx, win_idx)` para reagrupar todas as janelas de um mesmo documento na avaliação (`stride = 64`) ligando com `docs_meta.jsonl`. |
| **`bucket_NNN.tem_fronteira`** | `uint8` `(N_jan,)` | Indicador binário (`1` se a janela cruza transição ou toca `CABECALHO`/`ASSINATURA`; `0` se é janela interna pura de `CORPO`). |

---

#### 2. Reacerto dos *Buckets* (`v1 old/ → v2`): O Problema e as Correções Estruturais

O papel preventivo dos *smokes* foi decisivo antes de submeter `~18 horas` de treino na `NVIDIA L40`.

![Formato np.memmap, Reacerto de Buckets v1 para v2 e Economia Vocabular](m5_finetune_testes/figuras_seg/02_reacerto_buckets_e_formato_dados_seg.png)

##### 2.1 Diagnóstico do Bug `v1` (`old/`)
Na primeira materialização dos *buckets* (`v1`, `01/12 11:54 UTC`), a corrida *smoke v1* (`5,5 min`) revelou imediatamente que o conjunto de teste acumulava apenas **`10,45M` tokens** (`4,91M` em `CORPO` e `1,25M` em `ASSINATURA`), com **`taxa_fronteira_assinatura (±80)` entre `57,16%` e `60,99%`** (`p99 = 286 chars`, `IoU Macro = 0,8375–0,8568`). O pipeline sofria **truncamento silencioso de cauda**: em `transformers 5.x`, combinar `truncation=True` com `return_overflowing_tokens=True` descartava a porção final de documentos muito longos, amputando a região de `ASSINATURA`.

##### 2.2 Quatro Correções Implementadas nos *Buckets* `v2` (`14:45–14:57 UTC`)
1. **Tokenização integral + Fatiamento explícito (`truncation=False`, `usable=510`, `stride=64`, `step=446`):** o script passou a chamar `tokenizer(..., truncation=False, padding=False, return_offsets_mapping=True)` e executar o fatiamento manual em janelas deslizantes até o último caractere do documento (`max_janelas_doc = 1.148` no `stjiris`, `1.284` no `bertimbau_large` e `1.495` no `desotimizado`).
2. **Trava de integridade `--min-cobertura-assinatura 0.98`:** cada split verifica que ao menos `98%` dos documentos que possuem `assinatura < tamanho_chars` tenham janelas contendo o estado `2`. Na `v2`, **`cobertura_cabecalho = 1,0000` e `cobertura_assinatura = 1,0000` em todos os splits (`100%`)**, elevando os tokens avaliados no teste de `10,45M` para **`33,24M–36,99M`**.
3. **Contenção seletiva de miolo no treino (`_limitar_janelas_miolo`, `max_janelas_miolo=2`) vs. avaliação integral:** documentos gigantescos podem gerar dezenas ou centenas de janelas puramente internas de `CORPO` (`tem_fronteira = 0`) que não carregam nenhuma transição. No **treino**, mantém-se **`100%` das janelas com fronteira ou toque em `CABECALHO`/`ASSINATURA`** e amostram-se uniformemente no máximo `2` janelas de miolo puro por documento — reduzindo o treino do `stjiris` para `400.645` janelas sem perder nenhuma transição; já em **validação e teste**, `max_janelas_miolo = 0` (**preservação de 100% de todas as janelas sem subamostragem**).
4. **Ordenação por comprimento em 8 shards (`bucket_000..bucket_007`, `agrupamento = por_comprimento`):** minimiza drasticamente *padding* dentro dos batches (`BucketBatchSampler`), concentrando janelas curtas (`67..388` tokens) nos 3 primeiros buckets (`100%` com fronteira) e blocos densos (`512..512`, `100%` úteis sem `[PAD]`) nos buckets `004..007`:

| Shard Treino (`stjiris 67,2k`) | Docs Únicos | Janelas Totais | c/ Fronteira (`%`) | Faixa `len` (tok) | Preenchimento Útil | Tokens Úteis |
| :--- | ---: | ---: | ---: | :---: | ---: | ---: |
| `bucket_000` | `50.081` | `50.081` | `50.081` (`100,0%`) | `67 .. 242` | `30,70%` | `7.872.261` |
| `bucket_001` | `50.081` | `50.081` | `50.080` (`100,0%`) | `242 .. 315` | `54,86%` | `14.066.987` |
| `bucket_002` | `50.081` | `50.081` | `50.081` (`100,0%`) | `315 .. 388` | `68,25%` | `17.499.113` |
| `bucket_003` | `49.693` | `50.081` | `49.822` (`99,5%`) | `388 .. 512` | `86,90%` | `22.282.438` |
| `bucket_004` (`512` cheio) | `22.296` | `50.081` | `28.305` (`56,5%`) | `512 .. 512` | `100,00%` | `25.641.472` |
| `bucket_005` (`512` cheio) | `22.388` | `50.080` | `26.288` (`52,5%`) | `512 .. 512` | `100,00%` | `25.640.960` |
| `bucket_006` (`512` cheio) | `21.368` | `50.080` | `25.285` (`50,5%`) | `512 .. 512` | `100,00%` | `25.640.960` |
| `bucket_007` (`512` cheio) | `23.110` | `50.080` | `26.245` (`52,4%`) | `512 .. 512` | `100,00%` | `25.640.960` |
| **Total `stjiris` (`3` splits)** | `250.000` | **`566.308`** | `381.964` | `67 .. 512` | — | **`238.923.807`** |
| **Comp. `bertimbau_large` (`67,0k`)** | `250.000` | `579.657` | `391.372` | cortes `b3` até `404` | — | `247.023.285` |
| **Comp. `desotimizado` (`29,8k`)** | `250.000` | `612.645` | `412.430` | cortes `b3` até `431` | — | `264.955.730` |

O vocabulário estendido do **`STJ-IRIS (67.212)`** reduz a carga total em **`-26,03M` tokens úteis (`-9,83%`)** e **`-46.337` janelas (`-7,56%`)** frente ao tokenizador padrão sem expansão (`29.794`), mantendo **`100%` de cobertura de cabeçalho e assinatura**.

---

#### 3. Importância do *Sequence Labeling* Monotônico de 3 Estados e Decodificação Viterbi ($0 \to 1 \to 2$)

Em uma peça judicial válida, as macro-seções formam obrigatoriamente uma partição contígua não regressiva: `CABECALHO (0)` antecede `CORPO (1)`, que antecede `ASSINATURA (2)`. Ao formular o problema como **Rotulagem Densa em 3 Estados Contíguos** (`AutoModelForTokenClassification`, `num_labels = 3`, `CrossEntropyLoss(ignore_index=-100)` no treino) acoplada na inferência à função [`reconciliar_janelas_segmentacao`](../../experimentos/m5_segmentacao/finetune/workspace/novos_experimentos/segmentacao/finetune/telemetria_segmentacao.py#L139) + [`viterbi_monotonico_3estados`](../../experimentos/m5_segmentacao/finetune/workspace/novos_experimentos/segmentacao/finetune/telemetria_segmentacao.py#L34), obtêm-se três garantias decisivas:

1. **Reconciliação triangular de janelas sobrepostas (`stride = 64`):** um token próximo à borda direita de uma janela sofre truncamento de contexto futuro; por isso, `reconciliar_janelas_segmentacao` pondera cada log-probabilidade pelo peso triangular $w_k = \max(1, \min(d_{\text{esq}}, d_{\text{dir}}))$ indexado pela chave exata `(char_start, char_end)` (mantendo peso pleno nas extremidades absolutas do documento `j_idx == 0` e `j_idx == n_janelas - 1`).
2. **Programação Dinâmica Monotônica em $O(T)$ sem parâmetros extras:** sobre o vetor de log-emissões $E_{t,s}$ do documento inteiro, `viterbi_monotonico_3estados` restringe as transições permitidas a $\{0\to 0,\; 0\to 1,\; 1\to 1,\; 1\to 2,\; 2\to 2\}$:
   $$dp[t,0] = dp[t-1,0] + E_{t,0}$$
   $$dp[t,1] = \max\bigl(dp[t-1,1],\; dp[t-1,0] + \beta_t\bigr) + E_{t,1}$$
   $$dp[t,2] = \max\bigl(dp[t-1,2],\; dp[t-1,1] + \beta_t\bigr) + E_{t,2}$$
   Os índices ótimos de troca `b1_tok` (primeiro estado $\ge 1$) e `b2_tok` (primeiro estado $2$) mapeiam diretamente via `char_starts[b1_tok]` e `char_starts[b2_tok]` aos **offsets exatos em caracteres** sem precisar reconstruir texto.
3. **Eliminação empírica de `100%` das violações estruturais e dispensa de `SEG-08` (*Label Shift*):** mesmo modelos com `99,93%` de acurácia por token em `argmax` cru cometem regressões isoladas (`1→0`, `2→1`, `2→0`) ou saltos ilegais (`0→2`): **`1.350–1.846`** violações nos *Smokes v2* e **`287–327`** nos modelos *Full* — todas zeradas para **`0` absoluto** pelo Viterbi (`seg_stjiris` já tem `-13,5%` menos ruído cru antes do Viterbi: `287` vs. `327` do `seg_bert`). Como `ASSINATURA` saturou em `100,000%` e `56` dos `78–98` erros de `CORPO` são ambiguidades consensuais da base, a ablação auxiliar `SEG-08` (*Label Shift*, Malik et al. 2022, termo $\beta_t$) manteve-se implementada porém desnecessária neste ciclo.

---

#### 4. Confronto Global: Piso `SEG-01` vs. Bug `v1` vs. `Smoke v2` vs. `Full` na L40

![Salto Piso SEG-01 para Bug v1, Smoke v2 e Full L40](m5_finetune_testes/figuras_seg/01_piso_ancoras_v1_smoke_v2_vs_full_seg.png)

| Estágio / Modelo | Regime (`Docs Treino`) | Vocab (`Params`) | `CORPO ±80` | `CORPO 0 ch` (Exato) | `ASSINATURA ±80` (`0 ch`) | `Span Exato F1` | `IoU Macro` | `ECE` ↓ | `NLL` ↓ | Violações Cru → Viterbi | Wall (`min`) | Vazão (`docs/s`) | Pico VRAM (`GB`) |
| :--- | :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: |
| **`SEG-01` Âncoras** | Heurística (`64,7%` fallback) | — | `0,3220` | — | — | `0,1490` | — | — | — | — | — | — | — |
| **Smoke `v1 old/`** | Pré-reacerto (`10,45M` test) | `67k / 29,8k` | *n/a* | *n/a* | `0,5716–0,6099` (`p99=286`) | *n/a* | `0,8375–0,8568` | — | — | — | `~5,5` | — | — |
| **`seg_stjiris`** *(Campeão)* | **Full (`200k × 3`)** | `67.212` (`371,7M`) | `0,996560` | **`0,990441`** | **`1,000000`** (`1,0000`) | **`0,993627`** | `0,998824` | **`0,000435`** | `0,003494` | **`287 → 0`** | **`339,94`** | **`39,24`** | `21,25` |
| **`seg_bert`** | Full Abl. base (`200k × 3`) | `67.030` (`371,5M`) | `0,996080` | `0,989441` | **`1,000000`** (`1,0000`) | `0,992961` | `0,998801` | `0,000437` | **`0,003288`** | `327 → 0` | `351,57` | `38,55` | `21,25` |
| **`seg_stjiris_desotimizado`** | Full Abl. vocab (`200k × 3`) | `29.794` (`333,4M`) | **`0,996880`** | `0,990081` | **`1,000000`** (`1,0000`) | `0,993387` | **`0,998929`** | `0,000454` | `0,004243` | `308 → 0` | `372,61` | `35,81` | **`20,83`** |
| **`seg_smoke_stjiris`** | Smoke v2 (`15k × 1`) | `67.212` (`371,7M`) | `0,990761` | `0,964323` | **`1,000000`** (`0,99968`) | `0,976002` | `0,996957` | **`0,000348`** | `0,007337` | **`1.350 → 0`** | **`11,00`** | **`39,24`** | `21,25` |
| **`seg_smoke_bert`** | Smoke v2 (`15k × 1`) | `67.030` (`371,5M`) | `0,989561` | `0,964203` | **`1,000000`** (`1,00000`) | `0,976135` | `0,996829` | `0,000432` | `0,007440` | `1.846 → 0` | `12,83` | `38,31` | `21,25` |
| **`seg_smoke_stjiris_desotimizado`** | Smoke v2 (`15k × 1`) | `29.794` (`333,4M`) | **`0,991481`** | **`0,965363`** | **`1,000000`** (`0,99972`) | **`0,976722`** | **`0,997198`** | `0,000526` | **`0,007192`** | `1.552 → 0` | `12,30` | `35,96` | **`20,83`** |

> **Confronto com `expectativas.md`:** todas as 6 metas formais foram largamente batidas nos 3 modelos completos: `CORPO ±80 >= 0,90` (`0,9961–0,9969`), `ASSINATURA ±80 >= 0,95` (`1,00000`), `Ambas ±80 >= 0,88` (`0,9961–0,9969`), `Violações <= 0` (`0`), `IoU Macro >= 0,92` (`0,9988–0,9989`) e `ECE <= 0,03` (`0,000435–0,000454`).

---

#### 5. Box Plots, Dinâmica de Treino, Tolerâncias Espaciais, McNemar e Extrapolação `35×`

##### 5.1 Box Plots de Dispersão (`Top-15` Tipos, `7` Fatias e Vazão Steady-State)

![Box Plots de Dispersão nos Top-15 Tipos, 7 Fatias e Throughput GPU](m5_finetune_testes/figuras_seg/03_boxplots_tipos_fatias_e_vazao_seg.png)

| Modelo SFT | `Top-15 Tipos` Mediana | `Top-15` `Q1 / Q3` | `Top-15` `IQR` ↓ | `Top-15` `Min / Max` | `7 Fatias` Mediana | `7 Fatias` `Q1 / Q3` | `7 Fatias` `IQR` ↓ | `7 Fatias` `Min / Max` | Vazão GPU Steady-State (`tok/s` Mediana) |
| :--- | ---: | :---: | ---: | :---: | ---: | :---: | ---: | :---: | ---: |
| **`seg_stjiris`** | `0,9984` | `0,9965 / 1,0000` | `0,0035` | `0,9432 / 1,0000` | `0,9964` | `0,9951 / 0,9980` | `0,0030` | `0,9929 / 0,9997` | `28.741,3` |
| **`seg_bert`** | `0,9986` | `0,9959 / 1,0000` | `0,0041` | **`0,9509`** `/ 1,0000` | `0,9962` | `0,9939 / 0,9980` | `0,0042` | `0,9915 / 0,9998` | `28.671,9` |
| **`seg_stjiris_desotimizado`** | **`1,0000`** | `0,9977 / 1,0000` | **`0,0023`** | **`0,9509`** `/ 1,0000` | **`0,9969`** | `0,9957 / 0,9982` | **`0,0025`** | **`0,9929`** `/ 0,9995` | **`29.002,5`** |
| **`seg_smoke_stjiris`** | `0,9965` | `0,9824 / 1,0000` | `0,0176` | `0,8966 / 1,0000` | `0,9923` | `0,9840 / 0,9957` | `0,0116` | `0,9802 / 0,9990` | `29.093,8` |
| **`seg_smoke_bert`** | `0,9968` | `0,9828 / 1,0000` | `0,0172` | `0,9044 / 1,0000` | `0,9923` | `0,9804 / 0,9957` | `0,0152` | `0,9772 / 0,9990` | `28.821,4` |
| **`seg_smoke_stjiris_desotimizado`** | `0,9971` | `0,9827 / 1,0000` | `0,0173` | `0,9121 / 1,0000` | `0,9918` | `0,9868 / 0,9953` | `0,0085` | `0,9830 / 0,9989` | `28.433,3` |

- Ao escalar de *Smoke* para *Full*, o **`IQR` nos 15 tipos documentais encolhe `~4,3×–7,5×`** (`0,0172–0,0176 → 0,0023–0,0041`) e o **`IQR` entre as 7 fatias de comprimento e currículo contrai `~3,4×–3,9×`** (`0,0085–0,0152 → 0,0025–0,0042`), elevando o piso nas peças mais longas/difíceis (`2.401–6.000` chars) acima de `0,9915–0,9929`.

##### 5.2 Convergência, Perfil de Tolerância (`0..±160`), McNemar e `56` Erros Consensuais

![Curvas de Treino, Validação e Violações Viterbi](m5_finetune_testes/figuras_seg/04_curvas_treino_validacao_e_viterbi_seg.png)

![Tolerâncias em Caracteres, Top-15 Tipos, Erros Consensuais e McNemar](m5_finetune_testes/figuras_seg/05_tolerancias_fronteira_top15_e_mcnemar_seg.png)

- **Convergência de validação (`curvas_treino.jsonl`, épocas `1 → 2 → 3`):** `seg_stjiris` reduz `eval_loss_nll` continuamente (`0,003437 → 0,002801 → 0,002575`) com `CORPO ±80` subindo (`0,99384 → 0,99596 → 0,99644`), tal como `seg_bert` (`0,005763 → 0,003002 → 0,002550`); em contraste, `seg_stjiris_desotimizado` atinge um platô e sobe discretamente o `NLL` na 3ª época (`0,002770 → 0,002775`, refletido em `NLL = 0,004243` no teste).
- **Testes pareados exatos de McNemar (`n = 25.002`):**
  - Em **`±80 chars`**: `seg_stjiris` vs. `seg_stjiris_desotimizado` marca `18` vs. `26` discordâncias (**`p = 0,291215`**, empate estatístico completo); `seg_stjiris` vs. `seg_bert` marca `29` vs. `17` (`p = 0,103805`); e `desot.` vs. `seg_bert` `33` vs. `13` (`p = 0,004534`).
  - Na **borda exata literal (`0 chars`)**: **`seg_stjiris` vence estatisticamente `seg_bert`** (`75` vs. `50` discordâncias, **`p = 0,031409`**) com **`99,0441%` (`24.763 / 25.002`) de coincidência literal exata ao caractere**, empatando numericamente à frente do `desot.` (`71` vs. `62`, `p = 0,488022`).
- **Teto estrutural de `56` erros consensuais:** dos `86` erros `>80 chars` de `seg_stjiris` (`42` antecipações / `44` atrasos — viés simétrico), `98` de `seg_bert` (`54` / `44`) e `78` de `desot.` (`41` / `37`), exatamente **`56` documentos falham simultaneamente nos 3 backbones**, concentrados em `_termodeaudiencia` e `_acordao`, evidenciando ruído/ambiguidade intrínseca de rotulagem na base original.

##### 5.3 ROC/PR, Calibração (`ECE`), Matriz de Confusão e Extrapolação `35×`

![Curvas ROC PR Calibração e Extrapolação 35x](m5_finetune_testes/figuras_seg/06_roc_pr_calibracao_e_extrapolacao_35x_seg.png)

- **Confusão em tokens (`seg_stjiris`, `33.235.098` tokens):** **`0` erros nos `2.125.664` tokens de `ASSINATURA` (`100,000%` precisão e recall)** e **`0` confusões entre `CABECALHO ↔ ASSINATURA`**; os únicos desvios ocorrem na transição adjacente `CABECALHO ↔ CORPO` (`8.892` e `12.959` tokens).
- **Previsibilidade da escala `35×` (`Smoke v2 → Full`):** escalando de `14,05M–15,62M` para `492,86M–545,11M` tokens vistos (`34,90×–35,08×`), o **tempo líquido de gradiente** foi previsto com erro entre **`-1,20%` e `+2,05%`** (`stjiris`: `282,4m` proj. vs. `285,8m` real), o **pico de VRAM permaneceu invariante (`21.764,66 → 21.764,66 MB`, $\Delta = 0,0\text{ MB}$)** e a **vazão de inferência repetiu-se ao centésimo (`39,24 → 39,24 docs/s`)**.

---

#### 6. Síntese de Decisão Técnica

O modelo **`seg_stjiris`** (`STJ-IRIS Large 24 camadas + DAPT + vocabulário 67.212` com **`3-Estados Denso` + Viterbi Monotônico $0 \to 1 \to 2$** sobre *buckets* `v2`) é o **campeão operacional e técnico para M6**: empata estatisticamente em `±80 chars`, lidera em **borda exata `0 chars` (`99,0441%`, McNemar `p = 0,0314` vs. BERTimbau)**, **`Span Exato F1` (`0,993627`)**, **`ECE` (`0,000435`)** e **`ROC-AUC` (`0,999951`)**, gera menos ruído pré-Viterbi (`287` vs. `308–327`) e entrega **`-8,77%` de tempo de treino (`339,94` vs. `372,61 min`)** com **`+9,58%` maior vazão de inferência (`39,24` vs. `35,81 docs/s`)**.

---

> **Documento original:** [`m5_finetune_testes/05_analise_profunda_resumo_destilacao_lora_fusao_e_gguf.md`](m5_finetune_testes/05_analise_profunda_resumo_destilacao_lora_fusao_e_gguf.md)

### M5.5 — Análise Profunda de Resumo Abstrativo (`RES-01`..`RES-05`): Destilação *Black-Box Teacher–Student*, LoRA BF16 (`30k`), Fusão e Quantização `GGUF Q4_K_M`

Este documento aprofunda a frente **Resumo Abstrativo Jurídico** do módulo **M5 (`Fine-Tuning e Testes`)**, consolidando a curadoria `CNJ-20` ([`dataset_cnj20/relatorio_curadoria.json`](../../estatisticas/m5_resumo/destilacao/dataset_cnj20/relatorio_curadoria.json)), a otimização de *smokes* (`res_03_smoke_s5_lora`, `res_03_smoke_fast_b4`, `res_03_smoke_fast_b4_gc`), o treino completo de `30.000` documentos ([`res_03_s5_lora_bf16_30k/`](../../estatisticas/m5_resumo/destilacao/finetune/res_03_s5_lora_bf16_30k/)), a fusão definitiva dos pesos ([`res_03_s5_fundido_bf16/`](../../estatisticas/m5_resumo/destilacao/finetune/res_03_s5_fundido_bf16/)), os artefatos `GGUF` (`BF16` e `Q4_K_M`) e a avaliação cega pareada [`RES-05` (`N = 2.500`)](../../estatisticas/m5_resumo/destilacao/finetune/comparativo_final/comparativo.json).

Para execução interativa no Google Colab com tabelas `pandas`, curvas de treino, análise de box plots por tipo documental e reprodução de todos os gráficos, utilize o notebook autocontido [`analise_resumo_finetune_colab.ipynb`](notebooks/analise_resumo_finetune_colab.ipynb).

---

#### 1. Destilação *Black-Box Teacher–Student* em Regime Fechado com *Low-Rank Adaptation* (`LoRA`)

```mermaid
flowchart LR
    T["Professor Black-Box\nDeepSeek-V4-Flash-0731\n107.183 resumos (no reasoning)"] -->|"Curadoria CNJ-20 (SHA-1)\n93.120 pares | 61.605 CNJ-20"| D["Split 80/10/10 Disjunto\nTreino 30.000 amostrados\nVal 1.000 | Teste 2.500"]
    D -->|"LoRA BF16 Text-Only (r=32)\n248 projecoes = 1,54% (64,9M)\nVisao CPU + Tie Emb. congelado"| S["Aluno Hibrido S5-nano (4,21B)\n24 Gated DeltaNet + 8 Full Attn\nL40S 16,29h | 938 passos"]
    S -->|"Fusao W' = W0 + (alpha/r)BA\nmerge_and_unload(safe_merge)"| F["res_03_s5_fundido_bf16\n7,83 GiB (BF16 Safetensors)\ntie_word_embeddings = true"]
    F -->|"llama.cpp GGUF v3 (378 tens.)\nQuantizacao mista 4-bit"| Q["s5-nano-pje-resumo-Q4_K_M.gguf\n2,55 GiB (32,54% = ~1/3)\nFator 3,073x menor em disco"]
```

##### 1.1 Fundamento da Destilação *Black-Box Teacher–Student* (Sequence-Level KD)
Ao contrário de técnicas *white-box* baseadas em divergência KL de distribuições *softmax* internas (impossíveis quando o professor é proprietário ou acessado por API externa, além do descasamento de vocabulários), o pipeline implementa **Destilação em Nível de Sequência (*Sequence-Level Knowledge Distillation*, Kim & Rush, 2016)** em regime **black-box fechado**:
- **Professor *Black-Box*:** `deepseek-ai/DeepSeek-V4-Flash-0731` via API Runcrate (`--reasoning-effort none`, conforme [`00_proemio_obtencao_rotulos_4_trilhas.md`](m5_finetune_testes/00_proemio_obtencao_rotulos_4_trilhas.md)), gerando `107.183` rascunhos de ementas de parágrafo único.
- **Curadoria Estrita (`relatorio_curadoria.json`):** filtragem determinística descartando corpos `< 200` chars (`11.108`), duplicatas exatas (`2.834`), resumos $\ge$ corpo (`119`) e `< 40` chars (`2`), retendo **`93.120` pares (`86,88%`)** de `61.605` processos únicos **`CNJ-20`** (`74.438` treino / `9.359` validação / `9.323` teste, com `0` interseções entre splits e média de `12.306–12.418` caracteres de corpo vs. `338–340` caracteres de resumo alvo).

##### 1.2 Contrato Arquitetural do Aluno `maritaca-ai/S5-nano` e LoRA Seletivo BF16
Em vez de usar `QLoRA 4-bit` durante o ajuste fino (que introduz ruído de quantização nos gradientes e latência extra de dequantização em cada passo), [`03_treinar_avaliar_s5_nano.py`](../../experimentos/m5_resumo/destilacao/workspace/novos_experimentos/resumo/destilacao/03_treinar_avaliar_s5_nano.py) adota **LoRA em `bfloat16` nativo sobre a arquitetura híbrida `S5-nano` (`Qwen3.5-4B`)**:
- **Espaço de hipóteses de baixo posto (`LoRA r=32, α=64`):** de **`4.205.751.296` parâmetros totais (`4,21B`)**, apenas **`64.929.792` parâmetros (`1,54%`)** em `496` tensores (`247,75 MiB` em `FP32`) são atualizados — exclusivamente nas **`248` camadas lineares das `12` projeções textuais** (`q/k/v/o_proj`, `gate/up/down_proj`, `in_proj_qkv/z/a/b`, `out_proj` distribuídas nas `24` camadas `Gated DeltaNet` + `8` camadas `Full Attention`).
- **Regime fechado e preservação do conhecimento pré-treino:**
  1. **`embed_tokens` e `lm_head` congelados e amarrados (`tie_word_embeddings = true`):** protege integralmente o vocabulário jurídico/português de `248.320` tokens contra *catastrophic forgetting*.
  2. **Torre de visão congelada na CPU (`visao_params_cpu = 0` na GPU):** evita desperdício de VRAM em tarefa puramente textual.
  3. **`ZERO packing` multi-documento + *Head+Tail* (`35%` início / `65%` final até `4.096` tokens):** cada exemplo ocupa sua própria sequência sem contaminação cruzada de contexto (`1` peça/sequência) e preserva simultaneamente a petição/relatório inicial (`35%`) e o dispositivo final (`65%`).
  4. **Mascaramento `-100` e perda em blocos (`bloco = 256`):** a `CrossEntropyLoss` ignora prompt, corpo e `<think>\n\n</think>\n\n`, fatiando a projeção sobre `248.320` logits para evitar pico de memória `FP32`.
  5. **Critério composto de seleção de checkpoint:** `_score_selecao = 0,7 · ROUGE-L + 0,3 · ancoragem_precisao_com_nums`, impedindo que maior fluência textual sacrifique fidelidade a valores, datas e processos.

---

#### 2. Engenharia de *Smokes* (`b=2` → `b=4` [OOM] → `b=4+GC`) e Treino Final `30k`

Antes de comprometer `16+ horas` da `NVIDIA L40S (45.457,6 MB VRAM)`, três sondagens rápidas de `1.000` documentos calibraram o uso de memória e vazão:

![Engenharia de Smokes b2 para b4+GC e Previsibilidade 30x](m5_finetune_testes/figuras_resumo/04_engenharia_smokes_b2_b4_gc_e_escala_30x_resumo.png)

| Corrida (`RES-03`, `maritaca-ai/S5-nano`) | `n_train` / `n_val` | `batch` × `accum` (Efetivo) | Gradient Ckpt (`GC`) | Passos | Duração (`s` / `min–h`) | VRAM Pico (`MB` / `GiB`) | `eval_loss` ↓ | `score_selecao` ↑ | `ROUGE-L` (Val / Teste) | Status / Achado |
| :--- | :---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: | :---: | :--- |
| **`res_03_smoke_s5_lora`** | `1.000` / `200` | `2 × 16` (`32`) | Sim | `32` | `7.200,79 s` (`120,0 min`) | `24.278,95` (`23,71`) | `0,2898` | `0,7435` | `0,6495` / `0,6490` *(n=100)* | Estável, porém sub-utilizou VRAM (`53%`) |
| **`res_03_smoke_fast_b4`** | `1.000` / `200` | `4 × 8` (`32`) | **Não** | — | *Abortado* | `> 45.457,6` (**OOM**) | — | — | — | Falhou sem salvar checkpoints (`44,39 GiB` estourados) |
| **`res_03_smoke_fast_b4_gc`** | `1.000` / `200` | `4 × 8` (`32`) | **Sim** | `32` | **`2.416,34 s` (`40,27 min`)** | `39.133,30` (`38,22`) | `0,2866` | `0,7532` | `0,6633` / — | **`2,98×` mais rápido** mantido idêntico `accum*bs=32` |
| **`res_03_s5_lora_bf16_30k`** *(Final)* | **`30.000` / `1.000`** | `4 × 8` (`32`) | **Sim** | **`938`** | **`58.631,83 s` (`16,29 h`)** | **`39.235,55` (`38,32`)** | **`0,2134`** | **`0,7696`** | **`0,6818`** / **`0,6866`** *(N=2.500)* | **Invariância de VRAM (`+0,10 GiB` em `30×` dados)** |

![Curvas de Treinamento LoRA BF16 em 30.000 Documentos](m5_finetune_testes/figuras_resumo/03_destilacao_lora_curvas_treino_30k_resumo.png)

- **Convergência limpa no `30k` (`938` passos, `2,50 × 10^18` FLOs):** o *train loss* cai de `0,2917` (passo `50`) para `0,2078` (passo `900`), o *eval loss* cai continuamente entre a metade e o fim da época (`0,2226` no passo `469` → **`0,2134`** no passo `938`), com norma L2 de gradiente estável (`0,435–0,594`) sob decaimento cosseno do *learning rate* (`5e-5 → 2,1e-7`).
- **Ganho claro sobre os *Smokes*:** ao escalar de `1.000` para `30.000` documentos, o `eval_loss` cai **`-25,5%`** (`0,2866 → 0,2134`), `score_selecao` sobe de `0,7532` para **`0,7696`** e a validação generativa (`n = 300`) atinge `ROUGE-L = 0,6818`, `Ancoragem = 97,45%` e `Dispositivo = 90,07%`.

---

#### 3. Fusão Algébrica (`res_03_s5_fundido_bf16`) e Quantização 4-Bit `GGUF Q4_K_M` (`1/3` do Tamanho)

![Fusão Algébrica BF16 e Quantização GGUF Q4_K_M](m5_finetune_testes/figuras_resumo/05_fusao_bf16_e_quantizacao_gguf_q4km_resumo.png)

##### 3.1 Fusão Permanente do Adaptador (`_fundir_modelo` → `res_03_s5_fundido_bf16`)
Terminado o ajuste fino, o adaptador `melhor_adaptador` (`checkpoint-938`) deixa de depender de multiplicação extra em tempo de inferência ao ser reabsorvido nos pesos originais da base (`peft_mod.merge_and_unload(safe_merge=True)`):
$$W' = W_0 + \frac{\alpha}{r} B A = W_0 + 2 \cdot B A$$
Conforme [`relatorio_fusao.json`](../../estatisticas/m5_resumo/destilacao/finetune/res_03_s5_fundido_bf16/relatorio_fusao.json) e a auditoria binária direta dos cabeçalhos `safetensors`:
- **`tie_word_embeddings_pos_fusao: true`** — garante que nenhuma cópia espúria desamarrou a matriz de embeddings e a cabeça de saída (`4.205.751.296` parâmetros únicos em `426` tensores `BF16`, zero *overhead* paramétrico pós-fusão).
- O modelo fundido `model.safetensors` ocupa **`8.411.558.400 B` (`7,8339 GiB`)** em disco, pronto para exportação `llama.cpp` sem dependência do pacote `peft`.

##### 3.2 Exportação GGUF v3 e Quantização Mista 4-Bit (`s5-nano-pje-resumo-Q4_K_M.gguf`)
A partir de `res_03_s5_fundido_bf16/`, o modelo foi convertido para `GGUF` versão `3` (`378` tensores, `42` entradas KV) e comprimido via quantização em blocos **`Q4_K_M` (`4-bit K-Quant Medium`)**:

| Estágio / Artefato Auditado no Disco | Formato / Precisão | Tensores | Parâmetros Totais (`Treináveis`) | Tamanho Exato (Bytes) | Tamanho (`GiB`) | Razão vs. `GGUF BF16` |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: |
| `melhor_adaptador/adapter_model.safetensors` | Safetensors `FP32` | `496` | `64.929.792` (`1,54%`) | `259.787.008` | `0,2419` (`247,7 MiB`) | `3,08%` |
| `res_03_s5_fundido_bf16/model.safetensors` | Safetensors `BF16` | `426` | `4.205.751.296` (`100%`) | `8.411.558.400` | `7,8339` | `99,85%` |
| `s5-nano-pje-resumo-bf16.gguf` | `GGUF v3` `BF16` | `378` | `4.205.751.296` (`100%`) | `8.424.390.656` | `7,8458` | `100,00%` |
| **`s5-nano-pje-resumo-Q4_K_M.gguf`** | **`GGUF v3` `Q4_K_M` (4-bit)** | **`378`** | **`4.205.751.296`** | **`2.741.241.856`** | **`2,5530`** | **`32,54%` (`-67,46%`, fator `3,073×` ≈ `1/3`)** |

**Base arquitetural da compressão mista `Q4_K_M` (`1/3` do tamanho) e limitação de avaliação:**
- O método `Q4_K_M` não aplica quantização uniforme bruta em `4 bits` sobre toda a rede: ele preserva tensores de normalização (`RMSNorm`), vieses e projeções críticas (`attention.wv` / `feed_forward.w2` em camadas selecionadas) em **`6 bits` (`Q6_K`) / `FP16`/`FP32`** enquanto comprime blocos densos em super-blocos de 256 pesos com escalas sub-bloco de `4 bits`, reduzindo a pegada em disco de `7,85 GiB` para **`2,55 GiB` (`1/3,07` do tamanho)**.
- Em infraestrutura real (ex.: **RTX 5060 Ti 16 GiB**, onde o modelo em `BF16` exigia `16,65 GiB` só para alocar pesos + `22,48 GiB` de pico no eval HF — inviabilizando rodar junto aos classificadores/encoders), o artefato `Q4_K_M` de **`2,55 GiB`** viabiliza co-alocação confortável na mesma GPU com o pipeline completo de M6 (`seg_stjiris` + `ner_stjiris` + `stjiris_tapt` + `s5-nano Q4_K_M`).
- **Contrato de paridade e limitação pendente:** [`06_inferencia_resumo_s5.py`](../../experimentos/m5_resumo/destilacao/workspace/novos_experimentos/resumo/destilacao/06_inferencia_resumo_s5.py) implementa o modo `--backend openai --comparar-predicoes predicoes.jsonl` para verificar *exact match* e `ROUGE-1/L` de qualquer servidor `llama-server`/`vLLM` contra o gabarito `BF16`. Contudo, o comparativo pareado `RES-05` (`N = 2.500`) em `comparativo.json` foi aferido exclusivamente sobre o modelo **`30k` em `BF16`**. Em produção M6 (`44.298` docs), o servidor `Q4_K_M` produziu `0` resumos vazios e `0` vazamentos `<think>`, porém registrou **`383` resumos (`0,86%`) sem pontuação terminal (`.!?`)** (incluindo truncamento pontual de datas); a reavaliação pareada `N = 2.500` comparando diretamente `Q4_K_M` contra `BF16` permanece como verificação complementar pendente.

---

#### 4. Comparativo Oficial `RES-05` (`N = 2.500`), Box Plots, Bootstrap e Top-8 Tipos

![Piso Extrativo vs Zero-Shot vs Smoke vs 30k](m5_finetune_testes/figuras_resumo/01_piso_zeroshot_smoke_vs_30k_resumo.png)

##### 4.1 Placar Consolidado e Teste de Significância por *Bootstrap* Pareado

| Sistema | Universo (`Docs`) | `ROUGE-1` | `ROUGE-2` | `ROUGE-L` ★ | `Cosseno TF-IDF` | `Ancoragem Num.` | `Alucinação Num.` ↓ | `Recall Num. Ref.` | `Dispositivo Acc` (`F1`) ★ | `Corte Abrupto` ↓ | Chars Médios (`Ref = 339,4`) |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`RES-01` Piso Extrativo (`Head+Tail`)** | `2.500` comuns | `0,3801` | `0,1753` | `0,2674` | `0,2100` | **`1,0000`** | **`0,0000`** | `37,83%` | `0,2300` (`0,3004`) | `39,56%` | `577,8` |
| **`RES-02` `S5-nano` Zero-Shot** | `2.500` comuns | `0,5880` | `0,3763` | `0,4410` | `0,4032` | `0,9743` | `0,0257` | `80,42%` | `0,4231` (`0,4955`) | `29,28%` | `446,2` |
| **`RES-03` Smoke LoRA (`1k × 1`)** | `100` amostra | `0,7339` | `0,5699` | `0,6490` | `0,5884` | `0,9536` | `0,0464` | `84,98%` | `0,8621` (`0,8449`) | **`2,00%`** | `323,8` |
| **`RES-03` `s5_lora_30k` (Campeão)** | `2.500` comuns | **`0,7607`** | **`0,6127`** | **`0,6866`** | **`0,6073`** | `0,9841` | `0,0159` | **`85,37%`** | **`0,8954` (`0,9042`)** | `5,92%` | **`323,7`** |

- **Bootstrap pareado (`1.000` reamostragens, `N = 2.500`):**
  - `s5_lora_30k` vs. `extrativo`: **$\Delta\text{ROUGE-L} = +0,4192$** (`IC 95% [+0,4123, +0,4261]`, **`p = 0,0000`**), $\Delta\text{ROUGE-1} = +0,3806$, $\Delta\text{Cosseno TF-IDF} = +0,3973$, **$\Delta\text{Dispositivo Acc} = +0,6654$** (`+66,54 pp`, `p = 0,0000`).
  - `s5_lora_30k` vs. `s5_zeroshot`: **$\Delta\text{ROUGE-L} = +0,2456$**, com **`Dispositivo Acc` mais que dobrando (`42,31% → 89,54%`)**, `alucinação numérica` caindo **`-38%` (`2,57% → 1,59%`)** e `corte abrupto` caindo **`-80%` (`29,28% → 5,92%`)**.
  - **Vitórias documento a documento (`N = 2.500`):** `s5_lora_30k` supera `extrativo` em **`2.477 / 2.500` (`99,08%`)** dos documentos e supera `s5_zeroshot` em **`2.334 / 2.500` (`93,36%`)** dos documentos (`1` empate, `165` perdas). Higiene perfeita: **`100%` parágrafo único**, **`0%` vazamento `<think>`**, **`0%` markdown** e **`0%` repetição de trigrama**.

##### 4.2 Box Plots Globais e por Top-8 Tipos Documentais (`N = 2.500`)

![Box Plots de ROUGE-L Global, Top-8 Tipos e Concisão](m5_finetune_testes/figuras_resumo/02_boxplots_rouge_e_tipos_documentais_resumo.png)

![Comparativo Pareado, Bootstrap e Risco Residual](m5_finetune_testes/figuras_resumo/06_comparativo_pareado_bootstrap_e_dispositivo_resumo.png)

| Sistema / Tipo Processual (`N = 2.500` comuns) | `Mediana` (`ROUGE-L`) | `Q1` | `Q3` | `IQR` | `Min / Max` | `Mediana Extrativo` → `Zero-Shot` → `LoRA 30k` |
| :--- | ---: | ---: | ---: | ---: | :---: | :--- |
| **Global — `extrativo` (`N = 2.500`)** | `0,2341` | `0,1745` | `0,3404` | `0,1659` | `0,0465 / 0,7343` | Base *Head+Tail* |
| **Global — `s5_zeroshot` (`N = 2.500`)** | `0,4348` | `0,3502` | `0,5217` | `0,1715` | `0,0870 / 0,8600` | Sem ajuste fino |
| **Global — `smoke_lora` (`n = 100`)** | `0,6697` | `0,5648` | `0,7510` | `0,1863` | `0,2373 / 0,9323` | `1.000` docs treino |
| **Global — `s5_lora_30k` (`N = 2.500`)** | **`0,6923`** | **`0,5786`** | **`0,8030`** | `0,2244` | **`0,1653 / 1,0000`** | **`+0,4582` mediana vs. extrativo** |
| **Tipo: `Sentença` (`n = 582`)** | **`0,6854`** | — | — | `0,2356` | — | `0,1983` → `0,4023` → **`0,6854`** |
| **Tipo: `Decisão` (`n = 435`)** | **`0,6667`** | — | — | `0,2252` | — | `0,2400` → `0,4444` → **`0,6667`** |
| **Tipo: `Acórdão` (`n = 382`)** | **`0,6972`** | — | — | `0,2080` | — | `0,1944` → `0,3650` → **`0,6972`** |
| **Tipo: `Despacho` (`n = 347`)** | **`0,7089`** | — | — | `0,2508` | — | `0,3625` → `0,5152` → **`0,7089`** |
| **Tipo: `Ato Ordinatório` (`n = 201`)** | **`0,7573`** | — | — | `0,2257` | — | `0,3568` → `0,5042` → **`0,7573`** |
| **Tipo: `Certidão` (`n = 129`)** | **`0,7368`** | — | — | `0,2194` | — | `0,3774` → `0,4675` → **`0,7368`** |
| **Tipo: `Sentença tipo A` (`n = 120`)** | **`0,6716`** | — | — | `0,1713` | — | `0,2056` → `0,3947` → **`0,6716`** |
| **Tipo: `Termo de Audiência` (`n = 67`)** | **`0,6916`** | — | — | `0,2214` | — | `0,2222` → `0,4959` → **`0,6916`** |

---

#### 5. Síntese Técnica para o TCC

A trilha de sumarização comprova que a **destilação *black-box Teacher–Student* em regime fechado (`DeepSeek-V4-Flash-0731 → S5-nano`) via LoRA BF16 (`r=32`, apenas `1,54%` dos pesos em `30.000` peças `CNJ-20`)**, seguida pela **fusão algébrica `tie_word_embeddings = true` (`7,83 GiB`)** e **quantização `GGUF Q4_K_M` (`2,55 GiB`, `32,54%` = `~1/3`)**, entrega um modelo compacto pronto para produção local capaz de preservar o dispositivo jurídico com **`89,54%` de acurácia (`+66,54 pp` sobre o extrativo)**, **`98,41%` de ancoragem numérica** e **`ROUGE-L = 0,6866` (`p = 0,0000`)**, vencendo em **`99,08%` (`2.477 / 2.500`)** das peças avaliadas no teste cego.

---

> **Documento original:** [`m5_finetune_testes/06_analise_profunda_classificacao_ppl_tapt_e_60_classes.md`](m5_finetune_testes/06_analise_profunda_classificacao_ppl_tapt_e_60_classes.md)

### M5.6 — Análise Profunda de Classificação de Tipo Fino Funcional (`taxonomia_v1`, 60 Classes, RTX 5060 Ti): Pseudo-Perplexidade (`K=4`), Currículo Suave, TAPT e Duelo Completo

Este documento aprofunda a frente **Classificação de Tipo Fino Funcional (`secoes.corpo`, 60 classes)** do módulo **M5 (`Fine-Tuning e Testes`)**, consolidando todos os dados reais de `docs/experimentos/classificacao/tipo_fino/` (a fonte ficou no repositório de laboratório) e [`resumo_experimentos/classificacao/tipo_fino/`](../../estatisticas/m5_classificacao/tipo_fino/treino_completo_5060/comparativo_modelos.json): perfil estrutural e Pseudo-Perplexidade (`perfil_etiquetas/`), *buckets* e *schedules* ([`cls_buckets/`](../../estatisticas/m5_classificacao/tipo_fino/cls_buckets/stjiris/receita_manifesto.json)), sondagens (`smoke_5060/`, `smoke_xl_duelo_5060/`) e o duelo completo em `treino_completo_5060/` ([`stjiris_tapt/`](../../estatisticas/m5_classificacao/tipo_fino/treino_completo_5060/stjiris_tapt/relatorio_experimento.json) vs. `stjiris_desotimizado/`).

Para execução interativa no Google Colab com tabelas `pandas`, curvas completas, box plots nas 60 classes, duelo `45 × 14`, *sweep* de *Logit Adjustment* e todas as figuras, abra o notebook autocontido [`analise_classificacao_finetune_colab.ipynb`](notebooks/analise_classificacao_finetune_colab.ipynb).

---

#### 1. Pipeline de Perfil (`K=4` Passes PPL), *Buckets* (`np.memmap`) e Rebalanceamento em Dois Níveis

```mermaid
flowchart LR
    P1["Perfil & PPL K=4 (modelo_stj DAPT)\n198.755 docs | 121.735 MD5s (100%)\n6 arquetipos | Escala float64"] -->|"8 Shards Estratificados\ncabeca_cauda 50%/50% (512 tok)"| B1["cls_buckets np.memmap\nstjiris 67,2k: 65,93M tok (-4,14%)\nbertimbau 66,85M | desot 68,78M"]
    B1 -->|"Nivel Macro: Schedules .npy\nEp. 1: D01->D10 (60/60 classes)\nEp. 2..4: Disperso 60x4 quartis"| S1["Mega-Batch Length Bucketing\nJanela 64xbatch + pad mult. 8\nEconomia de padding = 97,59%"]
    S1 -->|"Sondagens RTX 5060 Ti\n15k (GC) -> 40k (--auto-batch-vram)"| F1["Duelo Completo (n=24.851 teste)\nstjiris_tapt (F1=0,8115 | +5,15 pp >512)\nvs stjiris_desotimizado (0,8051)"]
```

![Perfil PPL, Currículo Suave e Rebalanceamento Micro Mega-Batch](m5_finetune_testes/figuras_cls/02_perfil_ppl_curriculo_e_megabatch_buckets_cls.png)

##### 1.1 Cálculo Determinístico de Pseudo-Perplexidade (`perfil_etiquetas_finetuning.py`)
Conforme `perfil_etiquetas_finetuning.json` e `ppl_run.log`, a estimativa de dificuldade textual cobriu **`121.735` templates `md5` únicos (`100%` dos `248.451` docs dos 3 splits)** sem vazamento do modelo TAPT:
- **Avaliador imparcial (`modelo_stj` pós-DAPT, sem TAPT):** evita que os `47.538` documentos vistos no TAPT de M4 exibam perplexidade artificialmente reduzida.
- **Mascaramento determinístico em $K = 4$ passes (*Salazar et al., ACL 2020*):** para cada template recortado em `cabeca_cauda` (`512` tokens), os tokens úteis são particionados em 4 grades determinísticas $(i-1)\bmod 4 = k$, acumulando $\text{NLL}$ em `float64` para todos os tokens e calculando $\text{PPL}(d) = \exp(\min(\text{NLL}_{\text{média}}(d), 40{,}0))$ e `rank_pct_ppl_intraclasse` $\in [0, 1]$ dentro de cada classe.
- **Mapeamento em 6 arquétipos estruturais (`perfil_etiquetas_finetuning.csv`):** `intermediaria` (`30`), `heterogenea_redacional` (`10`), `dispersa_polimorfica` (`10`), `tipica_padronizada` (`4`), `rara_tipica` (`3`) e `atipica_residual` (`3`), com escala natural de PPL (`cabeca = 2,330 → cauda = 2,843 → *_outros = 3,318`).

##### 1.2 Rebalanceamento em Dois Níveis (`cls_buckets` × `curriculo_ppl_suave` × *Mega-Batch*)
- **Nível Macro — Shards físicos estratificados + *Schedules* Virtuais (`relatorio_schedules.json`):** cada classe é distribuída ciclicamente nos 8 shards (`24.841–24.849` docs/shard, mediana PPL idêntica entre `2,5683` e `2,5965`). A estratégia padrão **`curriculo_ppl_suave`** ordena a **Época 1** em rampa *easy → hard* com **`60/60` classes presentes desde o Decil `D01`** (`ppl_med = 1,5132`, `26,63%` cauda) até o Decil `D10` (`ppl_med = 6,3828`, `45,83%` cauda); nas **Épocas 2–4**, alterna para dispersão estratificada (`60 classes × 4 quartis PPL`, mantendo `~2,58` uniforme em todos os decis).
- **Nível Micro — *Mega-Batch Length Bucketing* e Compressão Vocabular:** agrupando mini-lotes ordenados em super-janelas de `64 × batch` com *dynamic padding* múltiplo de `8`, o ordenador da Época 1 reduziu os tokens `[PAD]` de **`48.978.285` para `1.178.605` (`97,59%` de economia de padding)** com **`97,82%`** de preenchimento médio útil nos lotes, somando-se à economia vocabular do **`stjiris 67,2k` (`65.930.427` tokens totais nos 3 splits vs. `68.777.704` do `29,8k`, `-4,14%`)**.

| Decil (`curriculo_ppl_suave`) | Época 1 `ppl_mediana` (`rank_ppl`) | Época 1 `% Cauda` | Épocas 2–4 `ppl_mediana` (`rank_ppl`) | Classes Cobertas |
| :---: | :---: | ---: | :---: | ---: |
| `D01` | **`1,5132`** (`0,0689`) | `26,63%` | `2,589` (`0,495`) | **`60 / 60`** |
| `D03` | `1,9334` (`0,2410`) | `30,05%` | `2,581` (`0,495`) | `60 / 60` |
| `D05` | `2,4340` (`0,4424`) | `33,24%` | `2,583` (`0,494`) | `60 / 60` |
| `D08` | `3,5659` (`0,7473`) | `38,53%` | `2,578` (`0,494`) | `60 / 60` |
| `D10` | **`6,3828`** (`0,9250`) | **`45,83%`** | `2,571` (`0,495`) | `60 / 60` |

---

#### 2. Escada Experimental (`15k` → `40k` → `198,8k`) e Duelo Completo (`n = 24.851`)

![Escada de Sondagens e Teste Cego Integral por Fatia Crítica](m5_finetune_testes/figuras_cls/01_escada_sondagens_smoke_xl_vs_duelo_full_cls.png)

##### 2.1 Sondagens na RTX 5060 Ti (`smoke_5060` e `smoke_xl_duelo_5060`)

| Estágio (RTX 5060 Ti) | Modelo | Vocab | `Val F1` | `Test F1` | `Test F1 (+LA)` | `MD5 Inédito` | `Q4 Complexo` | `ECE` ↓ | `Docs/s` | VRAM (`GiB`) | Duração (`s`) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Smoke 1** (`15k × 1`, GC=`True`) | **`stjiris_tapt`** | `67.212` | **`0,3895`** | **`0,3983`** | **`0,5139`** | **`0,3453`** | **`0,4025`** | `0,1164` | **`37,69`** | `6,66` | **`415,9`** |
| **Smoke 1** (`15k × 1`, GC=`True`) | `stjiris_dapt` | `67.212` | `0,3840` | `0,3920` | `0,5066` | `0,3427` | `0,4021` | `0,1130` | `37,66` | `6,66` | `416,2` |
| **Smoke 1** (`15k × 1`, GC=`True`) | `bertimbau_dapt` | `67.030` | `0,3665` | `0,3778` | `0,5022` | `0,3224` | `0,3897` | **`0,0990`** | `36,74` | `6,66` | `445,6` |
| **Smoke 1** (`15k × 1`, GC=`True`) | `stjiris_desot.` | `29.794` | `0,3388` | `0,3479` | `0,4782` | `0,2912` | `0,3473` | `0,1359` | `36,92` | **`6,09`** | `444,0` |
| **Smoke XL** (`40k × 2`, GC=`False`) | **`stjiris_tapt`** | `67.212` | **`0,7334`** | `0,7137` | `0,7154` | `0,6547` | `0,6855` | `0,0251` | `52,40` | `14,44` | `1.569,0` |
| **Smoke XL** (`40k × 2`, GC=`False`) | `stjiris_dapt` | `67.212` | `0,7316` | `0,7163` | **`0,7198`** | `0,6599` | `0,6872` | `0,0276` | **`52,41`** | `14,44` | **`1.568,7`** |
| **Smoke XL** (`40k × 2`, GC=`False`) | `bertimbau_dapt` | `67.030` | `0,7273` | `0,7114` | `0,7055` | `0,6679` | `0,6905` | **`0,0241`** | `51,76` | `14,44` | `1.588,2` |
| **Smoke XL** (`40k × 2`, GC=`False`) | `stjiris_desot.` | `29.794` | `0,7242` | **`0,7206`** | `0,7189` | **`0,6744`** | **`0,6975`** | `0,0305` | `50,79` | **`13,87`** | `1.618,4` |

##### 2.2 Duelo Completo Canônico (`treino_completo_5060`, `198.755` Treino / `24.851` Teste Cego)

| Métrica / Fatia Crítica (`n = 24.851`) | `stjiris_tapt` (`67,2k`, `4` ép.) | `stjiris_desotimizado` (`29,8k`, `3` ép.) | Diferença (`tapt − desot`) |
| :--- | ---: | ---: | :--- |
| **Parâmetros (`vocab` / `OOV [UNK]`)** | `372,8M` (`67.212` / `0,298%`) | **`334,5M`** (`29.794` / **`0,130%`**) | `-38,3M` params |
| **Validação (`n=24.845`) — `F1-Macro` (melhor / ep `3.0`)** | **`0,8227`** *(`0,8223` pareado)* | `0,8134` | **`+0,93 pp`** *(`+0,89 pp` no passo `9.318`)* |
| **Teste (`n=24.851`) — `F1-Macro`** ★ | **`0,811451`** | `0,805095` | **`+0,64 pp` ($\Delta > 0,005$)** |
| **Teste — `F1-Macro` (+Logit Adj. `τ* = 0,25`)** | **`0,810397`** | `0,805645` | **`+0,48 pp`** |
| **Teste — `F1-Weighted` / `Accuracy` / `Top-3`** | **`0,8396 / 0,8409 / 0,9575`** | `0,8337 / 0,8350 / 0,9556` | **`+0,59` / `+0,59` / `+0,19 pp`** |
| **Teste — `PR-AUC` / `ROC-AUC` macro** | **`0,8617`** / `0,9851` | `0,8574` / **`0,9857`** | `+0,43 pp` / `-0,06 pp` |
| **Teste — `ECE` (`sem LA` / `com LA τ*=0,25`) / `NLL`** | `0,0327` / `0,0283` / **`0,5757`** | **`0,0294` / `0,0238`** / `0,5811` | Melhor NLL (`-0,0054`) no `tapt` |
| **Teste — `md5_visto` / `md5_inedito`** | **`0,8618 / 0,7213`** | `0,8482 / 0,7171` | **`+1,36 pp` / `+0,42 pp`** |
| **Teste — `cabeca` / `cauda_reconvergida`** | **`0,8594 / 0,6905`** | `0,8538 / 0,6753` | **`+0,56 pp` / `+1,52 pp`** |
| **Teste — `completo_ate_512` / `truncado_cabeca_cauda`** | **`0,7862 / 0,7004`** | `0,7819 / 0,6489` | **`+0,43 pp` / `+5,15 pp`** *(decisivo)* |
| **Vitórias por classe (`60`) / Classes mortas (`F1=0`)** | **`45`** / **`0`** | `14` *(1 emp.)* / **`0`** | **`+31` classes** para `stjiris_tapt` |
| **Vazão / VRAM / Latência `bs=1 p50`** | **`53,24 docs/s`** · `14,44 GiB` · `13,08 ms` | `51,65 docs/s` · **`13,87 GiB`** · `13,07 ms` | **`+3,08%` mais rápido** |

> **Nota de auditoria sobre os logs e `protocolo.json`:** o arquivo [`protocolo.json`](../../estatisticas/m5_classificacao/tipo_fino/protocolo.json) na raiz de `tipo_fino/` registrou o último ponto gravado na fila cronológica (`stjiris_desotimizado_curriculo_ppl_suave_full`, `04/12 23:21Z`, `0,805095`), enquanto `total_5060_treino_comp.log` e [`comparativo_modelos.json`](../../estatisticas/m5_classificacao/tipo_fino/treino_completo_5060/comparativo_modelos.json) listaram `stjiris_tapt` duas vezes devido ao subdiretório backup `treino_completo_5060/back/`. Todas as análises deste relatório consideram estritamente os dois diretórios canônicos finais.

---

#### 3. Anatomia das Curvas e do Mergulho Sincronizado na Época `1.0`

![Curvas de Treino, Mergulho na Época 1.0 e Convergência NLL](m5_finetune_testes/figuras_cls/03_curvas_treino_mergulho_curriculo_e_convergencia_cls.png)

1. **Época `0.5` (`step 1.553`):** com horizonte cosseno de 3 épocas (`9.318` passos vs. `12.424`), `stjiris_desotimizado` recebe LR instantâneo maior no início (`0,7163` vs. `0,7001`), enquanto ambos empatam em `md5_inedito` (`0,6593` vs. `0,6595`).
2. **Época `1.0` (`step 3.106`) — Mergulho intencional do currículo:** ambos os modelos caem `~8 pp` (`0,6235` e `0,6328`). Trata-se do efeito direto do Decil `D10` de `curriculo_ppl_suave` (`ppl_med = 6,3828`, `45,83%` cauda), que submete os exemplos redacionais mais atípicos exatamente no fechamento da 1ª época.
3. **Épocas `1.5 → 2.0` (`steps 4.659–6.212`):** ao iniciar a mistura uniforme `60 × 4 quartis`, `val_f1_macro` salta **`+16–18 pp`** (`0,788–0,811`).
4. **Épocas `2.5 → 4.0` — Prova justa no passo `9.318` (`ep 3.0`):** `stjiris_desotimizado` estagna entre `ep 2.5` e `3.0` (`0,8134 → 0,8134`, `NLL` `0,5607 → 0,5579` e `md5_inedito = 0,7130`), enquanto **`stjiris_tapt` continua subindo** (`0,8180 → 0,8223`, **`+0,89 pp` pareado no mesmo número de passos**, `NLL = 0,5506 → 0,5501` na `ep 4.0`), confirmando ausência de *overfitting* destrutivo.

---

#### 4. Box Plots nas 60 Classes, Arquétipos, Duelo `45 × 14` e Top Confusões

![Box Plots nas 60 Classes, 6 Arquétipos e Quartis PPL](m5_finetune_testes/figuras_cls/04_boxplots_60_classes_arquetipos_e_quartis_cls.png)

| Distribuição (`60` Classes, Teste `n = 24.851`) | `Mediana` | `Q1` | `Q3` | `IQR` | `Min / Max` |
| :--- | ---: | ---: | ---: | ---: | :---: |
| **`stjiris_tapt` — `F1` por Classe (`60`)** | **`0,8417`** | `0,7128` | **`0,9081`** | `0,1953` | **`0,4673`** / **`0,9901`** |
| **`stjiris_desotimizado` — `F1` por Classe (`60`)** | `0,8359` | `0,7128` | `0,9048` | `0,1920` | `0,4211` / `0,9802` |
| **`stjiris_tapt` — `F1 MD5 Inédito` (`60`)** | **`0,7267`** | `0,6134` | `0,8410` | `0,2276` | — |
| **`stjiris_desotimizado` — `F1 MD5 Inédito` (`60`)** | `0,7240` | **`0,6287`** | **`0,8431`** | `0,2144` | — |

- **Por que `67,2k` domina `>512` (`+5,15 pp`):** sob orçamento rígido de `512` tokens (`255` cabeça + `255` cauda, sem *sliding window*), expandir o vocabulário de `29.794` para `67.212` reduz a quebra em subpalavras jurídicas e preserva mais cláusulas substantivas antes do truncamento central (`0,7004` vs. `0,6489`). Nos 6 arquétipos, o ganho é consistente em `rara_tipica` (`0,9859` vs `0,9789`), `dispersa_polimorfica` (`0,9009` vs `0,8922`) e `heterogenea_redacional` (**`0,8152` vs `0,8029`, `+1,23 pp`**).

![Duelo 45x14 por Classe e Top Confusões Semânticas](m5_finetune_testes/figuras_cls/05_duelo_45x14_classes_e_top_confusoes_cls.png)

- **Duelo `45 × 14` (`1` empate):** os maiores saltos do `stjiris_tapt` acontecem em classes redacionalmente heterogêneas e complexas (`decisao_embargos_declaracao +4,62 pp`, `decisao_indeferimento_pericia +3,59 pp`, `acordao_remessa_necessaria +2,65 pp`, `inicio_cumprimento_sentenca +2,47 pp`, `sentenca_extincao_sem_merito +2,33 pp`), enquanto `stjiris_desotimizado` pontua melhor em poucas classes específicas como `intimacao_autodeclaracao_beneficio` (`-4,03 pp`) e `certidao_retificacao_autuacao` (`-3,91 pp`).
- **Principais confusões residuais (`confusoes_top30.csv`):** pares juridicamente adjacentes como `sentenca_merito_beneficio ↔ sentenca_aposentadoria` (`107 + 97 = 204` no `tapt` vs. `121 + 76 = 197` no `desot.`) e `intimacao_manifestacao_prosseguimento ↔ manifestacao_ciencia` (`74 + 51 = 125` vs. `77 + 60 = 137`), onde o `tapt` reduz o erro de fronteira na segunda dupla e em `decisao_impugnacao_cumprimento_sentenca → decisao_homologacao_calculos` (`33` vs. `37`).

---

#### 5. Pós-Calibração (*Logit Adjustment* $\tau^*$), Confiabilidade e Eficiência 5060 Ti

![Logit Adjustment tau, Reliability Diagram e Eficiência RTX 5060 Ti](m5_finetune_testes/figuras_cls/06_logit_adjustment_calibracao_e_eficiencia_5060_cls.png)

- **Varredura de $\tau$ e *ECE*:** `Logit Adjustment` em $\tau^* = 0,25$ eleva discretamente `F1-Macro` na validação (`0,8227 → 0,8232`) e melhora o **`ECE` no teste cego de `0,0327` para `0,0283`** (`stjiris_tapt`) sem perda de `F1-Macro` (`0,8104` com LA vs. `0,8115` sem LA), tornando-o recomendável para regras de negócio baseadas em limiar de confiança.
- **Eficiência local (`RTX 5060 Ti`, `15,48 GiB`):** desligar `gradient_checkpointing` com `--auto-batch-vram` saltou de `37,69 docs/s` (`Smoke 15k`) para **`53,24 docs/s` (`+41,3%`, `14,44 GiB` VRAM)**, batendo ainda `stjiris_desotimizado` (`51,65 docs/s`) com latência de inferência `bs=1 p50 = 13,08 ms/peça`.

---

#### 6. Síntese para Decisão no TCC

Diferente de Segmentação e NER (onde janelas deslizantes compensam o vocabulário compacto no limite assintótico), na **Classificação de Tipo Fino Funcional em 60 classes** a trilha completa **`stjiris_tapt` (`67.212` tokens + DAPT + TAPT `secoes.corpo` + `curriculo_ppl_suave` + *Mega-Batch Length Bucketing*)** entrega ganho estrutural prático comprovado: **`F1-Macro = 0,8115` (`+0,64 pp`, `45 × 14` classes, `+0,89 pp` pareado no passo `9.318`), `+5,15 pp` em peças longas `>512`, `+1,52 pp` na cauda, `0` classes mortas e `+3,08%` de velocidade**.

---

> **Documento original:** [`comparativos/comparacao_sondagem_zero_shot_finetuning.md`](comparativos/comparacao_sondagem_zero_shot_finetuning.md)

### Cruzamento Comparativo: Sondagem Zero-Shot (M1) × Modelos Treinados de NER (`ner_stjiris` e Ablação)

Este relatório cruza os resultados da **sondagem zero-shot de NER** produzida no Milestone 1 — corrida completa `E1` sobre `198.048` documentos (`RELATORIO_PERFORMANCE_NER.md`) e proêmio `BIOES` (`NER-10`/`NER-11`) sobre `27.932` documentos (`01_zeroshot_e_arquitetura_treino.md`) — contra os modelos supervisionados treinados em [`resumo_experimentos/ner/finetune/modelos_treinados/`](../../estatisticas/m5_ner/finetune/modelos_treinados/ner_stjiris/resumo_treino_ner.json) (`relatorio_avaliacao_test.json`, `relatorio_avaliacao_test.md`, `relatorio_avaliacao_validation.md` e `resumo_treino_ner.json`), com destaque para o modelo selecionado **`ner_stjiris`** (`STJ-IRIS + DAPT + vocabulário 67.212`).

> **Nota de Protocolo e Separação de Universos (`00_protocolo.md`):** os três estágios comparados abaixo operam em **universos e partições distintos** e não devem ser misturados como se fossem o mesmo conjunto de avaliação *(nota: todos os rótulos de referência são pseudo-rótulos `silver` determinísticos Base64 + regex sem anotação humana em escala)*:
> 1. **Sondagem Zero-Shot `E1` Full (M1):** `198.048` documentos e `1.725.971` entidades *silver* em `DIR_VALIDA_CONSOLIDADO` (sem `OAB`, `MAGISTRADO` separado ou `VALOR_CAUSA`).
> 2. **Proêmio Zero-Shot `BIOES` (`NER-10` / `NER-11`):** `27.932` documentos e `211.141` *spans* *silver* em `base_test`/recorte `BIOES` (`11` classes PJe).
> 3. **Fine-Tuning Supervisionado `bioes_cnj20` (Smokes & Full L40 — M5):** teste cego disjunto por processo (`CNJ-20`, *zero leakage*) de **`28.012` documentos** e **`209.832` *spans*** nas `11` classes PJe (`40` tags `BIOES` + decodificação `ViterbiBIOES`), após treino em `109.007` documentos (`15.000` nos *smokes*).

```mermaid
flowchart LR
    ZS1["Sondagem E1 Full (198.048 docs): LeNER-large R_mencao=0,8398, F1-PJe=0,0000"] --> IND["Indícios da Sondagem: Encoder Large (24 cam.) + Vocab Jurídico + DAPT + SFT BIOES"]
    ZS2["Proêmio BIOES NER-10/11 (27.932 docs): F1_papel=0,0000, 41,55% spans invisíveis"] --> IND
    IND --> SMK["Smoke L40 (15k x 1 ep -> teste 28.012): smoke_stjiris f1_cauda=0,8951"]
    SMK --> FULL["Full L40 (109.007 x 3 ep -> teste 28.012): ner_stjiris f1_cauda=0,9486, strict_macro=0,9526"]
```

---

#### 1. Quadro Mestre: Sondagem Zero-Shot × Bateria Smoke × Fine-Tuning Full

| Estágio / Experimento | Modelo / Backbone | Camadas / Vocab | Universo Avaliado | Modo / Métrica Principal | `F1` Menção / Cauda | `Precision` (Strict / Menção) | `Recall` (Strict / Menção) | `F1-PJe` / `Strict Macro` | `ECE` | Velocidade / Custo |
|---|---|---|---|---|---:|---:|---:|---:|---:|---|
| **Sondagem E1 (M1)** | `LeNER-base` | 12 / `29.794` | `198.048` (`1.725.971` silver) | Overlap / Exact (LeNER) | `0,4171` / `0,2026` | `0,2765` / `0,1343` | `0,8487` / `0,4123` | **`0,0000`** (`PJe`) | — | `5.297.230` preds |
| **Sondagem E1 (M1, baseline)** | **`LeNER-large`** | **24 / `29.794`** | `198.048` (`1.725.971` silver) | Overlap / Exact (LeNER) | `0,4376` / `0,2124` | `0,2959` / `0,1436` | **`0,8398`** / `0,4077` | **`0,0000`** (`PJe`) | — | `4.898.740` preds |
| **Sondagem E1 (M1)** | `legal-BERT-NER` | 12 / `29.794` | `198.048` (`1.725.971` silver) | Overlap / Exact (LeNER) | `0,4498` / `0,2393` | `0,3162` / `0,1682` | `0,7786` / `0,4142` | **`0,0000`** (`PJe`) | — | `4.249.505` preds (`-22,14%` *silver*) |
| **Proêmio `NER-10`** | `legal-bert-ner-base` | 12 / `29.794` | `27.932` (`211.141` spans) | Overlap / Exact (`BIOES`) | `0,4073` / `0,1258` | `0,2933` (ov.) | `0,6663` (ov.) | **`0,0000`** (`papel`) | — | `2,23M` preds |
| **Proêmio `NER-11`** | `ner-bert-base-lener` | 12 / `29.794` | `27.932` (`211.141` spans) | Overlap / Exact (`BIOES`) | `0,5023` / `0,1243` | `0,3661` (ov.) | `0,7997` (ov.) | **`0,0000`** (`papel`) | — | `2,71M` preds |
| **Smoke L40 (`15k × 1 ép.`)** | `smoke_stjiris` | 24 / `67.212` | `28.012` (`209.832` spans) | `BIOES + Viterbi` (estrito) | **`0,8951`** (`f1_cauda`) | `0,8214` (micro) | `0,9730` (micro) | **`0,8763`** (`macro`) | `0,00652` | `53,36 docs/s` (`24,27 min`) |
| **Smoke L40 (`15k × 1 ép.`)** | `smoke_bertimbau` | 24 / `67.030` | `28.012` (`209.832` spans) | `BIOES + Viterbi` (estrito) | `0,8931` (`f1_cauda`) | `0,8137` (micro) | `0,9738` (micro) | `0,8648` (`macro`) | `0,00659` | `51,69 docs/s` (`25,02 min`) |
| **Smoke L40 (`15k × 1 ép.`)** | `smoke_stjiris_desotimizado` | 24 / `29.794` | `28.012` (`209.832` spans) | `BIOES + Viterbi` (estrito) | `0,8979` (`f1_cauda`) | `0,8229` (micro) | `0,9712` (micro) | `0,8684` (`macro`) | `0,00553` | `49,36 docs/s` (`26,57 min`) |
| **Full L40 (`109k × 3 ép.`, eleito)** | **`ner_stjiris`** | **24 / `67.212`** | **`28.012` (`209.832` spans)** | **`BIOES + Viterbi` (estrito)** | **`0,9486`** (`f1_cauda`) | **`0,9194`** (`micro`) | **`0,9825`** (`micro`) | **`0,9526`** (`macro`) | `0,00279` | **`52,13 docs/s` (`312,31 min`)** |
| **Full L40 (`109k × 3 ép.`)** | `ner_bert` | 24 / `67.030` | `28.012` (`209.832` spans) | `BIOES + Viterbi` (estrito) | `0,9480` (`f1_cauda`) | `0,9175` (`micro`) | `0,9843` (`micro`) | `0,9531` (`macro`) | `0,00268` | `51,76 docs/s` (`321,59 min`) |
| **Full L40 (`109k × 3 ép.`)** | `ner_stjiris_desotimizado` | 24 / `29.794` | `28.012` (`209.832` spans) | `BIOES + Viterbi` (estrito) | `0,9506` (`f1_cauda`) | `0,9230` (`micro`) | `0,9817` (`micro`) | `0,9528` (`macro`) | `0,00196` | `48,49 docs/s` (`345,59 min`) |

---

#### 2. Cinco Contrastes Científicos Centrais (`Zero-Shot` → `ner_stjiris`)

1. **Quebra do Teto Ontológico (`F1-PJe: 0,0000 → 0,9486`):**
   Na sondagem zero-shot (`E1` e `NER-10`/`NER-11`), nenhuma cabeça pública foi capaz de distinguir os papéis processuais do PJe (`F1-PJe = 0,0000` em todas as variantes). Com o ajuste fino supervisionado em `BIOES`, **`ner_stjiris`** atingiu **`f1_cauda = 0,9486`** (`POLO_ATIVO = 0,9189`, `ADVOGADO = 0,9270`, `MAGISTRADO = 1,0000`), **`strict_micro_f1 = 0,9499`** e **`strict_macro_f1 = 0,9526`**.

2. **Colapso da Lacuna de Fronteira (`Exact` vs. `Overlap`):**
   Na sondagem `LeNER-large` (`E1`), `51,46%` das detecções corretas por *overlap* falhavam no limite exato (`F1 menção overlap = 0,4376` contra `F1 menção exact = 0,2124` — uma queda de **`22,52 pp`** entre fronteira relaxada e exata; em `NER-10`/`NER-11` no `BIOES`, a queda foi de `0,4073 → 0,1258` e `0,5023 → 0,1243`). No **`ner_stjiris`** com esquema `BIOES` + decodificador `ViterbiBIOES` (`40 × 40`), **`strict_micro_f1 = 0,9499`** fica a apenas **`0,02 pp`** de `partial_match_f1 = 0,9501` e `type_match_ignoring_boundaries_f1 = 0,9501`, com **`0` violações sintáticas** (reduzidas de `5.099` no *argmax* cru) e `boundary_error_rate` próximo de zero (`0,0000` a `0,0043`).

3. **Resolução da Armadilha `Precision × Recall` e da Superpredição:**
   No zero-shot `E1`, `LeNER-large` gerou `4.898.740` predições contra `1.725.971` entidades *silver* (`2,84×`, `Precision menção = 0,2959` e `Recall = 0,8398`), enquanto o `legal-BERT-NER` atingiu `F1` ligeiramente maior (`0,4498`) às custas de omitir **`22,14%`** (`382.130` *spans*) do conjunto *silver*. O **`ner_stjiris`** resolve ambos os extremos simultaneamente no teste cego: **`micro_precision = 0,9194`** e **`micro_recall = 0,9825`** (`macro_precision = 0,9278` e `macro_recall = 0,9805`).

4. **Recuperação das Quatro Classes Invisíveis ao LeNER-Br (`41,55%` do conjunto *silver*):**
   Conforme o proêmio `NER-10`/`NER-11` (`01_zeroshot_e_arquitetura_treino.md`), `87.727` *spans* (`41,55%` do conjunto) correspondiam a `MAGISTRADO`, `NUMERO_PROCESSO`, `OAB` e `VALOR_CAUSA`, classes inexistentes no tagset LeNER. No **`ner_stjiris`**, essas quatro classes alcançaram F1 estrito entre **`0,9240` e `1,0000`** (`MAGISTRADO = 1,0000`, `NUMERO_PROCESSO = 1,0000`, `VALOR_CAUSA = 0,9293`, `OAB = 0,9240`).

5. **Confirmação do Indício Arquitetural da Sondagem (`BERT Large` + `STJ-IRIS 67,2k`):**
   A sondagem M1 apontou que encoders *Large* de `24` camadas (`LeNER-large`, `R = 0,8398`) superavam os *Base* de `12` camadas (`NER-10` `0,6663`, `NER-11` `0,7997`) na captura de sintaxe jurídica extensa. No fine-tuning full, os três modelos *Large* atingiram empate técnico de qualidade (`f1_cauda` entre `0,9480` e `0,9506`, diferença máxima de `0,26 pp < 0,50 pp`), mas **`ner_stjiris` (`67,2k + DAPT`)** consolidou a escolha do projeto pelos ganhos operacionais e estruturais: **`-9,08%` de janelas de teste** (`64.865` vs `71.345`), **`-9,63%` de tempo de treino** (`312,31` vs `345,59 min`), **`+7,51%` de vazão na inferência** (`52,13` vs `48,49 docs/s`) e **`-13,50%` de violações sintáticas pré-Viterbi** (`5.099` vs `5.895`).

---

#### 3. Raio-X Completo do Modelo Eleito (`ner_stjiris`) vs. Sondagem Zero-Shot

Dados extraídos diretamente de `resumo_experimentos/ner/finetune/modelos_treinados/ner_stjiris/relatorio_avaliacao_test.{json,md}`, `relatorio_avaliacao_validation.md` e `resumo_treino_ner.json`.

##### 3.1. Desempenho por Classe (`28.012` documentos, `209.832` *spans* em Teste)

| Entidade PJe | Status na Sondagem Zero-Shot (LeNER-Br) | Suporte (Teste) | Precisão | Recall | F1 Estrito | *Boundary Error* | ROC-AUC | PR-AUC |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`MAGISTRADO`** | Sem classe própria (misturado a `PESSOA` / ausente em `f1_lener`) | `27.555` | `1,0000` | `1,0000` | **`1,0000`** | `0,0000` | `1,0000` | `1,0000` |
| **`NUMERO_PROCESSO`** | **Inexistente** no tagset LeNER | `28.012` | `1,0000` | `1,0000` | **`1,0000`** | `0,0000` | `1,0000` | `1,0000` |
| **`PRAZO`** | Mapeável parcialmente a `TEMPO` | `8.247` | `0,9791` | `0,9949` | **`0,9869`** | `0,0001` | `1,0000` | `0,9964` |
| **`ORGAO_JULGADOR`** | Mapeável parcialmente a `ORGANIZACAO` | `5.111` | `0,9691` | `0,9867` | **`0,9778`** | `0,0043` | `0,9999` | `0,9954` |
| **`DATA_HORA`** | Mapeável parcialmente a `TEMPO` | `18.768` | `0,9745` | `0,9360` | **`0,9549`** | `0,0000` | `1,0000` | `0,9955` |
| **`TERCEIRO`** | Mapeável a `PESSOA`/`ORGANIZACAO` (sem papel) | `5.081` | `0,8996` | `0,9754` | **`0,9360`** | `0,0006` | `1,0000` | `0,9737` |
| **`VALOR_CAUSA`** | **Inexistente** no tagset LeNER | `2.583` | `0,8924` | `0,9694` | **`0,9293`** | `0,0015` | `1,0000` | `0,9877` |
| **`ADVOGADO`** | Mapeável a `PESSOA` (colide com partes; `F1-PJe=0`) | `30.546` | `0,8766` | `0,9836` | **`0,9270`** | `0,0001` | `0,9999` | `0,9820` |
| **`POLO_PASSIVO`** | Mapeável a `ORGANIZACAO`/`PESSOA` (ambíguo; `F1-PJe=0`) | `25.555` | `0,8793` | `0,9741` | **`0,9243`** | `0,0005` | `0,9998` | `0,9793` |
| **`OAB`** | **Inexistente** no tagset LeNER | `29.619` | `0,8690` | `0,9865` | **`0,9240`** | `0,0000` | `1,0000` | `0,9798` |
| **`POLO_ATIVO`** | Mapeável a `PESSOA` (colide com advogado/terceiro; `F1-PJe=0`) | `28.755` | `0,8658` | `0,9790` | **`0,9189`** | `0,0004` | `0,9999` | `0,9791` |

##### 3.2. Estabilidade Validação × Teste, Comprimento e Fatias (`ner_stjiris`)

- **Consistência Validação (`27.824` docs) → Teste (`28.012` docs):** `f1_cauda` **`0,9486 → 0,9486`**, `strict_micro_f1` **`0,9485 → 0,9499`**, `strict_macro_f1` **`0,9510 → 0,9526`**, `eval_loss_nll` **`0,0164 → 0,0158`**, `ECE` **`0,0027 → 0,0028`**, `token_accuracy` **`0,9953 → 0,9953`** — demonstrando ausência de *overfitting*.
- **Por faixa de comprimento (palavras):** `0–128` tokens (`0,9512`), `129–256` (`0,9469`), `257–512` (`0,9486`) e **`> 512` (`0,9556`)** — comprovando que a janela deslizante `512 / stride 64` + expansão vocabular `67.212` elimina a perda de precisão em documentos longos.
- **Por fatias de generalização e currículo (Teste):**
  - `deduplicado` (`13.752` docs): `f1_cauda = 0,9788`, `strict_micro = 0,9719`, `strict_macro = 0,9631`.
  - `nao_deduplicado` (`14.260` docs): `f1_cauda = 0,8941`, `strict_micro = 0,9198`, `strict_macro = 0,9294`.
  - `longos_gt_510` (`6.652` docs): `f1_cauda = 0,9701`, `strict_micro = 0,9557`.
  - `curtos_ate_510` (`21.360` docs): `f1_cauda = 0,9396`, `strict_micro = 0,9476`.
  - Currículo: `curriculum_facil` (`9.095` docs, `f1_cauda = 0,9536`), `curriculum_intermediario` (`10.944` docs, `0,9327`), `curriculum_dificil` (`7.973` docs, **`0,9666`**).
- **Telemetria de Treino e Inferência (`resumo_treino_ner.json` + `relatorio_avaliacao_test.json`):**
  - Treino: `109.007` documentos (`332.550` janelas), `446.314.206` tokens reais, `31.194` steps totais (melhor checkpoint na **época `2,5`**, step `25.995`, `1.425,23 MB` em disco), duração total `312,31 min` (`18.738,78 s` wall), pico VRAM treino `21.767,94 MB` (`44.632 MB` reservado na L40).
  - Inferência (teste): `64.865` janelas em `537,36 s` (**`52,13 docs/s`**, **`19,18 ms/doc`**), pico VRAM **`4.103,4 MB`**, latência de pós-processamento (`p50 = 3,79 ms`, `p95 = 31,76 ms`, `p99 = 101,52 ms`), taxa `[UNK] = 0,001719` (`0,17%`), `ROC-AUC macro OvR = 0,9999`, `PR-AUC macro = 0,9881`, `Brier = 0,0075`.

---

#### 4. Comparativo Ablativo dos Três Modelos Full e Salto `Smoke → Full`

| Dimensão | `ner_stjiris` (`67,2k` + DAPT) | `ner_bert` (`67,0k` + DAPT) | `ner_stjiris_desotimizado` (`29,8k` s/ dedup) | Salto `smoke_stjiris` → `ner_stjiris` |
|---|---:|---:|---:|---:|
| **`f1_cauda`** | `0,9486` | `0,9480` | `0,9506` | **`+5,35 pp`** (`0,8951 → 0,9486`) |
| **`strict_micro_f1`** | `0,9499` | `0,9497` | `0,9514` | **`+5,91 pp`** (`0,8908 → 0,9499`) |
| **`strict_macro_f1`** | `0,9526` | `0,9531` | `0,9528` | **`+7,63 pp`** (`0,8763 → 0,9526`) |
| **`f1_macro_raros`** | `0,9575` | **`0,9587`** | `0,9549` | **`+12,49 pp`** (`0,8326 → 0,9575`) |
| **Calibração (`ECE` / `Brier`)** | `0,00279` / `0,0075` | `0,00268` / `0,0077` | **`0,00196`** / **`0,0071`** | `ECE` **`-57,2%`** (`0,00652 → 0,00279`) |
| **Violações pré-Viterbi** | **`5.099`** (`→ 0`) | `5.517` (`→ 0`) | `5.895` (`→ 0`) | **`-75,3%`** (`20.649 → 5.099`) |
| **Janelas (Treino / Teste)** | **`332.550` / `64.865`** | `341.589` / `66.599` | `365.700` / `71.345` | — |
| **Tempo de treino (wall)** | **`312,31 min`** | `321,59 min` | `345,59 min` | — |
| **Vazão teste (`docs/s`)** | **`52,13`** (`19,18 ms/doc`) | `51,76` (`19,32 ms/doc`) | `48,49` (`20,62 ms/doc`) | — |
| **Taxa `[UNK]` (OOV)** | `0,001719` | `0,002637` | `0,000145` | Invariante no tokenizador |

**Síntese do Cruzamento:** A sondagem zero-shot de M1 (`E1` e `NER-10`/`NER-11`) diagnosticou com precisão a barreira ontológica (`F1-PJe = 0,0000`), o erro de fronteira dos modelos sem esquema explícito de fechamento (`51,46%` de perda exact no `LeNER-large`) e a vantagem estrutural da família `BERT Large` (`24` camadas). Quando cruzada com o resultado final de **`ner_stjiris`** em `resumo_experimentos/ner/finetune/modelos_treinados/ner_stjiris/`, observa-se que o ciclo **M1 → M2 (vocab `67,2k`) → M3 (DAPT) → M5 (`BIOES + ViterbiBIOES`)** elevou a extração de papéis processuais de **`0,0000` para `0,9486` (`f1_cauda`) e `0,9526` (`strict_macro_f1`)**, mantendo latência de **`19,18 ms/doc`** em **`4,1 GB` de VRAM**.

---

## Parte 6 — M6: Orquestração dos 4 Micro-Modelos e Artefato Final


> **Documento original:** [`m6_orquestracao_artefato/relatorio.md`](m6_orquestracao_artefato/relatorio.md)

### M6 — Relatório de Orquestração e do Artefato Final

**Estado do Marco:** **Fechado no escopo do TCC** *(2026-12-07)* — os **4 micro-modelos campeões de M5** foram integrados em um **orquestrador único** ([`01_pipeline_4_modelos_pje.py`](../../experimentos/m6_orquestracao/pipeline/workspace/novos_experimentos/pipeline_completo/01_pipeline_4_modelos_pje.py)) e validados em escala sobre **`44.298` processos distintos CNJ-20** do PJe-TRF3 (`run_150k/resposta.jsonl`), com **zero erros de execução**.

Os módulos de **micro-RAG diferencial** (consulta entre fases sucessivas), **gêmeo digital de processo** e malhas `SUPE`/`TOC` permanecem explicitamente delimitados como **projeto futuro consumidor** deste artefato canônico.

---

#### 1. Arquitetura do Orquestrador Único (`01_pipeline_4_modelos_pje.py`)

O script [`01_pipeline_4_modelos_pje.py`](../../experimentos/m6_orquestracao/pipeline/workspace/novos_experimentos/pipeline_completo/01_pipeline_4_modelos_pje.py) consolida, em um único processo Python (`Neuron`, GPU RTX 5060 Ti `16 GB VRAM` + servidor HTTP local para o decoder quantizado), a execução em cadeia dos 4 motores sobre um objeto transiente em memória (`DocumentoTransiente`), persistindo linha a linha em `resposta.jsonl` com retomada automática por `id`.

```mermaid
flowchart LR
    SEL["1. Selecao CNJ-20 (seed=42) -> 1 peca/processo (114.168 unicos de 1.042.907)"] --> NORM["2. normalizar_tipo_legivel (tipo_pje)"]
    NORM --> NER["3. MotorNER (ner_stjiris | 11 classes + Viterbi BIOES)"]
    NER --> SEG["4. MotorSegmentacao (seg_stjiris | 3 estados + Viterbi Monotonico)"]
    SEG -->|"Recorte limpo: secoes.corpo"| CLS["5. MotorClassificacao (stjiris_tapt | 60 classes + limiar/margem)"]
    CLS --> RES["6. ClienteResumoS5 (s5-nano Q4_K_M | HTTP paralelo c/ Corpo + Tipo)"]
    RES --> OUT["7. resposta.jsonl (44.298 CNJ-20 gravados | 0 erros)"]
    OUT -.->|"Escopo Futuro"| FUT["Micro-RAG Diferencial + Gemeo Digital (Delta entre Fases)"]
```

##### Contratos Implementados em `01_pipeline_4_modelos_pje.py`

- **Seleção anti-viés por processo (`selecionar_processos_cnj20`):** varreu todos os **`1.042.907` arquivos** em `dados_experimentos/textos_limpos_total/`, descartou apenas `3` arquivos abaixo de `200` bytes e selecionou **1 peça aleatória (`seed=42`) por `CNJ-20` distinto**, resultando em **`114.168` processos únicos** catalogados em [`selecao_processos.meta.json`](../../estatisticas/m6_orquestracao/pipeline/run_150k/selecao_processos.meta.json).
- **Três encoders simultâneos na GPU local (`FP16`/autocast) + decoder `Q4_K_M` via HTTP:** `MotorNER`, `MotorSegmentacao` e `MotorClassificacao` operam juntos com baixa pegada (`< 3 GB` em FP16) e janelamento em lote (`batch_janelas=32`), executando em **`~58 ms` medianos somados por documento**, enquanto o decoder `GGUF Q4_K_M` (`2,55 GiB`) roda em servidor HTTP externo/local separado (a soma `6,72 GiB` refere-se à pegada em disco do stack completo, não à VRAM de treino).
- **Concorrência assíncrona no resumo (`ThreadPoolExecutor` + `ClienteResumoS5`):** enquanto a GPU local processa os 3 encoders do próximo documento, múltiplas *threads* despacham o recorte `corpo` + `[TIPO: ...]` via HTTP (`openai` / `ollama`) para o `s5-nano-pje`, removendo `<think>` se presente e elevando a vazão global para **`~2,35 docs/s`** (`~7,6×` mais rápido que a soma sequencial pura das latências médias).
- **Controle de abstenção na classificação:** o limiar padrão (`--limiar-confianca 0.25` e `--margem-empate 0.05`) marca predições ambíguas como `NAO_CLASSIFICADO` (`rejeitado=true`), preservando ainda o `top_k` completo para auditoria posterior.
- **Versão Colab unificada:** o mesmo fluxo foi empacotado com interface **Gradio** e retomada incremental em [`pipeline_completo_4_modelos_colab.ipynb`](../../experimentos/m6_orquestracao/pipeline/workspace/novos_experimentos/pipeline_completo/pipeline_completo_4_modelos_colab.ipynb) (Google Drive ID documentado em [`links_download_cadernos.md`](links_download_cadernos.md)).

---

#### 2. Telemetria Auditada da Execução em Escala (`run_150k/resposta.jsonl`)

A bateria gravada em [`run_150k/`](../../estatisticas/m6_orquestracao/pipeline/run_150k/selecao_processos.meta.json) rodou continuamente em **2026-12-07** (`08:46:17` às `13:59:52 -03:00`, **`~5,23 horas`**), alcançando **`44.298` documentos CNJ-20 distintos válidos** (`132,44 MB`), com **`0` registros em `erros.jsonl` (`0` bytes)** e `1` última linha parcial (`44.299`, bytes nulos de interrupção controlada perfeitamente retomável pelo mecanismo de checkpoint `id`).

##### 2.1 Desempenho e Saída por Estágio (`N = 44.298` documentos reais)

| Estágio | Motor Campeão | Volume / Cobertura Medida | Qualidade / Integridade Operacional | Latência Média (`ms`) | `p50` (`ms`) | `p90` (`ms`) | `p99` (`ms`) |
| :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: |
| **1. NER** | `ner_stjiris` (`11` tipos `BIOES` + Viterbi) | **`403.656` entidades** (`99,90%` dos docs com $\ge 1$; média **`9,11`** / `p50 = 8,0`) | Top-5 classes: `ADVOGADO` (`54.129`), `OAB` (`53.937`), `POLO_ATIVO` (`53.167`), `POLO_PASSIVO` (`41.707`), `MAGISTRADO` (`39.868`) | `56,49` | **`23,65`** | `95,97` | `507,23` |
| **2. Segmentação** | `seg_stjiris` (`3` estados + Viterbi $O(T)$) | Médias: `401,5` ch (`CAB`), **`3.320,7` ch** (`CORPO`), `228,8` ch (`ASS`) | **`0` fallbacks** para texto completo (`0,000%` de falha de separação) | `54,42` | **`22,25`** | `103,35` | `482,33` |
| **3. Classificação** | `stjiris_tapt` (`60` classes + `Head+Tail`) | `60` classes ativas previstas sobre o `corpo` recortado | **`450` abstenções** `NAO_CLASSIFICADO` (`1,02%`); confiança Top-1 média **`0,90`** (`p50 = 0,96`) | `17,77` | **`12,41`** | `24,98` | `41,78` |
| **4. Resumo** | `s5-nano-pje` (`Qwen3.5-4B` `GGUF Q4_K_M`) | Média **`248,2` chars** / **`38,6` palavras** (`p50 = 243 ch / 38 pal.`) | **`0` resumos vazios (`0,000%`)**, **`0` vazamentos `<think>`**, e **`383` (`0,86%`)** sem fechamento de pontuação terminal (`.!?`, incl. truncamento pontual de datas) | `3.130,72` | **`2.822,16`** | `5.290,43` | `8.617,29` |
| **Soma dos Estágios** | **4 Motores Encadeados** | **`44.298` processos CNJ-20 únicos** | **`0` erros registrados em `erros.jsonl`** | `3.259,40` | **`2.902,28`** | `5.536,88` | `9.285,11` |

> [!NOTE]
> A soma mediana dos **3 modelos BERT juntos é de apenas `58,31 ms/doc`** (`2,0%` da latência total do documento). Como `01_pipeline_4_modelos_pje.py` despacha o estágio de resumo em `ThreadPoolExecutor` sobre HTTP paralelamente ao avanço dos encoders na GPU local, o tempo real médio de parede observado nos `44.298` documentos foi de apenas **`~425 ms/doc`** (`~2,35 docs/s`). *(Nota de auditoria: o benchmark pareado `RES-05` `N=2.500` de `ROUGE-L = 0,6866` foi medido sobre o modelo fundido `BF16`; em produção `Q4_K_M` foram auditados integridade, formato e taxa de `0,86%` de resumos sem pontuação final, permanecendo a suíte pareada `N=2.500` em `Q4_K_M` como verificação complementar pendente.)*

##### 2.2 Distribuição das Top-10 Classes Previstas em Produção (`N = 44.298`)

| Ranking | Classe Fina Prevista (`stjiris_tapt`) | Ocorrências | % do Lote | Ranking | Classe Fina Prevista (`stjiris_tapt`) | Ocorrências | % do Lote |
| :---: | :--- | ---: | ---: | :---: | :--- | ---: | ---: |
| `1` | `manifestacao_ciencia` | `3.071` | `6,93%` | `6` | `sentenca_merito_beneficio` | `2.024` | `4,57%` |
| `2` | `acordao_recurso_embargos` | `2.400` | `5,42%` | `7` | `decisao_sobrestamento_tema` | `1.790` | `4,04%` |
| `3` | `intimacao_contrarrazoes_recurso` | `2.268` | `5,12%` | `8` | `resultado_pedido_tutela` | `1.630` | `3,68%` |
| `4` | `intimacao_manifestacao_calculos` | `2.234` | `5,04%` | `9` | `finalizacao_acao` | `1.585` | `3,58%` |
| `5` | `conferencia_documental` | `2.150` | `4,85%` | `10` | `sentenca_aposentadoria` | `1.578` | `3,56%` |

---

#### 3. Exemplo Real Auditado do Elemento Estruturado (`linha 619` de `resposta.jsonl`)

O registro real abaixo (amostrado em regime estacionário de `run_150k/resposta.jsonl`) ilustra o ganho direto da composição dos 4 modelos: embora o arquivo estivesse rotulado no PJe apenas como `Sentença`, a segmentação isolou o `corpo` (`1.195` chars), o classificador identificou corretamente tratar-se de **`decisao_sobrestamento_tema`** (`94,07%`) e o resumidor `s5-nano` sintetizou com precisão os períodos especiais e o **Tema 1209 do STF**:

> *(Nota LGPD: embora o registro seja originário de peça pública da Consulta Pública do PJe-TRF3, os identificadores pessoais — número CNJ, ID interno do documento, nome da parte ativa, advogado, OAB e magistrado — foram pseudonimizados neste exemplo, preservando integralmente a estrutura JSON e o comprimento exato dos spans auditados.)*

```json
{
  "id": "XXXXXXXXX2020403XXXX000ID:_REDACTED_-_2023-09-06_18:20:10.036_-_Sentença_(Sentença)",
  "cnj20": "XXXXXXXXX2020403XXXX",
  "tipo_pje": "Sentença",
  "ner": {
    "por_tipo": {
      "ORGAO_JULGADOR": ["JUIZADO ESPECIAL FEDERAL DA 3a REGIÃO"],
      "NUMERO_PROCESSO": ["XXXXXXX-XX.2020.4.03.XXXX"],
      "POLO_ATIVO": ["[POLO_ATIVO_01]"],
      "ADVOGADO": ["[ADVOGADO_ANONIMIZADO]"],
      "OAB": ["SPXXXXXX"],
      "POLO_PASSIVO": ["INSTITUTO NACIONAL DO SEGURO SOCIAL - INSS"],
      "DATA_HORA": ["25/03/2022"],
      "MAGISTRADO": ["[MAGISTRADO_ANONIMIZADO]"]
    },
    "n_entidades": 8,
    "entidades": [
      {"tipo": "ORGAO_JULGADOR", "texto": "JUIZADO ESPECIAL FEDERAL DA 3a REGIÃO", "start": 17, "end": 54, "confianca": 0.6406},
      {"tipo": "NUMERO_PROCESSO", "texto": "XXXXXXX-XX.2020.4.03.XXXX", "start": 103, "end": 128, "confianca": 0.6919},
      {"tipo": "POLO_ATIVO", "texto": "[POLO_ATIVO_01]", "start": 171, "end": 186, "confianca": 0.9951}
    ]
  },
  "segmentacao": {
    "fronteiras_char": {"corpo": 300, "assinatura": 1495},
    "tamanhos_char": {"cabecalho": 300, "corpo": 1195, "assinatura": 228, "total": 1723},
    "usou_fallback_texto_completo": false
  },
  "classificacao": {
    "classe_final": "decisao_sobrestamento_tema",
    "confianca_topo": 0.940749,
    "margem_top1_top2": 0.934001,
    "rejeitado": false,
    "truncado_cabeca_cauda": false
  },
  "resumo": "A decisão converte o julgamento em diligência e determina a suspensão do processo, com base no Tema 1209 do STF (reconhecimento da atividade de vigilante como especial por exposição a perigo), até ulterior determinação do STF. Os períodos em discussão são de 22/07/2002 a 17/11/2017 e de 13/11/2017 a 09/07/2019.",
  "latencias_ms": {"ner": 36.13, "segmentacao": 48.52, "classificacao": 19.97, "resumo": 3856.24}
}
```

---

#### 4. Linhagem Completa dos Artefatos Integrados em M6

| Motor | Checkpoint / Artefato em Produção | DAPT Pai (`M3`) | TAPT (`M4`) | Massa / Semente | Telemetria Completa |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Segmentação** | [`seg_stjiris/melhor_checkpoint`](../../estatisticas/m5_segmentacao/finetune/modelos_treinados/seg_stjiris/telemetria_completa_treino.json) | `modelo_stj` (`67,2k`) | Dispensado (`M4`) | `199.996` docs (`seed=42`) | [`estatisticas_treino.md`](estatisticas_treino.md) |
| **NER** | [`ner_stjiris/melhor_checkpoint`](../../estatisticas/m5_ner/finetune/modelos_treinados/ner_stjiris/resumo_treino_ner.json) | `modelo_stj` (`67,2k`) | Dispensado (`M4`) | `109.007` docs (`seed=42`) | [`estatisticas_treino.md`](estatisticas_treino.md) |
| **Classificação** | [`stjiris_tapt/melhor_checkpoint`](../../estatisticas/m5_classificacao/tipo_fino/treino_completo_5060/stjiris_tapt/relatorio_experimento.json) | `modelo_stj` (`67,2k`) | `modelo_tapt_stj` (`50k` corpo) | `198.755` docs (`4` ép.) | [`estatisticas_treino.md`](estatisticas_treino.md) |
| **Resumo** | `s5-nano-pje-resumo-Q4_K_M.gguf` | `—` (`Qwen3.5-4B` híbrido) | `—` (Destilação *black-box*) | `30.000` pares `DeepSeek` | [`estatisticas_treino.md`](estatisticas_treino.md) |

---

#### 5. Fronteira de Escopo — Projeto Futuro (Fora do TCC Atual)

Conforme definido no memorial de 25 de novembro de 2026 e no contrato de fechamento deste marco, permanecem explicitamente reservados para o **ciclo / tese seguinte**, consumindo diretamente o JSON emitido por [`01_pipeline_4_modelos_pje.py`](../../experimentos/m6_orquestracao/pipeline/workspace/novos_experimentos/pipeline_completo/01_pipeline_4_modelos_pje.py):

1. **Micro-RAG diferencial entre fases consecutivas:** comparação estruturada entre a peça $t$ e o registro imediatamente anterior $t-1$ do mesmo `cnj20` para emissão dos campos `fase_anterior_consultada`, `delta` (entradas, revogações, controles satisfeitos/violados) e tagueamento de domínio (`jurídico-processual`, `médico-pericial`, `administrativo-previdenciário`, `controle interno` — van der Aalst, 2016; Park & van der Aalst, 2020; evitando RAG sobre histórico bruto conforme Liu et al., 2023).
2. **Gêmeo digital de processo, `SUPE` e `TOC`:** malha de simulação de fluxos processuais alimentada pela massa `40k+` já processada.

---

> **Documento original:** [`m6_orquestracao_artefato/objetivo.md`](m6_orquestracao_artefato/objetivo.md)

### M6 — Objetivo

Encerrar o escopo deste TCC na integração ponta a ponta dos 4 micro-modelos campeões ([`01_pipeline_4_modelos_pje.py`](../../experimentos/m6_orquestracao/pipeline/workspace/novos_experimentos/pipeline_completo/01_pipeline_4_modelos_pje.py)), emitindo um elemento JSON estruturado canônico por documento processado (`run_150k/resposta.jsonl`).

O documento entra nos 3 encoders locais (`NER`, `Segmentação`, `Classificação` sobre `secoes.corpo`) e segue em paralelo via HTTP para o sumarizador `s5-nano` (`GGUF Q4_K_M`). A camada de **micro-RAG diferencial** ($t$ vs. $t-1$) e a integração na malha de simulação do **gêmeo digital de processo** ficam explicitamente delimitadas para o ciclo seguinte (fora do escopo entregue neste TCC).

#### Campos do contrato canônico e fronteira de entrega

| Campo | Origem | Estado no TCC |
|---|---|---|
| Processo (`cnj20`), `id`, tipo PJe normalizado | M1 / Orquestrador | **Entregue** (`44.298` docs) |
| Seções em texto plano, com offsets (`CABECALHO` / `CORPO` / `ASSINATURA`) | Segmentador (`seg_stjiris`) | **Entregue** (`0` fallbacks) |
| Entidades com `start`, `end`, `confianca` e rótulo | NER (`ner_stjiris`) | **Entregue** (`403.656` spans) |
| Tipo funcional (`60` classes), confiança, margem e flag de abstenção | Classificador (`stjiris_tapt`) | **Entregue** (`1,02%` abstenção) |
| Síntese abstrativa e latências por estágio | Sumarizador (`s5-nano Q4_K_M`) | **Entregue** (`0` vazios; `0,86%` sem pontuação terminal) |
| Linhagem: seleção, semente, DAPT pai, TAPT, motor | Manifesto / Meta | **Entregue** (`selecao_processos.meta.json`) |
| `fase_anterior_consultada`, `delta` e tagueamento de 4 domínios | Micro-RAG / Gêmeo digital | **Projeto futuro** *(fora da entrega atual)* |

Um campo de tagueamento entre quatro domínios (jurídico-processual, médico-pericial, administrativo-previdenciário ou controle interno) e a comparação diferencial entre fases consecutivas pertencem ao estágio consumidor futuro sobre o JSON já produzido. O ciclo atual contém um único DAPT no PJe previdenciário, sem abrir quatro pré-treinos.

---

> **Documento original:** [`m6_orquestracao_artefato/status.md`](m6_orquestracao_artefato/status.md)

### M6 — Status

**Fechado no escopo do TCC** em **2026-12-07**.

- **Orquestrador único:** [`01_pipeline_4_modelos_pje.py`](../../experimentos/m6_orquestracao/pipeline/workspace/novos_experimentos/pipeline_completo/01_pipeline_4_modelos_pje.py) integrando `ner_stjiris` (`11` classes `BIOES` + Viterbi), `seg_stjiris` (`3` estados monotônicos), `stjiris_tapt` (`60` classes + threshold de rejeição) e `s5-nano-pje` (`Qwen3.5-4B` `GGUF Q4_K_M`).
- **Execução validada (`run_150k`):** **`44.298` documentos/processos CNJ-20 distintos** processados ponta a ponta em `~5,23 h` (`~2,35 docs/s`), **`0` erros**, **`403.656` entidades**, **`0` fallbacks** de segmentação e **`0` resumos vazios** — ver [`relatorio.md`](m6_orquestracao_artefato/relatorio.md).
- **Trabalho futuro delimitado:** o **micro-RAG diferencial** ($t$ vs. $t-1$), o campo de **delta entre os 4 domínios** e o **gêmeo digital de processo** (`SUPE` / `TOC`) permanecem reservados para a etapa/projeto seguinte, consumindo diretamente a base gerada em `resposta.jsonl`.

---

> **Documento original:** [`m6_orquestracao_artefato/gate.md`](m6_orquestracao_artefato/gate.md)

### M6 — Gate

Estado: **fechado no escopo do TCC** em **2026-12-07**.

O gate de entrega do TCC considera-se satisfeito pela entrega integral de:

1. **Orquestrador único de produção:** [`01_pipeline_4_modelos_pje.py`](../../experimentos/m6_orquestracao/pipeline/workspace/novos_experimentos/pipeline_completo/01_pipeline_4_modelos_pje.py) executando simultaneamente os 4 motores vencedores de M5 (`ner_stjiris`, `seg_stjiris`, `stjiris_tapt` e `s5-nano-pje` GGUF `Q4_K_M`) sobre um objeto transiente com persistência incremental e retomada por `id`.
2. **Elementos estruturados gravados em escala:** **`44.298` registros CNJ-20 válidos** em `run_150k/resposta.jsonl` (`0` erros em `erros.jsonl`, `0` falhas de segmentação, `0` resumos vazios), com linhagem completa documentada em [relatorio.md](m6_orquestracao_artefato/relatorio.md).

**Reserva explícita para projeto futuro (fora deste gate):** a camada de **micro-RAG diferencial** entre peças consecutivas do mesmo processo, a emissão do campo `delta` entre os 4 domínios e o **gêmeo digital de processo** (`SUPE` e `TOC`) ficam formalmente separados como trabalho futuro consumidor de `resposta.jsonl`.

---

> **Documento original:** [`m6_orquestracao_artefato/evidencias.md`](m6_orquestracao_artefato/evidencias.md)

### M6 — Evidências

| Afirmação | Estatuto | Fonte |
| :--- | :--- | :--- |
| Orquestrador único ponta a ponta dos 4 micro-modelos campeões | **Implementado e validado** em GPU única (`Neuron`) + versão Colab com UI Gradio | [`01_pipeline_4_modelos_pje.py`](../../experimentos/m6_orquestracao/pipeline/workspace/novos_experimentos/pipeline_completo/01_pipeline_4_modelos_pje.py) · [`pipeline_completo_4_modelos_colab.ipynb`](../../experimentos/m6_orquestracao/pipeline/workspace/novos_experimentos/pipeline_completo/pipeline_completo_4_modelos_colab.ipynb) |
| Seleção determinística de processos distintos CNJ-20 (`seed=42`) | **Executado**: `1.042.907` arquivos varridos $\to$ `114.168` CNJ-20 distintos | [`selecao_processos.meta.json`](../../estatisticas/m6_orquestracao/pipeline/run_150k/selecao_processos.meta.json) |
| Execução em escala gerando JSON estruturado canônico por documento | **Medido**: `44.298` documentos CNJ-20 válidos (`132,44 MB`), `0` erros, `0` vazios/fallbacks, `450` (`1,02%`) abstenções, `383` (`0,86%`) resumos `Q4_K_M` sem pontuação final | `run_150k/resposta.jsonl` · `erros.jsonl` |
| Linhagem completa de checkpoints e artefatos de entrega | **Documentado**: `seg_stjiris`, `ner_stjiris`, `stjiris_tapt`, `s5-nano-pje-resumo-Q4_K_M.gguf` + links Google Drive | [`relatorio.md`](m6_orquestracao_artefato/relatorio.md) · [`estatisticas_treino.md`](estatisticas_treino.md) · [`links_download_cadernos.md`](links_download_cadernos.md) |
| Micro-RAG diferencial ($t$ vs. $t-1$), campo de 4 domínios e gêmeo digital | **Delimitação de escopo futuro** *(fora da entrega atual do TCC)* | [`00_memoria_arquitetural.md`](00_memoria_arquitetural.md) · [`referencias_tecnicas.md`](referencias_tecnicas.md) |

---

> **Documento original:** [`m6_orquestracao_artefato/destaques.md`](m6_orquestracao_artefato/destaques.md)

### M6 — Destaques

- Orquestrador único [`01_pipeline_4_modelos_pje.py`](../../experimentos/m6_orquestracao/pipeline/workspace/novos_experimentos/pipeline_completo/01_pipeline_4_modelos_pje.py) integrando os 4 motores campeões com seleção determinística por `CNJ-20` (`seed = 42`, `114.168` processos únicos catalogados de `1.042.907` arquivos).
- Corrida em escala (`run_150k/resposta.jsonl`) concluiu **`44.298` documentos CNJ-20 distintos válidos** com **`0` registros em `erros.jsonl`**, `~2,35 docs/s` em paralelo (`58,31 ms/doc` somados nos 3 encoders BERT + HTTP assíncrono para `s5-nano Q4_K_M`).
- Integridade operacional aferida em produção: `0` fallbacks de segmentação, `403.656` entidades NER extraídas, `450` (`1,02%`) abstenções `NAO_CLASSIFICADO` por limiar/margem e `0` resumos vazios (com `383` [`0,86%`] sem pontuação terminal `.!?`).
- Pegada consolidada em disco de **`6,72 GiB`** (`3` encoders carregados em `< 3 GB` FP16 + decoder `Q4_K_M` em servidor HTTP); micro-RAG diferencial ($t$ vs. $t-1$) e gêmeo digital delimitados para o ciclo futuro.

---

## Parte 7 — Base Metodológica, Telemetria de Treino e Links de Download


> **Documento original:** [`referencias_tecnicas.md`](referencias_tecnicas.md)

### Base Metodológica Unificada e Referências Técnicas — TCC PJe-TRF3

Este documento consolida o **referencial teórico, algorítmico e arquitetural completo** que sustenta o projeto PJe-TRF3, organizado por **grandes áreas técnicas** (`Arquitetura`, `M1–M2 Dados & Shards`, `M3 DAPT`, `M4 TAPT`, `M5 Fine-Tuning` e `M5–M6 Avaliação & Orquestração`) e subdividido por **experimento/etapa concreta**.

Para cada obra ou padrão citado, explicita-se o **Grau de Aderência Metodológica**, o **experimento exato em que foi aplicado** e um **comentário técnico detalhado** explicando se o método foi seguido à risca, adaptado ao domínio jurídico-previdenciário/hardware ou estendido autoralmente no código do TCC.

- **Telemetria quantitativa e tempos reais associados:** [`estatisticas_treino.md`](estatisticas_treino.md) · [`telemetria_geral.ipynb`](notebooks/telemetria_geral.ipynb)
- **Memória conceitual de arquitetura:** [`00_memoria_arquitetural.md`](00_memoria_arquitetural.md)

---

#### Legenda de Aderência e Mapa Visual das Famílias Metodológicas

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

##### Índice Rápido por Área

| Área Metodológica | Marco(s) | Subseções Cobertas | Principais Artefatos e Experimentos |
| :--- | :---: | :--- | :--- |
| **1. Arquitetura & Modelos-Base** | `M0–M6` | `1.1` Micro-Modelos & Process Mining · `1.2` Cascata BERT → STJ-IRIS | [`00_memoria_arquitetural.md`](00_memoria_arquitetural.md) |
| **2. Dados, Retokenização & Shards** | `M1–M2` | `2.1` Tokenização & Fertilidade · `2.2` Deduplicação `Drain` · `2.3` Profiling & Currículo · `2.4` Buckets `MosaicML`/`Krell` | [`m2_retokenizacao_dataset/`](m2_retokenizacao_dataset/relatorio.md) |
| **3. DAPT (Fundação de Domínio)** | `M3` | `3.1` Adaptação Contínua & Anti-Esquecimento · `3.2` Inicialização de Embeddings · `3.3` Ablação `ReLoRA` | [`m3_dapt_fundacao/`](m3_dapt_fundacao/relatorio.md) |
| **4. TAPT (Adaptação de Tarefa)** | `M4` | `4.1` Template Agressivo & Temperatura · `4.2` `doc_sentences` + Cabeça-Cauda · `4.3` Matriz de Dispensa | [`m4_taps/`](m4_taps/relatorio.md) |
| **5. Fine-Tuning Especializado** | `M5` | `5.1` NER · `5.2` Segmentação 3-Estados · `5.3` Classificação 60 Classes · `5.4` Resumo `Qwen3.5-4B` (`S5-nano`) | [`m5_finetune_testes/`](m5_finetune_testes/relatorio.md) |
| **6. Avaliação, Calibração & M6** | `M5–M6` | `6.1` Calibração & Significância Estatística · `6.2` Micro-RAG Diferencial · `6.3` Contexto Institucional | [`m6_orquestracao_artefato/`](m6_orquestracao_artefato/relatorio.md) |

---

#### Área 1 — Arquitetura Sistêmica, Cascata de Herança e Modelos-Base (`M0–M6`)

##### 1.1 Arquitetura de Micro-Modelos e Mineração de Processos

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

##### 1.2 Cascata de Herança dos Backbones Encoders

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

#### Área 2 — Preparação de Dados, Retokenização, Deduplicação e Shards (`M1–M2`)

##### 2.1 Retokenização, Fertilidade e Expansão Vocabular

11. **Wu, Y., et al. (2016) / Schuster, M., & Nakajima, K. (2012).** *WordPiece (Google Neural Machine Translation / Japanese & Korean Voice Search)* · & **Sennrich, R., Haddow, B., & Birch, A. (2016).** *Neural Machine Translation of Rare Words with Subword Units (`BPE`)*. *Proc. of ACL*.
    - **Aderência:** `Adaptado ao domínio / hardware`
    - **Uso no TCC:** Diagnóstico comparativo de subwording (`M2`: [`01_retokenizacao_e_expansao_vocabulario.md`](m2_retokenizacao_dataset/01_retokenizacao_e_expansao_vocabulario.md)) nos scripts [`01_fertilidade_tokenizers.py`](../../experimentos/m2_vocabulario/tokenizer/workspace/novos_experimentos/base_comum/tokenizer/01_fertilidade_tokenizers.py), [`11_fertilidade_bpe_qwen.py`](../../experimentos/m2_vocabulario/tokenizer/workspace/novos_experimentos/base_comum/tokenizer/11_fertilidade_bpe_qwen.py) e [`12_fertilidade_bpe_roberta.py`](../../experimentos/m2_vocabulario/tokenizer/workspace/novos_experimentos/base_comum/tokenizer/12_fertilidade_bpe_roberta.py).
    - **Comentário Técnico e Adaptação:** Demonstrou-se que o `WordPiece` *cased* original (`29.794` tokens) fragmentava excessivamente siglas previdenciárias (`INSS`, `CNIS`, `RMI`, `DIB`, `DER`) e artigos legais, motivando a ampliação controlada da tabela `WordPiece` em vez de treinar um tokenizador BPE do zero que invalidaria os pesos do `STJ-IRIS`.

12. **Rust, P., Pfeiffer, J., Vulić, I., Ruder, S., & Gurevych, I. (2021).** *How Good is Your Tokenizer? On the Monolingual Performance of Multilingual Language Models*. *Proc. of ACL*, pp. 3118–3135.
    - **Aderência:** `Seguido à risca`
    - **Uso no TCC:** Métrica formal de fertilidade (subwords por palavra) e taxa de `[UNK]` em [`02_candidatos_vocabulario.py`](../../experimentos/m2_vocabulario/tokenizer/workspace/novos_experimentos/base_comum/tokenizer/02_candidatos_vocabulario.py) e [`03_estender_vocabulario.py`](../../experimentos/m2_vocabulario/tokenizer/workspace/novos_experimentos/base_comum/tokenizer/03_estender_vocabulario.py).
    - **Comentário Técnico e Adaptação:** Seguiram-se diretamente os critérios do artigo para medir o ganho de compressão marginal até o ponto de inflexão (*elbow*), estabilizando o vocabulário em **`67.212`** (`STJ-IRIS`) e **`67.030`** (`BERTimbau`) — gerando reduções reais de `-10,54%` tokens no NER, `-9,59%` na Segmentação e `+5,15 pp` em textos `>512` na Classificação.

<br>

##### 2.2 Deduplicação Estrutural e Controle de Redundância (`06_deduplicacao_tfidf_template.py`)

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

##### 2.3 Profiling Estatístico, Invariância (`TVD`) e Curriculum Learning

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

##### 2.4 Geração de Buckets, Pre-Tokenização e Shards Estilo `MosaicML` + `Krell`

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

#### Área 3 — DAPT: Adaptação Contínua de Domínio (`M3`)

##### 3.1 Estratégia de Adaptação em Domínio Amplo e Controle de Esquecimento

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

##### 3.2 Inicialização dos Embeddings Expandidos (`10_transferir_embeddings.py`, `dapt_bert/nucleo.py`)

27. **Tai, W., Kung, H. T., Dong, X. L., Comiter, M., & Kuo, C.-F. (2020).** *exBERT: Extending Pre-trained Models with Domain-specific Vocabulary Under Constrained Training Resources*. *Findings of EMNLP*, pp. 1433–1439 · **Hewitt, J. (2021).** *Initializing New Word Embeddings from Pretrained Vocabulary*. Stanford NLP Note · & **Minixhofer, B., Paischer, F., & Rekabsaz, N. (2022).** *WECHSEL: Effective Initialization of Subword Embeddings for Cross-lingual Transfer of Monolingual Language Models*. *Proc. of NAACL*, pp. 3992–4006.
    - **Aderência:** `Adaptado ao domínio / hardware`
    - **Uso no TCC:** Inicialização dos `37.418` (`STJ-IRIS`) e `37.236` (`BERTimbau`) novos tokens antes do DAPT em [`10_transferir_embeddings.py`](../../experimentos/m2_vocabulario/tokenizer/workspace/novos_experimentos/base_comum/tokenizer/10_transferir_embeddings.py) e [`dapt_bert/nucleo.py`](../../experimentos/m3_dapt/dapt_bert/workspace/novos_experimentos/base_comum/dapt_bert/nucleo.py) ([`01_arquitetura_dapt_mlm_e_inicializacao_embeddings.md`](m3_dapt_fundacao/01_arquitetura_dapt_mlm_e_inicializacao_embeddings.md)).
    - **Comentário Técnico e Adaptação:** Cada novo termo do domínio previdenciário/TRF3 foi decomposto pelo tokenizador pai e inicializado exatamente com a **média semântica dos vetores de suas subpalavras constituintes** (*mean-of-subwords*); na minoria dos termos sem decomposição suportada, aplicou-se a média global da matriz com ruído gaussiano na variância original. Isso permitiu estabilidade imediata desde a Época 1 sem congelar o restante do encoder como no *exBERT* original.

<br>

##### 3.3 Ablação Parameter-Efficient no Pré-Treino (`ReLoRA`)

28. **Lialin, V., Deshpande, V., Yao, X., & Rumshisky, A. (2023).** *ReLoRA: High-Rank Training Through Low-Rank Updates*. *arXiv:2307.05695* / *ICLR 2024*.
    - **Aderência:** `Referência de ablação / substituída`
    - **Uso no TCC:** Ablação negativa em `M3` ([`02_comparativo_modelos_dinamica_2_epocas_e_efetividade.md`](m3_dapt_fundacao/02_comparativo_modelos_dinamica_2_epocas_e_efetividade.md)).
    - **Comentário Técnico e Adaptação:** Testado como alternativa de pré-treino contínuo econômico; consumiu ~`40 GB` de VRAM, não convergiu para perda MLM útil e degradou os pesos do encoder base, confirmando a superioridade do **Full MLM em `bf16` + *gradient checkpointing*** (`~19,77 GiB` em `20,22 h`).

---

#### Área 4 — TAPT: Task-Adaptive Pretraining (`M4`)

##### 4.1 Curadoria com Template Agressivo e Mistura Long-Tail (`misturador_tapt.py`)

29. **Carlini, N., Ippolito, D., Jagielski, M., Lee, K., Tramèr, F., & Zhang, C. (2023).** *Quantifying Memorization Across Neural Language Models*. *Proc. of ICLR*.
    - **Aderência:** `Adaptado ao domínio / hardware`
    - **Uso no TCC:** Uso do **template agressivo** (obfuscação de entidades nomeadas, CPFs, datas e valores) combinado ao teto `max_docs_por_md5 = 10` ordenado por Guiraud em [`misturador_tapt.py`](../../experimentos/m4_tapt/tapt_classificacao/workspace/novos_experimentos/classificacao/tapt/misturador_tapt.py) e [`prepara_template_classificador.py`](../../experimentos/m5_classificacao/preparacao/workspace/novos_experimentos/classificacao/prepara_template_classificador.py) ([`01_curadoria_template_agressivo_e_mistura_tapt.md`](m4_taps/01_curadoria_template_agressivo_e_mistura_tapt.md)).
    - **Comentário Técnico e Adaptação:** Removeu `33.798` clones estruturais do pool de TAPT, impedindo que a adaptação de tarefa decorasse strings nominais de partes/processos e direcionando o MLM exclusivamente para a estrutura sintático-decisória das `76` classes.

30. **Conneau, A., & Lample, G. (2019).** *Cross-lingual Language Model Pretraining (`XLM`)*. *Advances in Neural Information Processing Systems (NeurIPS)*, 32 · & **Arivazhagan, N., et al. (2019).** *Massively Multilingual Neural Machine Translation in the Wild: Findings and Challenges*. *arXiv:1907.05019*.
    - **Aderência:** `Seguido à risca`
    - **Uso no TCC:** Amostragem suavizada por temperatura ($\alpha = 0,5$, probabilidade proporcional a $p_c^{\alpha}$) no balanceamento das `76` classes e `19` classes raras de [`misturador_tapt.py`](../../experimentos/m4_tapt/tapt_classificacao/workspace/novos_experimentos/classificacao/tapt/misturador_tapt.py).
    - **Comentário Técnico e Adaptação:** Aplicada diretamente a formulação de suavização exponencial por classe para elevar a presença da cauda longa jurídica nos `50.000` documentos do `modelo_tapt_stj`, reduzindo a perplexidade de validação de `2,1831` para `1,9735` em `83,38 min` na `RTX 5060 Ti`.

<br>

##### 4.2 Mudança de Packing (`doc_sentences` + Cabeça-Cauda) e Dispensa Seletiva de TAPT

31. **Sun, C., Qiu, X., Xu, Y., & Huang, X. (2019).** *How to Fine-Tune BERT for Text Classification?* *Proc. of CCL*, LNCS vol. 11856, Springer, pp. 194–206.
    - **Aderência:** `Seguido à risca`
    - **Uso no TCC:** Estratégia de truncamento **Cabeça-Cauda (`Head+Tail`)** em documentos `>512` tokens no TAPT (`M4`, [`dataset_creator_mlm.py`](../../experimentos/m4_tapt/tapt_classificacao/workspace/novos_experimentos/classificacao/tapt/dataset_creator_mlm.py)) e na Classificação (`M5`, [`03_finetune_tipo_fino.py`](../../experimentos/m5_classificacao/tipo_fino/workspace/novos_experimentos/classificacao/tipo_fino/03_finetune_tipo_fino.py)), além de **LLRD** descrito na Seção 5.3.
    - **Comentário Técnico e Adaptação:** Preserva simultaneamente o cabeçalho/premissas iniciais e a parte dispositiva/conclusiva final da peça processual, essencial em acórdãos e sentenças longas onde o dispositivo reside no terço final.

32. **Adaptação do Collator `4D` para `doc_sentences` (`CollatorMlBlocos`) e Dispensa Empírica de TAPT em NER/Segmentação (`M4`):**
    - **Aderência:** `Adaptado ao domínio / hardware`
    - **Uso no TCC:** [`02_mudanca_doc_sentences_treino_tapt_e_impacto_cls.md`](m4_taps/02_mudanca_doc_sentences_treino_tapt_e_impacto_cls.md) · [`03_dispensa_tapt_ner_segmentacao_e_matriz_ramos.md`](m4_taps/03_dispensa_tapt_ner_segmentacao_e_matriz_ramos.md).
    - **Comentário Técnico e Adaptação:** Ao migrar para `doc_sentences` (alinhando o TAPT ao exato regime de entrada da Classificação), adaptou-se `CollatorMlBlocos` passando `spans = [[0, comp]]` na máscara `4D` `[B, 1, L, L]` (bloqueando atenção em `[PAD]`). Conforme evidência empírica documentada em `M4`, o TAPT foi **dispensado para NER e Segmentação** por dois motivos complementares: saturação já obtida pelo DAPT em nível de tokens/fronteiras e o risco de o template agressivo descaracterizar entidades nominais e marcas literais de início/fim de documento.

---

#### Área 5 — Fine-Tuning Especializado dos 4 Micro-Modelos (`M5`)

##### 5.1 NER — Reconhecimento de Entidades Nomeadas (`06_treinar_avaliar_ner_bioes.py`)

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

##### 5.2 Segmentação Estrutural 3-Estados + Viterbi Monotônico (`05_treinar_avaliar_segmentacao.py`)

37. **Viterbi, A. (1967) — Extensão Autoral: *Sequence Labeling Monotônico de 3 Estados ($0 \to 1 \to 2$)*:**
    - **Aderência:** `Estendido autoralmente`
    - **Uso no TCC:** Motor completo de segmentação de peças em [`05_treinar_avaliar_segmentacao.py`](../../experimentos/m5_segmentacao/finetune/workspace/novos_experimentos/segmentacao/finetune/05_treinar_avaliar_segmentacao.py) e [`02_gerar_buckets_segmentacao.py`](../../experimentos/m5_segmentacao/dataset_cnj20/workspace/novos_experimentos/segmentacao/dataset_segmentacao_cnj20/02_gerar_buckets_segmentacao.py) ([`04_analise_profunda_segmentacao_viterbi_buckets_e_ablacoes.md`](m5_finetune_testes/04_analise_profunda_segmentacao_viterbi_buckets_e_ablacoes.md)).
    - **Comentário Técnico e Adaptação:** Diferentemente do Viterbi clássico em CRF irrestrito ou de rótulos `BIOES`, o TCC desenvolveu uma programação dinâmica $O(T)$ com **restrição estrutural monotônica estrita** sobre os 3 macro-estados do documento (`0: CABECALHO`, `1: CORPO`, `2: ASSINATURA`), permitindo apenas transições $\{0\to 0,\; 0\to 1,\; 1\to 1,\; 1\to 2,\; 2\to 2\}$, aliada à **reconciliação triangular** das médias ponderadas nas sobreposições de janelas e reacerto de *buckets* `v1 → v2` com `shift_weight`. Resultado medido em `25.002` documentos de teste: **`287 → 0` violações monotônicas** no `seg_stjiris` e **`IoU Macro = 0,998824`**.

38. **Malik, V., Sanjay, R., Guha, S. K., Hazarika, A., Nigam, S. K., Bhattacharya, A., & Modi, A. (2022).** *Semantic Segmentation of Legal Documents via Rhetorical Roles*. *Proc. of NLLP Workshop (EMNLP)*.
    - **Aderência:** `Adaptado ao domínio / hardware`
    - **Uso no TCC:** Referencial conceitual contrastado em [`04_analise_profunda_segmentacao_viterbi_buckets_e_ablacoes.md`](m5_finetune_testes/04_analise_profunda_segmentacao_viterbi_buckets_e_ablacoes.md).
    - **Comentário Técnico e Adaptação:** Enquanto a segmentação retórica clássica busca múltiplos papéis discursivos não-monotônicos (Fatos, Argumentos, Ratio, Decisão) em nível de sentença, a porta `M5.4 → M6` exige delimitação monotônica determinística por *offset* de caractere (`CABECALHO` / `CORPO` / `ASSINATURA`) livre de ruído HTML para alimentar a Classificação e o Resumo.

<br>

##### 5.3 Classificação Tipo Fino — 60 Classes (`03_finetune_tipo_fino.py`, `RTX 5060 Ti`)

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

##### 5.4 Resumo Abstrativo — `Qwen3.5-4B` / `maritaca-ai/S5-nano`, LoRA BF16 e GGUF (`03_treinar_avaliar_s5_nano.py`)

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

#### Área 6 — Avaliação Estatística, Calibração e Orquestração de Contexto (`M5–M6`)

##### 6.1 Calibração Probabilística e Inferência Estatística Pareada

50. **Guo, C., Pleiss, G., Sun, Y., & Weinberger, K. Q. (2017).** *On Calibration of Modern Neural Networks (`ECE`)*. *Proc. of ICML*, pp. 1321–1330 · & **Brier, G. W. (1950).** *Verification of Forecasts Expressed in Terms of Probability (`Brier Score`)*. *Monthly Weather Review*, 78(1), pp. 1–3.
    - **Aderência:** `Seguido à risca`
    - **Uso no TCC:** Módulo padronizado [`telemetria/avaliacao.py`](../../experimentos/m2_dataset/dataset_creator/workspace/novos_experimentos/base_comum/telemetria/avaliacao.py) e relatórios de NER (`ECE = 0,0028`), Segmentação (`ECE = 0,00044`) e Classificação (`ECE = 0,0327`).
    - **Comentário Técnico e Adaptação:** Fundamenta a confiabilidade dos limiares de decisão e dos diagramas de confiabilidade em todo o `M5`.

51. **McNemar, Q. (1947).** *Note on the Sampling Error of the Difference Between Correlated Proportions or Percentages*. *Psychometrika*, 12(2), pp. 153–157 · & **Efron, B. (1979).** *Bootstrap Methods: Another Look at the Jackknife*. *The Annals of Statistics*, 7(1), pp. 1–26.
    - **Aderência:** `Seguido à risca`
    - **Uso no TCC:** Teste pareado de McNemar em Segmentação/Classificação ([`m5_finetune_testes/relatorio.md`](m5_finetune_testes/relatorio.md)) e *bootstrap* pareado de `2.500` documentos em [`05_comparar_resumos.py`](../../experimentos/m5_resumo/destilacao/workspace/novos_experimentos/resumo/destilacao/05_comparar_resumos.py) (`IC 95%`, $p < 10^{-4}$ no ganho $\Delta\text{ROUGE-L} = +0,4192$ e $\Delta\text{Disp. Acc} = +66,54\text{ pp}$ vs. piso extrativo).
    - **Comentário Técnico e Adaptação:** Assegura rigor inferencial nas conclusões comparativas entre modelos e ablações sobre exatamente os mesmos documentos de teste.

<br>

##### 6.2 Orquestração de Contexto em M6 e Motivação Institucional

52. **Liu, N. F., Lin, K., Hewitt, J., Paranjape, A., Bevilacqua, M., Petroni, F., & Liang, P. (2023).** *Lost in the Middle: How Language Models Use Long Contexts*. *Transactions of the Association for Computational Linguistics (TACL)*, 12, pp. 157–173.
    - **Aderência:** `Adaptado ao domínio / hardware` *(delimitado ao escopo futuro pós-M6)*
    - **Uso no TCC:** Fundamentação do projeto futuro de **micro-RAG diferencial** consumidor do JSON estruturado de `M6` ([`00_memoria_arquitetural.md`](00_memoria_arquitetural.md), [`m6_orquestracao_artefato/relatorio.md`](m6_orquestracao_artefato/relatorio.md)).
    - **Comentário Técnico e Adaptação:** Embasou o descarte de *prompts* monolíticos contendo dezenas de peças brutas do processo; no ciclo futuro pós-TCC, o módulo diferencial injetará apenas o estado estruturado da peça imediatamente anterior ($t-1$) ao lado da peça atual ($t$).

53. **Conselho Nacional de Justiça (CNJ) (2024).** *Relatório Justiça em Números 2024* · **Monteiro, J. C. S., & Zanchettin, C. (2025).** *Domain-Adaptive Pre-training and Transfer Learning for Brazilian Legal Documents*. *Artificial Intelligence and Law* · & **Souza, S. R. S., et al. (2024/2026).** *Document Classification and Named Entity Recognition in Legal Texts Using Deep Learning Architectures*. *Applied Soft Computing*, vol. 154, 1113xx.
    - **Aderência:** `Referência de ablação / substituída` *(referências de contexto e trabalhos correlatos)*
    - **Uso no TCC:** Contextualização do gargalo processual brasileiro e estado da arte de NLP jurídico nacional em `docs/relatorio_incremental_2_ieee.tex` (a fonte ficou no repositório de laboratório).
    - **Comentário Técnico e Adaptação:** Fornecem a base quantitativa institucional e o comparativo acadêmico para a arquitetura de micro-modelos adotada neste TCC.

---

#### Índice Bibliográfico Consolidado (Ordem Alfabética)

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

---

> **Documento original:** [`estatisticas_treino.md`](estatisticas_treino.md)

### Estatísticas Consolidadas e Telemetria Geral de Treinamento — TCC PJe-TRF3

Este documento unifica, em fonte única e auditável, toda a **telemetria computacional, cronograma de execução, consumo de VRAM, vazão de tokens/documentos, FLOs, hiperparâmetros, curvas de aprendizado e pegada de artefatos** de todas as campanhas experimentais do TCC PJe-TRF3 — cobrindo da fundação de encoders (`DAPT` e `TAPT`) aos quatro micro-modelos especializados (`NER`, `Segmentação Estrutural`, `Classificação Tipo Fino` e `Resumo Abstrativo com Qwen3.5-4B / S5-nano`).

- **Notebook Colab interativo autossuficiente (com dados embarcados):** [`telemetria_geral.ipynb`](notebooks/telemetria_geral.ipynb)
- **Diretório das figuras de síntese (300 DPI):** [`figuras_telemetria/`](figuras_telemetria/01_orcamento_gpu_e_linha_do_tempo.png)
- **Janela cronológica completa observada:** **2026-11-25 21:39 UTC** a **2026-12-06 01:04 UTC** (`~10 dias` de campanha contínua em multi-GPU)
- **Total de execuções computadas:** **31 corridas concluídas** + **1 incidente OOM documentado** (`147,97 horas` líquidas de GPU em treino, sem contar inferências de validação avulsa e pontuação de perplexidade)

---

#### Sumário Global de Compute e Cronograma

##### 1. Mapa de Fluxo e Dependência Computacional (M3 → M4 → M5 → M6)

```mermaid
flowchart LR
    M3A["DAPT STJ-IRIS Large (67,2k | 20,22 h | 2 ep.)"] -->|"Pesos + Vocab 67,2k"| NER["M5 NER (L40 | 5,21 h Full)"]
    M3A -->|"Pesos + Vocab 67,2k"| SEG["M5 Segmentacao (L40 | 5,67 h Full)"]
    M3A -->|"Base para TAPT"| M4["M4 TAPT Classificacao (5060 Ti | 1,39 h)"]
    M4 -->|"Vocab 67,2k + PPL 1,97"| CLS["M5 Classificacao 60cl (5060 Ti | 4,19 h Full)"]
    M3B["DAPT BERTimbau Large (67,0k | 20,95 h)"] -->|"Ablacao"| NER
    M3B -->|"Ablacao"| SEG
    M3C["DAPT Desotimizado (29,8k | 40,70 h | 1 ep.)"] -->|"Controle"| CLS
    QWEN["Qwen3.5-4B / S5-nano (4,21B Hibrido)"] -->|"LoRA r=32 BF16 (L40S | 16,29 h)"| FUS["Fusao BF16 (7,83 GiB) -> GGUF Q4_K_M (2,55 GiB)"]
```

<br>

##### 2. Orçamento Consolidado por Fase e Infraestrutura de GPU

| Fase / Trilha | Regime | GPU / Hardware | Corridas | Tempo Total (`s`) | Tempo Total (`h`) | Fração do Total |
| :--- | :--- | :--- | :---: | ---: | ---: | ---: |
| **1. DAPT Otimizado** (`STJ` + `BERTimbau`) | `Full` (`2` ép.) | GPU dedicada `40–48 GB` (ext.) | `2` | `148.225,04` | **`41,17 h`** | `27,82%` |
| **1b. DAPT Desotimizado** (Controle `BC-05`) | `Full` (`1` ép.) | Host dedicado de treino (GPU local) | `1` | `146.510,45` | **`40,70 h`** | `27,50%` |
| **2. TAPT Classificação** (`modelo_tapt_stj`) | `Full` (`2` ép.) | `RTX 5060 Ti` (`15,48 GiB`) | `1` | `5.002,58` | **`1,39 h`** | `0,94%` |
| **2. TAPT Classificação** (`smoke_5060`) | `Smoke` (`128` jan.) | `RTX 5060 Ti` (`15,48 GiB`) | `1` | `45,67` | **`0,01 h`** | `0,01%` |
| **3. NER** (`3` Full) | `Full` (`3` ép.) | `NVIDIA L40` (`44,39 GiB`) | `3` | `58.769,50` | **`16,32 h`** | `11,03%` |
| **3. NER** (`3` Smokes) | `Smoke` (`1` ép.) | `NVIDIA L40` (`44,39 GiB`) | `3` | `4.551,37` | **`1,26 h`** | `0,85%` |
| **4. Segmentação** (`3` Full) | `Full` (`3` ép.) | `NVIDIA L40` (`44,39 GiB`) | `3` | `63.847,49` | **`17,74 h`** | `11,99%` |
| **4. Segmentação** (`3` Smokes) | `Smoke` (`1` ép.) | `NVIDIA L40` (`44,39 GiB`) | `3` | `2.168,02` | **`0,60 h`** | `0,41%` |
| **5. Classificação Tipo Fino** (`2` Full) | `Full` (`3–4` ép.) | `RTX 5060 Ti` (`15,48 GiB`) | `2` | `26.760,10` | **`7,43 h`** | `5,02%` |
| **5. Classificação Tipo Fino** (`9` Smokes) | `Smoke` (`1–2` ép.) | `RTX 5060 Ti` (`15,48 GiB`) | `9` | `8.579,48` | **`2,38 h`** | `1,61%` |
| **6. Resumo Qwen3.5-4B / S5-nano** (`30k`) | `Full` (`1` ép.) | `NVIDIA L40S` (`44,39 GiB`) | `1` | `58.631,83` | **`16,29 h`** | `11,01%` |
| **6. Resumo Qwen3.5-4B / S5-nano** (`b=2`, `b=4+GC`) | `Smoke` (`1` ép.) | `NVIDIA L40S` (`44,39 GiB`) | `2` | `9.617,13` | **`2,67 h`** | `1,81%` |
| **TOTAL GERAL VERIFICADO** | **Full + Smoke** | **4 ambientes distintos** | **`31`** | **`532.708,66 s`** | **`147,97 h`** | **`100,00%`** |

> [!NOTE]
> Somando-se aos treinos acima as etapas complementares de **inferência de teste em lote e preparação** — como a pontuação de perplexidade dos `121.735` templates MD5 (`~53,0 min` a `38,1 tpls/s`), as avaliações finais do comparativo de resumo em `2.500` documentos (`45,1 min` no zero-shot + `66,5 min` no `S5-nano LoRA 30k`) e as avaliações completas do test set de Segmentação (`~33,1 min` nas `3` corridas Full) e NER — o pipeline integral ultrapassa **`152 horas` de uso efetivo de GPU**.

![Linha do Tempo e Orçamento Global de GPU](figuras_telemetria/01_orcamento_gpu_e_linha_do_tempo.png)

---

#### 1. DAPT (M3) — STJ-IRIS Large, BERTimbau Large e Controle Desotimizado

Os treinos de *Domain-Adaptive Pretraining* (MLM `15%`, precisão `bf16`, *gradient checkpointing* ativado) ocorreram entre **25 e 29 de novembro de 2026** sobre o corpus previdenciário/cível do PJe-TRF3. Os dois modelos balanceados (`modelo_stj` e `modelo_bert`) receberam **expansão vocabular para ~67k subwords** e empacotamento por *buckets* (`np.memmap`) com máscara atencional `4D` booleana sobre massa deduplicada por `Drain + TF-IDF`; em contraste, `modelo_stj_desotimizado` rodou como controle com vocabulário original (`29.794`), *packing* tradicional e micro-batch `1` (`accum=16`).

##### 1.1 Períodos, Escala e Telemetria de Hardware (DAPT)

| Modelo (`base_comum/dapt_bert/`) | Início (UTC) | Término (UTC) | Duração Total | Tempo / Época | GPU / Ambiente | Vocab | Parâmetros Totais | Disco (`safetensors`) |
| :--- | :--- | :--- | ---: | ---: | :--- | :---: | ---: | ---: |
| **[`modelo_stj`](../../estatisticas/m3_dapt/dapt_bert/modelo_stj/experiment_report.json)** | `2026-11-25 21:39:05` | `2026-11-26 17:52:30` | `72.804,46 s` (**`20,22 h`**) | **`10,11 h`** | GPU dedicada `40–48 GB` (ext.) | `67.212` | `372.781.708` | `1.422,09 MB` |
| **[`modelo_bert`](../../estatisticas/m3_dapt/dapt_bert/modelo_bert/experiment_report.json)** | `2026-11-26 18:02:28` | `2026-11-27 14:59:29` | `75.420,58 s` (**`20,95 h`**) | **`10,48 h`** | GPU dedicada `40–48 GB` (ext.) | `67.030` | `372.595.158` | `1.421,38 MB` |
| **[`modelo_stj_desotimizado`](../../estatisticas/m3_dapt/dapt_bert/modelo_stj_desotimizado/experiment_report.json)** | `2026-11-28 06:11:05` | `2026-11-29 22:52:55` | `146.510,45 s` (**`40,70 h`**) | **`40,70 h`** | Host dedicado de treino (GPU local) | `29.794` | `334.428.258` | `1.275,79 MB` |

<br>

##### 1.2 Hiperparâmetros, Vazão, FLOs e Convergência MLM (DAPT)

| Modelo | Batch Efetivo | `lr` / Scheduler | Warmup | Passos (`Ep.`) | Janelas / Textos | Tokens Úteis (Total / por Época) | Vazão Média | VRAM Pico Aloc. | Total FLOs | `eval_loss` Ep. 1 → Ep. 2* | Perplexidade Final |
| :--- | :---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| **`modelo_stj`** | `32 × 2 = 64` | `2,5e-5` (`cosine`) | `1.000` | `43.990` (`2` ép.) | `1.407.677` jan. | `1.364.973.226` (2 ép.; `≤0,721B/ép.`) | **`18.747,54 tok/s`** | `19,774 GiB` | `2,624 × 10^18` | `0,5579 → 0,5133` | **`1,6708`** |
| **`modelo_bert`** | `32 × 2 = 64` | `2,5e-5` (`cosine`) | `1.000` | `45.462` (`2` ép.) | `1.454.774` jan. | `1.410.620.510` (2 ép.; `≤0,745B/ép.`) | **`18.702,45 tok/s`** | `19,730 GiB` | `2,712 × 10^18` | `0,5361 → 0,4940` | **`1,6389`** |
| **`modelo_stj_desotimizado`** | `1 × 16 = 16` | `5,0e-5` (`linear`) | `7.269` | `121.165` (`1` ép.) | `888.301` txt / `1.938.635` pct | `n/d` (não logado) | `13,232 samples/s` | `null` | `1,807 × 10^18` | `0,2531` *(1 ép.)* | `null` |

> [!IMPORTANT]
> **Notas de auditoria do DAPT:**
> 1. **Razão `~4×` de tempo de parede por época (`40,70 h` → `10,11–10,48 h/época`) entre regimes distintos:** a redução de tempo por época reflete o efeito combinado de operar em **regimes experimentais diferentes** (corpus deduplicado `455.953` vs. `888.301` textos brutos, lote efetivo `64` [`32×2`] vs. `16` [`1×16`], vocabulário `67,2k` vs. `29,8k` reduzindo `47.097` janelas frente ao `BERTimbau`, shards `np.memmap` com máscara 4D, host dedicado e cabeça MLM nova vs. hub) — **não constitui ablação isolada da máscara 4D nem equivalência de perda**.
> 2. **Proveniência exata de `eval_loss` nas Épocas 1 e 2 (\*):** o `trainer_state.json` (gravado antes da avaliação final) registra apenas a Época `1,0` (`eval_loss = 0,5579` / `PPL = 1,7470` em `modelo_stj`; `0,5361` / `1,7093` em `modelo_bert`), enquanto a avaliação final ao término da Época `2,0` (`0,5133` / `PPL = 1,6708`, `472,24 s` no passo `43.990`; `0,4940` / `PPL = 1,6389`, `487,24 s` no passo `45.462`) foi registrada separadamente em `relatorio_treino.json` (e propagada a `receita_treino.json` e `experiment_report.json`).
> 3. **Incomparabilidade direta de `eval_loss` do controle:** o `eval_loss = 0,2531` de `modelo_stj_desotimizado` foi medido em `102.033` pacotes tradicionais com *tokenizer* `29,8k`, e `peak_vram_allocated_mb` / `peak_vram_reserved_mb` não foram gravados no arquivo histórico desse controle (`null`).

---

#### 2. TAPT (M4) — Classificação Tipo Fino (`modelo_tapt_stj`)

O *Task-Adaptive Pretraining* (MLM `15%`, `adamw_torch_fused`, `bf16`, `doc_sentences`, estratégia cabeça-cauda, `max_len=512`, `grad_ckpt=True`) adaptou `modelo_stj` (`vocab = 67.212`) especificamente ao corpo estruturado (`secoes.corpo`) das peças jurídicas da taxonomia de classificação, utilizando amostragem balanceada *long-tail* (`50.000` documentos sem sobreposição com validação/teste). Antes da corrida completa na **RTX 5060 Ti (`15,478 GiB`)**, um *smoke* calibrou memória e latência.

##### 2.1 Telemetria TAPT (`workspace_tapt_l40/saida/`)

| Corrida | Início Estimado (UTC) | Término (UTC / mtime) | Duração | GPU | Batch (`accum`) | `lr` (`warmup`) | Janelas | Tokens Úteis | Vazão | VRAM Pico Aloc. | PPL Inicial → Final | `eval_loss` Inicial → Final |
| :--- | :--- | :--- | ---: | :--- | :---: | :--- | ---: | ---: | ---: | ---: | :---: | :---: |
| **[`smoke_5060`](../../estatisticas/m4_tapt/tapt_classificacao/workspace_tapt/saida/smoke_5060/smoke_5060_relatorio.json)** | `2026-12-03 13:13:27` | `2026-12-03 13:14:13` | `45,67 s` | `RTX 5060 Ti` | `8 (×8 = 64)` | `2,5e-5` | `128` (`1` pass) | `~99k` (estim.) | `2.173,9 tok/s` (`1,647 s/step`) | `7,372 GiB` (`47,6%`) | `2,4687` | `—` (ETA proj.: `214,02 min`) |
| **[`modelo_tapt_stj`](../../estatisticas/m4_tapt/tapt_classificacao/workspace_tapt/saida/modelo_tapt_stj/relatorio_treino.json)** | `2026-12-03 13:21:11` | `2026-12-03 14:44:33` | **`5.002,58 s`** (`83,38 min` / `1,39 h`) | `RTX 5060 Ti` | `8 (×8 = 64)` | `1,0e-5` (`148` `cosine`) | `47.538` tr / `2.327` val | `27.950.494` (`13,96M/ép.`) | **`5.587,21 tok/s`** (`3,366 s/step`) | **`9,274 GiB`** (`59,9%`) | **`2,1831 → 1,8857 (ep.1) → 1,9735`** | `0,7808 → 0,6343 (ep.1) → 0,6798` |

<br>

##### 2.2 Dinâmica Auxiliar do TAPT e Pontuação PPL para Currículo

- **Fator real vs. projeção do Smoke:** o smoke projetava `214,02 min` para 2 épocas; na corrida real com *buckets* em sequência contínua, a `RTX 5060 Ti` sustentou **`5.587,21 tok/s`** (`2,57×` acima dos `2.173,9 tok/s` iniciais com sobrecarga de compilação), encerrando as `2` épocas (`1.486` passos) em **`83,38 min`** (`1,39 h`).
- **Artefato final gravado:** `1.422,09 MB` (`model.safetensors`, `372.781.708` parâmetros, `vocab = 67.212`). Nota de telemetria: o `train_loss` agregado reportado pelo `Trainer` (`5,864`) reflete a convenção de soma pré-normalização do acúmulo `8×` do script local, enquanto o **`eval_loss = 0,6798`** (`PPL = 1,9735`) registra a queda real de `-9,60%` na perplexidade de validação em relação ao início (`2,1831`).
- **Pontuação de perplexidade pós-TAPT (`ppl_run.log`):** concluída em **`2026-12-03 21:04:45 -03:00`**, pontuou `121.235` templates MD5 inéditos (completando `121.735` totais) a **`38,1 tpls/s`** (`~53,0 min`) para construir o currículo suave da Classificação.

![Adaptação MLM DAPT e TAPT](figuras_telemetria/02_dapt_e_tapt_dinamica_mlm.png)

---

#### 3. NER (M5) — STJ-IRIS, BERTimbau, Desotimizado e Smokes (`NVIDIA L40`)

Todos os 6 experimentos de NER (`40` rótulos `BIO` + decodificação `Viterbi` em inferência) rodaram em sequência na mesma **`NVIDIA L40` (`44,39 GiB` úteis)** entre **30 de novembro e 1º de dezembro de 2026**, sob idêntico conjunto de treino (`109.007` documentos no Full; `15.000` documentos nos Smokes) e idêntica matriz de hiperparâmetros (`lr_encoder`, `lr_head` `5×`, `bf16`).

##### 3.1 Treinos Completos (`Full`, `3` épocas, `109.007` docs)

| Experimento (`ner/finetune/modelos_treinados/`) | Período (UTC) | Wall Total | Treino Líq. / Eval Val | Passos (`Best Ép.`) | Janelas | Tokens Reais | Vazão Treino | VRAM Aloc. / Res. | Disco (`MB`) | Strict Micro / Macro F1 | F1 Cauda (`Teste`) | Inferência (`ms/doc` / `docs/s`) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: | ---: |
| **[`ner_stjiris`](../../estatisticas/m5_ner/finetune/modelos_treinados/ner_stjiris/resumo_treino_ner.json)** | `11-30 16:50` → `22:02` | **`18.738,78 s`** (`5,21 h`) | `14.749,9 s` / `3.421,4 s` | `31.194` (`2,5`) | `332.550` | `446.314.206` | `30.258,8 tok/s` (`67,64 s/s`) | `21,258` / `43,586 GiB` | `1.425,23` | `0,9499` / `0,9526` | `0,9486` | **`19,18 ms`** (`52,13`) |
| **[`ner_bert`](../../estatisticas/m5_ner/finetune/modelos_treinados/ner_bert/resumo_treino_ner.json)** | `11-30 22:02` → `12-01 03:24` | `19.295,13 s` (`5,36 h`) | `15.236,2 s` / `3.488,3 s` | `32.040` (`2,5`) | `341.589` | `461.559.852` | `30.293,7 tok/s` (`67,26 s/s`) | `21,256` / `43,428 GiB` | `1.424,49` | `0,9497` / **`0,9531`** | `0,9480` | `19,32 ms` (`51,76`) |
| **[`ner_stjiris_desotimizado`](../../estatisticas/m5_ner/finetune/modelos_treinados/ner_stjiris_desotimizado/resumo_treino_ner.json)** | `12-01 03:23` → `09:09` | `20.735,59 s` (`5,76 h`) | `16.440,7 s` / `3.689,2 s` | `34.296` (`2,0`) | `365.700` | `498.888.636` | `30.344,8 tok/s` (`66,73 s/s`) | `20,829` / `43,484 GiB` | `1.272,47` | **`0,9514`** / `0,9528` | **`0,9506`** | `20,62 ms` (`48,49`) |

<br>

##### 3.2 Corridas Smoke (`1` época, `15.000` docs, calibração pré-Full)

| Experimento Smoke | Período (UTC, `2026-11-30`) | Wall Total | Treino Líq. / Eval Val | Passos (`Best`) | Janelas | Tokens Reais | Vazão Treino | VRAM Aloc. / Res. | Strict Micro / Macro F1 | F1 Cauda | Inferência (`ms/doc` / `docs/s`) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: | ---: |
| **[`smoke_stjiris`](../../estatisticas/m5_ner/finetune/modelos_treinados/smoke_stjiris/resumo_treino_ner.json)** | `15:30:36` → `15:54:52` | **`1.456,44 s`** (`24,27 min`) | `687,96 s` / `203,75 s` | `1.407` (`1,0`) | `44.961` | `20.067.625` | `29.169,8 tok/s` | `21,256` / `35,447 GiB` | **`0,8908`** / **`0,8763`** | `0,8951` | **`18,74 ms`** (`53,36`) |
| **[`smoke_bertimbau`](../../estatisticas/m5_ner/finetune/modelos_treinados/smoke_bertimbau/resumo_treino_ner.json)** | `15:54:41` → `16:19:42` | `1.500,92 s` (`25,02 min`) | `712,71 s` / `206,58 s` | `1.447` (`1,0`) | `46.222` | `20.762.767` | `29.132,1 tok/s` | `21,256` / `36,922 GiB` | `0,8866` / `0,8648` | `0,8931` | `19,34 ms` (`51,69`) |
| **[`smoke_stjiris_desotimizado`](../../estatisticas/m5_ner/finetune/modelos_treinados/smoke_stjiris_desotimizado/resumo_treino_ner.json)** | `16:19:22` → `16:45:56` | `1.594,01 s` (`26,57 min`) | `774,30 s` / `215,54 s` | `1.547` (`1,0`) | `49.447` | `22.453.464` | `28.998,4 tok/s` | `20,829` / `36,916 GiB` | `0,8909` / `0,8684` | `0,8979` | `20,26 ms` (`49,36`) |

- **Vantagem do vocabulário `67,2k` no NER:** `ner_stjiris` produziu **`10,54%` menos subwords** que `ner_stjiris_desotimizado` (`446,31M` vs. `498,89M`), reduzindo o tempo total em **`-9,63%`** (`-33,3 min`) e a latência de inferência em **`-6,98%`** (`19,18 ms` vs. `20,62 ms/doc`).

---

#### 4. Segmentação Estrutural (M5) — 3 Estados + Viterbi Monotônico (`NVIDIA L40`)

A trilha de segmentação (`CABECALHO` → `CORPO` → `ASSINATURA`, perda *Transition-Weighted* + decodificação `Viterbi` monotônica de 3 estados) treinou sobre **`199.996` documentos** no regime Full (`3` épocas, `batch=32`, `lr=2e-5`, `bf16` autocast, `SDPA`) e **`15.000` documentos** nos Smokes (`1` época), entre **1º e 2 de dezembro de 2026**.

##### 4.1 Treinos Completos (`Full`, `3` épocas, `199.996` docs)

| Experimento (`segmentacao/finetune/modelos_treinados/`) | Período (UTC) | Duração Total | Passos | Janelas | Tokens Vistos | Vazão Média | VRAM Aloc. / Res. | Disco (`MB`) | Fronteira Corpo / Ass. (`±80 ch`) | IoU Macro / Span F1 | Violações Argmax → Viterbi | Inferência (`docs/s` / `ms/doc`) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: | :---: | ---: |
| **[`seg_stjiris`](../../estatisticas/m5_segmentacao/finetune/modelos_treinados/seg_stjiris/telemetria_completa_treino.json)** | `12-01 17:25` → `23:05` | **`20.396,36 s`** (`5,67 h`) | `37.575` | `400.645` | `492.855.453` | `24.163,9 tok/s` (`29,42 d/s`) | `21,255` / `26,600 GiB` | `1.417,84` | `0,99656` / `1,0000` | `0,99882` / **`0,99363`** | `287` → **`0`** | **`39,24 d/s`** (**`25,48 ms`**) |
| **[`seg_bert`](../../estatisticas/m5_segmentacao/finetune/modelos_treinados/seg_bert/telemetria_completa_treino.json)** | `12-01 23:27` → `12-02 05:19` | `21.094,37 s` (`5,86 h`) | `38.424` | `409.689` | `509.736.534` | `24.164,6 tok/s` (`28,44 d/s`) | `21,253` / `27,039 GiB` | `1.417,13` | `0,99608` / `1,0000` | `0,99880` / `0,99296` | `327` → **`0`** | `38,55 d/s` (`25,94 ms`) |
| **[`seg_stjiris_desotimizado`](../../estatisticas/m5_segmentacao/finetune/modelos_treinados/seg_stjiris_desotimizado/telemetria_completa_treino.json)** | `12-02 05:42` → `11:55` | `22.356,76 s` (`6,21 h`) | `40.437` | `431.111` | `545.113.974` | `24.382,5 tok/s` (`26,84 d/s`) | `20,830` / `29,279 GiB` | `1.271,67` | **`0,99688`** / `1,0000` | **`0,99893`** / `0,99339` | `308` → **`0`** | `35,81 d/s` (`27,93 ms`) |

<br>

##### 4.2 Corridas Smoke (`1` época, `15.000` docs)

| Experimento Smoke | Período (UTC, `2026-12-01`) | Duração Total | Passos | Janelas | Tokens Vistos | Vazão | VRAM Aloc. / Res. | Fronteira Corpo (`±80`) | IoU Macro / Span F1 | Violações Argmax → Viterbi | Inferência (`docs/s` / `ms/doc`) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: | :---: | ---: |
| **[`seg_smoke_stjiris`](../../estatisticas/m5_segmentacao/finetune/modelos_treinados/seg_smoke_stjiris/telemetria_completa_treino.json)** | `16:01:48` → `16:12:48` | **`660,15 s`** (`11,00 min`) | `1.052` | `33.572` | `14.051.014` | `21.284,6 tok/s` | `21,255` / `28,418 GiB` | `0,99076` | `0,99696` / `0,97600` | `1.350` → **`0`** | **`39,24 d/s`** (`25,48 ms`) |
| **[`seg_smoke_bert`](../../estatisticas/m5_segmentacao/finetune/modelos_treinados/seg_smoke_bert/telemetria_completa_treino.json)** | `16:25:13` → `16:38:02` | `769,65 s` (`12,83 min`) | `1.079` | `34.419` | `14.543.944` | `18.896,8 tok/s` | `21,254` / `27,803 GiB` | `0,98956` | `0,99683` / `0,97614` | `1.846` → **`0`** | `38,31 d/s` (`26,10 ms`) |
| **[`seg_smoke_stjiris_desotimizado`](../../estatisticas/m5_segmentacao/finetune/modelos_treinados/seg_smoke_stjiris_desotimizado/telemetria_completa_treino.json)** | `16:51:15` → `17:03:33` | `738,22 s` (`12,30 min`) | `1.138` | `36.312` | `15.619.170` | `21.157,9 tok/s` | `20,827` / `26,748 GiB` | **`0,99148`** | **`0,99720`** / `0,97672` | `1.552` → **`0`** | `35,96 d/s` (`27,81 ms`) |

- **Ganho de eficiência do vocabulário `67,2k` na Segmentação:** `-9,59%` tokens vistos (`492,86M` vs. `545,11M`), `-8,77%` tempo de parede (`5,67 h` vs. `6,21 h`) e `+9,58%` mais velocidade na inferência final (`39,24` vs. `35,81 docs/s`), mantendo **`0` violações monotônicas** via Viterbi (eliminando `287–327` saltos inválidos do `argmax` no Full).

---

#### 5. Classificação Tipo Fino — 60 Classes (M5, `RTX 5060 Ti 16 GB`)

Toda a bateria de Classificação Tipo Fino rodou em **4 de dezembro de 2026** na estação local com **`NVIDIA GeForce RTX 5060 Ti` (`15,478 GiB`)**, combinando **auto-sonda dinâmica de VRAM**, **Length-Grouped Batching** (`97,46%–97,61%` de economia de padding) e **currículo suave guiado pela perplexidade (`PPL`)**. Foram `9` corridas Smoke (`smoke_5060`, `smoke_5060_turbo`, `smoke_xl_duelo_5060`) e `2` corridas Full (`treino_completo_5060`).

##### 5.1 Resumo das Baterias Smoke (`15k` a `80k` docs-passagem)

| Grupo / Modelo | Período (UTC, `2026-12-04`) | Ép. / `b×accum` / `GC` | Docs Proc. | Treino / Wall | Vazão Treino | VRAM Aloc. / Res. | F1-Macro | Acurácia | F1 MD5 Inédito | F1 `>512` |
| :--- | :--- | :---: | ---: | ---: | ---: | ---: | :---: | :---: | :---: | :---: |
| `smoke_5060` — `stjiris_tapt` | `10:05:42` → `10:12:38` | `1` / `8×8` / `Sim` | `15.000` | `397,96 s` / `415,87 s` | `37,69 d/s` | `6,663` / `7,055 GiB` | **`0,3983`** | **`0,6023`** | **`0,3453`** | **`0,4102`** |
| `smoke_5060` — `stjiris_dapt` | `10:12:43` → `10:19:40` | `1` / `8×8` / `Sim` | `15.000` | `398,29 s` / `416,22 s` | `37,66 d/s` | `6,663` / `7,055 GiB` | `0,3920` | `0,5943` | `0,3427` | `0,3788` |
| `smoke_5060` — `stjiris_desotimizado` | `10:19:45` → `10:27:09` | `1` / `8×8` / `Sim` | `15.000` | `406,28 s` / `444,03 s` | `36,92 d/s` | `6,092` / `6,352 GiB` | `0,3479` | `0,5783` | `0,2912` | `0,3310` |
| `smoke_5060` — `bertimbau_dapt` | `10:27:14` → `10:34:39` | `1` / `8×8` / `Sim` | `15.000` | `408,26 s` / `445,58 s` | `36,74 d/s` | `6,660` / `7,055 GiB` | `0,3778` | `0,5863` | `0,3224` | `0,3651` |
| `smoke_5060_turbo` — `stjiris_tapt` | `10:37:37` → `10:46:11` | `1` / `16×4` / `Não` | `15.000` | `465,09 s` / `513,49 s` | `32,25 d/s` | `13,420` / `15,268 GiB` | `0,3711` | `0,5913` | `0,3298` | `0,3689` |
| `smoke_xl_duelo` — `stjiris_tapt` | `10:55:54` → `11:22:03` | `2` / `16×4` / `Não` | `80.000` | `1.526,77 s` / `1.569,03 s` | `52,40 d/s` | `14,441` / `14,793 GiB` | `0,7137` | `0,7628` | `0,6547` | `0,5725` |
| `smoke_xl_duelo` — `stjiris_desotimizado` | `11:22:08` → `11:49:06` | `2` / `16×4` / `Não` | `80.000` | `1.575,09 s` / `1.618,36 s` | `50,79 d/s` | `13,870` / `14,213 GiB` | **`0,7206`** | **`0,7705`** | **`0,6744`** | `0,5522` |
| `smoke_xl_duelo` — `stjiris_dapt` | `11:58:10` → `12:24:18` | `2` / `16×4` / `Não` | `80.000` | `1.526,36 s` / `1.568,70 s` | **`52,41 d/s`** | `14,441` / `14,793 GiB` | `0,7163` | `0,7663` | `0,6599` | `0,5743` |
| `smoke_xl_duelo` — `bertimbau_dapt` | `12:24:24` → `12:50:52` | `2` / `16×4` / `Não` | `80.000` | `1.545,54 s` / `1.588,20 s` | `51,76 d/s` | `14,439` / `14,818 GiB` | `0,7114` | `0,7632` | `0,6679` | **`0,5772`** |

<br>

##### 5.2 Treino Completo (`treino_completo_5060`, `198.755` docs únicos/época, teste `n = 24.851`)

| Modelo Final | Período (UTC, `2026-12-04`) | Ép. | `b×accum` / `GC` | Docs Proc. | Tokens Úteis | Treino / Wall | Vazão Treino | VRAM Aloc. / Res. | F1-Macro | Acurácia / Weighted | F1 MD5 Inédito | F1 `>512` (Tr.) | ECE | Latência `p50` (`Eval docs/s`) |
| :--- | :--- | :---: | :---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: | :---: | :---: | :---: | ---: |
| **[`stjiris_tapt`](../../estatisticas/m5_classificacao/tipo_fino/treino_completo_5060/stjiris_tapt/relatorio_experimento.json)** | `13:09:19` → `17:20:30` | **`4`** | `16×4` / `Não` | `795.020` | `211.128.908` | `14.932,2 s` / **`15.071,5 s`** (`4,19 h`) | **`53,24 d/s`** (`14,14k tok/s`) | `14,441` / `14,814 GiB` (`93,3%`) | **`0,8115`** | **`0,8409`** / **`0,8396`** | **`0,7213`** | **`0,7004`** | `0,0327` | `13,08 ms` (**`196,50 d/s`**) |
| **[`stjiris_desotimizado`](../../estatisticas/m5_classificacao/tipo_fino/treino_completo_5060/stjiris_desotimizado/relatorio_experimento.json)** | `20:06:52` → `23:21:40` | `3` | `16×4` / `Não` | `596.265` | `165.171.804` | `11.543,7 s` / `11.688,6 s` (`3,25 h`) | `51,65 d/s` (`14,31k tok/s`) | `13,870` / `14,229 GiB` (`89,6%`) | `0,8051` | `0,8350` / `0,8337` | `0,7171` | `0,6489` | **`0,0294`** | `13,07 ms` (`188,52 d/s`) |

- **Sonda VRAM & Curvas:** sem precisar de *gradient checkpointing*, a `RTX 5060 Ti` (`15,478 GiB`) operou a **`93,3%`** da VRAM física com `batch=16` (`14,441 GiB` alocados, economizando `97,59%` de padding). O modelo campeão `stjiris_tapt` abriu **`+5,15 pp`** de vantagem (`0,7004` vs. `0,6489`) justamente nos documentos longos truncados (`>512` tokens), onde a menor fragmentação em subwords por termo jurídico (mantendo taxa de `[UNK]` em `0,298%` no teste) preserva muito mais contexto útil antes do corte.

![Hardware VRAM Encoders vs Qwen3.5](figuras_telemetria/03_mapa_hardware_vram_bert_vs_qwen.png)

![Convergencia dos 4 Micro-Modelos](figuras_telemetria/04_curvas_convergencia_4_micro_modelos.png)

![Eficiencia Vocabular e Calibracao Smoke-Full](figuras_telemetria/05_eficiencia_vocabular_e_escala_smoke_full.png)

---

#### 6. Resumo Abstrativo (`M5`) — Arquitetura Distinta: `Qwen3.5-4B` / `maritaca-ai/S5-nano`

> [!IMPORTANT]
> **Por que o Resumo se destaca de todos os demais experimentos do TCC:**
> Enquanto `DAPT`, `TAPT`, `NER`, `Segmentação` e `Classificação` utilizam **encoders BERT-large puramente bidirecionais (`333M–373M` parâmetros)** treinados em **Full Fine-Tuning**, a trilha de Resumo Abstrativo emprega um **Decoder Causal Híbrido `Qwen3.5ForCausalLM` (`maritaca-ai/S5-nano`, `4.205.751.296` parâmetros)** composto por **`24` camadas lineares `Gated DeltaNet` + `8` camadas `Full Attention`** (`full_attention_interval = 4`, vocabulário `248.320`, janela `4.096` tokens usada em treino sobre contexto máximo de `262k`). Para viabilizar destilação *black-box* (`DeepSeek → S5-nano`) em GPU única **`NVIDIA L40S` (`44,39 GiB`)**, o treino operou em **PEFT LoRA BF16 (`r=32`, `alpha=64`, `dropout=0,05`)** em **`248` projeções lineares (`64.929.792` parâmetros treináveis = `1,54%`)**, mantendo parâmetros de visão em CPU (`0` usados) e `tie_word_embeddings=true`.

##### 6.1 Corridas de Treinamento (`NVIDIA L40S`, host `pje-s5nano`)

| Corrida (`resumo/finetune/`) | `n_train` / `n_val` | `batch × accum` | `GC` | Passos | Duração | Vazão (`samples/s`) | VRAM Aloc. / Reservada (`%` L40S) | Total FLOs | `eval_loss` Final | `ROUGE-1 / 2 / L` (Val) | Score / Disp. Acc | Status |
| :--- | :---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: | :---: | :--- |
| **[`res_03_smoke_s5_lora`](../../estatisticas/m5_resumo/destilacao/finetune/res_03_smoke_s5_lora/relatorio_treino.json)** | `1.000` / `200` | `2 × 16 = 32` | `Não` | `32` | `7.200,79 s` (`120,01 min`) | `0,139` | `23,710` / `36,385 GiB` (`53,4%`) | `6,634 × 10^16` | `0,2898` | `0,7398 / 0,5777 / 0,6495` | `0,7435` / `89,47%` | Concluído |
| **`res_03_smoke_fast_b4`** | `1.000` / `200` | `4 × 8 = 32` | `Não` | `0` | `—` | `—` | `> 44,39 GiB` (OOM) | `—` | `—` | `—` | `—` | **OOM pré-step 1** |
| **[`res_03_smoke_fast_b4_gc`](../../estatisticas/m5_resumo/destilacao/finetune/res_03_smoke_fast_b4_gc/relatorio_treino.json)** | `1.000` / `200` | `4 × 8 = 32` | **`Sim`** | `32` | `2.416,34 s` (**`40,27 min`**) | `0,414` (**`2,98×`**) | `38,216` / `42,318 GiB` (`86,1%`) | `8,376 × 10^16` | `0,2866` | `0,7512 / 0,5899 / 0,6633` | `0,7532` / `89,47%` | Concluído |
| **[`res_03_s5_lora_bf16_30k`](../../estatisticas/m5_resumo/destilacao/finetune/res_03_s5_lora_bf16_30k/relatorio_treino.json)** | **`30.000`** / `1.000` | `4 × 8 = 32` | **`Sim`** | **`938`** (`1` ép.) | **`58.631,83 s`** (**`16,29 h`**) | **`0,512`** | **`38,316` / `43,854 GiB`** (`86,3%`) | **`2,501 × 10^18`** | **`0,2134`** | **`0,7609 / 0,6141 / 0,6818`** | **`0,7696`** / `90,07%` | **Campeão 30k** |

- **Economia empírica via calibração de smoke:** sem a troca para `batch=4 + Gradient Checkpointing` validada no smoke `b4_gc`, o mesmo treino `30k` escalado do regime `b=2` teria exigido **`~60,01 h`** (`7.200,8 s × 30`). O ajuste economizou **`~43,7 horas` de `L40S`** mantendo **idêntico lote efetivo (`32`)**.
- **Cronologia de sincronização e pós-processamento (05–06/12/2026):** os diretórios de treino remoto no `pje-s5nano` foram sincronizados ao repositório local até `2026-12-05 21:16 UTC` (`18:16` local), seguidos na mesma noite pela **fusão do adaptador** (`2026-12-05 23:23 UTC`), conversão para **`GGUF BF16`** (`2026-12-06 00:50 UTC`) e quantização final **`GGUF Q4_K_M`** (`2026-12-06 01:04 UTC`).

<br>

##### 6.2 Pipeline Pós-Treino (Fusão + Quantização GGUF) e Telemetria de Inferência (`n = 2.500`)

| Artefato / Avaliação Pós-Treino | Formato / Regime | Timestamp (`UTC`) | Tamanho Exato (`Bytes` / `GiB`) | Duração Eval (`n=2.500`) | Vazão / Latência (`p50` / `p90`) | VRAM Pico Eval | Qualidade (`ROUGE-L` / `Disp. Acc`) |
| :--- | :--- | :---: | ---: | ---: | ---: | ---: | :---: |
| **`melhor_adaptador`** (`r=32`) | LoRA `safetensors` (`1,54%`) | `2026-12-05 21:16` | `259.787.008 B` (`0,242 GiB`) | `—` | `—` | `—` | `—` |
| **[`res_03_s5_fundido_bf16`](../../estatisticas/m5_resumo/destilacao/finetune/res_03_s5_fundido_bf16/relatorio_fusao.json)** | Modelo fundido `BF16` (`4,21B`) | `2026-12-05 23:23` | `8.411.558.400 B` (**`7,834 GiB`**) | `—` | `—` | `—` | Idêntica ao adaptador (`tie_emb=true`) |
| **`s5-nano-pje-resumo-bf16.gguf`** | `GGUF` `BF16` (`llama.cpp`) | `2026-12-06 00:50` | `8.424.390.656 B` (`7,846 GiB`) | `—` | `—` | `—` | `—` |
| **`s5-nano-pje-resumo-Q4_K_M.gguf`** | `GGUF` `4-bit` (`Q4_K_M`) | `2026-12-06 01:04` | `2.741.241.856 B` (**`2,553 GiB`**) | `—` | Compressão **`3,073×`** (`32,54%` do BF16) | `—` | Benchmark `N=2.500` medido em BF16; `Q4_K_M` validado em produção M6 (`44.298` docs, `0` vazios, `0,86%` sem pontuação terminal) |
| **Eval `s5_zeroshot`** ([`comparativo.json`](../../estatisticas/m5_resumo/destilacao/finetune/comparativo_final/comparativo.json)) | Baseline zero-shot `BF16` | `2026-12-05` | `~7,83 GiB` | `2.703,04 s` (`45,1 min`) | `120,68 tok/s` / `0,92 d/s` (`p50=1.070,9 ms`) | `16,49 GiB` (`18,78 res.`) | `0,4410` / `42,31%` |
| **Eval `s5_lora_30k`** ([`comparativo.json`](../../estatisticas/m5_resumo/destilacao/finetune/comparativo_final/comparativo.json)) | Fine-tuned LoRA `30k` `BF16` | `2026-12-05` | `7,83 + 0,24 GiB` | `3.989,83 s` (`66,5 min`) | `62,94 tok/s` / `0,63 d/s` (`p50=1.656,3 ms`) | `22,48 GiB` (`43,85 res.`) | **`0,6866`** / **`89,54%`** |

---

#### 7. Quadro Consolidado dos 4 Campeões para Orquestração e Deploy (`M6`)

A síntese abaixo compara lado a lado os **4 micro-modelos selecionados para o pipeline integrado `M6`**, demonstrando que a pegada consolidada **em disco** do stack (`3` Encoders `STJ-IRIS` carregados em GPU local `< 3 GB` FP16 + `1` Decoder `Qwen3.5-4B` quantizado em `GGUF Q4_K_M` servido via HTTP) totaliza apenas **`6,72 GiB`** (não representando VRAM unificada de treino):

| Estágio do Pipeline M6 | Artefato Campeão | Arquitetura / Vocabulário | Parâmetros Totais (`Treináveis`) | Tamanho Final em Disco | Tempo de Treino Full | VRAM Pico no Treino | Métrica-Chave (Teste) | Latência / Vazão em Produção |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | :--- | ---: |
| **1. Segmentação** | `seg_stjiris` | `BERT-large` + Cabeça 3-Estados + `Viterbi` (`67,2k`) | `~371,7M` (`100%`) | `1.417,84 MB` (`1,38 GiB`) | `5,67 h` (`L40`) | `21,26 GiB` | IoU `0,9988` \| Span F1 `0,9936` \| **`0` viol.** | `25,48 ms/doc` (`39,24 d/s`) |
| **2. NER** | `ner_stjiris` | `BERT-large` + `Linear(40)` + `Viterbi` (`67,2k`) | `371.703.848` (`100%`) | `1.425,23 MB` (`1,39 GiB`) | `5,21 h` (`L40`) | `21,26 GiB` | Strict Micro-F1 `0,9499` \| F1 Cauda `0,9486` | `19,18 ms/doc` (`52,13 d/s`) |
| **3. Classificação** | `cls_stjiris_tapt` | `BERT-large` (`TAPT 2 ép.`) + Cabeça `60` cl. (`67,2k`) | `372.773.948` (`100%`) | `1.422,06 MB` (`1,39 GiB`) | `4,19 h` (`5060 Ti`) | `14,44 GiB` | F1-Macro `0,8115` \| Acc `0,8409` \| `>512`: `0,7004` | `13,08 ms/doc` (`196,50 d/s`) |
| **4. Resumo Abstrativo** | `s5-nano-pje-resumo-Q4_K_M.gguf` | `Qwen3.5-4B` (`24 DeltaNet + 8 Attn`, `248,3k`) | `4.205.751.296` (`LoRA 1,54%`) | **`2.614,25 MB` (`2,55 GiB`)** | `16,29 h` (`L40S`) | `38,32 GiB` | ROUGE-L **`0,6866`** \| Disp. Acc **`89,54%`** \| Anc. `98,41%` (`98,97%` global)* | `1.656,33 ms/doc` (`0,63 d/s` BF16)* |
| **TOTAL STACK M6** | **4 Modelos Especializados** | **3 Encoders + 1 Decoder Híbrido** | **`~5,32B` totais** | **`6,72 GiB`** | **`31,36 h`** *(corridas campeãs)* | `—` | **Pipeline Completo PJe-TRF3** | `~58 ms` encoders + `1,66 s` resumo |

> [!NOTE]
> \*Tanto a avaliação pareada de qualidade (`N = 2.500`: `ROUGE-L = 0,6866`, `Disp. Acc = 89,54%`, ancoragem numérica `98,41%` nos documentos com números / `98,97%` global) quanto a latência `p50 = 1.656,33 ms/doc` foram medidas no modelo fundido em precisão **`BF16`** na `L40S` (`HF Transformers`), enquanto o artefato `GGUF Q4_K_M` (`2,55 GiB`) é servido via servidor HTTP (`llama.cpp`/Ollama). No lote operacional M6 (`44.298` docs), `Q4_K_M` produziu `0` resumos vazios, `0` vazamentos `<think>` e `383` (`0,86%`) resumos sem pontuação final, restando a reavaliação pareada `N = 2.500` em `Q4_K_M` como verificação complementar.

![Pegada em Disco e Latencia de Producao M6](figuras_telemetria/06_pegada_artefatos_latencia_deploy_m6.png)

---

##### Fontes Primárias Auditadas

- **DAPT (`M3`):** [`modelo_stj/experiment_report.json`](../../estatisticas/m3_dapt/dapt_bert/modelo_stj/experiment_report.json) · [`modelo_bert/experiment_report.json`](../../estatisticas/m3_dapt/dapt_bert/modelo_bert/experiment_report.json) · [`modelo_stj_desotimizado/experiment_report.json`](../../estatisticas/m3_dapt/dapt_bert/modelo_stj_desotimizado/experiment_report.json)
- **TAPT (`M4`):** [`modelo_tapt_stj/relatorio_treino.json`](../../estatisticas/m4_tapt/tapt_classificacao/workspace_tapt/saida/modelo_tapt_stj/relatorio_treino.json) · [`smoke_5060_relatorio.json`](../../estatisticas/m4_tapt/tapt_classificacao/workspace_tapt/saida/smoke_5060/smoke_5060_relatorio.json) · `ppl_run.log`
- **NER (`M5`):** [`ner_stjiris/resumo_treino_ner.json`](../../estatisticas/m5_ner/finetune/modelos_treinados/ner_stjiris/resumo_treino_ner.json) · [`ner_bert/resumo_treino_ner.json`](../../estatisticas/m5_ner/finetune/modelos_treinados/ner_bert/resumo_treino_ner.json) · [`ner_stjiris_desotimizado/resumo_treino_ner.json`](../../estatisticas/m5_ner/finetune/modelos_treinados/ner_stjiris_desotimizado/resumo_treino_ner.json)
- **Segmentação (`M5`):** [`seg_stjiris/telemetria_completa_treino.json`](../../estatisticas/m5_segmentacao/finetune/modelos_treinados/seg_stjiris/telemetria_completa_treino.json) · [`seg_bert/telemetria_completa_treino.json`](../../estatisticas/m5_segmentacao/finetune/modelos_treinados/seg_bert/telemetria_completa_treino.json) · [`seg_stjiris_desotimizado/telemetria_completa_treino.json`](../../estatisticas/m5_segmentacao/finetune/modelos_treinados/seg_stjiris_desotimizado/telemetria_completa_treino.json)
- **Classificação (`M5`):** [`stjiris_tapt/relatorio_experimento.json`](../../estatisticas/m5_classificacao/tipo_fino/treino_completo_5060/stjiris_tapt/relatorio_experimento.json) · [`stjiris_desotimizado/relatorio_experimento.json`](../../estatisticas/m5_classificacao/tipo_fino/treino_completo_5060/stjiris_desotimizado/relatorio_experimento.json) · [`comparativo_modelos.json`](../../estatisticas/m5_classificacao/tipo_fino/treino_completo_5060/comparativo_modelos.json)
- **Resumo Qwen3.5 / S5-nano (`M5`):** [`res_03_s5_lora_bf16_30k/relatorio_treino.json`](../../estatisticas/m5_resumo/destilacao/finetune/res_03_s5_lora_bf16_30k/relatorio_treino.json) · [`res_03_smoke_fast_b4_gc/relatorio_treino.json`](../../estatisticas/m5_resumo/destilacao/finetune/res_03_smoke_fast_b4_gc/relatorio_treino.json) · [`res_03_smoke_s5_lora/relatorio_treino.json`](../../estatisticas/m5_resumo/destilacao/finetune/res_03_smoke_s5_lora/relatorio_treino.json) · [`comparativo_final/comparativo.json`](../../estatisticas/m5_resumo/destilacao/finetune/comparativo_final/comparativo.json) · [`relatorio_fusao.json`](../../estatisticas/m5_resumo/destilacao/finetune/res_03_s5_fundido_bf16/relatorio_fusao.json)
- **Notebook Colab:** [`telemetria_geral.ipynb`](notebooks/telemetria_geral.ipynb)

---

> **Documento original:** [`links_download_cadernos.md`](links_download_cadernos.md)

### Links de Download — Modelos, Massas e Cadernos Google Colab (TCC PJe-TRF3)

Os mesmos 19 arquivos, com nome de uso e célula de download, estão no caderno [`indice_materiais_colab.ipynb`](notebooks/indice_materiais_colab.ipynb).

Esta página centraliza todos os **19 artefatos hospedados no Google Drive** do projeto — organizados em **Modelos Treinados**, **Massa Processada (`40k`)**, **Cadernos de Inferência/Teste ao Vivo** e **Cadernos de Análises & Telemetria** — junto aos respectivos atalhos diretos para abrir no Google Colab e aos espelhos locais no repositório.

- **Índice principal da entrega final:** [`00_indice.md`](00_indice.md)
- **Estatísticas e telemetria consolidada:** [`estatisticas_treino.md`](estatisticas_treino.md)
- **Base metodológica unificada:** [`referencias_tecnicas.md`](referencias_tecnicas.md)

---

#### 1. Modelos Treinados (Checkpoints, Fundação DAPT e GGUF)

| Artefato | Papel no Pipeline | Descrição Técnica | ID no Google Drive | Link de Download (Google Drive) |
| :--- | :--- | :--- | :--- | :--- |
| **`s5-nano` Quantizado (`Q4_K_M`)** | **M5 / M6 — Resumo (Produção)** | `Qwen3.5-4B` / `maritaca-ai/S5-nano` (`LoRA 30k`) fundido e quantizado em `GGUF 4-bit` (`2,55 GiB`) para Ollama / `llama.cpp` | `1YKyjlhbsr8ZV1oBH9dkkSrfl2h7sZniY` | [Download Google Drive](https://drive.google.com/file/d/1YKyjlhbsr8ZV1oBH9dkkSrfl2h7sZniY/view?usp=drive_link) |
| **`s5-nano` Expandido (Fundido `BF16`)** | **M5 — Resumo (Pesos Densos)** | Modelo `S5-nano` (`4,21B` parâmetros) após fusão algébrica do adaptador LoRA `30k` em `BF16` (`7,83 GiB`, `tie_word_embeddings=true`) | `1JFQpV-goAvDj1hfYY_o4put-XoneGJ_9` | [Download Google Drive](https://drive.google.com/file/d/1JFQpV-goAvDj1hfYY_o4put-XoneGJ_9/view?usp=drive_link) |
| **Modelo NER (`ner_stjiris`)** | **M5 — Extração de Entidades** | `STJ-IRIS Large` (`67,2k` vocab) ajustado em `40` rótulos `BIOES` com decodificação restrita de Viterbi | `1OXY7xs917yEc--20MkmPJ8NQlXtQ1rf9` | [Download Google Drive](https://drive.google.com/file/d/1OXY7xs917yEc--20MkmPJ8NQlXtQ1rf9/view?usp=drive_link) |
| **Modelo Segmentação (`seg_stjiris`)** | **M5 — Segmentação Estrutural** | `STJ-IRIS Large` (`67,2k` vocab) em `3` estados monotônicos (`CABECALHO` / `CORPO` / `ASSINATURA`) + Viterbi $O(T)$ | `1HgVmd9FQWyPAWJ_1iTxkr2WJpMh2ZLzx` | [Download Google Drive](https://drive.google.com/file/d/1HgVmd9FQWyPAWJ_1iTxkr2WJpMh2ZLzx/view?usp=drive_link) |
| **Modelo Classificador (`stjiris_tapt`)** | **M5 — Classificação Tipo Fino** | `STJ-IRIS Large` pós-TAPT (`67,2k` vocab) com cabeça linear de `60` classes finas e truncamento Cabeça+Cauda | `12oZsJf1y9jApeVyqm1wAn08bnnlE9UA-` | [Download Google Drive](https://drive.google.com/file/d/12oZsJf1y9jApeVyqm1wAn08bnnlE9UA-/view?usp=drive_link) |
| **Modelo `STJ-IRIS` Apenas DAPT (`modelo_stj`)** | **M3 — Fundação Compartilhada** | Checkpoint fundação pós-DAPT (`2` épocas MLM, `1,36B` tokens úteis, `67.212` tokens) sem fine-tuning de tarefa | `1ssGqeQzeLX2Yl2kjMVU2Wl6DRuik6cSE` | [Download Google Drive](https://drive.google.com/file/d/1ssGqeQzeLX2Yl2kjMVU2Wl6DRuik6cSE/view?usp=drive_link) |

---

#### 2. Massa Processada pelo Pipeline Completo (`40k`)

| Artefato | Conteúdo e Origem | ID no Google Drive | Link de Download (Google Drive) |
| :--- | :--- | :--- | :--- |
| **Massa `40k` Pipeline Completo** | Saída integral de **`40.000` documentos** processados ponta a ponta pelos 4 modelos em cadeia (`NER` $\to$ `Segmentação` $\to$ `Classificação` $\to$ `Resumo`) | `11trfCt3MpNHdo6tBMMkmHdwa0N5Mogkg` | [Download Google Drive](https://drive.google.com/file/d/11trfCt3MpNHdo6tBMMkmHdwa0N5Mogkg/view?usp=drive_link) |

---

#### 3. Cadernos Google Colab — Inferência, Pipeline Integrado e Teste ao Vivo

| Caderno | Escopo Funcional | ID no Google Drive | Google Drive | Abrir no Colab | Cópia Local no Repositório |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`pipeline_completo_4_modelos_colab`** | Orquestração ponta a ponta dos **4 modelos** (`NER` $\to$ `Seg` $\to$ `Cls` $\to$ `Resumo`), processamento em lote com retomada e UI Gradio unificada | `1CkrDMFSKu6BdYCWyLOTjVDSYTMZBv9LG` | [Drive](https://drive.google.com/file/d/1CkrDMFSKu6BdYCWyLOTjVDSYTMZBv9LG/view?usp=drive_link) | [Colab](https://colab.research.google.com/drive/1CkrDMFSKu6BdYCWyLOTjVDSYTMZBv9LG) | [`pipeline_completo_4_modelos_colab.ipynb`](../../experimentos/m6_orquestracao/pipeline/workspace/novos_experimentos/pipeline_completo/pipeline_completo_4_modelos_colab.ipynb) |
| **`testa_ner`** | Teste isolado de **NER** (`ner_stjiris` `BIOES` + Viterbi), inspeção nas amostras JSONL (`exemplo.jsonl` / `exemplo_completo.jsonl`) e UI Gradio | `1eKuG6EucD-aysZrxsvsBt4U05dde6SqK` | [Drive](https://drive.google.com/file/d/1eKuG6EucD-aysZrxsvsBt4U05dde6SqK/view?usp=drive_link) | [Colab](https://colab.research.google.com/drive/1eKuG6EucD-aysZrxsvsBt4U05dde6SqK) | [`notebooks/testa_ner.ipynb`](notebooks/testa_ner.ipynb) |
| **`testa_segmentacao`** | Teste isolado de **Segmentação** (`seg_stjiris` 3 estados + Viterbi monotônico $O(T)$), amostra `amostra_ner_750.jsonl` e UI Gradio | `1y9FwBCCnQlwk--SAS9dYe4nERMPJ7g_A` | [Drive](https://drive.google.com/file/d/1y9FwBCCnQlwk--SAS9dYe4nERMPJ7g_A/view?usp=drive_link) | [Colab](https://colab.research.google.com/drive/1y9FwBCCnQlwk--SAS9dYe4nERMPJ7g_A) | [`notebooks/testa_segmentacao.ipynb`](notebooks/testa_segmentacao.ipynb) |
| **`teste_classificador`** | Teste isolado de **Classificação Tipo Fino** (`60` classes `stjiris_tapt`, truncamento Cabeça+Cauda Top-K) e UI Gradio | `1D1K_k1FKlU_gQ5XKRXXyxlmizL23LKQK` | [Drive](https://drive.google.com/file/d/1D1K_k1FKlU_gQ5XKRXXyxlmizL23LKQK/view?usp=drive_link) | [Colab](https://colab.research.google.com/drive/1D1K_k1FKlU_gQ5XKRXXyxlmizL23LKQK) | [`notebooks/teste_classificador.ipynb`](notebooks/teste_classificador.ipynb) |
| **`testa_resumo`** | Teste isolado de **Resumo Abstrativo** (`S5-nano` `GGUF Q4_K_M` via servidor Ollama no Colab), truncamento `35%/65%` e UI Gradio | `17Mgocpv2s8Er7JJHwhSoWcXNOmWM68Kc` | [Drive](https://drive.google.com/file/d/17Mgocpv2s8Er7JJHwhSoWcXNOmWM68Kc/view?usp=drive_link) | [Colab](https://colab.research.google.com/drive/17Mgocpv2s8Er7JJHwhSoWcXNOmWM68Kc) | [`notebooks/testa_resumo.ipynb`](notebooks/testa_resumo.ipynb) |

---

#### 4. Cadernos Google Colab — Análises Quantitativas, Gráficos e Telemetria

| Caderno | Escopo Analítico | ID no Google Drive | Google Drive | Abrir no Colab | Cópia Local no Repositório |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`telemetria_geral`** | Consolidação global de hardware, tempos, VRAM, curvas de convergência e deploy (`DAPT` $\to$ `TAPT` $\to$ `NER` $\to$ `Seg` $\to$ `Cls` $\to$ `Resumo Qwen3.5`) | `1nM2UXwnAkjugWzdiLtEEcvyq_U8pUk0m` | [Drive](https://drive.google.com/file/d/1nM2UXwnAkjugWzdiLtEEcvyq_U8pUk0m/view?usp=drive_link) | [Colab](https://colab.research.google.com/drive/1nM2UXwnAkjugWzdiLtEEcvyq_U8pUk0m) | [`notebooks/telemetria_geral.ipynb`](notebooks/telemetria_geral.ipynb) |
| **`analise_ner_finetune_colab`** | Análise profunda do NER supervisionado (`ner_stjiris`, `ner_bert`, `desotimizado`, smokes, box plots e ablações zero-shot `NER-10`/`NER-11`) | `1-dah41IGV6AaRBwUR6eef2LDfLovV9Ec` | [Drive](https://drive.google.com/file/d/1-dah41IGV6AaRBwUR6eef2LDfLovV9Ec/view?usp=drive_link) | [Colab](https://colab.research.google.com/drive/1-dah41IGV6AaRBwUR6eef2LDfLovV9Ec) | [`notebooks/analise_ner_finetune_colab.ipynb`](notebooks/analise_ner_finetune_colab.ipynb) |
| **`analise_segmentacao_finetune_colab`** | Análise profunda da Segmentação (`Viterbi` $0\to 1\to 2$, reacerto de buckets `v1 -> v2`, IoU e ablações `seg_stjiris` vs. controles) | `1ItyLWO13uJKoCXLj7UB1KBGS60JlrJ7c` | [Drive](https://drive.google.com/file/d/1ItyLWO13uJKoCXLj7UB1KBGS60JlrJ7c/view?usp=drive_link) | [Colab](https://colab.research.google.com/drive/1ItyLWO13uJKoCXLj7UB1KBGS60JlrJ7c) | [`notebooks/analise_segmentacao_finetune_colab.ipynb`](notebooks/analise_segmentacao_finetune_colab.ipynb) |
| **`analise_classificacao_finetune_colab`** | Análise profunda da Classificação (`RTX 5060 Ti`, `121,7k` PPL templates, currículo `Q1..Q4`, *Logit Adjustment* $\tau^*$ e ganho em `>512`) | `1V2pCQFkmfpaF2jMF4RPaOzMvTlkXNVXo` | [Drive](https://drive.google.com/file/d/1V2pCQFkmfpaF2jMF4RPaOzMvTlkXNVXo/view?usp=drive_link) | [Colab](https://colab.research.google.com/drive/1V2pCQFkmfpaF2jMF4RPaOzMvTlkXNVXo) | [`notebooks/analise_classificacao_finetune_colab.ipynb`](notebooks/analise_classificacao_finetune_colab.ipynb) |
| **`analise_resumo_finetune_colab`** | Análise profunda da destilação *black-box* (`DeepSeek -> S5-nano` LoRA `30k`), fusão `BF16`, quantização `GGUF Q4_K_M` e bootstrap `2.500` docs | `1BtNbUWzETXJ7zJdouKqOqMeHRtIDA0WU` | [Drive](https://drive.google.com/file/d/1BtNbUWzETXJ7zJdouKqOqMeHRtIDA0WU/view?usp=drive_link) | [Colab](https://colab.research.google.com/drive/1BtNbUWzETXJ7zJdouKqOqMeHRtIDA0WU) | [`notebooks/analise_resumo_finetune_colab.ipynb`](notebooks/analise_resumo_finetune_colab.ipynb) |
| **`comparacao_buckets`** | Auditoria de invariância `TVD`, distribuição por tipo e progressão de dificuldade entre *shards* (`M2`) | `1G7KjLwtIp7WdiwQ3cwgYBZ6tod9BLPdu` | [Drive](https://drive.google.com/file/d/1G7KjLwtIp7WdiwQ3cwgYBZ6tod9BLPdu/view?usp=drive_link) | [Colab](https://colab.research.google.com/drive/1G7KjLwtIp7WdiwQ3cwgYBZ6tod9BLPdu) | [`tratamento_dados/comparacao_buckets.ipynb`](tratamento_dados/comparacao_buckets.ipynb) |
| **`comparacao_massas`** | Comparativo estatístico entre massas brutas, deduplicação `Drain + TF-IDF` e subamostras fiéis (`M2`) | `17yMuCWCx_3tt-1ouwNrICLgwO8KFaIXE` | [Drive](https://drive.google.com/file/d/17yMuCWCx_3tt-1ouwNrICLgwO8KFaIXE/view?usp=drive_link) | [Colab](https://colab.research.google.com/drive/17yMuCWCx_3tt-1ouwNrICLgwO8KFaIXE) | [`tratamento_dados/comparacao_massas.ipynb`](tratamento_dados/comparacao_massas.ipynb) |

---

#### 5. Como Baixar Qualquer Artefato via CLI (`gdown`)

Em terminal Linux ou célula do Google Colab, basta informar o ID listado nas tabelas acima:

```bash
pip install -q gdown

# Exemplo: baixar o modelo quantizado s5-nano (Q4_K_M)
gdown --id 1YKyjlhbsr8ZV1oBH9dkkSrfl2h7sZniY -O s5-nano-pje-resumo-Q4_K_M.gguf

# Exemplo: baixar o checkpoint NER (ner_stjiris)
gdown --id 1OXY7xs917yEc--20MkmPJ8NQlXtQ1rf9

# Exemplo: baixar a massa 40k processada pelo pipeline completo
gdown --id 11trfCt3MpNHdo6tBMMkmHdwa0N5Mogkg
```

---
