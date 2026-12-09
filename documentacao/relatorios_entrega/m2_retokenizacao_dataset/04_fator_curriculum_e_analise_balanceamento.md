# M2 — Desdobramento 4: Fator de Curriculum e Análise de Balanceamento

Este documento apresenta de forma **isolada, matemática e aplicada** o mecanismo composto que governa tanto o **balanceamento e a ordenação curricular dos *buckets*** ([`_motor_buckets_dataset.py`](../../../experimentos/m2_dataset/dataset_creator/workspace/novos_experimentos/base_comum/dataset_creator/_motor_buckets_dataset.py)) quanto os **redutores fiéis de escala** ([`subamostrar_massa_fiel.py`](../../../experimentos/m2_dataset/dataset_creator/workspace/novos_experimentos/base_comum/dataset_creator/subamostrar_massa_fiel.py)) sobre os recortes gerados em [`resumo_experimentos/base_comum/dataset_creator/`](../../../estatisticas/m2_dataset/dataset_creator/deduplicacao/manifesto_deduplicacao.json) (`deduplicacao`, `dapt_mlm_455953`, `250000`, `200000`, `150000`, `50000` e `25000`).

---

## 1. Visão Executiva: Por Que o Fator de Curriculum Não é Puro

Em um corpus processual como o do PJe TRF3 (`1.041.566` documentos após segmentação V2 e `455.953` após deduplicação `Drain + TF-IDF`), ordenar ou amostrar apenas por **tamanho do texto** ou apenas por **classe documental** quebra a representatividade estatística:

- Atos ordinatórios, despachos e certidões são curtos e repetitivos; acórdãos e sentenças concentram fundamentação densa e chegam a dezenas de milhares de tokens.
- Um currículo ingênuo baseado só em comprimento empurraria todas as certidões para o início da época e todas as sentenças/acórdãos para o fim, induzindo ***Distribution Shift*** e quebra da premissa **I.I.D.**
- Uma redução de escala aleatória ou desbalanceada destruiria classes raras da cauda longa ou faria um *smoke test* / TAPT menor treinar majoritariamente em minutas fáceis, gigantescas ou repetidas.

Por isso, o módulo [`03_profiling_corpus.py`](../../../experimentos/m2_dataset/dataset_creator/workspace/novos_experimentos/base_comum/dataset_creator/03_profiling_corpus.py) constrói um **sistema composto em 6 blocos independentes**, combinando comprimento, riqueza vocabular de Guiraud, densidade de conteúdo, temperatura inter-classe/intra-classe, projeção *water-filling* com Método dos Maiores Restos de Hamilton e estratificação 3D:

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

## 2. Conceitos Isolados, Fórmulas Exatas e Bases Teóricas

### Bloco 1 — Normalização por Postos Estável a Empates (`_ranks_normalizados`)

Antes de combinar grandezas em escalas incompatíveis (tokens de `10` a `>160.000`, índice de Guiraud e razão lexical em `[0, 1]`), [`_ranks_normalizados`](../../../experimentos/m2_dataset/dataset_creator/workspace/novos_experimentos/base_comum/dataset_creator/03_profiling_corpus.py#L479-L496) converte cada métrica $x$ em percentil médio de empates no intervalo $[0, 1]$:

$$r(x_i) = \frac{i_{\text{ini}} + i_{\text{fim}}}{2(N - 1)} \in [0, 1]$$

onde $[i_{\text{ini}}, i_{\text{fim}}]$ é o intervalo de índices ordenados ocupados pelos documentos empatados no valor $x_i$.

- **Efeito matemático isolado:** neutraliza *outliers* extremos (como acórdãos de `161.968` palavras) e assegura distribuição uniforme de postos por variável antes da ponderação linear.

---

### Bloco 2 — Fator Composto de Curriculum (`score_dificuldade` e `faixa_curriculum`)

Em [`anexar_curriculum_global`](../../../experimentos/m2_dataset/dataset_creator/workspace/novos_experimentos/base_comum/dataset_creator/03_profiling_corpus.py#L499-L520), o fator de dificuldade é definido como a combinação convexa de três dimensões normalizadas por posto:

$$\text{score\_dificuldade}(d) = 0{,}45 \cdot r(\text{tokens\_estimados\_mlm}_d) + 0{,}40 \cdot r(\text{guiraud\_doc}_d) + 0{,}15 \cdot r(\text{razao\_conteudo\_gt3}_d)$$

Em seguida, aplica-se um segundo ranqueamento (`percentil_dificuldade_global = _ranks_normalizados(scores)`) para partir exatamente o universo em **terços** (`faixa_curriculum`): `facil` ($< 1/3$), `intermediario` ($[1/3, 2/3)$) e `dificil` ($\ge 2/3$).

| Componente do Mix | Peso | Fórmula / Definição Direta no Código | O Que Isola no Texto Jurídico |
|---|---:|---|---|
| **1. Esforço estrutural** (`tokens_estimados_mlm`) | **`0,45`** | Comprimento ponderado convertido para janela BERT (`FATOR_FERTILIDADE = 1,35`, `FATOR_MLM = 1,0`) | Demanda de contexto e encadeamento sintático de longo alcance |
| **2. Riqueza lexical** (`guiraud_doc`) | **`0,40`** | $G_d = \dfrac{u_d}{\sqrt{c_d + \epsilon}}$ (palavras únicas $u_d$ e totais $c_d$ `>3` letras, peso `1,0` corpo / `0,5` bordas) | Diversidade terminológica corrigida para o tamanho do texto (Guiraud, 1954) |
| **3. Densidade de conteúdo** (`razao_conteudo_gt3`) | **`0,15`** | Razão entre palavras `>3` letras e palavras totais do documento | Concentração de termos informativos frente a preposições, números curtos e ruído |

- **Base teórica:** *Curriculum Learning* e *Competence-based Curriculum Learning* — **Bengio et al. (ICML 2009)**, **Platanios et al. (NAACL-HLT 2019)** e **Soviany et al. (IEEE TPAMI 2022)** — onde a medida de dificuldade captura competência lexical e esforço estrutural, sem confundir comprimento bruto com complexidade isolada.

---

### Bloco 3 — Balanceamento Inter-Classe (`03_profiling_corpus.py` e `_calcular_pesos_interclasse`)

O código isola quatro formulações complementares para definir o peso de cada classe documental $c$, registradas em `perfil_classes.json` e selecionáveis em [`_calcular_pesos_interclasse`](../../../experimentos/m2_dataset/dataset_creator/workspace/novos_experimentos/base_comum/dataset_creator/_motor_buckets_dataset.py#L472-L538):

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

### Bloco 4 — Balanceamento Intra-Classe e Decaimento Anti-Template

Dentro de cada classe documental, três mecanismos evitam selecionar "sempre o mesmo padrão":

1. **Temperatura intra-classe clássica (`pesos_intra_classe` → `classe_densidade`):**
   $$I_d = \frac{u_d}{c_d + \epsilon} \cdot \mathrm{clamp}\!\left(\frac{c_d}{\max(\text{mediana}_c, 1)}, 0{,}1, 1{,}5\right)$$
   particionando os documentos em quatro quartis (`altissimo`, `alto`, `medio`, `baixo`).
2. **Peso intra-classe por Guiraud sem viés curto (`pesos_intra_guiraud`):**
   $$s_d = G_d \cdot \ln(1 + \max(0, c_d))$$
3. **Penalidade anti-template + sorteio ponderado sem reposição (`_selecionar_por_peso_intra`):** documentos agrupados pela assinatura `(tipo_documento, palavras_gt3, unicas_gt3)` mantêm peso integral até a 15ª ocorrência (`ASSINATURA_CHEIA = 15`); a partir da 16ª, multiplicam o peso por **`PENALIDADE_ASSINATURA = 0,05`** (`5%`). Quando ativada a seleção ponderada, aplica-se amostragem sequencial sem reposição via chave $k_d = U_d^{1/w_d}$ ($U_d \sim \mathcal{U}(0,1)$ — **Efraimidis & Spirakis, 2006**).

---

### Bloco 5 — Redução Fiel de Escala: *Water-Filling* + Hamilton + Estratificação 3D (`subamostrar_massa_fiel.py`)

Para extrair uma subamostra de tamanho arbitrário $M < N$ (como `250k`, `150k` ou `25k` a partir dos `455.953` únicos), [`subamostrar_massa_fiel.py`](../../../experimentos/m2_dataset/dataset_creator/workspace/novos_experimentos/base_comum/dataset_creator/subamostrar_massa_fiel.py#L915-L1170) opera em **dois níveis em cascata**:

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

### Bloco 6 — Particionamento em Buckets e Mistura Curricular (`_motor_buckets_dataset.py`)

Na construção dos *shards* binários (`buckets_treino/`), [`construir_buckets`](../../../experimentos/m2_dataset/dataset_creator/workspace/novos_experimentos/base_comum/dataset_creator/_motor_buckets_dataset.py#L789-L915) resolve o conflito entre *Curriculum Learning* e convergência estocástica I.I.D.:

1. **Zero Data Leakage por `processo_id`:** treino e validação jamais compartilham documentos do mesmo processo.
2. **Distribuição em Zigue-Zague (*Boustrophedon*) Intra-Classe:** dentro de cada classe ordenada por `(score_dificuldade, guiraud_doc, nome_do_arquivo)`, os documentos são distribuídos pelos $K=8$ buckets alternando sentido crescente e decrescente com deslocamento por índice de classe `c_idx`. Resultado: **todos os 8 buckets mantêm `TV_tipo` entre `0,00075` e `0,00093` frente à massa deduplicada** (ninguém fica só com atos ou só com sentenças).
3. **Ordenação Interna `mista_adaptativa` (`FRACAO_WARMUP_MISTA = 0,15`):**
   - Os primeiros **`15%`** de cada bucket operam como aquecimento estratificado por classe ordenado pelos menores `score_dificuldade` (concentrando `44,3%` de faixa `facil` nos `bucket_000` e `bucket_001`).
   - Os **`85%`** restantes passam por [`_intercalar_contraste_informacional`](../../../experimentos/m2_dataset/dataset_creator/workspace/novos_experimentos/base_comum/dataset_creator/_motor_buckets_dataset.py#L679-L735): alternam documentos **densos** e **leves** de tipos distintos após embaralhamento local em janelas de `8`, amortecendo a variância de gradiente entre passos.
   - *(Para o formato físico desses shards `np.memmap`, os contratos `.bin`/`.len`/`.spans`/`.meta.json`, os Virtual Epoch Schedules `.npy` e sua inspiração em MosaicML MDS / MosaicBERT / Megatron-LM, consulte [05_pre_tokenizacao_e_shards.md](05_pre_tokenizacao_e_shards.md)).*

---

## 3. Auditoria Empírica das Reduções em `dataset_creator/` (`455.953 → 250k..25k`)

Os resultados abaixo provêm diretamente de `auditoria_distribuicao.tv_por_dimensao` em cada `manifesto.json` e de `bert_profiling.json` nas pastas [`dapt_mlm_250000`](../../../estatisticas/m2_dataset/dataset_creator/dapt_mlm_250000/manifesto.json) a [`dapt_mlm_25000`](../../../estatisticas/m2_dataset/dataset_creator/dapt_mlm_25000/manifesto.json) (geradas em `2026-12-01` com `seed=42`, `faltantes=0`, `modo_distribuicao: proporcional`, `estrategia_intra: estratificada_proporcional`).

### 3.1. Paridade Multidimensional (`TVD` em 11 Dimensões contra `455.953`)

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

### 3.2. Preservação da Capacidade Informacional (`bert_profiling.json`)

| Massa | Docs | Tipos | `IEOT` | Tokens Úteis/Jan | Guiraud Médio | `score_dif` Médio | `Fácil / Interm. / Difícil` |
|---|---:|---:|---:|---:|---:|---:|---|
| **`dapt_mlm_455953` (`corpus_deduplicado`)** | `455.953` | `139` | `0,7242` | `370,78` | `9,7388` | `0,500000` | `33,33% / 33,33% / 33,33%` |
| **`dapt_mlm_250000`** | `250.000` | `139` | `0,7244` | `370,90` | `9,7381` | `0,499936` | `33,34% / 33,33% / 33,33%` |
| **`dapt_mlm_200000`** | `200.000` | `139` | `0,7235` | `370,46` | `9,7362` | `0,499903` | `33,34% / 33,33% / 33,32%` |
| **`dapt_mlm_150000`** | `150.000` | `139` | `0,7231` | `370,25` | `9,7356` | `0,499861` | `33,36% / 33,33% / 33,31%` |
| **`dapt_mlm_50000`** | `50.000` | `139` | `0,7215` | `369,41` | `9,7260` | `0,499516` | `33,42% / 33,32% / 33,26%` |
| **`dapt_mlm_25000`** | `25.000` | `139` | `0,7189` | `368,08` | `9,7104` | `0,498735` | `33,54% / 33,31% / 33,15%` |

---

## 4. Benefícios Práticos para Treinos Menores (TAPT / Ablações) e *Smoke Tests*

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

## 5. Referências Bibliográficas do Desdobramento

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
