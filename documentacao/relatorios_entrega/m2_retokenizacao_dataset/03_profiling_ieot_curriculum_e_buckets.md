# M2 — Desdobramento 3: Profiling Multi-Arquitetura (`512/8k/16k`), Salto `IEOT`, Riqueza Lexical e Família de Buckets `np.memmap`

Este documento consolida o motor de profiling canônico ([`03_profiling_corpus.py`](../../../experimentos/m2_dataset/dataset_creator/workspace/novos_experimentos/base_comum/dataset_creator/03_profiling_corpus.py), [`03.1_profiling_corpus.py`](../../../experimentos/m2_dataset/dataset_creator/workspace/novos_experimentos/base_comum/dataset_creator/03.1_profiling_corpus.py)), a análise multi-arquitetura (`bert_profiling.json`, `qwen_causal1_profiling.json`, `qwen_causal2_profiling.json`), os graus de riqueza textual por tipo documental ([../tratamento_dados/relatorio_distribuicao.md](../tratamento_dados/relatorio_distribuicao.md)), a família completa de geradores de buckets binários (`np.memmap`) e a auditoria visual em [`../tratamento_dados/comparacao_buckets.ipynb`](../tratamento_dados/comparacao_buckets.ipynb).

---

## 1. Modelagem Matemática de Profiling Lexical e Temperaturas (`03_profiling_corpus.py`)

O módulo [`03_profiling_corpus.py`](../../../experimentos/m2_dataset/dataset_creator/workspace/novos_experimentos/base_comum/dataset_creator/03_profiling_corpus.py) emitiu o cache canônico (`profiling_corpus.jsonl` com **43 campos por documento**, auditável via `profiling_corpus_mini.jsonl`, e `perfil_classes.json`) para a massa integral **`corpus_total`** (`1.041.566` docs, `147` classes) e para a massa deduplicada **`corpus_deduplicado`** (`455.953` docs, `139` classes, `FATOR_FERTILIDADE = 1,35`), apoiado em quatro pilares:

1. **Filtragem Lexical e Ponderação Seccional:** contabilizam-se apenas palavras alfabéticas `> 3` letras (`palavras_gt3`), aplicando **`PESO_CORPO = 1,0`** ao `[CORPO]` e **`PESO_BORDA = 0,5`** ao `[CABECALHO]` e `[ASSINATURA_RODAPE]` para impedir que carimbos padronizados distorçam a densidade informacional.
2. **Riqueza Lexical de Guiraud com Correção de Escala pela Lei de Heaps ($\beta_H = 0,52$):** para evitar a penalização artificial que o *Type-Token Ratio* simples ($\text{TTR} = V/N$) impõe a classes volumosas, projeta-se a escala $s_i = \max(1, n_{\text{usado}, i}/n_{\text{medido}, i})$ (Guiraud, 1954; Heaps, 1978):
   $$N_{\text{proj}, i} = N_{\text{medido}, i} \cdot s_i, \qquad V_{\text{proj}, i} = V_{\text{medido}, i} \cdot s_i^{0,52}, \qquad R_i = \frac{V_{\text{proj}, i}}{\sqrt{N_{\text{proj}, i}}}$$
3. **Temperatura Inter-Classe ($P_i$):** balanceamento multinomial inspirado em XLM-R (Conneau et al., ACL 2020) combinando volume amortecido ($\alpha = 0,6$), riqueza de Guiraud ($\beta = 0,8$) e substância mediana ($\gamma = 0,4$):
   $$S_i = (n_{\text{usado}, i})^{0,6} \cdot (R_i)^{0,8} \cdot [\ln(1 + \text{mediana}_i)]^{0,4}, \qquad P_i = \frac{S_i}{\sum_j S_j}$$
   O `perfil_classes.json` também calcula pesos comparativos sob **XLM ($\alpha=0,5$)**, **XLM-R ($\alpha=0,3$)** e **UniMax com teto $N \le 4$ épocas** (Chung et al., 2023; Muennighoff et al., NeurIPS 2023).
4. **Temperatura Intra-Classe ($I_d$) e Decaimento Anti-Template:** mede o ganho informacional do documento $d$ ($c_d$ palavras ponderadas `>3` letras, $u_d$ únicas):
   $$I_d = \frac{u_d}{c_d + \epsilon} \cdot \mathrm{clamp}\left(\frac{c_d}{\max(\text{mediana}_i, 1)}, 0{,}1, 1{,}5\right)$$
   Os documentos recebem quartil `classe_densidade` (`altissimo`, `alto`, `medio`, `baixo`) e sofrem decaimento **`PENALIDADE_ASSINATURA = 0,05`** (`5%` do peso) a partir da 16ª ocorrência (`ASSINATURA_CHEIA = 15`) da mesma assinatura `(tipo_documento, c_d, u_d)`.

### Índice Composto de Riqueza Textual e Varredura Documento a Documento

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

Na varredura documento a documento de [relatorio_distribuicao.md](../tratamento_dados/relatorio_distribuicao.md), a deduplicação alonga o acervo de forma real e preservada nas subamostras: peças curtas (`0–128` tokens) caem de **`13,20%`** (`corpus_total`) para **`9,07%`** (`corpus_deduplicado`, `9,08%` em `150k`), peças longas (`2.048+` tokens) quase dobram de **`7,60%`** para **`13,53%`** (`13,48%` em `150k`) e `elegivel_so_corpo = true` sobe de **`83,06%`** para **`89,32%`** (`89,36%` em `150k`).

---

## 2. Profiling Multi-Arquitetura (`03.1_profiling_corpus.py`), Salto `IEOT` e Argumento $O(L^2)$

O agregador em *streaming* [`03.1_profiling_corpus.py`](../../../experimentos/m2_dataset/dataset_creator/workspace/novos_experimentos/base_comum/dataset_creator/03.1_profiling_corpus.py) processa `profiling_corpus.jsonl` sem carregá-lo integralmente e emite 3 perfis independentes comparando janelas **BERT (`512`, MLM)**, **Qwen Contexto 1 (`8.192`, CLM)** e **Qwen Contexto 2 (`16.384`, CLM)**.

### Comparativo Quantitativo Multi-Arquitetura (`corpus_total` vs. `corpus_deduplicado`)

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

### Argumento de Hardware ($O(L^2)$) e *Sequence Packing* sem Contaminação Cruzada

Como a matriz de autoatenção cresce quadraticamente ($O(L^2)$) com o comprimento da janela $L$, tanto a queda de `padding` em BERT (`33,81% → 27,58%`) quanto os diagnósticos causais em `8k` (`79,21%–85,43%` *padding*) e `16k` (`89,01%–92,49%` *padding*) provam que treinar `doc_sentences` sem empacotamento desperdiça memória e FLOPs multiplicando zeros. Por isso, [`_motor_buckets_dataset.py`](../../../experimentos/m2_dataset/dataset_creator/workspace/novos_experimentos/base_comum/dataset_creator/_motor_buckets_dataset.py) implementa **Sequence Packing sem Contaminação Cruzada** (Krell et al., 2021; Portes et al., NeurIPS 2023 — *MosaicBERT*, `MAX_SPANS_POR_JANELA = 24`), projetando `IEOT → 1,00` e reduzindo em **`27,51%`** o volume de janelas BERT pós-deduplicação (`1.265.666 → 917.458`) e em **`79,20%`–`89,01%`** nas arquiteturas causais.

---

## 3. Família Completa de Geradores de Buckets Binários (`np.memmap`)

Todos os consumidores de treino em M3, M4 e M5 foram padronizados sobre a família de empacotadores de [`novos_experimentos/base_comum/dataset_creator/`](../../../experimentos/m2_dataset/dataset_creator/workspace/novos_experimentos/base_comum/dataset_creator/_motor_buckets_dataset.py), gravando *shards* imutáveis (`bucket_NNN.bin`, `.len`, `.meta.json` e `receita_manifesto.json`) com **isolamento estrito por `processo_id`** (resolvendo em caráter definitivo os vazamentos observados nos JSONLs pré-bucket de [`01_montar_dataset_ner.py`](../../../experimentos/m2_dataset/dataset_creator/workspace/scripts_experimentos/ner/01_montar_dataset_ner.py)):

| Módulo Gerador | Arquitetura / Tarefa | Regras Específicas de Construção de Buckets | Saídas e Contratos |
|---|---|---|---|
| **[`_motor_buckets_dataset.py`](../../../experimentos/m2_dataset/dataset_creator/workspace/novos_experimentos/base_comum/dataset_creator/_motor_buckets_dataset.py)** (`2.291` linhas) | Núcleo compartilhado (`DAPT` canônico / `TAPT` `70/15/15`) | Isola splits por `processo_id`; suporta 5 estratégias (`adaptativa`, `xlm_temp`, `unimax_cap`, `guiraud_perfil`, `round_robin`), 5 organizações (`mista_adaptativa`, `curriculum_easy_to_hard`, `anti_curriculum_hard_to_easy`, `stratified_batching`, `diversidade_informacional`) e *packing* (`hibrido_equilibrado`, `best_fit`) | Shards `np.memmap` (`.bin`+`.len`+`.meta.json`) ou `.arrow` |
| **[`dataset_creator_bert_mlm.py`](../../../experimentos/m2_dataset/dataset_creator/workspace/novos_experimentos/base_comum/dataset_creator/dataset_creator_bert_mlm.py)** | Encoder BERT MLM (M3 `modelo_stj`, `modelo_bert`) | Empacota janelas `[CLS] ... [SEP]` com tolerância de sobra e *spillover*; materializou os **8 buckets** de `buckets_stj_mlm_adaptativo` (`433.242` linhas) | `buckets_treino/`, `buckets_validacao/`, `buckets_teste/` |
| **[`dataset_creator_bert_ner.py`](../../../experimentos/m2_dataset/dataset_creator/workspace/novos_experimentos/base_comum/dataset_creator/dataset_creator_bert_ner.py)** (`723` linhas) | NER BIOES pós-DAPT (M5 `ner_stjiris`, `ner_bert`) | **Sem *packing* entre documentos** (`doc_sentences` com janela deslizante `stride=64`); **sem descarte de *spillover* curto** (preservando `MAGISTRADO` e `DATA_HORA` no rodapé); rótulo no 1º subtoken e `-100` nos demais | Estende o shard com `labels`, `word_ids`, `doc_idx` e `win_idx` sobre splits `bioes_cnj20` |
| **[`dataset_creator_bert_cls.py`](../../../experimentos/m2_dataset/dataset_creator/workspace/novos_experimentos/base_comum/dataset_creator/dataset_creator_bert_cls.py)** (`1.243` linhas) | Classificação de Peças (M5 `60` classes) | Gera uma única cópia física dos shards e **4 *schedules* virtuais leves por época** (`schedules/<nome>/epoca_E.npy`: `disperso_equilibrado`, `curriculo_ppl_suave`, `fases_clean_first` com `rank_ppl<=0,70`, `curriculo_ppl_com_cap_md5`) | Corpo limpo + cabeça/cauda por classe e quartil PPL |
| **[`dataset_creator_qwen_clm.py`](../../../experimentos/m2_dataset/dataset_creator/workspace/novos_experimentos/base_comum/dataset_creator/dataset_creator_qwen_clm.py)** e **[`dataset_creator_causal.py`](../../../experimentos/m2_dataset/dataset_creator/workspace/novos_experimentos/base_comum/dataset_creator/dataset_creator_causal.py)** | Decoders Causais (`Qwen` 8k/16k, `S5-nano` / SLMs) | Empacota janelas separadas por `EOS` (`<|endoftext|>`) sem `[CLS]`; produziu os buckets `buckets_s5_clm_4k` (`502.520` janelas de treino / `26.332` validação) antes da reprovação do pré-treino causal do `S5-nano` | `np.memmap` causal com detecção automática de `eos_token_id` e `pad_token_id` |

---

## 4. Os 8 Buckets de Treino (`buckets_stj_mlm_adaptativo`) e Auditoria Visual (`comparacao_buckets.ipynb`)

### O Paradoxo do *Curriculum Learning* Resolvido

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

### Auditoria Visual no Caderno [`comparacao_buckets.ipynb`](../tratamento_dados/comparacao_buckets.ipynb)

As 10 células do caderno interativo Plotly (alimentadas por [`sumarios/buckets_treino.json`](../tratamento_dados/sumarios/buckets_treino.json) via `scripts/03_sumarizar_buckets.py`) validam os 8 buckets por meio de quatro painéis visuais:
1. **`TV_tipo` dos 8 Buckets vs. Subamostras Fiéis (`250k`, `200k`, `150k`, `50k`):** confirma que a divergência de qualquer bucket (`0,00075–0,00093`) situa-se abaixo da subamostra `50k` (`0,00171`) e em ordem de grandeza próxima de `150k` (`0,00040`).
2. **Barras Sobrepostas Multissérie (`Original × Dedup × 250k × 150k × bucket_000 × bucket_007`):** demonstra a sobreposição visual das fatias Top 10 entre `bucket_000` (fácil), `bucket_007` (difícil) e a deduplicada, destacando apenas o contraste legítimo contra a coleta original (`1,04M`).
3. ***Bubble Chart* Contrastivo Tipo × Bucket (`Top 12 × 8 Buckets`):** substitui mapas de calor estáticos dimensionando cada bolha por `|Δ pp|` com escala divergente centrada em zero.
4. **Composição de `faixa_curriculum` e `score_dificuldade` nos 8 Buckets:** exibe a rampa controlada frente ao corte de `1/3` (`33,33%`) da massa deduplicada, validando o modelo *Competence-based Curriculum Learning* (Bengio et al., 2009; Platanios et al., 2019; Soviany et al., 2022).

---

## 5. Arquitetura de Persistência Binária (Pré-Tokenização Offline e Shards `np.memmap`)

Ao substituir o formato textual `.jsonl` por *shards* binários mapeados em memória, a camada `dataset_creator/` adota o paradigma de **Pré-Tokenização Offline com *Shards* Binários Mapeados em Memória** (*Offline Pre-Tokenized Sharded Binary Memory-Mapped Dataset*), com detalhamento integral em [05_pre_tokenizacao_e_shards.md](05_pre_tokenizacao_e_shards.md):

- **Genealogia técnica (MosaicML + Megatron-LM):** herda do **MosaicML Streaming (`MDS`)** o desacoplamento offline/online, o manifesto de índice (`receita_manifesto.json` + `<bucket>.meta.json`) e a retomada determinística por *shard*; herda do **Megatron-LM / GPT-NeoX** a camada física contígua `.bin` + `.len` em `uint16`/`int32` lida via `np.memmap` (*zero-copy*); e herda do **MosaicBERT** (Portes et al., NeurIPS 2023) o *Sequence Packing* sem atenção cruzada via matriz `<bucket>.spans` (`[n_janelas, 24, 2]`).
- **Contribuição autoral do TCC:** estende esses *shards* com invariância **`TVD` controlada (`0,00075–0,00093`)**, selagem física `zero leakage` por `processo_id`, auditoria *round-trip* pré-treino (`validar_round_trip_memmap`) e **desacoplamento físico × lógico** via *Virtual Epoch Schedules* (`.npy`) na classificação (`dataset_creator_bert_cls.py`).
- **Unidades intercambiáveis e *trade-off* explícito:** um *smoke test* usa apenas `bucket_000`, um TAPT parcial consome `k` buckets e novas ablações de hiperparâmetros reutilizam os mesmos tensores sem repagar limpeza ou tokenização. O único acoplamento — pertencer cada árvore binária a um par `(tokenizador, max_length)` — é resolvido gerando conjuntos paralelos por vocabulário (`29.794` / `67.030` / `67.212`, `int32` acima de `65.535`), enquanto o mascaramento `[MASK]` do MLM permanece dinâmico no *collator* (RoBERTa *Dynamic Masking*).
