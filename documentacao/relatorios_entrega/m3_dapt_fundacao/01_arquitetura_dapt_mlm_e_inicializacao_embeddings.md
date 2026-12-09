# M3 — Desdobramento 1: Arquitetura do DAPT MLM, Inicialização pelos Subtokens e Atenção em Bloco 4D

Este documento detalha os mecanismos internos implementados em [`treinar_dapt_bert.py`](../../../experimentos/m3_dapt/dapt_bert/workspace/novos_experimentos/base_comum/dapt_bert/treinar_dapt_bert.py) e [`nucleo.py`](../../../experimentos/m3_dapt/dapt_bert/workspace/novos_experimentos/base_comum/dapt_bert/nucleo.py) para o pré-treino adaptativo de domínio (**DAPT**) sobre os *buckets* deduplicados e os vocabulários *cased* estendidos oriundos do [M2](../m2_retokenizacao_dataset/relatorio.md), em contraste com o controle pré-deduplicação [`05_dapt_mlm.py`](../../../experimentos/m3_dapt/adaptacao/workspace/novos_experimentos/base_comum/adaptacao/05_dapt_mlm.py) / [`mlm.py`](../../../experimentos/m2_dataset/dataset_creator/workspace/novos_experimentos/base_comum/mlm.py) (`BC-05`).

---

## 1. Conexão M2 → M3: Efeito Direto da Fertilidade nos Pacotes do DAPT

A redução de fertilidade lexical medida no [M2](../m2_retokenizacao_dataset/01_retokenizacao_e_expansao_vocabulario.md) sobre `resumo_experimentos/base_comum/tokenizer/` produziu impacto mensurável diretamente na entrada tensorial do M3:

| Família | Vocabulário Base → Estendido | Fertilidade *Cased* (`1.042.000` docs) | Palavras / `512` tok | Janelas de Treino Geradas (M3) | Tokens Úteis em `2` Épocas (`relatorio_treino.json`) |
|---|---|---:|---:|---:|---:|
| **`STJ-IRIS` (`modelo_stj`)** | `29.794 → 67.212` (`+37.418`) | `2,0566 → 1,8305` (**`-10,99%`**) | `249,0 → 280,0` | **`1.407.677`** (`75.184` val) | **`1.364.973.226`** |
| **`BERTimbau-large` (`modelo_bert`)** | `29.794 → 67.030` (`+37.236`) | `2,0566 → 1,9008` (**`-7,58%`**) | `249,0 → 269,0` | **`1.454.774`** (`77.999` val) | **`1.410.620.510`** |
| **Ganho `STJ-IRIS` vs `BERTimbau-L`** | `+182` peças exclusivas *cased* | `-3,41 pp` mais compacto | `+11,0` pal./janela | **`-47.097` janelas (`-3,24%`)** | **`-45.647.284` tokens (`1.472` passos a menos)** |

Sobre a **mesma massa deduplicada**, o vocabulário estendido do `STJ-IRIS` exigiu **`47.097` janelas de treino a menos** (`21.995` passos/época contra `22.731` do `BERTimbau-large`), processando `~45,6 milhões` de subwords a menos nas 2 épocas com cobertura lexical superior por janela.

---

## 2. Inicialização dos Subtokens de Origem e *Weight Tying* (`_aplicar_expansao`)

O estágio `vocab_stjiris` e `vocab_bertimbau_large` gravado no M2 continha pesos apenas do encoder base (`AutoModel` / `BertModel`), sem a cabeça de projeção MLM (`checkpoint_tem_cabeca_mlm: false`, `origem_pesos: encoder_bertmodel_cabeca_mlm_nova`). A preparação executada por [`_carregar_bert_mlm`](../../../experimentos/m3_dapt/dapt_bert/workspace/novos_experimentos/base_comum/dapt_bert/treinar_dapt_bert.py#L241-L257) e [`_aplicar_expansao`](../../../experimentos/m3_dapt/dapt_bert/workspace/novos_experimentos/base_comum/dapt_bert/treinar_dapt_bert.py#L260-L316) seguiu cinco etapas estritas:

1. **Preservação do Prefixo de IDs (`prefixo_de_ids_estavel = true`):** valida que todos os `29.794` índices originais ocupam exatamente as mesmas posições no vocabulário expandido (`tokens_conhecidos_realinhados = 0`), garantindo compatibilidade bit-a-bit com os pesos pré-treinados originais do encoder.
2. **Redimensionamento sem Sobrescrita Espúria (`_resize_embeddings`):** expande a matriz de entrada para `67.212` ou `67.030` linhas passando `mean_resizing=False`, evitando recálculo descartável antes da inicialização informada.
3. **Inicialização pela Média dos Subtokens de Origem ([`vetor_token_novo`](../../../experimentos/m3_dapt/dapt_bert/workspace/novos_experimentos/base_comum/dapt_bert/nucleo.py#L243-L264)):** cada novo token $t$ acrescentado é re-tokenizado pelo tokenizador base original (`stj_iris/original` ou `bertimbau_large/original`, ignorando `unk_token`).
   - Quando $S_{\text{base}}(t) \neq \emptyset$ (caso majoritário): $\mathbf{e}_{\text{novo}}(t) = \frac{1}{|S_{\text{base}}(t)|} \sum_{s \in S_{\text{base}}(t)} \mathbf{e}_{\text{base}}(s)$ (Tai et al., 2020; Hewitt, 2021; Minixhofer et al., 2022).
   - Quando $S_{\text{base}}(t) = \emptyset$: inicializa pela média global da matriz base acrescida de ruído gaussiano regulador $\mathcal{N}(0, (\sigma_{\text{frac}} \cdot \text{std}(\mathbf{E}_{\text{base}}))^2)$, com `SIGMA_RUIDO = 0,01`.
4. **Contagens Auditadas nas Receitas Oficiais (`receita_treino.json`):**
   - **`modelo_stj` (`67.212` linhas):** **`37.402`** tokens por média de subtokens + **`16`** por média global com ruído ($\sigma = 0,01$).
   - **`modelo_bert` (`67.030` linhas):** **`37.220`** tokens por média de subtokens + **`16`** por média global com ruído ($\sigma = 0,01$).
5. **Amarração de Pesos (`tie_weights`), Bias Zero e `mult_embeddings = 1,0`:** o viés de saída `cls.predictions.bias` nos novos índices é zerado (`vies.bias[indice] = 0`) e [`modelo.tie_weights()`](../../../experimentos/m3_dapt/dapt_bert/workspace/novos_experimentos/base_comum/dapt_bert/treinar_dapt_bert.py#L307-L308) amarra os pesos de saída do MLM diretamente à matriz de embeddings de entrada. O multiplicador de taxa dos embeddings permanece em **`1,0`** (`lr_embeddings = 2,5e-5`), impedindo perturbação excessiva sobre os `29.794` vetores originais já convergidos.

> **Explicação do pico no Passo 1 (`loss = 22,02` / `22,70`):** como a projeção intermediária e o decodificador da cabeça `BertForMaskedLM` (`cls.predictions.transform` + `cls.predictions.bias`) nascem aleatórios quando `checkpoint_tem_cabeca_mlm = false`, o passo 1 reflete apenas a cabeça MLM recém-nascida diante de `~67k` classes (a entropia inicial $\approx \ln(67.212) \approx 11,1$ multiplicada por `accum = 2` resulta em $\approx 22,2$). Já no fim do *warmup* (passo `1.000`), a `loss` colapsa para **`3,46` (`modelo_stj`)** e **`3,43` (`modelo_bert`)**.

---

## 3. MLM Dinâmico com Máscara de 15%, *Whole-Word Masking* e Atenção em Bloco 4D

O [`CollatorMlBlocos`](../../../experimentos/m3_dapt/dapt_bert/workspace/novos_experimentos/base_comum/dapt_bert/treinar_dapt_bert.py#L120-L239) executa três otimizações simultâneas sobre os *buckets* `np.memmap`:

```mermaid
flowchart LR
    SHARD["Shard Bucket (.bin + .len + .spans)"] --> WWM["grupos_palavra: agrupa subwords ## intra-span"]
    WWM --> DYN["Mascara Dinamica 15% por Epoca (semente_lote 32-bit)"]
    DYN --> R8010["Regra 80% [MASK] / 10% aleatorio / 10% original (labels = -100 fora)"]
    SHARD --> BLK["mascara_blocos_e_posicoes: Matriz [L, L] por documento (.spans)"]
    R8010 --> BATCH["Lote GPU: input_ids, attention_mask (4D bool), position_ids, labels"]
    BLK --> BATCH
```

1. **Máscara Dinâmica de `15%` por Época (`Liu et al., 2019` — RoBERTa):** em [`semente_lote`](../../../experimentos/m3_dapt/dapt_bert/workspace/novos_experimentos/base_comum/dapt_bert/nucleo.py#L293-L303), uma mistura hash 32-bit de `(semente, worker, epoca, chamadas)` alimenta o gerador NumPy por lote. Mesmo usando `dataloader_persistent_workers=True`, os workers leem o relógio compartilhado `epoca = mp.Value("i", 0)` atualizado pelo callback `_SincronizaEpoca`, garantindo que a Época 2 sorteie máscaras totalmente inéditas em relação à Época 1.
2. ***Whole-Word Masking* (`grupos_palavra`):** verifica `continua[tok]` para subpalavras WordPiece prefixadas por `##`, mascarando palavras jurídicas inteiras (ex.: `previdenci` + `##aria`) sem nunca cruzar fronteiras de documentos empacotados (`spans`), seguindo a proporção clássica **80% `[MASK]` / 10% token aleatório do vocabulário / 10% inalterado** (`prob_mascara = 0,15`).
3. **Empacotamento `hibrido_equilibrado` (`receita_manifesto.json` + `_motor_buckets_dataset.py`):** ao contrário do que se costuma assumir como `full_sentences` puro, ambos os DAPTs balanceados ([`buckets_stj_mlm_adaptativo/receita_manifesto.json`](../../../estatisticas/m2_dataset/dataset_creator/buckets_stj_mlm_adaptativo/receita_manifesto.json#L51) e [`buckets_bert_mlm_adaptativo/receita_manifesto.json`](../../../estatisticas/m2_dataset/dataset_creator/buckets_bert_mlm_adaptativo/receita_manifesto.json#L51)) usaram **`packing = "hibrido_equilibrado"`** (`tolerancia_sobra = 0,15`, `stride = 64`, `tolerancia_spillover = 0,03`, `min_spillover_tokens = 16`). O cursor olha estritamente o próximo documento da fila (`pendentes[0]`, preservando 100% a ordem FIFO do bucket):
   - Se o documento cabe inteiro na janela restante (`<= 511` tokens úteis de miolo + `[CLS]` e até `24` documentos), entra completo e registra seus limites em `.spans`;
   - Se não cabe (ou a sobra cai abaixo de `15%`), a janela fecha com `[PAD]` sem cortar o documento no meio e sem deixar um documento posterior "furar a fila";
   - Apenas peças longas (`> 512` tokens, como sentenças e acórdãos) são fatiadas com `stride = 64` e descarte de *spillover* residual (`< 3%` ou `< 16` tokens).

| Modo de *Packing* | Mistura múltiplos docs curtos na janela? | Corta doc curto/médio entre janelas? | Preserva ordem FIFO do bucket? | Tratamento de docs `> 512` tok | Onde foi usado |
|---|---|---|---|---|---|
| **`doc_sentences`** | Não (desperdiça GPU com `[PAD]`) | Não | Sim | `stride = 64` | NER BIOES, `S5-nano` (`DeltaNet`) |
| **`full_sentences`** | Sim | **Sim** (doc continua na janela seguinte) | Sim | Contínuo (sem `stride`) | Controle `BC-05` ([`mlm.py`](../../../experimentos/m2_dataset/dataset_creator/workspace/novos_experimentos/base_comum/mlm.py)) |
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
   - Em [`mascara_blocos_e_posicoes`](../../../experimentos/m3_dapt/dapt_bert/workspace/novos_experimentos/base_comum/dapt_bert/nucleo.py#L217-L240), cada bloco `(a, b)` de `.spans` preenche `mascara[a:b, a:b] = 1.0` mantendo posições absolutas contínuas `0..L-1` (sem injetar `[CLS]` intermediários). Em [`_mascara_atencao`](../../../experimentos/m3_dapt/dapt_bert/workspace/novos_experimentos/base_comum/dapt_bert/treinar_dapt_bert.py#L226-L238), o lote é convertido para `torch.tensor(pilha > 0, dtype=torch.bool).unsqueeze(1)` (**`[B, 1, L, L]` `bool`**) porque no `transformers >= 5` matrizes 3D em `float` disparam `bitwise_and_cuda` e falham na GPU, enquanto 4D `bool` entra direto no núcleo SDPA sem cópia extra.

---

## 4. Hiperparâmetros Compilados, Ordenação sem *Shuffle* na Época 1 e Resiliência Operacional

Em [`compilar_hiperparametros`](../../../experimentos/m3_dapt/dapt_bert/workspace/novos_experimentos/base_comum/dapt_bert/nucleo.py#L347-L445):

- **Escalonamento de Taxa pelo Lote Efetivo:** para `BERT-large` (`hidden_size = 1024`), o referencial é **`2,5e-5`** em `batch_efetivo = 64` (escalando por $\sqrt{B/64}$ até teto `4e-5`). Ambos os modelos balanceados rodaram com **`batch = 32`, `accum = 2` (`batch_efetivo = 64`)**, **`warmup_steps = 1.000`**, **`lr_scheduler_type = "cosine"`** até `0,0`, **`weight_decay = 0,01`**, **`max_grad_norm = 1,0`**, **`bf16 = True`**, **`TF32` ativo**, **`adamw_torch_fused`** e **`gradient_checkpointing` (`use_reentrant=False`)**.
- **Desligamento Deliberado do *Shuffle* na Época 1 (`AmostradorEpocas` + `indices_epoca`):**
  - Para impedir que o `Trainer` do HuggingFace embaralhasse aleatoriamente os dados e destruísse a ordem curricular criada no M2, [`_Treinador._get_train_sampler`](../../../experimentos/m3_dapt/dapt_bert/workspace/novos_experimentos/base_comum/dapt_bert/treinar_dapt_bert.py#L796-L800) substituiu o amostrador padrão pelo [`AmostradorEpocas`](../../../experimentos/m3_dapt/dapt_bert/workspace/novos_experimentos/base_comum/dapt_bert/treinar_dapt_bert.py#L784-L795) apoiado em [`indices_epoca`](../../../experimentos/m3_dapt/dapt_bert/workspace/novos_experimentos/base_comum/dapt_bert/nucleo.py#L172-L185).
  - **Época 1 — SEM *shuffle* (`epoca == 0` → `list(range(n))`):** a GPU percorre sequencialmente `bucket_000` completo → `bucket_001` → ... → `bucket_007`, respeitando integralmente o aquecimento curricular, o contraste informacional e a fila FIFO do `hibrido_equilibrado`.
  - **Época 2 — *shuffle* global reprodutível (`mistura_apos_primeira_epoca: true`):** a partir da 2ª passagem, `random.Random(seed + epoca).shuffle(ordem)` embaralha as janelas para evitar repetir o mesmo percurso curricular e prevenir esquecimento do início do corpus (**Gururangan et al., ACL 2020**; manter `--sem-mistura` desligaria também o embaralhamento da Época 2).
- **Resiliência e Rastreabilidade:** bloqueio explícito em `Demiurgo-dev` (`6 GB`, permitindo apenas `--conferir`), checkpoints atômicos a cada `500` passos (`save_total_limit = 2`), captura segura de `SIGTERM`/`SIGINT` preservando `SIGHUP` sob `nohup` e validação integral posterior via `python3 -m telemetria validar` (`relatorio.md` (a fonte ficou no repositório de laboratório)).
