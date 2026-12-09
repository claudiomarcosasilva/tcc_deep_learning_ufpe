# Adaptação Hierárquica por Pré-Treino Contínuo (CPT) e Federação de Micro-Modelos com Contrato Canônico para Acervos Judiciais

**Nota de Referência Técnica Consolidada (Marcos M1 a M6) — Subdomínio PJe-TRF3 e Arquitetura Extensível para Roteamento Multi-Tribunal**  
*Centro de Informática (CIn) – UFPE | Especialização em Deep Learning*

| Acervo Bruto (M1) | Massa Deduplicada (M2) | DAPT STJ-IRIS (M3) | Produção Validada (M6) |
| :--- | :--- | :--- | :--- |
| **1.045.341 HTMLs** (`114.175` CNJ-20) | **455.953 docs** (`Drain + TF-IDF`, `2,28×`) | **10,11 h / época** (vs. `40,70 h` em outro regime) | **44.298 docs** (`2,35 docs/s` \| `0` erros) |

Esta Nota de Referência Técnica sintetiza a tese arquitetural, a engenharia de dados e os resultados experimentais auditados (Marcos M1 a M6) sobre o acervo eletrônico do PJe-TRF3. Em oposição a LLMs monolíticos genéricos, demonstra-se que uma **federação de quatro micro-modelos especializados**, ancorada em uma cascata de **Pré-Treino Contínuo (CPT)** hierárquico (Devlin et al., 2019; Souza, Nogueira & Lotufo, 2020; Chalkidis et al., 2020; Gururangan et al., 2020), alcança alta precisão e vazão de produção em GPU única (`6,72 GiB` em disco).

Cada estágio de especialização (*Fundação*, *DAPT*, *TAPT* e *Fine-Tuning*) é preservado como artefato independente e imutável. A especialização ao subdomínio PJe-TRF3 ocorre nas camadas internas de representação a partir de `STJ-IRIS` (STJ, 2024), preservando um **contrato canônico de saída invariante** (**60 classes funcionais** e **11 papéis de entidades nomeadas**). O JSON do M6 já serve à triagem, à distribuição e à instrução. Redes de grafos e gêmeos digitais ficam para o ciclo seguinte. O mesmo contrato habilita extensão multi-tribunal futura via *Semantic / LLM Routing*.

---

## 1. Tese Arquitetural: CPT Hierárquico, Eficiência em Massa Reduzida e Contrato Canônico

### 1.1 Cascata em Camadas Independentes e Reutilizáveis (Gururangan et al., 2020; Chronopoulou et al., 2022)
Para capturar jargão forense local sem sofrer esquecimento catastrófico (McCloskey & Cohen, 1989; Kirkpatrick et al., 2017) e mantendo cada estágio reutilizável como ponto de partida limpo para novas especializações (Chronopoulou et al., 2022):

| Nível | Artefato Preservado | Domínio / Escopo Absorvido | Base na Literatura |
| :--- | :--- | :--- | :--- |
| 1 | `BERT` Original | Sintaxe geral, atenção bidirecional e objetivo MLM. | Devlin et al. (2019) |
| 2 | `BERTimbau-Large` | Português brasileiro geral (`brWaC`, `29.794` subwords). | Souza, Nogueira & Lotufo (2020) |
| 3 | `STJ-IRIS` (Legal-BERT PT) | Domínio judicial geral: normas e léxico de tribunais superiores. | Chalkidis et al. (2020); STJ (2024) |
| 4a | `modelo_stj` (Pós-DAPT) | Subdomínio PJe-TRF3 (previdenciário/cível 1º grau e JEF). | Gururangan et al. (2020) |
| 4b | `modelo_tapt_stj` + SFT | Tarefa específica (Classificação) e cabeças supervisionadas finais. | Gururangan et al. (2020); Chronopoulou et al. (2022) |

### 1.2 Eficiência com Massa Reduzida: Deduplicação, Máscara 4D e Shards Binários Contíguos
Os Marcos M2 e M3 demonstram que treinar com **menos dados** (redução de `2,28×` via `Drain + TF-IDF`) encurta o tempo de parede por época (`~10,1–10,5 h` contra `40,70 h` de uma época do controle). A razão é de relógio, não de qualidade: o controle usa outro vocabulário, outra massa, outro lote e outra cabeça. O tempo menor aparece com:
1. **Máscara de atenção 4D (`[B, 1, L, L]`):** empacotamento FIFO sem contaminação cruzada entre documentos contíguos (Portes et al., 2023; Krell et al., 2021).
2. **Buckets com preservação distribucional:** os 8 buckets mantêm as 139 classes da massa deduplicada (`TVD = 0,00075–0,00093`; ordem curricular na Época 1 e embaralhamento na Época 2). As subamostras fiéis de `dataset_creator/dapt_mlm_*` também conservam essas 139 classes (`TVD ≤ 0,00385`). As pastas `corpus_dapt/corpus_150000`, `corpus_50000` e `corpus_25000` são outro sorteio (80, 55 e 50 tipos; TVD 0,0729, 0,1568 e 0,1716).
3. **Leitura zero-copy (`np.memmap`):** arquitetura de *shards* binários contíguos inspirada no *MosaicML StreamingDataset (MDS)* e no *Megatron-LM* (Shoeybi et al., 2019), eliminando o gargalo de CPU de `JSONL` e `PyArrow`.

### 1.3 Delimitação de Escopo: PJe-TRF3 Validado vs. Roteamento Futuro e Model Soup
- **Validado empiricamente (M1–M6):** apenas o subdomínio **PJe-TRF3** (`60` classes `taxonomia_v1` e `11` papéis BIOES).
- **Extensão futura:** um *Semantic Router / LLM Routing* encaminhando processos de múltiplos tribunais (`EPROC/TJSP`) para federações adaptadas que devolvem exatamente o mesmo contrato JSON canônico.
- **Model Soup:** a média de pesos na mesma bacia (Wortsman et al., 2022; Souza, Monteiro & Zanchettin, 2026) motivou congelar o tronco pós-DAPT. O script `07_soup_tres_sementes.py` foi **formalmente dispensado** neste ciclo. A `receita_treino.json` de M3 não grava semente nem SHA-256 do corpus. A semente 42 do M6 seleciona uma peça por processo e não é a semente do tronco DAPT.

### 1.4 Full CPT em BF16 vs. Adaptadores em Encoders BERT-Large
Nos *encoders* de ~372M parâmetros, o descongelamento completo em `bf16` supera `LoRA/QLoRA` (Hu et al., 2022; Dettmers et al., 2023): consome `< 20 GiB` de VRAM com lote efetivo `64`, atualiza em posto completo os *embeddings* expandidos (`67,2k × 1024`) ligados à cabeça *tied-weights* e evita o custo de desquantização `NF4`.

---

## 2. Captação do Acervo e Proêmio de Rótulos (M1 e Proêmio M5)

- **Captação e Segmentação V1→V2:** `1.045.341` HTMLs (`114.175` processos CNJ-20) $\rightarrow$ `1.042.907` textos limpos $\rightarrow$ `1.041.566` segmentados (`99,87%` de retenção após segregar `1.338` anomalias).
- **Zero-Shot:** `LeNER-large` (Luz de Araujo et al., 2018) obteve `F1-Papel PJe = 0,0000` em `198.048` docs; *Change-Point* SBERT teve `F1-Corte = 0,6297` (`161` FP / `159` TP).
- **Quatro conjuntos disjuntos por CNJ-20:** Segmentação (`250.000` docs), NER Base64 (`279.323` docs, `109.007` treino), Classificação (`248.451` docs via `122.087` moldes `TemplateMaskerAgressivo` + API `DeepSeek-V4-Flash`) e Resumo (`93.120` pares filtrados por SHA-1).

---

## 3. Engenharia de Massa, Retokenização Cased e Shards Binários (M2)

- **Drain + TF-IDF vs. MinHash LSH:** árvores sintáticas de profundidade fixa (He et al., 2017) contra `MinHash LSH` (Broder, 1997; Lee et al., 2022) reduziram `1.041.566` $\rightarrow$ `455.953` docs (`2,28×`, $TV_{\text{tipo}} = 0,2324$, Guiraud `+12,5%`).
- **Expansão Cased (`67,2k`):** baseada em Rust et al. (2021), Tai et al. (2020) e Minixhofer et al. (2022), com ruído $\sigma = 0,01$ nos 16 termos sem subpalavras, reduzindo fertilidade em `-10,99%` (`2,0566 → 1,8305`) e elevando o IEOT BERT-512 de `0,6619` para `0,7242` (`+9,4%`).
- **Ocupação:** ato ordinatório, despacho e certidão somam `57,3%` dos arquivos de origem. O desperdício médio de `[PAD]` no BERT-512 é `33,8%` (IEOT `0,6619`). Na certidão a ocupação cai a `0,3379` (até `66,2%` da janela em `[PAD]`). Sentença e acórdão (`12,96%` dos arquivos) concentram `41,27%` das janelas.
- **IEOT causal** no par `corpus_total` → `corpus_deduplicado`: Qwen `8k` `0,1457 → 0,2079` e `16k` `0,0751 → 0,1099`.
- **Subamostras fiéis e 8 buckets:** `dataset_creator/dapt_mlm_{250k..25k}` preserva `139` classes (`TVD ≤ 0,00385`). Não são as pastas `corpus_dapt/corpus_150000`, `corpus_50000` e `corpus_25000`. Os 8 buckets (Guiraud + Heaps $\beta_H = 0,52$ + comprimento; Bengio et al., 2009) ficam com `TVD = 0,00075–0,00093`.

---

## 4. Pré-Treino Adaptativo (DAPT) e Critério Seletivo de TAPT (M3–M4)

- **DAPT 4D em `bf16`:** `modelo_stj` (`1.407.677` janelas) e `modelo_bert` (`1.454.774` janelas) completaram 2 épocas em `20,22 h` e `20,95 h`. O `trainer_state.json` (salvo antes da última avaliação) registra apenas a avaliação da época 1: `eval_loss` `0,5579` (PPL `1,7470`, `472,6 s`) e `0,5361` (PPL `1,7093`, `490,7 s`). A segunda avaliação em validação, ao fim da época 2, foi executada e gravada em `relatorio_treino.json` (espelhada em `receita_treino.json`): `eval_loss` `0,5133` (PPL `1,6708`, `472,2 s`) e `0,4940` (PPL `1,6389`, `487,2 s`), com perda média de treino final `1,139` e `1,110`. A razão de relógio (`10,1–10,5 h/ép.` contra `40,70 h` do controle `BC-05`) mistura massa, vocabulário, lote e máscara 4D entre regimes distintos, sem equivalência de perda (Muennighoff et al., 2023).
- **Critério Seletivo de TAPT (M4):** executado apenas na Classificação (`50.000` peças, queda de `PPL = 2,1831 → 1,8857` na Época `1,0` [`-13,62%`] e fechamento em `1,9735` na Época `2,0` [`-9,60%` vs. início], `83,4 min`); dispensado formalmente em NER e Segmentação por supervisão densa em janela deslizante.

---

## 5. Fine-Tuning Especializado e Telemetria Global (M5)

Validação estatística com McNemar (1947) e Bootstrap pareado ($N=1.000$; Efron, 1979):
- **Segmentação (`seg_stjiris`):** `Span F1 = 0,99363`, Viterbi Monotônico $O(T)$ (Forney, 1973) zerando `287` saltos inválidos, `-8,77%` tempo vs. controle.
- **NER (`ner_stjiris`):** `Strict Macro F1 = 0,9526` (`f1_cauda = 0,9486`, Monteiro & Zanchettin, 2025), `-10,54%` tokens e `-9,63%` tempo vs. `29,8k`.
- **Classificação (`stjiris_tapt`):** `F1-Macro = 0,8115` (`Acc = 84,09%`, `45×14` classes, `+5,15 pp` em peças `>512` tokens), currículo por PPL (Salazar et al., 2020), *Logit Adjustment* ($\tau^* = 0,25$; Menon et al., 2021, ECE `0,0327 → 0,0283`), **vazão de treino** `53,24 docs/s` e **latência de inferência `bs=1 p50`** de `13,08 ms/doc` (`196,50 docs/s` em lote).
- **Resumo (`s5-nano-pje`):** destilação *sequence-level* (Kim & Rush, 2016) em *Qwen3.5-4B / Gated DeltaNet* (Yang et al., 2025) via LoRA `r=32 BF16` (`ROUGE-L = 0,6866`, dispositivo `89,54%`, ancoragem `98,41%`), fusão `7,83 GiB` $\rightarrow$ `GGUF Q4_K_M` (`2,55 GiB`).
- **Orçamento Global (M3–M5):** `31` corridas concluídas, **147,97 horas líquidas de GPU** em 4 ambientes.

---

## 6. Orquestração em Produção e Validação em Escala (M6)

Pipeline unificado em RTX 5060 Ti + HTTP local `Q4_K_M`: **44.298 processos CNJ-20 válidos** (`0` erros, `0` fallbacks de segmentação, `0` resumos vazios, `403.656` entidades). Os 3 *encoders* consomem `58,31 ms` medianos (`23,65 + 22,25 + 12,41`); com despacho assíncrono (`ThreadPoolExecutor`), o tempo real de parede cai para `~425 ms/doc` (`~2,35 docs/s`), **6,8×** mais rápido que a mediana da soma sequencial (`2.902,28 ms`, distinta da soma das medianas isoladas `58,31 + 2.822,16 = 2.880,47 ms`). Auditoria pontual (`linha 619` de `resposta.jsonl`) confirmou reclassificação de *Sentença* genérica para `decisao_sobrestamento_tema` (`94,07%`) com síntese fiel ao Tema 1209 do STF.

---

## 7. Extensão Multi-Tribunal, Aplicações Sistêmicas e Limitações

- **Semantic Router Futuro (`EPROC/TJSP`):** contrato canônico imutável habilita roteamento multi-tribunal mantendo consumidores agnósticos ao domínio.
- **O que o M6 entrega:** o JSON do orquestrador já sustenta triagem (`1,02%` de abstenção). Redes de grafos, micro-RAG diferencial e gêmeo digital (peça $t$ vs. $t-1$) não foram produzidos neste ciclo.
- **Limitações:** validação pareada pendente diretamente sobre o servidor `GGUF Q4_K_M`, auditoria jurídica estratificada (`50–100` peças) em M6, ausência de `seed`/SHA-256 nos JSONs finais de receita de M3 (e *Model Soup* dispensado), além de TAPT Sequencial/Contrastivo e *Semantic Router* reservados para o ciclo futuro.

---

## 8. Painel Gráfico Comparativo dos Experimentos de Fine-Tuning (M5–M6)

A versão corrigida está em [nota_tecnica_sintetica_tcc_imp.pdf](nota_tecnica_sintetica_tcc_imp.pdf). A figura 4 diferencia o ponto cheio da época 1 (`trainer_state.json`) do ponto aberto da época 2 (`relatorio_treino.json`, `472,2 s` / `487,2 s`) e retira `~4×` do cabeçalho de resumo. A figura 3 restringe o TVD às subamostras `dataset_creator/dapt_mlm_*`.

---

## 9. Referências Bibliográficas Consolidadas

- Bengio, Y., Louradour, J., Collobert, R., & Weston, J. (2009). *Curriculum Learning*. Proceedings of ICML, pp. 41–48.
- Broder, A. Z. (1997). *On the resemblance and containment of documents*. Compression and Complexity of Sequences (IEEE), pp. 21–29.
- Chalkidis, I., Fergadiotis, M., Malakasiotis, P., Aletras, N., & Androutsopoulos, I. (2020). *LEGAL-BERT: The Muppets Straight Out of Law School*. Findings of EMNLP, pp. 2898–2904.
- Chronopoulou, A., Peters, M. E., & Dodge, J. (2022). *Efficient Hierarchical Domain Adaptation for Pretrained Language Models*. Proceedings of NAACL, pp. 1336–1351.
- Dettmers, T., Pagnoni, A., Holtzman, A., & Zettlemoyer, L. (2023). *QLoRA: Efficient Finetuning of Quantized LLMs*. NeurIPS.
- Devlin, J., Chang, M.-W., Lee, K., & Toutanova, K. (2019). *BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding*. Proceedings of NAACL-HLT, pp. 4171–4186.
- Efron, B. (1979). *Bootstrap Methods: Another Look at the Jackknife*. The Annals of Statistics, 7(1), pp. 1–26.
- Forney, G. D. (1973). *The Viterbi Algorithm*. Proceedings of the IEEE, 61(3), pp. 268–278.
- Gururangan, S., Marasović, A., Swayamdipta, S., Lo, K., Beltagy, I., Downey, D., & Smith, N. A. (2020). *Don't Stop Pretraining: Adapt Language Models to Domains and Tasks*. Proceedings of ACL, pp. 8342–8360.
- He, P., Zhu, J., Zheng, Z., & Lyu, M. R. (2017). *Drain: An Online Log Parsing Approach with Fixed Depth Tree*. IEEE ICWS, pp. 33–40.
- Hu, E. J., et al. (2022). *LoRA: Low-Rank Adaptation of Large Language Models*. ICLR.
- Kim, Y., & Rush, A. M. (2016). *Sequence-Level Knowledge Distillation*. Proceedings of EMNLP, pp. 1317–1327.
- Kirkpatrick, J., et al. (2017). *Overcoming catastrophic forgetting in neural networks*. PNAS, 114(13), pp. 3521–3526.
- Krell, M. M., Kosec, M., Perez, S. P., & Fitzgibbon, A. (2021). *Efficient Sequence Packing without Cross-Contamination*. arXiv:2107.02027.
- Lee, K., et al. (2022). *Deduplicating Training Data Makes Language Models Better*. Proceedings of ACL.
- Lin, C.-Y. (2004). *ROUGE: A Package for Automatic Evaluation of Summaries*. ACL Workshop, pp. 74–81.
- Liu, N. F., et al. (2023). *Lost in the Middle: How Language Models Use Long Contexts*. TACL.
- Luz de Araujo, P. H., et al. (2018). *LeNER-Br: A Dataset for Named Entity Recognition in Brazilian Legal Text*. PROPOR, pp. 313–323.
- McCloskey, M., & Cohen, N. J. (1989). *Catastrophic Interference in Connectionist Networks*. Psychology of Learning and Motivation, 24, pp. 109–165.
- McNemar, Q. (1947). *Note on the Sampling Error of the Difference Between Correlated Proportions or Percentages*. Psychometrika, 12(2), pp. 153–157.
- Menon, A. K., et al. (2021). *Long-Tail Learning via Logit Adjustment*. ICLR.
- Minixhofer, B., Paischer, F., & Rekabsaz, N. (2022). *WECHSEL: Effective initialization of subword embeddings for cross-lingual transfer*. Proceedings of NAACL, pp. 3992–4006.
- Monteiro, M., & Zanchettin, C. (2025). *Optimization Strategies for BERT-based Named Entity Recognition*. CIn-UFPE.
- Muennighoff, N., et al. (2023). *Scaling Data-Constrained Language Models*. NeurIPS.
- Park, G., & van der Aalst, W. M. P. (2020). *Action-Oriented Process Mining: Bridging the Gap Between Insights and Actions*. ICPM Workshops.
- Portes, J., et al. (2023). *MosaicBERT: A Bidirectional Encoder Optimized for Fast Pretraining*. NeurIPS, vol. 36.
- Rust, P., et al. (2021). *How Good is Your Tokenizer? On the Monolingual Performance of Multilingual Language Models*. Proceedings of ACL.
- Salazar, J., et al. (2020). *Masked Language Model Scoring*. Proceedings of ACL.
- Shoeybi, M., et al. (2019). *Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism*. arXiv:1909.08053.
- Souza, M., Monteiro, M., & Zanchettin, C. (2026). *Tackling low-resource NER: Exploring model soup, domain adaptation, few-shot and zero-shot strategies*. Applied Soft Computing, Elsevier.
- Souza, F. C., Nogueira, R., & Lotufo, R. (2020). *BERTimbau: Pretrained BERT Models for Brazilian Portuguese*. BRACIS, pp. 403–417.
- Superior Tribunal de Justiça — STJ (2024). *Projeto IRIS: Modelos de Linguagem Jurídicos* (`stjiris/bert-large-portuguese-cased-legal-mlm`).
- Tai, W., et al. (2020). *exBERT: Extending Pre-trained Models with Domain-Specific Vocabulary Under Constrained Training Resources*. Findings of EMNLP.
- van der Aalst, W. M. P. (2016). *Process Mining: Data Science in Action* (2ª ed.). Springer.
- Wortsman, M., et al. (2022). *Model soups: averaging weights of multiple fine-tuned models improves accuracy without increasing inference time*. ICML.
- Yang, S., Kautz, J., & Hatamizadeh, A. (2025). *Gated Delta Networks: Improving Mamba2 with Delta Rule*. ICLR.
