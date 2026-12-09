# M2 — Status

## Atualização — `2026-12-07` (Revisão 4 — Desdobramento 5: Pré-Tokenização Offline e Shards Binários)

- Criado o relatório isolado [05_pre_tokenizacao_e_shards.md](05_pre_tokenizacao_e_shards.md) formalizando a arquitetura de pré-tokenização offline e *shards* `np.memmap`, sua genealogia em **MosaicML Streaming (`MDS`)**, **MosaicBERT**, **Megatron-LM IndexedDataset**, **PyArrow IPC** e **RoBERTa Dynamic Masking**, o diferencial autoral (`TVD`, `processo_id`, *Virtual Schedules* `.npy`, `validar_round_trip_memmap` e leitor em `dapt_bert/nucleo.py`) e os 4 contratos binários (MLM/CLM, NER BIOES, Classificação e Segmentação).
- Incorporada a síntese arquitetural formal diretamente na Seção 5 de [03_profiling_ieot_curriculum_e_buckets.md](03_profiling_ieot_curriculum_e_buckets.md), adicionada remissão em [04_fator_curriculum_e_analise_balanceamento.md](04_fator_curriculum_e_analise_balanceamento.md) e atualizado o índice em [relatorio.md](relatorio.md), [objetivo.md](objetivo.md) e [evidencias.md](evidencias.md).

---

## Atualização — `2026-12-07` (Revisão 3 — Desdobramento 4: Fator de Curriculum e Balanceamento)

- Criado o relatório isolado [04_fator_curriculum_e_analise_balanceamento.md](04_fator_curriculum_e_analise_balanceamento.md) detalhando em 6 blocos matemáticos as fórmulas, pesos (`0,45 / 0,40 / 0,15`), temperaturas inter/intra-classe (`Guiraud-Heaps`, `XLM`, `XLM-R`, `UniMax`, `adaptativa`, penalidade anti-template `0,05×`), *water-filling* + Hamilton e mistura `mista_adaptativa`, junto à auditoria das 11 dimensões em `dapt_mlm_{250000..25000}/manifesto.json` e seus benefícios para TAPT e *smoke tests*.
- Integrado no mapa de [relatorio.md](relatorio.md), [objetivo.md](objetivo.md) e [evidencias.md](evidencias.md).

---

## Atualização — `2026-12-07` (Revisão 2 — Consolidação Integral)

**Fechado, revisado e integralmente rastreado.** O pacote documental do marco M2 foi ampliado para incorporar toda a linhagem de refundação de dados, scripts pré-bucket, meta-arquivos e auditoria visual em Plotly:

- Criado o desdobramento [00_refundacao_corpus_ner_segmentacao_e_pipeline.md](00_refundacao_corpus_ner_segmentacao_e_pipeline.md) consolidando `docs/melhorar/`, `processamento_dados/`, os 4 relatórios de refundação em `docs/` (Segmentação V2 `99,87%`, Censo Tri-Modal + diagnóstico `trata_tipo_arquivo` `147` vs `44`, e NER Padrão Limpo V2) e os exportadores/protótipos pré-bucket (`exportadores/` e `scripts_experimentos/ner/`).
- Aprofundado [01_retokenizacao_e_expansao_vocabulario.md](01_retokenizacao_e_expansao_vocabulario.md) com a engenharia dos scripts `scripts_experimentos/preparacao_modelo/01..04_*.py`, detalhe algorítmico da inicialização pela média dos subwords (`tokens_adicionados.joblib`) e contagens totais de tokens verificadas.
- Aprofundado [02_deduplicacao_drain_tfidf_e_invariancia_tvd.md](02_deduplicacao_drain_tfidf_e_invariancia_tvd.md) com as 4 etapas de `manifesto_deduplicacao.json`, evolução `adaptacao/` → `subamostrar_massa_fiel.py`, consistência cruzada entre escalas (`250k↔25k`), catálogo completo dos meta-arquivos e mapeamento das 9 visualizações de [`comparacao_massas.ipynb`](../tratamento_dados/comparacao_massas.ipynb).
- Aprofundado [03_profiling_ieot_curriculum_e_buckets.md](03_profiling_ieot_curriculum_e_buckets.md) com o comparativo multi-arquitetura (`BERT 512`, `Qwen 8k`, `Qwen 16k` diretamente dos JSONs `bert_profiling.json` e `qwen_causal{1,2}_profiling.json`), toda a família de empacotadores `dataset_creator_{bert_mlm,bert_ner,bert_cls,qwen_clm,causal}` e os painéis de [`comparacao_buckets.ipynb`](../tratamento_dados/comparacao_buckets.ipynb).
- Atualizados [relatorio.md](relatorio.md), [objetivo.md](objetivo.md), [evidencias.md](evidencias.md), [gate.md](gate.md) e [destaques.md](destaques.md).

---

## Atualização — `2026-12-07`

**Fechado e consolidado.** O marco M2 passa a **satisfeito** após a consolidação completa das evidências de tokenização, deduplicação estrutural (`Drain + TF-IDF`), invariância por `TVD` nas 7 massas e auditoria dos 8 buckets:

- Relatório principal reestruturado em [relatorio.md](relatorio.md), incluindo o esclarecimento metodológico `Drain + TF-IDF` vs `MinHash LSH`, o argumento de hardware ($O(L^2)$ / `IEOT`), a análise de `TVD` e a síntese para o relatório IEEE.
- Desdobramentos criados: [01_retokenizacao_e_expansao_vocabulario.md](01_retokenizacao_e_expansao_vocabulario.md), [02_deduplicacao_drain_tfidf_e_invariancia_tvd.md](02_deduplicacao_drain_tfidf_e_invariancia_tvd.md) e [03_profiling_ieot_curriculum_e_buckets.md](03_profiling_ieot_curriculum_e_buckets.md).
- Governança atualizada em [objetivo.md](objetivo.md), [evidencias.md](evidencias.md), [gate.md](gate.md) e [destaques.md](destaques.md).

---

## Registro Anterior — `2026-11-29`

Atualização de 29 de novembro de 2026. A pasta `corpus_dapt/corpus_deduplicado` tem **455.953** documentos e **139** tipos (`protocolo.json`). O teto de 500 mil está atendido nessa contagem. O módulo que produz a lista de únicos é `06_deduplicacao_tfidf_template.py` (Template Masking no estilo Drain e TF-IDF intra-classe). MinHash LSH não é o algoritmo desse arquivo. A comparação das fatias está em [../tratamento_dados/relatorio_deduplicacao.md](../tratamento_dados/relatorio_deduplicacao.md). O Draft 4, de 17 de novembro, continua descrevendo a amostra de 888.303. Essa descrição é o resultado daquela data.

---

## Registro Anterior — `2026-11-28`

**Parcial** em 2026-11-28.

Fechado na partição `base_comum/tokenizer` (12 de novembro de 2026) e na partição `dataset_creator` (14 a 16 de novembro de 2026): fertilidade, vocabulário cased, profiling, IEOT, curriculum e amostra BC-04.
