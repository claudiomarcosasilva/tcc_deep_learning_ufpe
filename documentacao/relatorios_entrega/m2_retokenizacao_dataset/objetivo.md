# M2 — Objetivo

Quatro frentes integradas, nesta ordem de dependência técnica:

1. **Refundação de corpus, segmentação V2 e saneamento NER pré-bucket:** consolidação estrutural da raiz (`docs/melhorar/`, `processamento_dados/`), recuperação de *edge cases* de segmentação (`99,87%` retidos em `1.041.566` docs), censo tri-modal (`1.042.907` textos), diagnóstico do bug `trata_tipo_arquivo` (`147` vs `44` classes) e refundação NER (`pipeline_ner_consolidado.py`, `exportadores/` e detecção de vazamentos em `01_montar_dataset_ner.py`).
2. **Vocabulário *cased* estendido com inicialização informada (`scripts_experimentos/preparacao_modelo/`):** medição de fertilidade antes e depois, preservação de caixa e acento (`do_lower_case=False`, `--sem-marcas`) e inicialização dos novos vetores pela média dos subtokens originais (`03_estender_vocabulario.py`, fallback na média global da matriz, mapa persistido em `tokens_adicionados.joblib`).
3. **Deduplicação estrutural abaixo de `500.000` documentos únicos e redução fiel de escala:** executada por **Template Masking estilo Drain + TF-IDF intra-classe** (`06_deduplicacao_tfidf_template.py`, evolução justificada frente ao `MinHash LSH` para documentos processuais estruturados), removendo minutas cartorárias repetitivas sem descartar peças raras e provando invariância por **Total Variation Distance (`TVD`)** nas subamostras estratificadas (`250k` a `25k` via `subamostrar_massa_fiel.py`).
4. **Profiling multi-arquitetura (`512/8k/16k`) e família de buckets binários `np.memmap`:** modelagem por Riqueza de Guiraud + Lei de Heaps ($\beta_H = 0,52$), temperaturas $P_i$ e $I_d$, salto de ocupação tensorial (`IEOT`), particionamento `zero leakage` por `processo_id` e *Sequence Packing* sem contaminação cruzada (`_motor_buckets_dataset.py` e empacotadores MLM/NER/CLS/CLM).

## O que este marco afirma como fechado

- Segmentação V2 validada em **`1.041.566` documentos (`99,87%`)** e NER Padrão Limpo V2 consolidado (`dados_experimentos/ner/`, `279.323` docs globais, `0` erros de offset na mini).
- Vocabulários *cased* estendidos (`67.212` no `STJ-IRIS` e `67.030` no `BERTimbau-large`) e queda de fertilidade (`2,0566 → 1,8305`, `-10,99%`; janela de `512` ampliada de `249,0` para `280,0` palavras).
- Massa deduplicada abaixo do teto de `500.000`: **`455.953` documentos únicos** (`139` tipos, redução `2,28×` sobre `1.041.566`), com manifesto SHA-256 (`manifesto_deduplicacao.json`).
- Subamostras fiéis (`250k`, `200k`, `150k`, `50k`, `25k`) com `TV_tipo` entre `0,000169` e `0,003850` (`0,000403` em `150k`, `139/139` tipos, `faltantes = 0`).
- Profiling multi-arquitetura (`BERT 512`: `IEOT 0,6619 → 0,7242`; `Qwen 8k`: `0,1457 → 0,2079`; `Qwen 16k`: `0,0751 → 0,1099`) e **8 buckets** de treinamento (`433.242` linhas, `TV_tipo` entre `0,00075` e `0,00093`) com família binária completa (`MLM`, `NER`, `CLS`, `CLM`).

## Documentação Relacionada

- Relatório principal: [relatorio.md](relatorio.md)
- Desdobramento 0 (Refundação e Pré-Buckets): [00_refundacao_corpus_ner_segmentacao_e_pipeline.md](00_refundacao_corpus_ner_segmentacao_e_pipeline.md)
- Desdobramento 1 (Retokenização e Embeddings): [01_retokenizacao_e_expansao_vocabulario.md](01_retokenizacao_e_expansao_vocabulario.md)
- Desdobramento 2 (Deduplicação e TVD): [02_deduplicacao_drain_tfidf_e_invariancia_tvd.md](02_deduplicacao_drain_tfidf_e_invariancia_tvd.md)
- Desdobramento 3 (Profiling Multi-Arquitetura e Buckets): [03_profiling_ieot_curriculum_e_buckets.md](03_profiling_ieot_curriculum_e_buckets.md)
- Desdobramento 4 (Fator de Curriculum e Balanceamento): [04_fator_curriculum_e_analise_balanceamento.md](04_fator_curriculum_e_analise_balanceamento.md)
- Desdobramento 5 (Pré-Tokenização e Shards Binários): [05_pre_tokenizacao_e_shards.md](05_pre_tokenizacao_e_shards.md)
- Análises e cadernos em `tratamento_dados/`: [../tratamento_dados/00_indice.md](../tratamento_dados/00_indice.md)
