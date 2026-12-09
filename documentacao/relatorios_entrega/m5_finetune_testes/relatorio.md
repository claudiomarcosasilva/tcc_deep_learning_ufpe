# M5 — Relatório Consolidado de Fine-Tuning, Proêmio de Rótulos e Validação dos 4 Micro-Modelos

**Estado do Marco:** **Satisfeito e Fechado** (concluído em GPU entre `2026-11-30` e `2026-12-05`; consolidação documental integral em `2026-12-07`).

Este relatório consolida o **Milestone 5** — a transformação dos modelos fundação de [M3 (`modelo_stj`)](../m3_dapt_fundacao/relatorio.md) e do TAPT de [M4 (`modelo_tapt_stj`)](../m4_taps/relatorio.md) nos **quatro micro-modelos especializados do TCC** pronto-produção para [M6 (`orquestração e artefato`)](../m6_orquestracao_artefato/relatorio.md): **`seg_stjiris` (Segmentação)**, **`ner_stjiris` (NER)**, **`stjiris_tapt` (Classificação de Tipo Fino)** e **`s5-nano-pje-resumo` (Resumo Abstrativo)**.

> **Estrutura do relato:** primeiro documenta-se o **Proêmio de Obtenção e Saneamento dos Rótulos nas 4 Trilhas** (incluindo os algoritmos legados de segmentação e o pipeline multi-estágio de NER via Base64 em `~1/4` dos docs, regex e sondagem `LeNER`), seguido pelos placares integrais de fine-tuning em teste cego disjunto por `CNJ-20`.

---

## Mapa da Documentação do M5

| Documento | Papel e Conteúdo |
| --- | --- |
| **[relatorio.md](relatorio.md)** *(este arquivo)* | Síntese executiva, fluxo ponta a ponta, painel unificado dos 4 micro-modelos campeões, reconciliação de desvios e texto-síntese para o TCC/IEEE |
| **[00_proemio_obtencao_rotulos_4_trilhas.md](00_proemio_obtencao_rotulos_4_trilhas.md)** | Inventário completo de códigos `.py` e correções em código para obtenção de rótulos nas 4 trilhas (`Segmentação V1→V2`, `NER Base64 + Regex + LeNER`, `Classificação Template+LLM` e `Resumo Teacher–Student`) |
| **[01_finetune_segmentacao_e_ner.md](01_finetune_segmentacao_e_ner.md)** | Resultados completos na L40 (`n=25.002` Seg e `n=28.012` NER), extrapolação `Smoke → Full` (`35×` / `22,2×`), McNemar, curvas ROC/PR/ECE e escolha de `seg_stjiris` e `ner_stjiris` |
| **[04_analise_profunda_segmentacao_viterbi_buckets_e_ablacoes.md](04_analise_profunda_segmentacao_viterbi_buckets_e_ablacoes.md)** | Aprofundamento de Segmentação (`3-Estados Denso`): formato `np.memmap`, reacerto de buckets `v1 → v2`, DP Viterbi Monotônico $0 \to 1 \to 2$, confronto `SEG-01` / `Smokes` / `Fulls`, box plots, McNemar e 6 figuras em `figuras_seg/` |
| **[analise_segmentacao_finetune_colab.ipynb](analise_segmentacao_finetune_colab.ipynb)** | Notebook Colab autocontido de Segmentação com metadados `buckets_cnj20`, predições `n=25.002` e código reprodutível |
| **[03_analise_profunda_ner_finetune_ablacoes_e_smokes.md](03_analise_profunda_ner_finetune_ablacoes_e_smokes.md)** | Confronto completo NER: ablações zero-shot (`NER-10`, `NER-11`, `NER-01`), `ner_stjiris` vs. `ner_bert` vs. `ner_stjiris_desotimizado`, pares `Smoke → Full`, box plots (11 entidades / 8 fatias / tok/s), curvas de treino e 6 figuras em `figuras_ner/` |
| **[analise_ner_finetune_colab.ipynb](analise_ner_finetune_colab.ipynb)** | Notebook Colab autocontido com os dados reais extraídos de `resumo_experimentos/ner/` e código Python/matplotlib reprodutível para gráficos, box plots e tabelas |
| **[02_finetune_classificacao_e_resumo.md](02_finetune_classificacao_e_resumo.md)** | Duelo `stjiris_tapt` vs. controle na RTX 5060 Ti (`n=24.851`, `+5,15 pp` em `>512`), currículo PPL e destilação `S5-nano` LoRA BF16 (`RES-01..RES-05`, GGUF `Q4_K_M`) |
| **[06_analise_profunda_classificacao_ppl_tapt_e_60_classes.md](06_analise_profunda_classificacao_ppl_tapt_e_60_classes.md)** | Aprofundamento de Classificação (`60` classes): PPL determinística (`k=4`), `cls_buckets` + `curriculo_ppl_suave` + *Mega-Batch* (`97,59%` pad), escada `15k → 40k → 198,8k`, duelo `45 × 14`, box plots, LA $\tau^*=0,25$ e 6 figuras em `figuras_cls/` |
| **[analise_classificacao_finetune_colab.ipynb](analise_classificacao_finetune_colab.ipynb)** | Notebook Colab autocontido de Classificação com perfis das 60 classes, decis PPL, curvas, confusões e gráficos reprodutíveis |
| **[05_analise_profunda_resumo_destilacao_lora_fusao_e_gguf.md](05_analise_profunda_resumo_destilacao_lora_fusao_e_gguf.md)** | Aprofundamento de Resumo: destilação *black-box* Teacher–Student com LoRA BF16 (`30k`), otimização de *smokes* (`b2 → b4 [OOM] → b4+GC`), fusão `res_03_s5_fundido_bf16`, GGUF `Q4_K_M` (`1/3`), box plots, Bootstrap e 6 figuras em `figuras_resumo/` |
| **[analise_resumo_finetune_colab.ipynb](analise_resumo_finetune_colab.ipynb)** | Notebook Colab autocontido de Resumo com dados pareados (`N=2.500`), auditoria binária `safetensors`/`GGUF` e gráficos reprodutíveis |
| **[objetivo.md](objetivo.md)** · **[evidencias.md](evidencias.md)** · **[gate.md](gate.md)** · **[status.md](status.md)** · **[destaques.md](destaques.md)** | Governança, matriz de evidências auditadas, gate satisfeito, destaques e histórico |

---

## Fluxo Ponta a Ponta do Milestone 5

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

## 1. Síntese do Proêmio: Como Nasceram os Rótulos nas 4 Trilhas

Conforme detalhado no código-fonte inventariado em [00_proemio_obtencao_rotulos_4_trilhas.md](00_proemio_obtencao_rotulos_4_trilhas.md):

1. **Segmentação (Algoritmo Legado DOM → Motor V2 de Alta Retenção → `CNJ-20`):** o parser V1 ([`segmenta_documento.py`](../../../preparacao_datasets/tratamento_de_dados/validacao/segmenta_documento.py)) ancorado em `div.folha`, brasão e `"Assinado eletronicamente por:"` acertava `~95%` dos documentos, mas falhou em `55.410` casos de cabeçalho longo (`> 15` linhas). O motor V2 ([`pipeline_segmentador.py`](../../../experimentos/classificadores/segmentacao/pipeline_segmentador.py) + [`04_run_tratador_retencao_edge_cases.py`](../../../experimentos/classificadores/segmentacao/04_run_tratador_retencao_edge_cases.py)) isolou `10` submotivos forenses (títulos espaçados `1C`, vazamentos de *Tópico síntese* `2B`, falso `RE_POLOS` no corpo `2A`, páginas de login `3A`), recuperando **`99,87%`** (`1.041.566` docs). Em seguida, [`01_preparar_dataset_segmentacao_cnj20.py`](../../../novos_experimentos/segmentacao/dataset_segmentacao_cnj20/01_preparar_dataset_segmentacao_cnj20.py) e [`02_gerar_buckets_segmentacao.py`](../../../novos_experimentos/segmentacao/dataset_segmentacao_cnj20/02_gerar_buckets_segmentacao.py) converteram `250.000` documentos para texto plano puro (zero tags sintéticas) com trava `--min-cobertura-assinatura 0.98`, elevando a detecção de assinatura nos buckets `v2` de `57,2%–61,0%` (`v1`) para `100,00%`.
2. **NER (Base64 em `~1/4` dos Processos + Batimento Regex + Sondagem Zero-Shot `LeNER` → `BIOES`):** em `1.045.341` HTMLs, **`279.326` (`26,72%`)** continham atributos Base64 `data-polo`/`data-mostrar`, decodificados com higienização URL-safe e recomposição de *padding* ([`extrai_pseudo_ner.py`](../../../preparacao_datasets/tratamento_de_dados/profiling/extrai_pseudo_ner.py)). O batimento em múltiplas fases (`03_run`, `03_1_run`, `04_run` + [`pipeline_ner_consolidado.py`](../../../experimentos/experimento_ner/pipeline_ner_consolidado.py)) resolveu polimorfismo `dict` vs. `list`, promoveu `21.150` dos `26.510` parciais, tratou aditivamente `81.278` docs sem `data-polo`, extraiu 6 entidades acessórias limpas sem *boilerplate* e resolveu colisões por `(start, -(end - start))`. Na etapa zero-shot ([`RELATORIO_PERFORMANCE_NER.md`](../../../experimentos/experimento_ner/descoberta_zero_shot/RELATORIO_PERFORMANCE_NER.md)), **`LeNER-large` (`24` camadas)** confirmou alta cobertura de menções (`recall = 0,8398`), mas exibiu **`f1_papel = 0,0000`** e `4,90M` predições fora do esquema — razão pela qual o dataset `BIOES` final (`279.323` docs → `109.007` treino balanceado `CNJ-20`) preservou exclusivamente os rótulos ratificados por **Base64 + Regex em código** sem contaminá-los com falsos positivos do LeNER.
3. **Classificação (`taxonomia_v1` `60` classes) e Resumo (`RES-D01` `93.120` pares):** na classificação, a suíte [`prospecta_api/`](../../../novos_experimentos/classificacao/prospecta_api/README.md) consumiu os `122.087` moldes `agressivo` (`-51,17%` de chamadas pagas frente a `250k` docs + **ofuscação prévia de nomes/dados sensíveis via placeholders `<NOME_PROPRIO>`, `<COD_PREV>`, `<NUM>`**), rotulou e reconvergiu a cauda via API (\$7,83 na Rodada 1, `248.641` docs em `60` classes); já no resumo, o corpus `resumo_maior/` (`107.183` peças) foi produzido via API Runcrate com `deepseek-ai/DeepSeek-V4-Flash-0731` (script externo dedicado de geração de resumos, `--reasoning-effort none`, preferência pelo dispositivo em `PROMPT.txt`) e filtrado por SHA-1, comprimento e `RX_META_RECUSA` para `93.120` pares disjuntos por `61.605` `CNJ-20`.

---

## 2. Placar Unificado dos 4 Micro-Modelos Campeões Entregues para M6

| Tarefa | Modelo Campeão (Artefato Final) | Base M3 / M4 (Vocab) | Massa & Split (`CNJ-20` disjunto) | Métrica Primária no Teste Cego | Ganho vs. Piso / Controle | Calibração / Confiabilidade | Hardware & Tempo |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **1. Segmentação Estrutural** | [`seg_stjiris`](../../../resumo_experimentos/segmentacao/finetune/modelos_treinados/seg_stjiris/) *(3-Estados + Viterbi)* | `modelo_stj` (`67.212`) | `199.996` / `25.002` / `25.002` (`90.401` proc.) | **`Span F1 = 0,99363`**, `CORPO ±80 = 0,99656`, `ASSIN = 1,00000` | vs. `SEG-01` (`Span F1 = 0,1490` / `CORPO = 0,3220`); empate `p=0,2912` vs. `desot` com **`-8,77%` tempo** | **`ECE = 0,000435`**, `ROC-AUC = 0,99995`, **`0`** violações | L40 (`339,9 min`), `39,24 docs/s` |
| **2. NER Jurídico (`BIOES`)** | [`ner_stjiris`](../../../resumo_experimentos/ner/finetune/modelos_treinados/ner_stjiris/) *(40 tags + ViterbiBIOES)* | `modelo_stj` (`67.212`) | `109.007` bal. / `27.824` / `28.012` (`75.310` proc.) | **`f1_cauda = 0,9486`**, `strict_macro = 0,9526`, **`dedup = 0,9788`** | vs. Zero-Shot **`0,0000`**; empate no teto vs. `desot` com **`-9,63%` tempo**, **`-13,5%` violações cruas** e liderança em `dedup` | `ECE = 0,00279`, `ROC-AUC Macro Ent. = 0,99994` (`OvR = 0,99992`), **`0`** violações | L40 (`312,3 min` wall; `302,9 min` tr.+eval), `52,13 docs/s` |
| **3. Classificação (`60` classes)** | [`stjiris_tapt`](../../../resumo_experimentos/classificacao/tipo_fino/treino_completo_5060/stjiris_tapt/) *(so corpo Head+Tail)* | `modelo_tapt_stj` (`67.212`) | `198.755` / `24.845` / `24.851` (`90.338` proc.) | **`F1-Macro = 0,8115`**, `Acc = 84,09%`, `Top-3 = 95,75%` | **`+0,64 pp` global**, **`+1,52 pp` cauda**, **`+5,15 pp` `>512` tok** vs. `desot` | `ECE = 0,0327` (`0,0283` c/ LA), `0/60` F1=0 | 5060 Ti (`251,2m` 4 ép.), `53,24 docs/s`, `14,44 GiB` |
| **4. Resumo Abstrativo** | [`res_03_s5_fundido_bf16`](../../../resumo_experimentos/resumo/finetune/res_03_s5_fundido_bf16/) + [`GGUF Q4_K_M`](../../../resumo_experimentos/resumo/finetune/s5-nano-pje-resumo-Q4_K_M.gguf) | `maritaca-ai/S5-nano` (`LoRA r=32`) | `30.000` / `1.000` (`N=2.500` pareado em BF16 de `93.120`) | **`ROUGE-L = 0,6866`**, `ROUGE-1/2 = 0,7607 / 0,6127` *(em BF16)* | **`+0,4192 ROUGE-L`** vs. extrativo (`p=0,0000`), **`+0,2456`** vs. zero-shot | **`Ancoragem Num. = 98,41%`** *(docs c/ núm.; `98,97%` global)*, **`Dispositivo Acc = 89,54%`**, `0%` `<think>` *(em BF16)* | L40S (`16,29 h`, `38,32 GiB` aloc. / `39.235,6 MB`), GGUF **`2,55 GiB`** |

---

## 3. Tese Unificadora e Reconciliação com o Memorial de `25/11`

1. **Coerência mecanística nos três encoders `BERT-Large`:** quando há janela deslizante (`Segmentação` e `NER`), o modelo de vocabulário menor compensa a fragmentação gerando `+7,6%` a `+10,8%` mais tokens/janelas e empata no teto estatístico ao custo direto de **`~9%–10%` mais horas de GPU**. Quando há **orçamento rígido de `512` tokens** (`Classificação` com corte cabeça–cauda), a compressão vocabular de `67,2k` + DAPT + TAPT + currículo PPL retém mais conteúdo substantivo e converte-se em **ganho qualitativo real (`+0,64 pp` global e `+5,15 pp` em peças `> 512`)**.
2. **Desvios documentados frente ao esboço inicial de `25/11`:**
   - **DataJud `< 150k` e MCR:** a classificação de objetivo via DataJud foi abortada pelo *kill-switch*; em seu lugar nasceu a **`taxonomia_v1` (`60` classes)** sobre `secoes.corpo`, dispensando módulo MCR separado via TAPT + currículo PPL + Logit Adjustment.
   - **Qwen QLoRA → `maritaca-ai/S5-nano` LoRA BF16:** substituído por modelo híbrido *Attention + Gated DeltaNet* nativo para o português jurídico (`RES-03`), fundido em BF16 e quantizado em `Q4_K_M` (`2,55 GiB`) para caber confortavelmente em produção.
   - **Model Soup (`07_soup_tres_sementes.py`):** mantido opcional fora do gate após os vencedores com `seed = 42` superarem isoladamente todas as metas.

---

## Síntese para o Relatório Final (TCC / IEEE)

> No Milestone 5, a obtenção em larga escala dos rótulos *silver* (gerados deterministicamente ou destilados sem auditoria humana estratificada em escala) dependeu de engenharia dedicada em código nas quatro frentes: evolução do segmentador DOM legado (`V1`) para o motor tripartite `V2` de retenção `99,87%` com remoção de tags sintéticas e trava de cobertura da assinatura (`100,00%`); consolidação do NER por decodificação Base64 URL-safe em `26,7%` do acervo, resolução polimórfica `dict/list`, parser limpo de 6 entidades acessórias e sondagem zero-shot com `LeNER-large` (`recall = 0,8398`, `f1_papel = 0,0000`, ratificando os rótulos puramente no pipeline Base64+regex em `BIOES`); rotulagem taxonômica via `prospecta_api/` sobre `122.087` templates agressivos (combinando redução de `51,17%` em tokens pagos com ofuscação prévia de nomes e identificadores pessoais) para `60` classes; e geração Teacher do resumo via API Runcrate (`deepseek-ai/DeepSeek-V4-Flash-0731` sem raciocínio explícito) seguida de curadoria para `93.120` pares livres de meta-recusas e duplicatas SHA-1. Em avaliação cega com isolamento estrito de processo (`CNJ-20` / `processo_id`), a linhagem unificada `STJ-IRIS (67,2k)` combinou **empate estatístico no teto de qualidade + ganho operacional de `~9%–10%` de velocidade** em Segmentação (`seg_stjiris`, `Span F1 = 0,99363`, `-8,77%` tempo L40) e NER (`ner_stjiris`, `f1_cauda = 0,9486`, liderança na fatia `dedup = 0,9788`, `-9,63%` tempo L40) com **ganho qualitativo real** na Classificação sob orçamento fixo de `512` tokens (`stjiris_tapt`, `F1-Macro = 0,8115`, `+0,64 pp` global e `+5,15 pp` em textos truncados `> 512`), enquanto a destilação em BF16 do `maritaca-ai/S5-nano` alcançou `ROUGE-L = 0,6866` (`+0,4192` sobre o piso extrativo, `p = 0,0000`), `98,41%` de ancoragem numérica (`98,97%` global) e `89,54%` de acurácia de dispositivo (em BF16, acompanhada do artefato `GGUF Q4_K_M` de `2,55 GiB` para *serving*).
