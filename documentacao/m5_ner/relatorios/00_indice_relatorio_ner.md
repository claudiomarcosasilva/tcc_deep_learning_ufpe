# Relatório Final Consolidado — NER Jurídico em Papéis Processuais (`BIOES` / `CNJ-20`)

Suíte modular de relatórios técnicos e acadêmicos da trilha de **Reconhecimento de Entidades Nomeadas (NER)** sobre o corpus do PJe/TRF3, cobrindo desde o fracasso estrutural do **Zero-Shot** até os **treinamentos completos de 3 épocas em NVIDIA L40 (48 GB)** em `resumo_experimentos/ner/finetune/modelos_treinados/`.

---

## Mapa dos Relatórios

| Documento | Escopo e Conteúdo | Principais Figuras / Artefatos |
| --- | --- | --- |
| **[`00_indice_relatorio_ner.md`](00_indice_relatorio_ner.md)** *(este arquivo)* | Sumário executivo, jornada evolutiva cronológica, cadeia de decisão pelo `STJ-IRIS (67,2k + DAPT)` e **glossário acadêmico** (20 termos técnicos) | Quadro evolutivo completo |
| **[`01_zeroshot_e_arquitetura_treino.md`](01_zeroshot_e_arquitetura_treino.md)** | **Ordem cronológica da preparação:** Proêmio **Zero-Shot (`NER-01`, `NER-10`, `NER-11`)** como indício de arquitetura `BERT Large (24 camadas)` + expansão `67,2k`/DAPT, escolha do formato **`BIOES`** + `ViterbiBIOES`, dataset `bioes_cnj20`, **distribuição integral dos *buckets* (`bucket_000..007`)** e histórico dos *smokes* | `sonda.json`, [`manifesto_bioes_cnj20.json`](../../../transf_estatisticas/m5_ner/dataset_bioes_cnj20/bioes_cnj20/manifesto_bioes_cnj20.json), [`receita_manifesto.json`](../../../transf_estatisticas/m5_ner/dataset_bioes_cnj20/bioes_buckets/stjiris/receita_manifesto.json) |
| **[`02_comparativo_modelos_e_convergencia.md`](02_comparativo_modelos_e_convergencia.md)** | Comparativo integral dos 3 modelos completos (`ner_stjiris`, `ner_bert`, `ner_stjiris_desotimizado`), salto *Smoke → Full*, análise das **curvas de convergência** (`ep 0.5..3.0`), custos na L40 e veredito ablativo ($\Delta > 0,005$) | [`comparativo_curvas_ner_full.png`](../../../transf_estatisticas/m5_ner/finetune/modelos_treinados/comparativo_curvas_ner_full.png) |
| **[`03_analise_entidades_fronteiras_e_fatias.md`](03_analise_entidades_fronteiras_e_fatias.md)** | Desempenho por entidade (11 classes), redução de erro de fronteira (*boundary error*), assimetria *precision × recall*, fronteiras de deduplicação/comprimento/currículo e síntese transversal do TCC | [`comparativo_entidades_fatias_ner.png`](../../../transf_estatisticas/m5_ner/finetune/modelos_treinados/comparativo_entidades_fatias_ner.png) |
| **[`../finetune/relatorio_final_ner_finetune.md`](../finetune/relatorio_final_ner_finetune.md)** | **Relatório Final Unificado dentro de `ner/finetune/`** (espelho estrutural da Classificação): reúne cronologia, `BIOES`, *buckets*, curvas **ROC / PR / Calibração**, matriz de confusão e veredito final | [`curvas_roc_pr_calibracao_ner.png`](../../../transf_estatisticas/m5_ner/finetune/modelos_treinados/curvas_roc_pr_calibracao_ner.png) |
| **[`../finetune/comparacao_modelos_sondagem_ner.md`](../finetune/comparacao_modelos_sondagem_ner.md)** | **Sondagens (*Smoke* `15k×1`) e Extrapolação (`22,2×`)**: viabilidade, erro temporal (`+3,7%..+4,6%`), invariância VRAM e contração de dispersão (*spread*) | [`extrapolacao_smoke_vs_full_ner.png`](../../../transf_estatisticas/m5_ner/finetune/modelos_treinados/extrapolacao_smoke_vs_full_ner.png) |

---

## Sumário Executivo: Jornada Evolutiva do NER (Ordem Cronológica)

| Estágio Experimental (Cronologia) | Modelo / Configuração | Massa Avaliada | `f1_cauda` | `strict_micro` | `strict_macro` | Achado / Decisão Gerada |
| --- | --- | --- | ---: | ---: | ---: | --- |
| **1a. Proêmio Zero-Shot (`NER-01`)** | `ner-bert-large` (**24 camadas**, LeNER) | Validação PJe *(prev.)* | **`0,0000`** | — | — | `recall_mencao_overlap = 0,8398` (`recall c/ tipo = 0,7057`): **indício de que encoders Large (24 camadas) capturam melhor a sintaxe jurídica** |
| **1b. Proêmio Zero-Shot (`NER-10`, 21/11)** | `dominguesm/legal-bert-ner-base` (**12 cam.**) | `27.932` docs (`211k` spans) | **`0,0000`** | — | — | `mencao_overlap F1 = 0,4073` (`recall = 0,6663`), `f1_lener = 0,0363`, **`0` papel processual** |
| **1c. Proêmio Zero-Shot (`NER-11`, 23/11)** | `pierreguillou/ner-bert-base-lener` (**12 cam.**) | `27.932` docs (`211k` spans) | **`0,0000`** | — | — | `mencao_overlap F1 = 0,5023` (`recall = 0,7997`), `f1_lener = 0,0348`; exige supervisão `BIOES` |
| **2. Preparação `BIOES` + Buckets (30/11)** | `bioes_cnj20` + `bioes_buckets` (`stjiris 67,2k`) | `279.323` docs (`3` splits) | — | — | — | `0` colisões CNJ-20; vocabulário `67,2k` reduz janelas em **`-9,07%`** e tokens em **`-10,82%`** |
| **3. Smoke `bf16` puro** | `bertimbau_large` (`15k × 1 ép`, val) | `3.000` docs | `0,7883` | `0,7026` | `0,6068` | *Underflow* numérico do AdamW em `step ~750` (`loss` travou em `0,0512`) |
| **4. Smoke `fp32+bf16` (`NER-14`)** | `bertimbau_large` (`15k × 1 ép`, teste 3k) | `3.000` docs | `0,8804` | `0,8700` | `0,8511` | Pesos mestres `fp32` + `autocast bf16` destravaram o gradiente |
| **5. Bateria Smoke L40 (3 modelos)** | `15k × 1 ép` L40 (`batch=32×1`) | **`28.012` docs** | `0,893–0,898` | `0,887–0,891` | `0,865–0,876` | **`stjiris` liderou `strict_macro` (`0,8763`), `raros` (`0,8326`, `+2,45 pp`) e teve menor ruído pré-Viterbi** |
| **6. Full `ner_stjiris` (`NER-16`, 30/11)** | **`modelo_stj` (`67,2k`, `3 ép`, L40)** | **`28.012` docs** | **`0,9486`** | **`0,9499`** | **`0,9526`** | **Modelo selecionado: empate técnico em F1 + `-9,6%` tempo (`312,3m`), `-13,5%` violações cruas e `+7,5%` docs/s** |
| **7. Full `ner_bert` (`NER-15`)** | `modelo_bert` (`67,0k`, `3 ép`, L40) | **`28.012` docs** | `0,9480` | `0,9497` | **`0,9531`** | **Líder numérico em `strict_macro` (`0,9531`) e `f1_macro_raros` (`0,9587`)** |
| **8. Full `ner_desot.` (`NER-17`)** | `modelo_stj_desotimizado` (`29,8k`, `3 ép`, L40) | **`28.012` docs** | **`0,9506`** | **`0,9514`** | `0,9528` | **Menor `ECE` (`0,00196`), porém `+10,7%` mais lento (`345,6m`)** |

### Cadeia de Decisão para Escolha do `STJ-IRIS + DAPT + Vocab Estendido (67,2k)`

1. **Por que `BERT Large` (`24` camadas) em vez de `Base` (`12`):** o proêmio zero-shot (`NER-01` vs. `NER-10/11`) mostrou que a versão `Large` de 24 camadas sustenta maior cobertura em menções jurídicas extensas (`0,8398` vs. `0,6663–0,7997`).
2. **Por que `STJ-IRIS` em vez de `BERTimbau`:** no `base_comum/tokenizer` (`1,042M` docs), apenas o `STJ-IRIS` estendido para `67.212` peças rompeu o portão de `-10%` em fertilidade (`-10,99%` tokens/palavra vs. `-7,58%` do BERTimbau), e nos *smokes* NER `stjiris` liderou `strict_macro` e `f1_macro_raros`.
3. **Por que `67,2k + DAPT` venceu a ablação contra `29,8k` (`desot`):** no teste integral de `28.012` documentos, a diferença em `f1_cauda` foi estatisticamente irrelevante (`0,20 pp`, bem abaixo do limiar $\Delta > 0,50\text{ pp}$), mas `ner_stjiris` reduziu a carga do corpus em **`-9,07%` janelas (`-10,82%` tokens)**, cortou **`-13,5%` das violações BIOES pré-Viterbi**, treinou em **`-33,3 min` (`-9,6%`)** e entregou **`52,13 docs/s` (`+7,5%`)** na inferência.

---

## Glossário e Legendas de Termos Técnicos e Acadêmicos

| Termo / Sigla | Definição operacional neste TCC |
| --- | --- |
| **Ablação (Estudo Ablativo)** | Comparação controlada mantendo tarefa, hiperparâmetros e splits idênticos e variando apenas o histórico de adaptação (`modelo_stj` vs. `modelo_bert` vs. `modelo_stj_desotimizado` / BC-05) para isolar ganhos causais. |
| **Zero-Shot (NER)** | Aplicação direta de modelos públicos pré-treinados (`LeNER-Br`, `Legal-BERT-NER`) sem nenhum ajuste fino sobre o esquema alvo de papéis processuais do PJe. |
| **Esquema `BIOES`** | Marcação sequencial de fronteiras por token com 5 prefixos: **B** (*Begin*), **I** (*Inside*), **O** (*Outside*), **E** (*End*) e **S** (*Single-token*), separando limites explícitos de entidades multi-palavra e unitárias. |
| **Decodificador `ViterbiBIOES`** | Programação dinâmica pós-inferência que aplica matriz de transição admissível de `40 × 40` tags sobre as log-probabilidades do modelo, garantindo **`0` transições ilegais** (ex.: `O → I-` ou `B-X → E-Y`). |
| **Sliding Window (`512 / 64`)** | Janela deslizante de até `512` tokens com sobreposição (*stride*) de `64` tokens entre janelas consecutivas, preservando contexto nas emendas sem descartar textos longos (*zero spillover loss*). |
| **Particionamento `CNJ-20`** | Isolamento de `treino / validação / teste` por número único de processo (`CNJ-20` = 20 dígitos), garantindo *zero leakage* (nenhum documento de um mesmo processo aparece em mais de um split). |
| **Peso Mestre `fp32` + `autocast bf16`** | Treinamento em precisão mista segura: os pesos de referência e momentos do `AdamW` ficam em `32 bits` (evitando *underflow* de atualizações pequenas), enquanto o *forward/backward* roda em `bfloat16` para máxima velocidade nos Tensor Cores. |
| **`f1_cauda`** | Métrica primária do protocolo NER: média aritmética do F1 estrito dos 3 papéis processuais estratégicos definidos no projeto (`POLO_ATIVO`, `ADVOGADO`, `MAGISTRADO`). |
| **`strict_micro_f1` / `strict_macro_f1`** | Avaliação exata por *span*: exige **fronteira inicial, fronteira final e tipo idênticos** ao ouro; `micro` pondera por quantidade de spans, `macro` dá peso igual às 11 classes. |
| **`relaxed` (`partial_match` / `type_match`)** | Métricas de tolerância parcial: `partial_match` contabiliza acerto proporcional à interseção de tokens; `type_match_ignoring_boundaries` exige sobreposição de mesmo tipo ignorando diferença de borda. |
| **`f1_macro_raros`** | Média macro sobre as classes de menor suporte no corpus (ex.: `VALOR_CAUSA`, `TERCEIRO`, `ORGAO_JULGADOR`, `PRAZO`), sensível à perda de capacidade em cauda longa. |
| **`boundary_error_rate`** | Fração de entidades preditas com o tipo correto (sobreposição ≥ 1 token), porém com início ou fim deslocado em relação ao ouro. |
| **OOV (`[UNK]`)** | Taxa de subtokens desconhecidos emitidos pelo tokenizador. Vocabulários maiores reduzem o número de subtokens por documento (menos janelas e menos padding), com pequena troca em `[UNK]` (`~0,17%` vs. `0,01%`). |
| **ECE / NLL / Brier Score** | Métricas de calibração e qualidade probabilística em nível de token (`ECE`: erro esperado em bins de confiança; `NLL`: entropia cruzada negativa; `Brier`: erro quadrático médio das probabilidades). |
| **ROC-AUC (OvR) / PR-AUC macro** | Áreas sob as curvas ROC e *Precision–Recall* calculadas sobre as probabilidades por classe/entidade; `PR-AUC` destaca qualidade de ranqueamento em tokens positivos raros (não-`O`). |
| **DAPT balanceado vs. `BC-05` (`desotimizado`)** | `modelo_stj`/`modelo_bert` receberam vocabulário jurídico (`~67k`) e DAPT deduplicado/ordenado em buckets; `stjiris_desotimizado` (`BC-05`) manteve o vocabulário original (`29.794`) e DAPT de 1 época sobre corpus bruto sem deduplicação nem ordenação. |
| **Limiar de efeito prático ($\Delta > 0,005$)** | Critério estatístico-operacional definido na trilha NER: variações inferiores a `0,5 pp` (`0,005`) no teste cego completo caracterizam **empate técnico**, deslocando a escolha para eficiência computacional, calibração e custos. |
