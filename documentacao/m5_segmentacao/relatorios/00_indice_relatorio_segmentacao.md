# Relatório Final Consolidado — Segmentação Estrutural: Rotulagem Densa em 3 Estados Contíguos com Viterbi Monotônico (`CNJ-20`)

Suíte modular de relatórios técnicos e acadêmicos da trilha de **Segmentação Estrutural** sobre o corpus do PJe/TRF3 (`250.000` documentos, `90.401` processos `CNJ-20` disjuntos), formulada metodologicamente como **Rotulagem Densa em 3 Estados Contíguos (`CABECALHO` / `CORPO` / `ASSINATURA`) com Decodificação Viterbi Monotônica ($0 \to 1 \to 2$)** *(em inglês: Dense 3-State Sequence Labeling; forma curta em quadros: **`3-Estados Denso`** / Estados Planos em 3 classes)*. Cobre em **ordem cronológica** desde o proêmio (`Sentence-BERT` / piso por âncoras `SEG-01`), a descoberta forense do truncamento silencioso nos *buckets* iniciais (`old/`) e a suíte de **6 execuções (`3` smokes + `3` treinos completos de `3` épocas em NVIDIA L40 de 48 GB)** persistidas em [`resumo_experimentos/segmentacao/finetune/modelos_treinados/`](../../../transf_estatisticas/m5_segmentacao/finetune/modelos_treinados).

---

## Mapa dos Relatórios

| Documento | Escopo e Conteúdo | Principais Figuras / Artefatos |
| --- | --- | --- |
| **[`00_indice_relatorio_segmentacao.md`](00_indice_relatorio_segmentacao.md)** *(este arquivo)* | Sumário executivo, jornada evolutiva completa (`SEG-01` → `old/` → `Smoke v2` → `Full L40`), confronto oficial das expectativas e **glossário acadêmico** (20 termos) | Quadro evolutivo completo |
| **[`01_fronteira_e_arquitetura_treino.md`](01_fronteira_e_arquitetura_treino.md)** | **Ordem cronológica:** Proêmio (`SBERT` + piso `SEG-01`), **prospecção e literatura** da **Rotulagem Densa em 3 Estados Contíguos (`CABECALHO` / `CORPO` / `ASSINATURA`) com Decodificação Viterbi Monotônica ($0 \to 1 \to 2$)**, engenharia `dataset_cnj20` (`SEG-D01`), **distribuição integral dos *buckets* (`bucket_000..007`)** e auditoria `old/` → `Smoke v2` | [`05_treinar_avaliar_segmentacao.py`](../../../transf_experimentos/m5_segmentacao/finetune/workspace/novos_experimentos/segmentacao/finetune/05_treinar_avaliar_segmentacao.py), [`telemetria_segmentacao.py`](../../../transf_experimentos/m5_segmentacao/finetune/workspace/novos_experimentos/segmentacao/finetune/telemetria_segmentacao.py) |
| **[`02_comparativo_modelos_e_convergencia.md`](02_comparativo_modelos_e_convergencia.md)** | Comparativo integral dos 3 modelos completos (`seg_stjiris`, `seg_bert`, `seg_stjiris_desotimizado`), salto *Smoke v2 → Full*, curvas época a época (`ep1 → ep3`), teste pareado exato de **McNemar** (`±80` e `0` chars), eficiência computacional na L40 e veredito ablativo | [`comparativo_curvas_seg_full.png`](../../../transf_estatisticas/m5_segmentacao/finetune/modelos_treinados/comparativo_curvas_seg_full.png) |
| **[`03_analise_fronteiras_tolerancias_e_sintese_tcc.md`](03_analise_fronteiras_tolerancias_e_sintese_tcc.md)** | Anatomia das fronteiras (`ASSINATURA 100%` × `CORPO 0..±160 chars`), viés direcional, matriz de confusão em tokens (`33,2M–37,0M` tokens), cortes por comprimento/currículo/Top-15 tipos, análise dos `56` erros consensuais e **síntese transversal definitiva dos 3 pilares do TCC (`Segmentação × NER × Classificação`)** | [`comparativo_fronteiras_tolerancias_seg.png`](../../../transf_estatisticas/m5_segmentacao/finetune/modelos_treinados/comparativo_fronteiras_tolerancias_seg.png) |
| **[`relatorio_final_segmentacao_finetune.md`](../finetune/relatorio_final_segmentacao_finetune.md)** | **Relatório consolidado do pilar `segmentacao/finetune/`**: proêmio SBERT/`SEG-01`, justificativa acadêmica da **Rotulagem Densa em 3 Estados Contíguos (`CABECALHO` / `CORPO` / `ASSINATURA`) com Decodificação Viterbi Monotônica ($0 \to 1 \to 2$)**, distribuição dos *buckets* `SEG-D01`, curvas ROC/PR/confiabilidade e veredito ablativo | [`curvas_roc_pr_calibracao_seg.png`](../../../transf_estatisticas/m5_segmentacao/finetune/modelos_treinados/curvas_roc_pr_calibracao_seg.png) |
| **[`comparacao_modelos_sondagem_seg.md`](../finetune/comparacao_modelos_sondagem_seg.md)** | **Comparativo de sondagem e extrapolação `Smoke v2 → Full`**: evolução cronológica (`old/ → Smoke v2`), validação quantitativa do fator linear `~35×`, invariância de VRAM/throughput na L40 e colapso de dispersão entre arquiteturas | [`extrapolacao_smoke_vs_full_seg.png`](../../../transf_estatisticas/m5_segmentacao/finetune/modelos_treinados/extrapolacao_smoke_vs_full_seg.png) |

---

## Sumário Executivo: Jornada Evolutiva da Segmentação Estrutural

| Estágio Experimental | Modelo / Configuração | Massa Avaliada | `CORPO ±80` | `ASSIN ±80` | `Span Exato F1` | `IoU Macro` | Achado Principal |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| **1a. Piso `SEG-01` (condicional)** | Âncoras regex/linha (`01_baseline_ancoras.py`) | `8.825` docs (`35,3%`) | `0,9123` | `1,0000` | `0,4220` | — | Só cobre `35,30%` do teste (`16.177` docs caem em `fallback`) |
| **1b. Piso `SEG-01` (incondicional)** | Âncoras regex/linha (`fallback = erro`) | **`25.002` docs** | **`0,3220`** | **`0,3530`** | **`0,1490`** | — | **Inviável em produção**: falha em `64,70%` do acervo |
| **2. Smoke `v1` (`old/`, trunc.)** | `stjiris / bert / desot` (`15k × 1 ép.`) | `25.002` (`10,45M` tok) | `0,9769–0,9850` | **`0,5716–0,6100`** | `0,6955–0,7216` | `0,8375–0,8568` | **Expôs truncamento de cauda (`assin p99 = 286 chars`) antes do treino L40** |
| **3. Smoke `v2` Oficial (3 modelos)** | `15k × 1 ép.` L40 (*buckets* v2 integrais) | **`25.002` docs** | `0,9896–0,9915` | **`1,0000`** | `0,9760–0,9767` | `0,9968–0,9972` | `--min-cobertura-assinatura 0.98` levou `ASSINATURA` a **`100,00%`** (`~11–13 min`) |
| **4. Full `seg_stjiris` (`SEG-05`)** | **`modelo_stj` (`67,2k`, `3 ép.`, L40)** | **`25.002` docs** | **`0,99656`** | **`1,00000`** | **`0,99363`** | **`0,99882`** | **Líder em `Span F1`, `0 chars` (`99,04%`), `ECE` (`0,000435`) e eficiência (`-8,8%` tempo, `+9,6% docs/s`)** |
| **5. Full `seg_bert` (`SEG-06`)** | `modelo_bert` (`67,0k`, `3 ép.`, L40) | **`25.002` docs** | `0,99608` | **`1,00000`** | `0,99296` | `0,99880` | Forte calibração (`NLL = 0,003288`), porém atrás no teste pareado McNemar (`p < 0,04`) |
| **6. Full `seg_desot.` (`SEG-07`)** | `modelo_stj_desotimizado` (`29,8k`, `3 ép.`, L40) | **`25.002` docs** | **`0,99688`** | **`1,00000`** | `0,99339` | **`0,99893`** | **Empate estatístico com `seg_stjiris` (`p = 0,2912`)**, porém **`+9,6%` mais lento** (`372,6 min`) e pior `NLL` |

---

## Confronto Oficial com as Expectativas (`finetune/expectativas.md`)

Todas as métricas obrigatórias do protocolo em [`finetune/expectativas.md`](../finetune/expectativas.md) foram **superadas com ampla margem** nos `3` modelos completos avaliados no teste cego integral (`25.002` documentos):

| `id_metrica` | Expectativa | `seg_stjiris` (`SEG-05`) | `seg_bert` (`SEG-06`) | `seg_stjiris_desotimizado` (`SEG-07`) | Juízo |
| --- | ---: | ---: | ---: | ---: | --- |
| `taxa_fronteira_corpo` (`±80`) | `>= 0,9000` | `0,99656` (`+9,66 pp`) | `0,99608` (`+9,61 pp`) | **`0,99688`** (`+9,69 pp`) | **Alcançada** |
| `taxa_fronteira_assinatura` (`±80`) | `>= 0,9500` | **`1,00000`** (`+5,00 pp`) | **`1,00000`** (`+5,00 pp`) | **`1,00000`** (`+5,00 pp`) | **Alcançada (teto 100%)** |
| `taxa_ambas_fronteiras_80` | `>= 0,8800` | `0,99656` (`+11,66 pp`) | `0,99608` (`+11,61 pp`) | **`0,99688`** (`+11,69 pp`) | **Alcançada** |
| `violacoes_monotonicas` | `<= 0` | **`0`** *(de `287` cru)* | **`0`** *(de `327` cru)* | **`0`** *(de `308` cru)* | **Alcançada** |
| `iou_macro` | `>= 0,9200` | `0,998824` (`+7,88 pp`) | `0,998801` (`+7,88 pp`) | **`0,998929`** (`+7,89 pp`) | **Alcançada** |
| `ece_token` | `<= 0,0300` | **`0,000435`** (`69×` menor) | `0,000437` (`69×` menor) | `0,000454` (`66×` menor) | **Alcançada** |
| `macro_f1_token` | *informativa* | `0,999025` | `0,998993` | **`0,999078`** | **Registrada** |
| `roc_auc_macro_ovr` | *informativa* | **`0,999951`** | `0,999933` | `0,999919` | **Registrada** |
| `duracao_treino_segundos` | *informativa* | **`20.396,36 s`** (`339,9 min`) | `21.094,37 s` (`351,6 min`) | `22.356,76 s` (`372,6 min`) | **Registrada** |

---

## Glossário e Legendas de Termos Técnicos e Acadêmicos

| Termo / Sigla | Definição operacional neste TCC |
| --- | --- |
| **Ablação (Estudo Ablativo)** | Experimento controlado mantendo arquitetura, hiperparâmetros e splits `CNJ-20` idênticos e variando apenas a base pré-treinada (`modelo_stj` `67,2k` vs. `modelo_bert` `67,0k` vs. `modelo_stj_desotimizado` `29,8k` sem expansão/deduplicação) para isolar efeitos causais de vocabulário e adaptação ao domínio. |
| **Fronteira de Seção / `3-Estados Denso`** | **Forma curta** para **Rotulagem Densa em 3 Estados Contíguos (`CABECALHO` / `CORPO` / `ASSINATURA`) com Decodificação Viterbi Monotônica ($0 \to 1 \to 2$)** (*Dense 3-State Sequence Labeling*, também referida como *Estados Planos em 3 classes*). Partição contígua `[0, b1)`, `[b1, b2)`, `[b2, L)` sem inserção de tags artificiais no texto de entrada. |
| **Piso por Âncoras (`SEG-01`)** | Heurística determinística baseada em prefixos de abertura (`Vistos`, `RELATÓRIO`, `Trata-se`, `Cuida-se`) e marcadores de assinatura eletrônica/magistratura; quando ausentes ou invertidos, classifica o documento como `fallback`. |
| **Viterbi Monotônico (`0 → 1 → 2`)** | Decodificador por programação dinâmica sobre as log-probabilidades em nível de subtoken/caractere que restringe transições exclusivamente ao conjunto $\{0\to 0, 0\to 1, 1\to 1, 1\to 2, 2\to 2\}$, garantindo monotonicidade e `0` regressões estruturais. |
| **Violações Monotônicas do Argmax Cru** | Contagem de tokens no documento onde `argmax(logits)` executa saltos proibidos (`0 → 2`) ou retrocessos (`1 → 0`, `2 → 1`, `2 → 0`) antes da aplicação do decodificador Viterbi. |
| **Reconciliação Triangular (`stride = 64`)** | Algoritmo de fusão de janelas deslizantes de `512` tokens com passo de `64` tokens que pondera cada predição pela distância às bordas da janela ($w_k = \max(1, \min(d_{\text{esq}}, d_{\text{dir}}))$), eliminando ruído de contexto truncado nas emendas. |
| **Tolerância de Fronteira (`±k` chars)** | Critério espacial por documento que considera acertada a fronteira `CORPO` ou `ASSINATURA` quando $\| \hat{b} - b_{\text{ouro}} \| \le k$ caracteres (padrão do TCC: `k = 80`; auditado também em `0`, `≤5`, `≤10`, `≤20`, `≤40` e `≤160`). |
| **Erro Exato (`0 chars`) e `Span Exato F1`** | `0 chars` exige coincidência até o caractere exato da fronteira ($\hat{b} = b_{\text{ouro}}$); `Span Exato F1` mede micro/macro F1 exigindo que os intervalos exatos `(start, end, label)` das `3` seções coincidam integralmente com o ouro. |
| **`IoU Macro`** | Média aritmética da Interseção sobre União (*Intersection over Union* / índice de Jaccard em caracteres/spans) das classes `CABECALHO`, `CORPO` e `ASSINATURA`. |
| ***Label Shift* (Malik et al., 2022)** | Cabeça linear auxiliar binária opcional (`--usar-label-shift`) proposta por Malik et al. (NLLP/EMNLP 2022) para explicitar transições entre seções com perda $L_{\text{BCE}}$ ponderada (`lambda_shift=0,5`, `pos_weight=15,0`) e bônus nos arcos `0→1` e `1→2` do Viterbi. |
| **Truncamento Silencioso e `--min-cobertura-assinatura`** | Bug identificado na primeira geração de *buckets* (`old/`), que descartava janelas finais de peças longas e suprimia `ASSINATURA` em ~`39%–43%` dos casos; corrigido pela trava `--min-cobertura-assinatura 0.98` na geração de `buckets_cnj20` v2. |
| **Particionamento `CNJ-20` e Distância `TV`** | Separação disjunta de treino/validação/teste pelo número de processo de `20` dígitos (`0` colisões), verificada pela Distância de Variação Total ($TV = \frac{1}{2}\sum_i |p_i - q_i| \le 0,02$) em `tipo_documento`, `faixa_curriculum` e `classe_densidade`. |
| **`faixa_curriculum`** | Estratificação estrutural por complexidade/extensão do documento (`facil`, `intermediario`, `dificil`) preservada nos splits `SEG-D01`. |
| **Precisão Mista (`fp32 master + bf16 autocast`)** | Treinamento com pesos de referência e estados do AdamW mantidos em `float32` (prevenindo *underflow* de gradiente) e operações matriciais aceleradas em `bfloat16` nos Tensor Cores Ada Lovelace (`L40`). |
| **`SDPA` e `TF32`** | *Scaled Dot-Product Attention* nativo do PyTorch 2.x combinado à aritmética `TensorFloat-32` habilitada em GPUs Ada/Ampere (`sm_89`). |
| **OOV (`[UNK]`)** | Taxa de subtokens fora do vocabulário emitidos pelo tokenizador. Vocabulários expandidos (`~67k`) comprimem sequências e janelas às custas de fração residual em `[UNK]` (`0,186%` no `stjiris` vs. `0,034%` no `desot`). |
| **`ECE` / `NLL` / `Brier Score`** | Métricas de calibração em nível de token (`ECE`: erro esperado em `15` bins de confiança; `NLL`: entropia cruzada; `Brier`: erro quadrático médio das probabilidades preditas). |
| **`ROC-AUC (OvR)` / `PR-AUC Macro`** | Áreas sob as curvas ROC (*One-vs-Rest*) e *Precision–Recall* avaliadas nas probabilidades por classe de token sobre `33,2M–37,0M` tokens. |
| **Teste Pareado Exato de McNemar** | Teste não-paramétrico exato aplicado nos `25.002` documentos pareados de teste comparando discordâncias (`só modelo A acerta` vs. `só modelo B acerta`) para distinguir diferença estatística real de empate técnico. |
| **Limiar de Efeito Prático ($\Delta > 0,005$)** | Regra transversal adotada no TCC: diferenças inferiores a `0,5 pp` (`0,005`) na métrica primária de avaliação cega definem **empate técnico**, transferindo o critério de decisão para precisão exata, calibração e eficiência computacional. |
