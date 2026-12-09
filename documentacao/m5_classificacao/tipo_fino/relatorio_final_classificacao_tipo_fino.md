# Relatório Final — Classificação de Tipo Fino Funcional (`taxonomia_v1`, 60 classes)

Relatório técnico e acadêmico consolidado do ciclo experimental de **classificação por tipo fino funcional** sobre `secoes.corpo` (`250.000` documentos deduplicados do PJe/TRF3, `198.755` treino / `24.845` validação / `24.851` teste, *zero leakage* de `processo_id`), cobrindo toda a escada experimental em `resumo_experimentos/classificacao/tipo_fino/`: TAPT MLM, perfil estrutural + PPL (`121.735` MD5s), *buckets* em `np.memmap`, sondagens comparativas (`smoke_5060` e `smoke_xl_duelo_5060`) e o **treino completo** (`treino_completo_5060`) comparando o modelo otimizado (**`stjiris_tapt`**, `67.212` tokens) contra o controle sem expansão/ordenação (**`stjiris_desotimizado`**, `29.794` tokens).

---

## 1. Sumário Executivo e Achados Principais

1. **Vitória consistente do modelo otimizado no teste cego integral (`n = 24.851`):**
   - **`stjiris_tapt`** (`67,2k`, DAPT + TAPT + currículo PPL): **`F1-Macro = 0,8115`**, `Accuracy = 0,8409`, `Top-3 = 0,9575`, `PR-AUC = 0,8617`, `ROC-AUC = 0,9851`, `md5_inedito = 0,7213`.
   - **`stjiris_desotimizado`** (`29,8k`, DAPT s/ redução/ordenação): **`F1-Macro = 0,8051`**, `Accuracy = 0,8350`, `Top-3 = 0,9556`, `PR-AUC = 0,8574`, `ROC-AUC = 0,9857`, `md5_inedito = 0,7171`.
   - **Diferença líquida global:** **`+0,64 pp`** em `F1-Macro` (`0,8115` vs. `0,8051`) — **acima do limiar de efeito prático definido no TCC ($\Delta > 0,005$)** — com vantagem em **`45` das `60` classes (`45 × 14`, `1` empate)**.
2. **Prova justa no mesmo orçamento de passos (Passo `9.318` = Época `3.0`):**
   - Embora `stjiris_tapt` tenha rodado `4` épocas (`12.424` passos) e `stjiris_desotimizado` `3` épocas (`9.318` passos), no **ponto exatamente pareado da época `3.0` (passo `9.318`)** na validação integral (`24.845` docs), **`stjiris_tapt` já vencia por `+0,89 pp` em `F1-Macro` (`0,8223` vs. `0,8134`)** e **`+0,64 pp` em `md5_inedito` (`0,7194` vs. `0,7130`)**, além de continuar evoluindo entre `ep 2.5 → 3.0` (`+0,43 pp`) enquanto `stjiris_desotimizado` já havia estagnado (`0,8134 → 0,8134`).
3. **Ganho estrutural decisivo na fronteira de comprimento (`+5,15 pp` em textos truncados `>512`):**
   - Nos documentos que excedem a janela de `512` subtokens (`truncado_cabeca_cauda`), **`stjiris_tapt` atingiu `0,7004` contra `0,6489` do `stjiris_desotimizado` (`+5,15 pp`)**, pois o vocabulário jurídico expandido (`67,2k` vs. `29,8k`) reduz a fragmentação em subpalavras e acomoda mais contexto útil dentro dos mesmos `512` tokens — além de entregar **maior throughput em documentos/segundo (`53,24` vs. `51,65 docs/s`, `-3%` de tempo por época)**.
4. **Cobertura completa das 60 classes:**
   - Ambos os modelos zeraram o número de classes mortas (**`0 / 60` classes com `F1 = 0`**), com `47 / 60` classes acima de `0,70` e `16 / 60` acima de `0,90`. Apenas a classe `decisao_embargos_declaracao` (`n=70`) ficou abaixo de `0,50` (`0,4673` no `tapt` vs. `0,4211` no `desot`, vantagem de `+4,62 pp` para o `tapt`).

---

## 2. Glossário e Legendas de Termos Técnicos e Acadêmicos

| Termo / Sigla | Definição operacional neste TCC |
| --- | --- |
| **Ablação (Estudo Ablativo)** | Experimento controlado em que um componente isolado é removido ou mantido sem otimização para medir sua contribuição real (ex.: `stjiris_tapt` completo vs. `stjiris_dapt` sem TAPT vs. `stjiris_desotimizado` sem expansão/ordenação). |
| **DAPT** (*Domain-Adaptive Pretraining*) | Pós-treinamento MLM sobre corpus jurídico amplo (no caso, `STJ IRIS` / jurisprudência PJe) para adaptar o modelo de linguagem ao domínio legal antes das tarefas supervisionadas. |
| **TAPT** (*Task-Adaptive Pretraining*) | Segundo estágio MLM realizado exclusivamente sobre os textos da tarefa-alvo (`secoes.corpo` do split de treino, `zero leakage` com val/teste), reduzindo a perplexidade antes do fine-tuning. |
| **Mascaramento Determinístico (`k_passes = 4`)** | Avaliação completa de Pseudo-Perplexidade (*Salazar et al., ACL 2020*) particionando os tokens úteis em 4 passagens disjuntas ($(i-1) \bmod 4 = k$), cobrindo `100%` dos tokens de cada template único sem aleatoriedade. |
| **Pseudo-Perplexidade (`PPL`) e `rank_ppl`** | Medida exponencial da NLL média por token ($\exp(\min(\text{NLL}, 40))$) calculada por MD5 único (`121.735` templates) com `modelo_stj` imparcial; `rank_ppl` $\in [0, 1]$ normaliza a posição do documento dentro de sua própria classe. |
| **Rebalanceamento em Dois Níveis (Macro × Micro)** | Combinação entre **schedules virtuais `.npy`** (nível macro: currículo por PPL na Época 1 + dispersão estratificada nas Épocas `2..4`) e ***Mega-Batch Length Bucketing*** (nível micro: ordenação local em super-janelas de `64 × batch` para reduzir `[PAD]`). |
| **Curriculum Learning (`curriculo_ppl_suave`)** | Ordenação pedagógica intra-classe *easy → hard* na Época 1 preservando **`60 / 60` classes já no 1º decil** (`ppl_med 1,51 → 6,38`), seguida de mistura uniforme `(60 classes × 4 quartis PPL)` nas épocas seguintes. |
| **Mega-Batch Length Bucketing** | Estratégia de agrupamento que ordena mini-lotes por comprimento dentro de super-janelas (`64×batch`), reduzindo tokens de preenchimento (`[PAD]`) em **`97,59%`** sem destruir a rampa macro de perplexidade. |
| **LLRD** (*Layer-wise Learning Rate Decay*) | Taxa de aprendizado decrescente das camadas superiores até os embeddings ($\eta_l = \eta_{\text{topo}} \cdot 0,95^{d}$), preservando representações de base e adaptando o topo sem esquecimento catastrófico. |
| **Logit Adjustment ($\tau$)** | Rebalanceamento pós-treino dos logits ($z'_c = z_c - \tau \log P_c$) para corrigir viés das classes majoritárias sem precisar retreinar; com 150k+ documentos, o modelo já calibra bem sozinho ($\tau^* = 0,25$). |
| **OOV (`[UNK]`)** | Percentual de subtokens desconhecidos emitidos pelo tokenizador. Vocabulários menores fragmentam palavras raras em pedaços menores (menos `[UNK]`, porém sequências mais longas e pior aproveitamento da janela `512`). |
| **F1-Macro vs. F1-Weighted** | `F1-Macro` dá peso igual ($1/60$) a cada uma das 60 classes (métrica mais exigente em cauda longa); `F1-Weighted` pondera pelo suporte de cada classe na amostra. |
| **Top-3 Accuracy** | Fração de documentos cuja classe verdadeira está entre as 3 maiores probabilidades preditas pelo modelo (indica utilidade prática em sistemas de triagem/sugestão assistida). |
| **ROC-AUC (OvR) / PR-AUC macro** | Áreas sob as curvas ROC (*One-vs-Rest*) e *Precision–Recall* médias nas 60 classes; `PR-AUC` é particularmente sensível à qualidade de ranqueamento em classes minoritárias. |
| **ECE / NLL / Brier Score** | Métricas de calibração e qualidade probabilística (`ECE` em 15 bins: `< 0,04` indica ótima calibração; `NLL`: entropia cruzada; `Brier`: erro quadrático médio). |
| **MD5 visto vs. MD5 inédito** | `md5_visto`: template textual já presente em outro processo do treino; `md5_inedito`: redação totalmente nova, medindo generalização semântica pura. |
| **Cauda reconvergida** | Documentos originalmente fora das cabeças frequentes (`rotulos_cauda`), recuperados/consolidados via reclassificação na preparação da `taxonomia_v1`. |
| **Truncamento cabeça–cauda** | Recorte aplicado quando o documento excede `512` tokens, preservando metade inicial (exórdio, `255` tok) e metade final (dispositivo/conclusão, `255` tok) de `secoes.corpo`. |
| **Limiar prático ($\Delta > 0,005$) e Empate técnico** | Critério adotado no projeto: diferenças $\Delta \ge 0,5\text{ pp}$ (`0,005`) em métrica primária sobre o teste completo configuram ganho prático relevante; diferenças menores configuram empate técnico. |

---

## 3. Linha do Tempo Cronológica, Cálculo da Pseudo-Perplexidade e Rebalanceamento dos *Buckets*

### 3.1 Cronologia Completa do Pipeline (`TAPT` → `PPL` → *Buckets* → Sondagens → Treino Completo)

| Ordem | Etapa / Experimento (Data UTC / GPU) | Diretório / Artefato | Escopo / Volume | Duração / VRAM | Resultado / Decisão Gerada |
| :---: | --- | --- | --- | --- | --- |
| **1** | **TAPT MLM (`modelo_tapt_stj`)** | `workspace_tapt_l40/saida/modelo_tapt_stj/` | `47.538` janelas `secoes.corpo` (`2` ép., `zero leakage`) | `83,3 min` · `9,27 GiB` *(5060 Ti)* | Perplexidade val: `2,1831 → 1,9735` |
| **2** | **Perfil + Pseudo-Perplexidade (`04/12 00:04Z`)** | `tipo_fino/perfil_etiquetas/` | `198.755` docs · **`121.735` MD5s** (`100%` cob.) | [`perfil_etiquetas_finetuning.py`](../../../transf_experimentos/m5_classificacao/tipo_fino/workspace/novos_experimentos/classificacao/tipo_fino/perfil_etiquetas_finetuning.py) | Escada PPL: `cabeca 2,330 → cauda 2,843 → *_outros 3,318` |
| **3** | **Buckets Físicos + *Schedules* (`04/12 08:25–09:04Z`)** | `tipo_fino/cls_buckets/` | `3` vocabs (`67,2k`, `67,0k`, `29,8k`), `8+1+1` buckets, `4` *schedules* | `220,6s` (`stj`) / `101,1s` (`bert`) / `95,4s` (`desot`) | Compressão `65,93M` vs `68,78M` tok + **`97,59%` econ. padding** |
| **4** | **Sondagem 1 (`smoke_5060`, `04/12 10:12Z`)** | `tipo_fino/smoke_5060/` | `4` modelos · `15k × 1 ép.` (`235` passos, `grad_ckpt=True`) | `~7 min`/mod · `6,66 GiB` · `37,7 docs/s` | **`stjiris_tapt` líder absoluto (`0,3983` / `+5,04 pp` vs `desot`)** |
| **5** | **Sondagem XL (`smoke_xl_duelo_5060`, `04/12 11:22Z`)** | `tipo_fino/smoke_xl_duelo_5060/` | `4` modelos · `40k × 2 ép.` (`1.250` passos, `grad_ckpt=False`) | `~26 min`/mod · `14,44 GiB` · `52,4 docs/s` | Destravou `+39%` vazão; empate `0,719–0,724`; selecionou duelo final |
| **6a** | **Treino Completo `stjiris_tapt` (`04/12 17:20Z`)** | `treino_completo_5060/stjiris_tapt/` | `198.755 × 4 ép.` (`12.424` passos) + test `24.851` | **`251,19 min`** · `14,44 GiB` · **`53,24 docs/s`** | **Vencedor final: `F1 = 0,8115` (`+0,64 pp`), `>512 = +5,15 pp`** |
| **6b** | **Treino Completo `stjiris_desot.` (`04/12 23:21Z`)** | `treino_completo_5060/stjiris_desotimizado/` | `198.755 × 3 ép.` (`9.318` passos) + test `24.851` | `194,81 min` · `13,87 GiB` · `51,65 docs/s` | `F1 = 0,8051` · `Acc = 0,8350` · saturado na `ep 3.0` |

> **Nota técnica sobre a pasta de resultados:** o diretório `treino_completo_5060/back/` contém um backup intermediário do `stjiris_tapt` preservado antes da segunda corrida, motivo pelo qual o comparativo automático gerado por `--comparar-raiz` listou `stjiris_tapt` duas vezes. Todas as análises deste relatório utilizam exclusivamente as pastas canônicas `treino_completo_5060/stjiris_tapt/` e `treino_completo_5060/stjiris_desotimizado/`.

### 3.2 Operações Executadas para Calcular a Pseudo-Perplexidade (`perfil_etiquetas_finetuning.py`)

Para viabilizar o currículo por perplexidade sobre quase `200 mil` documentos sem contaminação do modelo TAPT, [`perfil_etiquetas_finetuning.py`](../../../transf_experimentos/m5_classificacao/tipo_fino/workspace/novos_experimentos/classificacao/tipo_fino/perfil_etiquetas_finetuning.py) executou a seguinte sequência de operações determinísticas:
1. **Deduplicação por assinatura `md5`:** agrupou os `248.451` registros totais dos `3` splits (`198.755` treino + `24.845` val + `24.851` teste) em **`121.735` templates MD5 únicos** de `secoes.corpo` (sem tags de seção).
2. **Escolha imparcial do avaliador MLM:** carregou **`modelo_stj` (pós-DAPT, sem TAPT)** em `bfloat16`, evitando que os `47.538` documentos vistos no TAPT tivessem perplexidade artificialmente deflacionada.
3. **Recorte estrutural cabeça–cauda (`max_length = 512`):** textos acima de `510` tokens úteis tiveram exatamente os `255` primeiros tokens concatenados aos `255` últimos (`[CLS] + cabeça_255 + cauda_255 + [SEP]`), ordenados por comprimento para reduzir padding durante a inferência MLM.
4. **Mascaramento determinístico em $K = 4$ passes (`k_passes = 4`, *Salazar et al., ACL 2020*):** em cada template de comprimento $L$, os tokens de conteúdo ($1 \le i < L-1$) foram particionados em 4 grades determinísticas $M_k = \{i \mid (i - 1) \bmod 4 = k\}$. Com `batch = 64`, cada lote passou exatamente 4 vezes pelo `BertForMaskedLM`, acumulando as perdas `cross_entropy` em **`float64`** de modo que `100%` dos tokens válidos fossem preditos exatamente uma vez.
5. **Conversão para PPL e rank percentil intra-classe:**
   $$\text{NLL}_{\text{média}}(d) = \frac{1}{N_{\text{tok}}(d)} \sum_{k=0}^{3} \sum_{i \in M_k(d)} \Big(-\log P_{\text{MLM}}(x_i \mid x_{\setminus M_k(d)})\Big), \qquad \text{PPL}(d) = \exp\!\big(\min(\text{NLL}_{\text{média}}(d),\ 40{,}0)\big)$$
   A seguir, calculou-se o **rank percentil intra-classe (`rank_pct_ppl_intraclasse` $\in [0, 1]$)** dentro de cada uma das 60 etiquetas (isolando a variação de estilo por classe da dificuldade linguística real) e o agrupamento nos **6 arquétipos** (`intermediaria = 30`, `heterogenea_redacional = 10`, `dispersa_polimorfica = 10`, `tipica_padronizada = 4`, `rara_tipica = 3`, `atipica_residual = 3`).

### 3.3 Distribuição Física dos *Buckets* (`cls_buckets`) e Rebalanceamento em Dois Níveis

A criação dos *buckets* físicos em [`dataset_creator_bert_cls.py`](../../../transf_experimentos/m2_dataset/dataset_creator/workspace/novos_experimentos/base_comum/dataset_creator/dataset_creator_bert_cls.py) e sua leitura no treino via [`ordenador_buckets_cls.py`](../../../transf_experimentos/m5_classificacao/tipo_fino/workspace/novos_experimentos/classificacao/tipo_fino/ordenador_buckets_cls.py) realizam um **rebalanceamento estruturado em dois níveis** (armazenando cada peça uma única vez em `np.memmap` e permutando índices por época via *schedules* `.npy`):

#### Nível A — Distribuição Física dos `8` Shards de Treino + Val/Teste (`particionar_buckets_estratificados`)
Cada classe $c \in \{0..59\}$ tem seus documentos ordenados por comprimento estimado e distribuídos ciclicamente nos `8` shards com deslocamento `(c * 7 + i) % 8`. Assim, **todos os `8` buckets de treino carregam mistura idêntica das 60 classes e da mediana de PPL (`2,568–2,597`)**:

| Modelo (`cls_buckets`) | `buckets_treino` (`8` shards) Docs / shard | Tokens Úteis (Treino) | Preenchimento Médio | `ppl_mediana` nos Shards | Val (`24.845`) + Teste (`24.851`) | Total Corpus (`3` splits) |
| --- | :---: | ---: | ---: | :---: | :---: | ---: |
| **`stjiris` (`67.212`)** | `24.841–24.849` (`198.755`) | **`52.782.227`** | **`51,87%`** | `2,5683 .. 2,5965` | `6,58M` + `6,56M` tok | **`65.930.427` tok (`-4,14%` vs `desot`)** |
| `bertimbau_large` (`67.030`) | `24.841–24.849` (`198.755`) | `53.519.391` | `52,59%` | `2,5683 .. 2,5965` | `6,68M` + `6,66M` tok | `66.851.419` tok (`-2,80%` vs `desot`) |
| `stjiris_desotimizado` (`29.794`) | `24.841–24.849` (`198.755`) | `55.057.268` | `54,11%` | `2,5683 .. 2,5965` | `6,87M` + `6,85M` tok | `68.777.704` tok *(baseline)* |

Detalhamento por shard em [`cls_buckets/stjiris/receita_manifesto.json`](../../../transf_estatisticas/m5_classificacao/tipo_fino/cls_buckets/stjiris/receita_manifesto.json) (comprovando o balanceamento uniforme):

| Shard (`stjiris`) | `n_docs` | `tokens_uteis_totais` | Preenchimento | `ppl_mediana` |
| --- | ---: | ---: | ---: | ---: |
| `bucket_000` / `bucket_001` | `24.842` / `24.841` | `6.596.923` / `6.595.541` | `51,87%` / `51,86%` | `2,5683` / `2,5810` |
| `bucket_002` / `bucket_003` | `24.843` / `24.843` | `6.603.921` / `6.599.910` | `51,92%` / `51,89%` | `2,5896` / `2,5763` |
| `bucket_004` / `bucket_005` | `24.849` / `24.849` | `6.598.797` / `6.594.626` | `51,87%` / `51,83%` | `2,5915` / `2,5885` |
| `bucket_006` / `bucket_007` | `24.845` / `24.843` | `6.595.674` / `6.596.835` | `51,85%` / `51,86%` | `2,5965` / `2,5813` |
| `bucket_val_000` / `bucket_test_000` | `24.845` / `24.851` | `6.583.210` / `6.564.990` | `51,75%` / `51,60%` | `2,5701` / `2,5871` |

#### Nível B — Rebalanceamento Pedagógico via *Schedules* Virtuais por Pseudo-Perplexidade (`curriculo_ppl_suave`)
O gerador produziu 4 estratégias permutáveis (`disperso_equilibrado`, `curriculo_ppl_suave` [padrão adotado], `fases_clean_first` com `139.632` docs na ép. 1 via `rank_ppl <= 0,70`, e `curriculo_ppl_com_cap_md5` com `183.882` docs limitando templates repetidos):
- **Na Época 1 (`_schedule_curriculo_epoca1`):** cada exemplo recebe o escore $\text{score}(d) = \text{rank\_ppl}_c(d) + \mathcal{U}(-0{,}12,+0{,}12) + 0{,}06\cdot\mathbb{I}[\text{cauda}]$ e é posicionado proporcionalmente $(j+0{,}5)/N_c$ dentro da classe $c$, garantindo presença simultânea das **`60 / 60` classes desde o Decil 1** com progressão monotonicamente crescente de dificuldade.
- **Nas Épocas `2..4` (`_schedule_disperso_equilibrado`):** os exemplos são agrupados em **`240` estratos (`60 classes × 4 quartis de PPL`)** e intercalados de forma uniforme ao longo da época, evitando esquecimento das peças fáceis ou viés de cauda tardia.
- **Rebalanceamento Micro em Tempo Real (*Mega-Batch Length Bucketing*):** antes de entregar à GPU, `BatchSamplerOrdenadoPorEpoca` agrupa janelas locais de `64 × batch_size` documentos, ordena por comprimento para aplicar *Dynamic Padding* múltiplo de `8` e embaralha os mini-lotes na janela — gerando **`97,59%` de economia de padding** sem romper a curva de PPL.

| Regime do `curriculo_ppl_suave` (`n = 198.755`) | Decil `D01` (`ppl_med` / `rank` / `cauda`) | Decil `D03` | Decil `D05` | Decil `D08` | Decil `D10` (`ppl_med` / `rank` / `cauda`) | Classes no `D01` |
| --- | :---: | :---: | :---: | :---: | :---: | ---: |
| **Época 1 (Rampa Easy → Hard)** | **`1,5132`** / `0,0689` / `26,63%` | `1,9334` / `0,2410` | `2,4340` / `0,4424` | `3,5659` / `0,7473` | **`6,3828`** / `0,9250` / `45,83%` | **`60 / 60`** |
| **Épocas 2, 3 e 4 (Disperso `60×4`)** | `2,580–2,589` / `0,494–0,495` / `~34,8%` | `2,581–2,583` | `2,583–2,592` | `2,578–2,587` | `2,571–2,584` / `0,494–0,495` / `~34,6%` | **`60 / 60`** |

*(Essa dinâmica decil a decil explica exatamente o comportamento observado nas curvas da Seção 6: o Decil 10 concentrado em `ppl_med = 6,3828` e `45,83%` de cauda causa a queda sincronizada na avaliação exata da época `1.0`, seguida pelo salto de `+16–18 pp` na época `1.5` quando o schedule passa para a dispersão estratificada!)*

---

## 4. Testes de *Smoke* em Ordem Cronológica e Cadeia de Seleção do `STJ-IRIS + DAPT + TAPT + 67,2k`

Antes do treino integral, uma escada de dois estágios de *smoke* na **RTX 5060 Ti** validou hiperparâmetros de hardware e filtrou os 4 competidores ([`comparacao_modelos_sondagem.md`](comparacao_modelos_sondagem.md)):
1. **Sondagem 1 (`smoke_5060`, `15k × 1 ép.`, `04/12 10:12Z`):** regime conservador (`grad_ckpt=True`, `6,66 GiB`, `37,7 docs/s`) mostrou **vantagem expressiva de eficiência amostral do `stjiris_tapt` (`F1-Macro = 0,3983` / `0,5139` c/ LA)** frente a `stjiris_dapt` (`0,3920`), `bertimbau_dapt` (`0,3778`) e `stjiris_desotimizado` (`0,3479`, **`-5,04 pp`**).
2. **Sondagem XL (`smoke_xl_duelo_5060`, `40k × 2 ép.`, `04/12 11:22Z`):** validou a sonda automática de VRAM sem `gradient_checkpointing` e sem `torch.compile`, elevando a vazão para **`52,40 docs/s` (`+39,0%`)**. Na média Val+Teste (`12k` docs), os 4 modelos ficaram em faixa estreita (`0,7194–0,7240`), com **`stjiris_tapt`** liderando na Validação (`0,7334`, `ROC-AUC = 0,9836`, `27` vitórias por classe) e **`stjiris_desotimizado`** empatando no Teste (`0,7206`) — tornando obrigatório o **duelo completo em `198.755` docs** entre a pipeline otimizada (`stjiris_tapt`) e o controle ablativo (`stjiris_desotimizado`).
3. **Por que `stjiris_tapt` (`67,2k + DAPT + TAPT`) foi escolhido ao final do ciclo:** ao contrário de Segmentação e NER (onde a janela deslizante anula o custo do truncamento), na classificação limitada a `512` subtokens o modelo completo **`stjiris_tapt`** converteu o ganho de vocab + TAPT + currículo PPL em **vitória prática acima do limiar $\Delta > 0,50\text{ pp}$ (`+0,64 pp` no teste global; `+0,89 pp` pareado na época `3.0`; `45 × 14` classes)**, **`+1,52 pp` em cauda reconvergida** e **`+5,15 pp` em peças truncadas `>512`**, mantendo ainda **`+3,08%` maior velocidade** (`53,24` vs. `51,65 docs/s`).

---

## 5. Comparativo Completo entre Modelos (`treino_completo_5060`)

### 5.1 Duelo Integral (`198.755` treino · `24.845` validação · `24.851` teste cego)

| Métrica / Dimensão | `stjiris_tapt` (`67,2k`, 4 ép.) | `stjiris_desotimizado` (`29,8k`, 3 ép.) | Diferença (`tapt − desot`) |
| --- | ---: | ---: | ---: |
| **Arquitetura / Vocab / Parâmetros** | `67.212` · `372,8M` (`1.429 MB`) | **`29.794` · `334,5M` (`1.276 MB`)** | `-38,3M` params no `desot` |
| **OOV `[UNK]` no teste** | `0,298%` | **`0,130%`** | `-0,168 pp` *(mais subtokens)* |
| **Validação (`n=24.845`) — F1-Macro (melhor)** | **`0,8227`** *(ep 3.0: **`0,8223`**)* | `0,8134` | **`+0,93 pp`** *(`+0,89 pp` na ep 3)* |
| **Validação — F1-Weighted / Accuracy** | **`0,8441 / 0,8455`** | `0,8369 / 0,8382` | **`+0,72 / +0,73 pp`** |
| **Validação — `md5_inedito` F1-Macro** | **`0,7167`** *(ep 3.0: **`0,7194`**)* | `0,7130` | **`+0,37 pp`** *(`+0,64 pp` na ep 3)* |
| **Teste (`n=24.851`) — F1-Macro** | **`0,8115`** | `0,8051` | **`+0,64 pp`** *($\Delta > 0,005$)* |
| **Teste — F1-Macro (+Logit Adj. `τ*=0,25`)** | **`0,8104`** | `0,8056` | **`+0,48 pp`** |
| **Teste — F1-Weighted** | **`0,8396`** | `0,8337` | **`+0,59 pp`** |
| **Teste — Precision / Recall macro** | **`0,8167 / 0,8097`** | `0,8120 / 0,8016` | **`+0,47 / +0,81 pp`** |
| **Teste — Accuracy / Top-3 Accuracy** | **`0,8409 / 0,9575`** | `0,8350 / 0,9556` | **`+0,59 / +0,19 pp`** |
| **Teste — PR-AUC macro / ROC-AUC macro** | **`0,8617`** / `0,9851` | `0,8574` / **`0,9857`** | `+0,43 pp` / `-0,06 pp` |
| **Teste — ECE (sem LA / com LA `τ=0,25`)** | `0,0327` / `0,0283` | **`0,0294` / `0,0238`** | `-0,33 pp` / `-0,45 pp` |
| **Teste — NLL / Brier Score** | **`0,5757 / 0,2352`** | `0,5811 / 0,2401` | **`-0,0054 / -0,0049`** |
| **Teste — `md5_visto` / `md5_inedito` F1** | **`0,8618 / 0,7213`** | `0,8482 / 0,7171` | **`+1,36 / +0,42 pp`** |
| **Teste — Quartil `Q1` / `Q4_complexo` PPL** | **`0,8407 / 0,7748`** | `0,8336 / 0,7695` | **`+0,71 / +0,53 pp`** |
| **Teste — Origem `cabeca` / `cauda_reconvergida`** | **`0,8594 / 0,6905`** | `0,8538 / 0,6753` | **`+0,56 / +1,52 pp`** |
| **Teste — `completo_ate_512` / `truncado_cabeca_cauda`** | **`0,7862 / 0,7004`** | `0,7819 / 0,6489` | **`+0,43 / +5,15 pp`** |
| **Teste — Vitórias diretas por classe (60)** | **`45`** | `14` *(1 empate)* | **`+31` classes** |
| **Throughput treino / VRAM pico** | **`53,24 docs/s`** / `14,44 GiB` | `51,65 docs/s` / **`13,87 GiB`** | **`+3,1%` mais rápido** / `+0,57 GiB` |
| **Latência inferência `bs=1` (`p50` / `p95`)** | `13,08 ms` / **`13,10 ms`** | **`13,07 ms`** / `13,10 ms` | empate (~13,1 ms/peça) |
| **Duração real (5060 Ti) / ETA 3 ép. (5060 / L40)** | `251,19m` (`4 ép.`) · **`193,7m / 80,7m`** | `194,81m` (`3 ép.`) · `199,8m / 83,3m` | **`-6,1m` / `-2,6m` por 3 ép.** |

### 5.2 Evolução Completa nas 3 Escalas do Experimento (incluindo os 4 modelos em sondagem)

| Modelo | Sondagem 1 (`15k × 1`, `n=3k`) F1 Teste (`+LA`) | Sondagem XL (`40k × 2`, `n=6k`) F1 Val / Teste | Treino Completo (`198,8k`, `n=24.851`) F1 Val / Teste |
| --- | ---: | ---: | ---: |
| **`stjiris_tapt`** (`67,2k`) | **`0,3983`** (**`0,5139`**) | **`0,7334`** / `0,7137` | **`0,8227` / `0,8115`** |
| **`stjiris_dapt`** (`67,2k`) | `0,3920` (`0,5066`) | `0,7316` / `0,7163` | *(pendente)* |
| **`stjiris_desotimizado`** (`29,8k`) | `0,3479` (`0,4782`) | `0,7242` / **`0,7206`** | `0,8134` / `0,8051` |
| **`bertimbau_dapt`** (`67,0k`) | `0,3778` (`0,5022`) | `0,7273` / `0,7114` | *(pendente)* |

---

## 6. Análise das Curvas, Taxas de Convergência e Tendências

![Comparativo de curvas de treinamento e fatias críticas](../../../transf_estatisticas/m5_classificacao/tipo_fino/treino_completo_5060/comparativo_curvas_treino_completo.png)

*(Artefatos individuais gerados em [`stjiris_tapt/curvas_treino.png`](../../../transf_estatisticas/m5_classificacao/tipo_fino/treino_completo_5060/stjiris_tapt/curvas_treino.png) e [`stjiris_desotimizado/curvas_treino.png`](../../../transf_estatisticas/m5_classificacao/tipo_fino/treino_completo_5060/stjiris_desotimizado/curvas_treino.png).)*

### Progressão época a época na validação integral (`n = 24.845`)

| Época | Step | `stjiris_tapt` `F1` | `stjiris_desot.` `F1` | `tapt` `MD5 inédito` | `desot` `MD5 inédito` | `tapt` `NLL` | `desot` `NLL` |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `0.5` | `1.553` | `0,7001` | **`0,7163`** | **`0,6595`** | `0,6593` | `0,9263` | **`0,8766`** |
| `1.0` | `3.106` | `0,6235` | **`0,6328`** | `0,5811` | **`0,5849`** | `1,2765` | **`1,1917`** |
| `1.5` | `4.659` | `0,7884` | **`0,7910`** | **`0,7083`** | `0,7075` | `0,6262` | **`0,6214`** |
| `2.0` | `6.212` | `0,8073` | **`0,8114`** | `0,7200` | **`0,7215`** | `0,5779` | **`0,5700`** |
| `2.5` | `7.765` | **`0,8180`** | `0,8134` | **`0,7175`** | `0,7110` | `0,5643` | **`0,5607`** |
| `3.0` | `9.318` | **`0,8223`** | `0,8134` | **`0,7194`** | `0,7130` | **`0,5506`** | `0,5579` |
| `3.5` | `10.871` | `0,8220` | — | `0,7173` | — | `0,5509` | — |
| `4.0` | `12.424` | **`0,8227`** | — | `0,7167` | — | **`0,5501`** | — |

### Os 4 regimes observados nas curvas
1. **Época `0.5` — Vantagem aparente do horizonte de 3 épocas:** como `stjiris_desotimizado` usou cronograma cosseno de `9.318` passos (vs. `12.424`), atingiu o pico de *warmup* mais cedo e recebeu LR instantâneo ligeiramente maior no passo `1.553` (`val_f1 = 0,7163` vs. `0,7001`), enquanto em `md5_inedito` ambos já empataram (`0,6595` vs. `0,6593`).
2. **Época `1.0` — Mergulho sincronizado pelo currículo (`curriculo_ppl_suave`):** em ambos os modelos o `val_f1` recuou `~8 pp` exatamente ao fechar a 1ª época (`0,6235` e `0,6328`). Isso **não é instabilidade**, e sim o efeito esperado da segunda metade de `epoca_1.npy` concentrar os documentos de maior perplexidade (`Q4_complexo`), puxando os gradientes temporariamente para os casos mais heterogêneos antes da mistura estratificada da época 2.
3. **Épocas `1.5 → 2.0` — Salto e pico de generalização inédita:** na passagem para a época 2 (onde o currículo mistura faixas de dificuldade), `val_f1_macro` salta `+16–18 pp` (`~0,79 → 0,81`) e `md5_inedito` atinge seu platô alto (`0,7200` no `tapt`, `0,7215` no `desot`).
4. **Épocas `2.5 → 4.0` — Descolamento de teto do `stjiris_tapt` e ausência de overfitting destrutivo:**
   - Entre `ep 2.0` e `ep 3.0`, **`stjiris_desotimizado` saturou cedo** (`0,8114 → 0,8134 → 0,8134`, com `md5_inedito` caindo `0,7215 → 0,7130`).
   - No mesmo intervalo, **`stjiris_tapt` seguiu ganhando** (`0,8073 → 0,8180 → 0,8223`, mantendo `md5_inedito = 0,7194`), ultrapassando o controle na `ep 2.5` e fechando a `ep 3.0` com **`+0,89 pp` de vantagem**.
   - Na `ep 4.0` do `tapt`, a curva entra em platô estável (`0,8223 → 0,8227`, `val_nll = 0,5506 → 0,5501`) — provando **ausência de overfitting destrutivo**, embora o ganho adicional após a época 3 seja pequeno em `F1_macro` (`+0,04 pp`).

---

## 7. Pontos Críticos de Fronteira

### 7.1 Fronteira da janela de 512 subtokens (`+5,15 pp` para `stjiris_tapt`)
- Em `completo_ate_512` (peças curtas e médias que cabem integralmente na janela), a diferença foi moderada (`0,7862` vs. `0,7819`, `+0,43 pp`).
- Em **`truncado_cabeca_cauda`** (peças longas que ultrapassam `512` subtokens), o ganho explodiu para **`+5,15 pp` (`0,7004` vs. `0,6489`)**. Esse é o impacto direto da expansão de vocabulário (`29,8k → 67,2k`): com tokens jurídicos inteiros no vocabulário, cada subtoken carrega mais conteúdo semântico e mais partes da peça cabem antes do corte de `512`.

### 7.2 Fronteira de generalização de templates (`md5_visto` vs. `md5_inedito` e `cauda_reconvergida`)
- Nos `md5_visto` (templates recorrentes de processos inéditos), `stjiris_tapt` abriu `+1,36 pp` (`0,8618` vs. `0,8482`).
- Nos `md5_inedito` (redações nunca vistas no treino), `stjiris_tapt` manteve `+0,42 pp` (`0,7213` vs. `0,7171`), e na **`cauda_reconvergida`** (classes originalmente raras/reclassificadas) abriu **`+1,52 pp` (`0,6905` vs. `0,6753`)**.
- O **Logit Adjustment ($\tau^* = 0,25$)** manteve o `F1-Macro` estável (`0,8104` no `tapt`, `0,8056` no `desot`), mas melhorou a calibração em ambos (`ECE` caiu de `0,0327 → 0,0283` no `tapt` e de `0,0294 → 0,0238` no `desot`).

### 7.3 Fronteiras semânticas entre classes (duelo `45 × 14` e principais confusões)

**Maiores vantagens do `stjiris_tapt` (`45` vitórias no teste):**

| Classe (`taxonomia_v1`) | Suporte | `stjiris_tapt` | `stjiris_desot.` | Ganho `tapt` | Arquétipo |
| --- | ---: | ---: | ---: | ---: | --- |
| `decisao_embargos_declaracao` | `70` | **`0,4673`** | `0,4211` | **`+4,62 pp`** | `heterogenea_redacional` |
| `decisao_indeferimento_pericia` | `165` | **`0,7126`** | `0,6767` | **`+3,59 pp`** | `intermediaria` |
| `acordao_remessa_necessaria` | `44` | **`0,8736`** | `0,8471` | **`+2,65 pp`** | `dispersa_polimorfica` |
| `inicio_cumprimento_sentenca` | `389` | **`0,7794`** | `0,7547` | **`+2,47 pp`** | `intermediaria` |
| `decisao_inadmissao_recurso_especial` | `157` | **`0,8650`** | `0,8415` | **`+2,35 pp`** | `intermediaria` |
| `sentenca_extincao_sem_merito` | `190` | **`0,8861`** | `0,8628` | **`+2,33 pp`** | `heterogenea_redacional` |
| `despacho_prevencao` | `87` | **`0,6936`** | `0,6703` | **`+2,33 pp`** | `intermediaria` |
| `decisao_implantacao_beneficio` | `182` | **`0,6789`** | `0,6558` | **`+2,31 pp`** | `intermediaria` |

**Onde `stjiris_desotimizado` ainda levou vantagem (`14` vitórias):** `intimacao_autodeclaracao_beneficio` (`0,7114` vs. `0,6711`), `certidao_retificacao_autuacao` (`0,7961` vs. `0,7570`), `certidao_outros` (`0,8303` vs. `0,8099`), `certidao_sobrestamento_autos` (`0,9322` vs. `0,9138`) e `decisao_destaque_honorarios` (`0,7133` vs. `0,6996`).

**Fronteiras de maior confusão mútua (pares semanticamente colados no teste `n=24.851`):**
1. **`sentenca_merito_beneficio ↔ sentenca_aposentadoria`:** `107 + 97` (`204` confusões no `tapt`) vs. `121 + 76` (`197` no `desot`) — ambas são sentenças previdenciárias de mérito, diferenciadas sobretudo pelo benefício específico no dispositivo.
2. **`intimacao_manifestacao_prosseguimento ↔ manifestacao_ciencia`:** `74 + 51` (`125` confusões no `tapt`) vs. `77 + 60` (`137` no `desot`) — fronteira tênue entre o ato de intimação para prosseguimento e o despacho/ciência de prosseguimento.
3. **`decisao_impugnacao_cumprimento_sentenca → decisao_homologacao_calculos`:** `33` casos no `tapt` vs. `37` no `desot` — ambas ocorrem na fase de cumprimento de sentença com análise de cálculos.

### 7.4 Desempenho por quartil de perplexidade (`PPL`) e arquétipo estrutural

- **Quartis PPL (`stjiris_tapt` / `stjiris_desotimizado`):** `Q1_facil = 0,8407 / 0,8336` (`+0,71 pp`) · `Q2 = 0,8095 / 0,8111` (`-0,16 pp`) · `Q3 = 0,8005 / 0,7898` (`+1,07 pp`) · `Q4_complexo = 0,7748 / 0,7695` (`+0,53 pp`).
- **Arquétipos (`stjiris_tapt` / `stjiris_desotimizado`):** `rara_tipica` (`0,9859` vs. `0,9789`), `tipica_padronizada` (`0,9698` vs. `0,9671`), `dispersa_polimorfica` (`0,9009` vs. `0,8922`), `intermediaria` (`0,8480` vs. `0,8426`), `heterogenea_redacional` (`0,8152` vs. `0,8029`, **`+1,23 pp`**) e `atipica_residual` (`0,7740` vs. `0,7808`).

---

## 8. Síntese Transversal no TCC e Recomendações Finais

1. **Coerência entre as 3 tarefas do TCC:**
   - Em **Segmentação** (~`0,998`) e **NER completo** (~`0,95`), o sinal local/estrutural permite que modelos com DAPT desordenado alcancem empate técnico no limite superior após treino integral.
   - Na **Classificação fina em 60 classes**, onde a decisão depende do **sentido semântico global da peça inteira** e de nuances em peças longas, a trilha otimizada (`stjiris_tapt`: DAPT organizado + vocabulário `67,2k` + TAPT + currículo PPL) entregou **ganho prático confirmado no teste integral (`+0,64 pp` global, `45 × 14` classes, `+1,52 pp` em cauda reconvergida e `+5,15 pp` em peças truncadas `>512`)**.
2. **Modelo recomendado para inferência em produção/sandbox:** **`stjiris_tapt`** salvo em `resumo_experimentos/classificacao/tipo_fino/treino_completo_5060/stjiris_tapt/melhor_checkpoint/`, opcionalmente com **Logit Adjustment `tau=0,25`** quando se priorizar menor erro de calibração (`ECE = 0,0283`) para cortes por limiar de confiança.
3. **Uso eficiente da RTX 5060 Ti:** `3` épocas com `--sem-gradient-checkpointing --auto-batch-vram --vram-folga-gib 1.25` rodam o corpus completo de `198.755` docs em **`~3 h 15 min`**, tornando desnecessário o aluguel de L40 quando se treina 1–2 modelos finais (mantendo exatamente a mesma qualidade matemática).
