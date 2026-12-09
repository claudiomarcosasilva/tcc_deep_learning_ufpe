# M5.6 — Análise Profunda de Classificação de Tipo Fino Funcional (`taxonomia_v1`, 60 Classes, RTX 5060 Ti): Pseudo-Perplexidade (`K=4`), Currículo Suave, TAPT e Duelo Completo

Este documento aprofunda a frente **Classificação de Tipo Fino Funcional (`secoes.corpo`, 60 classes)** do módulo **M5 (`Fine-Tuning e Testes`)**, consolidando todos os dados reais de `docs/experimentos/classificacao/tipo_fino/` (a fonte ficou no repositório de laboratório) e [`resumo_experimentos/classificacao/tipo_fino/`](../../../resumo_experimentos/classificacao/tipo_fino/treino_completo_5060/comparativo_modelos.json): perfil estrutural e Pseudo-Perplexidade ([`perfil_etiquetas/`](../../../resumo_experimentos/classificacao/tipo_fino/perfil_etiquetas/perfil_etiquetas_finetuning.json)), *buckets* e *schedules* ([`cls_buckets/`](../../../resumo_experimentos/classificacao/tipo_fino/cls_buckets/stjiris/receita_manifesto.json)), sondagens ([`smoke_5060/`](../../../resumo_experimentos/classificacao/tipo_fino/smoke_5060_bateria.log), `smoke_xl_duelo_5060/`) e o duelo completo em `treino_completo_5060/` ([`stjiris_tapt/`](../../../resumo_experimentos/classificacao/tipo_fino/treino_completo_5060/stjiris_tapt/relatorio_experimento.json) vs. `stjiris_desotimizado/`).

Para execução interativa no Google Colab com tabelas `pandas`, curvas completas, box plots nas 60 classes, duelo `45 × 14`, *sweep* de *Logit Adjustment* e todas as figuras, abra o notebook autocontido [`analise_classificacao_finetune_colab.ipynb`](analise_classificacao_finetune_colab.ipynb).

---

## 1. Pipeline de Perfil (`K=4` Passes PPL), *Buckets* (`np.memmap`) e Rebalanceamento em Dois Níveis

```mermaid
flowchart LR
    P1["Perfil & PPL K=4 (modelo_stj DAPT)\n198.755 docs | 121.735 MD5s (100%)\n6 arquetipos | Escala float64"] -->|"8 Shards Estratificados\ncabeca_cauda 50%/50% (512 tok)"| B1["cls_buckets np.memmap\nstjiris 67,2k: 65,93M tok (-4,14%)\nbertimbau 66,85M | desot 68,78M"]
    B1 -->|"Nivel Macro: Schedules .npy\nEp. 1: D01->D10 (60/60 classes)\nEp. 2..4: Disperso 60x4 quartis"| S1["Mega-Batch Length Bucketing\nJanela 64xbatch + pad mult. 8\nEconomia de padding = 97,59%"]
    S1 -->|"Sondagens RTX 5060 Ti\n15k (GC) -> 40k (--auto-batch-vram)"| F1["Duelo Completo (n=24.851 teste)\nstjiris_tapt (F1=0,8115 | +5,15 pp >512)\nvs stjiris_desotimizado (0,8051)"]
```

![Perfil PPL, Currículo Suave e Rebalanceamento Micro Mega-Batch](figuras_cls/02_perfil_ppl_curriculo_e_megabatch_buckets_cls.png)

### 1.1 Cálculo Determinístico de Pseudo-Perplexidade (`perfil_etiquetas_finetuning.py`)
Conforme [`perfil_etiquetas_finetuning.json`](../../../resumo_experimentos/classificacao/tipo_fino/perfil_etiquetas/perfil_etiquetas_finetuning.json) e [`ppl_run.log`](../../../resumo_experimentos/classificacao/tipo_fino/perfil_etiquetas/ppl_run.log), a estimativa de dificuldade textual cobriu **`121.735` templates `md5` únicos (`100%` dos `248.451` docs dos 3 splits)** sem vazamento do modelo TAPT:
- **Avaliador imparcial (`modelo_stj` pós-DAPT, sem TAPT):** evita que os `47.538` documentos vistos no TAPT de M4 exibam perplexidade artificialmente reduzida.
- **Mascaramento determinístico em $K = 4$ passes (*Salazar et al., ACL 2020*):** para cada template recortado em `cabeca_cauda` (`512` tokens), os tokens úteis são particionados em 4 grades determinísticas $(i-1)\bmod 4 = k$, acumulando $\text{NLL}$ em `float64` para todos os tokens e calculando $\text{PPL}(d) = \exp(\min(\text{NLL}_{\text{média}}(d), 40{,}0))$ e `rank_pct_ppl_intraclasse` $\in [0, 1]$ dentro de cada classe.
- **Mapeamento em 6 arquétipos estruturais (`perfil_etiquetas_finetuning.csv`):** `intermediaria` (`30`), `heterogenea_redacional` (`10`), `dispersa_polimorfica` (`10`), `tipica_padronizada` (`4`), `rara_tipica` (`3`) e `atipica_residual` (`3`), com escala natural de PPL (`cabeca = 2,330 → cauda = 2,843 → *_outros = 3,318`).

### 1.2 Rebalanceamento em Dois Níveis (`cls_buckets` × `curriculo_ppl_suave` × *Mega-Batch*)
- **Nível Macro — Shards físicos estratificados + *Schedules* Virtuais (`relatorio_schedules.json`):** cada classe é distribuída ciclicamente nos 8 shards (`24.841–24.849` docs/shard, mediana PPL idêntica entre `2,5683` e `2,5965`). A estratégia padrão **`curriculo_ppl_suave`** ordena a **Época 1** em rampa *easy → hard* com **`60/60` classes presentes desde o Decil `D01`** (`ppl_med = 1,5132`, `26,63%` cauda) até o Decil `D10` (`ppl_med = 6,3828`, `45,83%` cauda); nas **Épocas 2–4**, alterna para dispersão estratificada (`60 classes × 4 quartis PPL`, mantendo `~2,58` uniforme em todos os decis).
- **Nível Micro — *Mega-Batch Length Bucketing* e Compressão Vocabular:** agrupando mini-lotes ordenados em super-janelas de `64 × batch` com *dynamic padding* múltiplo de `8`, o ordenador da Época 1 reduziu os tokens `[PAD]` de **`48.978.285` para `1.178.605` (`97,59%` de economia de padding)** com **`97,82%`** de preenchimento médio útil nos lotes, somando-se à economia vocabular do **`stjiris 67,2k` (`65.930.427` tokens totais nos 3 splits vs. `68.777.704` do `29,8k`, `-4,14%`)**.

| Decil (`curriculo_ppl_suave`) | Época 1 `ppl_mediana` (`rank_ppl`) | Época 1 `% Cauda` | Épocas 2–4 `ppl_mediana` (`rank_ppl`) | Classes Cobertas |
| :---: | :---: | ---: | :---: | ---: |
| `D01` | **`1,5132`** (`0,0689`) | `26,63%` | `2,589` (`0,495`) | **`60 / 60`** |
| `D03` | `1,9334` (`0,2410`) | `30,05%` | `2,581` (`0,495`) | `60 / 60` |
| `D05` | `2,4340` (`0,4424`) | `33,24%` | `2,583` (`0,494`) | `60 / 60` |
| `D08` | `3,5659` (`0,7473`) | `38,53%` | `2,578` (`0,494`) | `60 / 60` |
| `D10` | **`6,3828`** (`0,9250`) | **`45,83%`** | `2,571` (`0,495`) | `60 / 60` |

---

## 2. Escada Experimental (`15k` → `40k` → `198,8k`) e Duelo Completo (`n = 24.851`)

![Escada de Sondagens e Teste Cego Integral por Fatia Crítica](figuras_cls/01_escada_sondagens_smoke_xl_vs_duelo_full_cls.png)

### 2.1 Sondagens na RTX 5060 Ti (`smoke_5060` e `smoke_xl_duelo_5060`)

| Estágio (RTX 5060 Ti) | Modelo | Vocab | `Val F1` | `Test F1` | `Test F1 (+LA)` | `MD5 Inédito` | `Q4 Complexo` | `ECE` ↓ | `Docs/s` | VRAM (`GiB`) | Duração (`s`) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Smoke 1** (`15k × 1`, GC=`True`) | **`stjiris_tapt`** | `67.212` | **`0,3895`** | **`0,3983`** | **`0,5139`** | **`0,3453`** | **`0,4025`** | `0,1164` | **`37,69`** | `6,66` | **`415,9`** |
| **Smoke 1** (`15k × 1`, GC=`True`) | `stjiris_dapt` | `67.212` | `0,3840` | `0,3920` | `0,5066` | `0,3427` | `0,4021` | `0,1130` | `37,66` | `6,66` | `416,2` |
| **Smoke 1** (`15k × 1`, GC=`True`) | `bertimbau_dapt` | `67.030` | `0,3665` | `0,3778` | `0,5022` | `0,3224` | `0,3897` | **`0,0990`** | `36,74` | `6,66` | `445,6` |
| **Smoke 1** (`15k × 1`, GC=`True`) | `stjiris_desot.` | `29.794` | `0,3388` | `0,3479` | `0,4782` | `0,2912` | `0,3473` | `0,1359` | `36,92` | **`6,09`** | `444,0` |
| **Smoke XL** (`40k × 2`, GC=`False`) | **`stjiris_tapt`** | `67.212` | **`0,7334`** | `0,7137` | `0,7154` | `0,6547` | `0,6855` | `0,0251` | `52,40` | `14,44` | `1.569,0` |
| **Smoke XL** (`40k × 2`, GC=`False`) | `stjiris_dapt` | `67.212` | `0,7316` | `0,7163` | **`0,7198`** | `0,6599` | `0,6872` | `0,0276` | **`52,41`** | `14,44` | **`1.568,7`** |
| **Smoke XL** (`40k × 2`, GC=`False`) | `bertimbau_dapt` | `67.030` | `0,7273` | `0,7114` | `0,7055` | `0,6679` | `0,6905` | **`0,0241`** | `51,76` | `14,44` | `1.588,2` |
| **Smoke XL** (`40k × 2`, GC=`False`) | `stjiris_desot.` | `29.794` | `0,7242` | **`0,7206`** | `0,7189` | **`0,6744`** | **`0,6975`** | `0,0305` | `50,79` | **`13,87`** | `1.618,4` |

### 2.2 Duelo Completo Canônico (`treino_completo_5060`, `198.755` Treino / `24.851` Teste Cego)

| Métrica / Fatia Crítica (`n = 24.851`) | `stjiris_tapt` (`67,2k`, `4` ép.) | `stjiris_desotimizado` (`29,8k`, `3` ép.) | Diferença (`tapt − desot`) |
| :--- | ---: | ---: | :--- |
| **Parâmetros (`vocab` / `OOV [UNK]`)** | `372,8M` (`67.212` / `0,298%`) | **`334,5M`** (`29.794` / **`0,130%`**) | `-38,3M` params |
| **Validação (`n=24.845`) — `F1-Macro` (melhor / ep `3.0`)** | **`0,8227`** *(`0,8223` pareado)* | `0,8134` | **`+0,93 pp`** *(`+0,89 pp` no passo `9.318`)* |
| **Teste (`n=24.851`) — `F1-Macro`** ★ | **`0,811451`** | `0,805095` | **`+0,64 pp` ($\Delta > 0,005$)** |
| **Teste — `F1-Macro` (+Logit Adj. `τ* = 0,25`)** | **`0,810397`** | `0,805645` | **`+0,48 pp`** |
| **Teste — `F1-Weighted` / `Accuracy` / `Top-3`** | **`0,8396 / 0,8409 / 0,9575`** | `0,8337 / 0,8350 / 0,9556` | **`+0,59` / `+0,59` / `+0,19 pp`** |
| **Teste — `PR-AUC` / `ROC-AUC` macro** | **`0,8617`** / `0,9851` | `0,8574` / **`0,9857`** | `+0,43 pp` / `-0,06 pp` |
| **Teste — `ECE` (`sem LA` / `com LA τ*=0,25`) / `NLL`** | `0,0327` / `0,0283` / **`0,5757`** | **`0,0294` / `0,0238`** / `0,5811` | Melhor NLL (`-0,0054`) no `tapt` |
| **Teste — `md5_visto` / `md5_inedito`** | **`0,8618 / 0,7213`** | `0,8482 / 0,7171` | **`+1,36 pp` / `+0,42 pp`** |
| **Teste — `cabeca` / `cauda_reconvergida`** | **`0,8594 / 0,6905`** | `0,8538 / 0,6753` | **`+0,56 pp` / `+1,52 pp`** |
| **Teste — `completo_ate_512` / `truncado_cabeca_cauda`** | **`0,7862 / 0,7004`** | `0,7819 / 0,6489` | **`+0,43 pp` / `+5,15 pp`** *(decisivo)* |
| **Vitórias por classe (`60`) / Classes mortas (`F1=0`)** | **`45`** / **`0`** | `14` *(1 emp.)* / **`0`** | **`+31` classes** para `stjiris_tapt` |
| **Vazão / VRAM / Latência `bs=1 p50`** | **`53,24 docs/s`** · `14,44 GiB` · `13,08 ms` | `51,65 docs/s` · **`13,87 GiB`** · `13,07 ms` | **`+3,08%` mais rápido** |

> **Nota de auditoria sobre os logs e `protocolo.json`:** o arquivo [`protocolo.json`](../../../resumo_experimentos/classificacao/tipo_fino/protocolo.json) na raiz de `tipo_fino/` registrou o último ponto gravado na fila cronológica (`stjiris_desotimizado_curriculo_ppl_suave_full`, `04/12 23:21Z`, `0,805095`), enquanto [`total_5060_treino_comp.log`](../../../resumo_experimentos/classificacao/tipo_fino/total_5060_treino_comp.log) e [`comparativo_modelos.json`](../../../resumo_experimentos/classificacao/tipo_fino/treino_completo_5060/comparativo_modelos.json) listaram `stjiris_tapt` duas vezes devido ao subdiretório backup `treino_completo_5060/back/`. Todas as análises deste relatório consideram estritamente os dois diretórios canônicos finais.

---

## 3. Anatomia das Curvas e do Mergulho Sincronizado na Época `1.0`

![Curvas de Treino, Mergulho na Época 1.0 e Convergência NLL](figuras_cls/03_curvas_treino_mergulho_curriculo_e_convergencia_cls.png)

1. **Época `0.5` (`step 1.553`):** com horizonte cosseno de 3 épocas (`9.318` passos vs. `12.424`), `stjiris_desotimizado` recebe LR instantâneo maior no início (`0,7163` vs. `0,7001`), enquanto ambos empatam em `md5_inedito` (`0,6593` vs. `0,6595`).
2. **Época `1.0` (`step 3.106`) — Mergulho intencional do currículo:** ambos os modelos caem `~8 pp` (`0,6235` e `0,6328`). Trata-se do efeito direto do Decil `D10` de `curriculo_ppl_suave` (`ppl_med = 6,3828`, `45,83%` cauda), que submete os exemplos redacionais mais atípicos exatamente no fechamento da 1ª época.
3. **Épocas `1.5 → 2.0` (`steps 4.659–6.212`):** ao iniciar a mistura uniforme `60 × 4 quartis`, `val_f1_macro` salta **`+16–18 pp`** (`0,788–0,811`).
4. **Épocas `2.5 → 4.0` — Prova justa no passo `9.318` (`ep 3.0`):** `stjiris_desotimizado` estagna entre `ep 2.5` e `3.0` (`0,8134 → 0,8134`, `NLL` `0,5607 → 0,5579` e `md5_inedito = 0,7130`), enquanto **`stjiris_tapt` continua subindo** (`0,8180 → 0,8223`, **`+0,89 pp` pareado no mesmo número de passos**, `NLL = 0,5506 → 0,5501` na `ep 4.0`), confirmando ausência de *overfitting* destrutivo.

---

## 4. Box Plots nas 60 Classes, Arquétipos, Duelo `45 × 14` e Top Confusões

![Box Plots nas 60 Classes, 6 Arquétipos e Quartis PPL](figuras_cls/04_boxplots_60_classes_arquetipos_e_quartis_cls.png)

| Distribuição (`60` Classes, Teste `n = 24.851`) | `Mediana` | `Q1` | `Q3` | `IQR` | `Min / Max` |
| :--- | ---: | ---: | ---: | ---: | :---: |
| **`stjiris_tapt` — `F1` por Classe (`60`)** | **`0,8417`** | `0,7128` | **`0,9081`** | `0,1953` | **`0,4673`** / **`0,9901`** |
| **`stjiris_desotimizado` — `F1` por Classe (`60`)** | `0,8359` | `0,7128` | `0,9048` | `0,1920` | `0,4211` / `0,9802` |
| **`stjiris_tapt` — `F1 MD5 Inédito` (`60`)** | **`0,7267`** | `0,6134` | `0,8410` | `0,2276` | — |
| **`stjiris_desotimizado` — `F1 MD5 Inédito` (`60`)** | `0,7240` | **`0,6287`** | **`0,8431`** | `0,2144` | — |

- **Por que `67,2k` domina `>512` (`+5,15 pp`):** sob orçamento rígido de `512` tokens (`255` cabeça + `255` cauda, sem *sliding window*), expandir o vocabulário de `29.794` para `67.212` reduz a quebra em subpalavras jurídicas e preserva mais cláusulas substantivas antes do truncamento central (`0,7004` vs. `0,6489`). Nos 6 arquétipos, o ganho é consistente em `rara_tipica` (`0,9859` vs `0,9789`), `dispersa_polimorfica` (`0,9009` vs `0,8922`) e `heterogenea_redacional` (**`0,8152` vs `0,8029`, `+1,23 pp`**).

![Duelo 45x14 por Classe e Top Confusões Semânticas](figuras_cls/05_duelo_45x14_classes_e_top_confusoes_cls.png)

- **Duelo `45 × 14` (`1` empate):** os maiores saltos do `stjiris_tapt` acontecem em classes redacionalmente heterogêneas e complexas (`decisao_embargos_declaracao +4,62 pp`, `decisao_indeferimento_pericia +3,59 pp`, `acordao_remessa_necessaria +2,65 pp`, `inicio_cumprimento_sentenca +2,47 pp`, `sentenca_extincao_sem_merito +2,33 pp`), enquanto `stjiris_desotimizado` pontua melhor em poucas classes específicas como `intimacao_autodeclaracao_beneficio` (`-4,03 pp`) e `certidao_retificacao_autuacao` (`-3,91 pp`).
- **Principais confusões residuais (`confusoes_top30.csv`):** pares juridicamente adjacentes como `sentenca_merito_beneficio ↔ sentenca_aposentadoria` (`107 + 97 = 204` no `tapt` vs. `121 + 76 = 197` no `desot.`) e `intimacao_manifestacao_prosseguimento ↔ manifestacao_ciencia` (`74 + 51 = 125` vs. `77 + 60 = 137`), onde o `tapt` reduz o erro de fronteira na segunda dupla e em `decisao_impugnacao_cumprimento_sentenca → decisao_homologacao_calculos` (`33` vs. `37`).

---

## 5. Pós-Calibração (*Logit Adjustment* $\tau^*$), Confiabilidade e Eficiência 5060 Ti

![Logit Adjustment tau, Reliability Diagram e Eficiência RTX 5060 Ti](figuras_cls/06_logit_adjustment_calibracao_e_eficiencia_5060_cls.png)

- **Varredura de $\tau$ e *ECE*:** `Logit Adjustment` em $\tau^* = 0,25$ eleva discretamente `F1-Macro` na validação (`0,8227 → 0,8232`) e melhora o **`ECE` no teste cego de `0,0327` para `0,0283`** (`stjiris_tapt`) sem perda de `F1-Macro` (`0,8104` com LA vs. `0,8115` sem LA), tornando-o recomendável para regras de negócio baseadas em limiar de confiança.
- **Eficiência local (`RTX 5060 Ti`, `15,48 GiB`):** desligar `gradient_checkpointing` com `--auto-batch-vram` saltou de `37,69 docs/s` (`Smoke 15k`) para **`53,24 docs/s` (`+41,3%`, `14,44 GiB` VRAM)**, batendo ainda `stjiris_desotimizado` (`51,65 docs/s`) com latência de inferência `bs=1 p50 = 13,08 ms/peça`.

---

## 6. Síntese para Decisão no TCC

Diferente de Segmentação e NER (onde janelas deslizantes compensam o vocabulário compacto no limite assintótico), na **Classificação de Tipo Fino Funcional em 60 classes** a trilha completa **`stjiris_tapt` (`67.212` tokens + DAPT + TAPT `secoes.corpo` + `curriculo_ppl_suave` + *Mega-Batch Length Bucketing*)** entrega ganho estrutural prático comprovado: **`F1-Macro = 0,8115` (`+0,64 pp`, `45 × 14` classes, `+0,89 pp` pareado no passo `9.318`), `+5,15 pp` em peças longas `>512`, `+1,52 pp` na cauda, `0` classes mortas e `+3,08%` de velocidade**.
