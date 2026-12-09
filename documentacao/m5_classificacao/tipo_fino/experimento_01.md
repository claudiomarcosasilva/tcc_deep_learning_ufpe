# CLS-TF-01 — Fine-tuning de Tipo Fino (`secoes.corpo`, 60 classes)

Classificação supervisionada do ato processual sobre `secoes.corpo` usando a **`taxonomia_v1`** (`60` classes finais, com avaliação paralela nas `57` classes canônicas principais), lendo diretamente os shards `np.memmap` e os *schedules* virtuais via `ordenador_buckets_cls.py` + `02_treinar_avaliar_cls_tipo_fino.py`.

> Substitui o desenho legado (`03_finetune_tipo_fino.py` / `bert-base-portuguese-cased` / 44 classes de nome de arquivo / `max_length=256`), mantendo compatibilidade com `atualizar_acompanhamento.py`.

---

## 1. Pré-requisitos concluídos

| Artefato | Localização | Números verificados |
|---|---|---|
| Rotulagem 1ª rodada (`122.087` templates) + Reclassificação da cauda (`53.366` templates) | `resumo_experimentos/classificacao/template_250000/agressivo/taxonomia_v1/reclassificacao_cauda/` | `250.000/250.000` docs cobertos (`93,74%` válidos nas 57 principais, custo cauda `US$ 0,49`). |
| Splits estratificados por `processo_id` (`zero_leakage_processo_ok=True`) | `.../taxonomia_v1/splits/` | `treino_60=198.755` · `val_60=24.845` · `teste_60=24.851` (`90.338` processos; `41,19%` de `md5` inéditos no teste). |
| TAPT MLM (`doc_sentences`, `cabeca_cauda`, WWM 15%) | `resumo_experimentos/classificacao/workspace_tapt_l40/saida/modelo_tapt_stj/` | Concluído em `83,3 min` na RTX 5060 Ti (`9,274 GiB` VRAM), `1.486` passos, perplexidade `2,1831 → 1,9735`. |
| Perfil estrutural + PPL (`121.735/121.735` MD5s) | `resumo_experimentos/classificacao/tipo_fino/perfil_etiquetas/` | `100%` cobertura; escada `cabeca_direta=2,330 → cabeca_alias=2,530 → cauda=2,843 → *_outros=3,318`. |
| Buckets binários `np.memmap` + 4 *schedules* virtuais | `resumo_experimentos/classificacao/tipo_fino/cls_buckets/{stjiris,bertimbau_large,stjiris_desotimizado}/` | Todos os 3 conjuntos gerados com `0` faltantes; ordenador *Mega-Batch* economiza **`97,6%`** de padding. |

---

## 2. Scripts e modos do pipeline de fine-tuning

- `novos_experimentos/classificacao/tipo_fino/ordenador_buckets_cls.py`: `CorpusBucketsCls`, `BatchSamplerOrdenadoPorEpoca` (*schedule* pedagógico por época + *Mega-Batch Length Bucketing*) e `CollatorDinamicoCls`.
- `novos_experimentos/classificacao/tipo_fino/telemetria_cls.py`: métricas globais, `md5` vistos vs inéditos, quartis PPL (`Q1..Q4`), arquétipos, ECE 15 bins, Brier, ROC/PR-AUC, OOV `[UNK]`, *logit adjustment* e diagnóstico de viabilidade RTX 5060 Ti vs L40.
- `novos_experimentos/classificacao/tipo_fino/02_treinar_avaliar_cls_tipo_fino.py`: executor unificado (`--conferir`, `--smoke`, `--treinar`, `--avaliar`, `--comparar-raiz`, `--auto-batch-vram`, `--vram-folga-gib`, `--sem-salvar-ultimo-checkpoint`).
- `novos_experimentos/classificacao/tipo_fino/rodar_bateria_smoke_5060.sh`: bateria smoke conservadora (`15k × 1 ep`, `batch=8×8`, `grad_ckpt=True`) dos **4 modelos** na RTX 5060 Ti.
- `novos_experimentos/classificacao/tipo_fino/rodar_bateria_smoke_5060_turbo.sh`: bateria smoke otimizada com sonda automática de VRAM (`--auto-batch-vram --sem-gradient-checkpointing`).
- `novos_experimentos/classificacao/tipo_fino/rodar_smoke_xl_duelo_5060.sh`: sondagem em escala XL (`40k × 2 ep = 1.250 passos`, `val=6k`, `teste=6k`, `folga=1,25 GiB`, sem `torch.compile`).
- `novos_experimentos/classificacao/tipo_fino/rodar_treino_completo_5060.sh`: treino completo (`198.755 × 3 épocas` + teste integral `24.851` docs) para **1 modelo por vez**, com checagem de disco e `--sem-salvar-ultimo-checkpoint` por padrão.

> Síntese comparativa completa das sondagens (15k×1 ep e XL 40k×2 ep) para os **4 modelos**: ver [`comparacao_modelos_sondagem.md`](comparacao_modelos_sondagem.md).

---

## 3. Matriz de modelos e ablações no TCC

| ID / Preset | Caminho do modelo autocontido | Vocab | Objetivo |
|---|---|---|---|
| `AB-01` / `stjiris_dapt` | `resumo_experimentos/base_comum/dapt_bert/modelo_stj/` | `67.212` | Baseline STJ IRIS pós-DAPT (sem TAPT) |
| `AB-02` / `stjiris_tapt` | `resumo_experimentos/classificacao/workspace_tapt_l40/saida/modelo_tapt_stj/` | `67.212` | Ganho líquido do TAPT + currículo PPL + LLRD + *logit adjustment* |
| `AB-03` / `stjiris_desotimizado` | `resumo_experimentos/base_comum/dapt_bert/modelo_stj_desotimizado/` | `29.794` | Impacto da expansão de vocabulário (`29,8k → 67,2k`) em OOV e F1 |
| `AB-04` / `bertimbau_dapt` | `resumo_experimentos/base_comum/dapt_bert/modelo_bert/` | `67.030` | Comparação STJ IRIS vs BERTimbau Large na mesma tarefa |

---

## 4. Resultados dos Treinos Completos (`198.755` treino / `24.851` teste cego)

Execução integral no Neuron (`RTX 5060 Ti`, `batch=16 × accum=4 = 64`, `grad_ckpt=False`, `schedule=curriculo_ppl_suave`, `vram_folga=1.25 GiB`) concluída para **`stjiris_tapt`** (`67,2k`, `4` épocas, `251,19 min`) e **`stjiris_desotimizado`** (`29,8k`, `3` épocas, `194,81 min`) em `resumo_experimentos/classificacao/tipo_fino/treino_completo_5060/`.

> **Relatório final completo** (glossário acadêmico, curvas passo a passo, análise de fronteiras e confusões): [`relatorio_final_classificacao_tipo_fino.md`](relatorio_final_classificacao_tipo_fino.md) e gráfico [`comparativo_curvas_treino_completo.png`](../../../transf_estatisticas/m5_classificacao/tipo_fino/treino_completo_5060/comparativo_curvas_treino_completo.png).

### 4.1 Duelo completo no conjunto de teste (`n = 24.851`)

| Métrica (Teste Integral) | `stjiris_tapt` (`67,2k`, 4 ép.) | `stjiris_desotimizado` (`29,8k`, 3 ép.) | Diferença (`tapt − desot`) |
| --- | ---: | ---: | ---: |
| **F1-Macro** | **`0,8115`** | `0,8051` | **`+0,64 pp`** *($\Delta > 0,005$)* |
| **F1-Macro (+Logit Adj. `τ*=0,25`)** | **`0,8104`** | `0,8056` | **`+0,48 pp`** |
| **F1-Weighted / Accuracy** | **`0,8396 / 0,8409`** | `0,8337 / 0,8350` | **`+0,59 / +0,59 pp`** |
| **Top-3 Accuracy / PR-AUC macro** | **`0,9575 / 0,8617`** | `0,9556 / 0,8574` | **`+0,19 / +0,43 pp`** |
| **F1 `md5_visto` / `md5_inedito`** | **`0,8618 / 0,7213`** | `0,8482 / 0,7171` | **`+1,36 / +0,42 pp`** |
| **F1 `cauda_reconvergida`** | **`0,6905`** | `0,6753` | **`+1,52 pp`** |
| **F1 `truncado_cabeca_cauda` (`>512`)** | **`0,7004`** | `0,6489` | **`+5,15 pp`** |
| **ECE (sem LA / com LA `τ=0,25`)** | `0,0327 / 0,0283` | **`0,0294 / 0,0238`** | `-0,33 / -0,45 pp` |
| **Vitórias diretas por classe (60)** | **`45`** | `14` *(1 empate)* | **`+31` classes** |
| **Throughput / VRAM / Duração real** | **`53,24 docs/s`** · `14,44 GiB` · `251,2m` | `51,65 docs/s` · **`13,87 GiB`** · **`194,8m`** | **`+3,1%` docs/s** |

*(Ambos os modelos tiveram `0 / 60` classes zeradas; apenas `decisao_embargos_declaracao` ficou abaixo de `0,50` — `0,4673` no `tapt` vs. `0,4211` no `desot`.)*

### 4.2 Convergência pareada na validação (`n = 24.845`) e platô da 4ª época

| Época (Step) | `tapt` `val_f1` | `desot` `val_f1` | `tapt` `inedito` | `desot` `inedito` | `tapt` `NLL` | `desot` `NLL` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `0.5` (`1.553`) | `0,7001` | **`0,7163`** | **`0,6595`** | `0,6593` | `0,9263` | **`0,8766`** |
| `1.0` (`3.106`) | `0,6235` | **`0,6328`** | `0,5811` | **`0,5849`** | `1,2765` | **`1,1917`** |
| `1.5` (`4.659`) | `0,7884` | **`0,7910`** | **`0,7083`** | `0,7075` | `0,6262` | **`0,6214`** |
| `2.0` (`6.212`) | `0,8073` | **`0,8114`** | `0,7200` | **`0,7215`** | `0,5779` | **`0,5700`** |
| `2.5` (`7.765`) | **`0,8180`** | `0,8134` | **`0,7175`** | `0,7110` | `0,5643` | **`0,5607`** |
| `3.0` (`9.318`) | **`0,8223`** | `0,8134` | **`0,7194`** | `0,7130` | **`0,5506`** | `0,5579` |
| `3.5` (`10.871`) | `0,8220` | — | `0,7173` | — | `0,5509` | — |
| `4.0` (`12.424`) | **`0,8227`** | — | `0,7167` | — | **`0,5501`** | — |

- No **ponto exatamente pareado de 3 épocas (`passo 9.318`)**, `stjiris_tapt` já superava `stjiris_desotimizado` por **`+0,89 pp`** (`0,8223` vs. `0,8134`) e **`+0,64 pp` em inéditos** (`0,7194` vs. `0,7130`), enquanto `stjiris_desotimizado` já havia estagnado entre `ep 2.5 → 3.0`.
- A 4ª época do `tapt` confirmou **platô saudável** (`val_nll 0,5506 → 0,5501`, `+0,04 pp` para `+~63 min`), mantendo `EPOCAS=3` como padrão eficiente para rodadas seguintes.

---

## 5. Contrato de saída para acompanhamento

Os resultados consolidados de avaliação no `teste_60.jsonl` devem ser gravados como JSONL em:

```text
/srv/refator/trabalho_tcc_deep/resumo_experimentos/classificacao/tipo_fino/*.jsonl
```

Com as chaves esperadas por `expectativas.md`: `f1_macro`, `f1_macro_md5_inedito`, `f1_weighted`, `accuracy` (e execução posterior de `python3 novos_experimentos/base_comum/atualizar_acompanhamento.py`).
