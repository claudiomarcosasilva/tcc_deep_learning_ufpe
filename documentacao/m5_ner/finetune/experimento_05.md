# NER-14 — Smoke test Full Fine-Tuning pós-DAPT (`bertimbau_large`, `fp32+bf16`)

Execução concluída no Neuron (`192.168.15.15`) em **2026-11-30** (`15.000` docs treino / `3.000` val / `3.000` teste cego em `bioes_cnj20`, `1` época, `1.445` steps, `seed = 42`, `batch = 16 × accum = 2`, `--sem-gradient-checkpointing`).

## Correção de precisão que destravou o treino

No 1º smoke (`ner_smoke_modelo_bert`), o carregamento com pesos em `bf16` puro causou *underflow* das atualizações do AdamW a partir de `step = 750`, estagnando a perda em `~0,052` e limitando `f1_cauda` a `0,7883` (`3.533 MB` VRAM). Ao manter os pesos mestres em `fp32` com `torch.autocast(dtype=torch.bfloat16)` (`14.770 MB` VRAM), o aprendizado seguiu até o último passo:

| Condição (mesmos 15k docs, 1 época) | `train_loss` final | `f1_cauda` | `POLO_ATIVO` | `ADVOGADO` | `MAGISTRADO` | `strict_micro` | `strict_macro` |
|---|---:|---:|---:|---:|---:|---:|---:|
| Smoke 1 (`bf16` puro, val) | 0,0512 | 0,7883 | 0,6256 | 0,7827 | 0,9566 | 0,7026 | 0,6068 |
| **Smoke 2 (`fp32+bf16`, val 0,5 ep)** | 0,1803 | 0,8680 | 0,7977 | 0,8072 | 0,9991 | 0,8482 | 0,8154 |
| **Smoke 2 (`fp32+bf16`, val 1,0 ep)** | **0,0152** | **0,8907** | **0,8296** | **0,8427** | **0,9998** | **0,8771** | **0,8510** |
| **Smoke 2 (`fp32+bf16`, test cego 3k)** | — | **0,8804** | **0,8127** | **0,8284** | **1,0000** | **0,8700** | **0,8511** |

O decodificador `ViterbiBIOES` zerou todas as transições ilegais (`4.253 → 0` em 0,5 ep; `2.900 → 0` em 1,0 ep; `3.083 → 0` no teste cego).

## Desempenho por classe no teste cego (`3.000` docs CNJ-20 inéditos)

| Entidade | Suporte | Precisão | Recall | F1 | Boundary Error |
|---|---:|---:|---:|---:|---:|
| `MAGISTRADO` | 2.868 | 1,0000 | 1,0000 | **1,0000** | 0,0000 |
| `NUMERO_PROCESSO` | 3.000 | 0,9963 | 1,0000 | **0,9982** | 0,0000 |
| `PRAZO` | 940 | 0,8329 | 0,9649 | **0,8940** | 0,0000 |
| `DATA_HORA` | 2.134 | 0,8817 | 0,8664 | **0,8740** | 0,0009 |
| `ORGAO_JULGADOR` | 832 | 0,7754 | 0,9087 | **0,8367** | 0,0865 |
| `ADVOGADO` | 3.222 | 0,7147 | 0,9851 | **0,8284** | 0,0012 |
| `OAB` | 3.151 | 0,7076 | 0,9914 | **0,8258** | 0,0003 |
| `POLO_PASSIVO` | 2.425 | 0,7219 | 0,9592 | **0,8238** | 0,0049 |
| `POLO_ATIVO` | 3.104 | 0,7052 | 0,9588 | **0,8127** | 0,0006 |
| `TERCEIRO` | 262 | 0,6356 | 0,9122 | **0,7492** | 0,0267 |
| `VALOR_CAUSA` | 369 | 0,7201 | 0,7182 | **0,7191** | 0,1030 |

## Diagnóstico

- Em `POLO_ATIVO`, `POLO_PASSIVO`, `ADVOGADO` e `OAB`, o erro de fronteira ficou abaixo de `0,5%` e o *recall* entre `95,9%` e `99,1%`; a perda de F1 concentra-se em *precision* (`70,5%–72,2%`), esperada em 15k docs × 1 época e candidata a melhorar na corrida oficial de `109.007` docs × `3` épocas.
- `f1_macro_raros = 0,7998`, `partial_match_f1 = 0,8747`, `type_match_ignoring_boundaries_f1 = 0,8756`, `weighted_f1 = 0,8749`.
- Retorno de protocolo gravado em `/srv/refator/trabalho_tcc_deep/resumo_experimentos/ner/finetune/experimento_05.jsonl` (`NER-14`).

---

## Prévia comparativa dos 3 modelos (L40 48 GB — teste cego completo de 28.012 docs)

> [!NOTE]
> Os números abaixo constituem a **prévia comparativa de smoke** (`15.000` docs de treino / `3.000` de validação / `1` época, `seed = 42`, `batch = 32 × accum = 1`, `--sem-gradient-checkpointing`, usando `bioes_buckets` e `06_treinar_avaliar_ner_bioes.py`), avaliada integralmente sobre os **`28.012` documentos do teste cego completo**. Os treinos oficiais de `109.007` docs × `3` épocas (`NER-15`, `NER-16`, `NER-17`) foram posteriormente **concluídos**, e a prova matemática de extrapolação (`22,2×` carga) está documentada em [`comparacao_modelos_sondagem_ner.md`](comparacao_modelos_sondagem_ner.md) e no relatório final [`relatorio_final_ner_finetune.md`](relatorio_final_ner_finetune.md).

### 1. Evolução na validação (`3.000` docs, `0,5 ep` → `1,0 ep`)

| Modelo | Época (step) | `train_loss` | `val_loss` | `tok_acc` | `f1_cauda` | `strict_micro` | `strict_macro` | `roc_auc_ovr` | `pr_auc_macro` | `ece` | `brier` | Tempo (s) | VRAM (MB) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `modelo_stj` | 0,50 (704) | 0,1880 | 0,0282 | 0,9915 | 0,8633 | 0,8495 | 0,8267 | 0,9989 | 0,8789 | 0,0053 | 0,0144 | 438,49 | 21.766,6 |
| `modelo_stj` | **1,00 (1.407)** | **0,0177** | 0,0219 | 0,9931 | 0,8854 | 0,8733 | **0,8509** | **0,9994** | **0,9151** | 0,0035 | 0,0115 | **886,24** | 21.766,6 |
| `modelo_bert` | 0,50 (724) | 0,1959 | 0,0266 | 0,9911 | 0,8602 | 0,8444 | 0,8180 | 0,9987 | 0,8741 | 0,0052 | 0,0147 | 453,33 | 21.766,0 |
| `modelo_bert` | 1,00 (1.447) | 0,0181 | 0,0232 | 0,9926 | 0,8797 | 0,8664 | 0,8411 | 0,9992 | 0,9038 | 0,0036 | 0,0123 | 913,71 | 21.766,0 |
| `stj_desotimizado` | 0,50 (774) | 0,1708 | 0,0234 | 0,9914 | 0,8646 | 0,8479 | 0,8211 | 0,9986 | 0,8710 | 0,0031 | 0,0133 | 490,50 | 21.329,3 |
| `stj_desotimizado` | 1,00 (1.547) | 0,0182 | **0,0200** | **0,9932** | **0,8912** | **0,8766** | 0,8486 | 0,9993 | 0,9134 | **0,0029** | **0,0110** | 985,22 | 21.329,3 |

### 2. Comparativo global no teste cego completo (`28.012` documentos CNJ-20 inéditos)

| Métrica | `modelo_stj` (`stjiris`) | `modelo_bert` (`bertimbau_large`) | `modelo_stj_desotimizado` (`BC-05`) |
|---|---:|---:|---:|
| **`f1_cauda`** *(média 3 classes)* | `0,8951` | `0,8931` | **`0,8979`** *(Δ `+0,0028` vs `stj`)* |
| `POLO_ATIVO` | `0,8407` | `0,8343` | **`0,8417`** |
| `ADVOGADO` | `0,8447` | `0,8450` | **`0,8520`** |
| `MAGISTRADO` | `0,9999` | `0,9999` | **`0,9999`** |
| **`strict_micro_f1`** *(P / R)* | `0,8908` *(0,8214 / 0,9730)* | `0,8866` *(0,8137 / 0,9738)* | **`0,8909`** *(0,8229 / 0,9712)* |
| **`strict_macro_f1`** | **`0,8763`** | `0,8648` | `0,8684` |
| `strict_weighted_f1` | **`0,8951`** | `0,8911` | `0,8949` |
| `partial_match_f1` / `type_match_f1` | `0,8951` / `0,8960` | `0,8924` / `0,8936` | **`0,8963` / `0,8973`** |
| **`f1_macro_raros`** | **`0,8326`** | `0,8040` | `0,8081` |
| `eval_loss_nll` | `0,0349` | `0,0360` | **`0,0307`** |
| `token_accuracy` | `0,9894` | `0,9891` | **`0,9896`** |
| `roc_auc_macro_ovr` / `entidades` | **`0,9994` / `0,9995`** | `0,9991` / `0,9992` | `0,9992` / `0,9993` |
| `roc_auc_micro_ovr` / `entidades` | **`0,999961` / `0,999811`** | `0,999955` / `0,999770` | **`0,999961`** / `0,999784` |
| **`pr_auc_macro`** | **`0,9284`** | `0,9178` | `0,9282` |
| `ece` / `brier_score` | `0,0065` / `0,0180` | `0,0066` / `0,0187` | **`0,0055` / `0,0170`** |
| Transições inválidas (cru → Viterbi) | **20.649 → 0** | 25.112 → 0 | 22.246 → 0 |
| Steps / Tempo treino+val (L40) | **1.407 · 886,24 s** | 1.447 · 913,71 s | 1.547 · 985,22 s *(+11,2% tempo)* |

### 3. Comparativo por classe no teste cego completo (`28.012` documentos)

| Entidade | Suporte | `F1 stj` | `F1 bert` | `F1 desot.` | `BndErr stj` | `BndErr bert` | `BndErr desot.` | `PR-AUC stj` | `PR-AUC bert` | `PR-AUC desot.` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `ADVOGADO` | 30.546 | 0,8447 | 0,8450 | **0,8520** | 0,0023 | 0,0027 | **0,0021** | 0,8725 | 0,8428 | **0,8804** |
| `DATA_HORA` | 18.768 | **0,9267** | 0,9221 | 0,9225 | 0,0008 | **0,0006** | 0,0008 | **0,9883** | 0,9873 | 0,9857 |
| `MAGISTRADO` | 27.555 | **0,9999** | **0,9999** | **0,9999** | **0,0000** | **0,0000** | **0,0000** | **1,0000** | **1,0000** | **1,0000** |
| `NUMERO_PROCESSO` | 28.012 | **0,9998** | 0,9995 | 0,9997 | **0,0000** | **0,0000** | **0,0000** | **1,0000** | **1,0000** | **1,0000** |
| `OAB` | 29.619 | 0,8466 | 0,8447 | **0,8540** | 0,0002 | 0,0002 | **0,0001** | 0,8815 | 0,8568 | **0,8819** |
| `ORGAO_JULGADOR` | 5.111 | **0,8488** | 0,8010 | 0,8238 | **0,0996** | 0,1442 | 0,1258 | **0,9535** | 0,9427 | 0,9441 |
| `POLO_ATIVO` | 28.755 | 0,8407 | 0,8343 | **0,8417** | 0,0027 | 0,0027 | **0,0016** | 0,8747 | 0,8477 | **0,8784** |
| `POLO_PASSIVO` | 25.555 | 0,8504 | **0,8515** | 0,8503 | **0,0028** | 0,0036 | 0,0042 | 0,8990 | 0,8833 | **0,9057** |
| `PRAZO` | 8.247 | **0,9397** | 0,9256 | 0,9309 | 0,0010 | **0,0008** | 0,0010 | **0,9897** | 0,9859 | 0,9857 |
| `TERCEIRO` | 5.081 | **0,8087** | 0,7840 | 0,7783 | **0,0199** | 0,0364 | 0,0374 | 0,8169 | 0,8153 | **0,8227** |
| `VALOR_CAUSA` | 2.583 | **0,7333** | 0,7055 | 0,6995 | **0,1270** | 0,1572 | 0,1456 | **0,9363** | 0,9344 | 0,9261 |

### 4. Leitura técnica da prévia

- **`modelo_stj` lidera com folga nas métricas macro, raras e de eficiência:** abre `+2,45 pp` sobre `stj_desotimizado` e `+2,86 pp` sobre `modelo_bert` em `f1_macro_raros` (`0,8326`), lidera `strict_macro_f1` (`0,8763`, `+0,79 pp` / `+1,15 pp`), reduz o erro de fronteira em `ORGAO_JULGADOR` (`9,96%`), `TERCEIRO` (`1,99%`) e `VALOR_CAUSA` (`12,70%`), produz menos violações BIOES cruas (`20.649`) e executa em menos tempo (`886,24 s`, `-10,0%` vs `stj_desotimizado`).
- **Empate técnico na cauda no regime de 1 época:** em `f1_cauda` (`0,8979` vs `0,8951`, `Δ = +0,0028 < 0,005`) e `strict_micro_f1` (`0,8909` vs `0,8908`, `Δ = +0,0001`), `stj_desotimizado` e `modelo_stj` ficam dentro da faixa sem efeito prático no smoke, beneficiando o controle transitoriamente por executar `+10%` mais *steps* na mesma época (`1.547` vs `1.407` janelas) sobre embeddings mais compactos (`29,8k` tokens).
- **`modelo_bert` em 3º lugar:** mesmo com vocabulário expandido e DAPT idênticos, o pré-treino jurídico prévio do STJ IRIS sustenta vantagem consistente sobre BERTimbau-large.
- **Decisão final consolidada:** a bateria completa de `109.007` docs × `3` épocas (`NER-15`, `NER-16`, `NER-17`) confirmou o empate técnico de qualidade ($\Delta = 0,25\text{ pp} < 0,50\text{ pp}$ em `f1_cauda`, com redução de `47%` a `97%` na dispersão inter-modelos) e validou a seleção operacional de **`ner_stjiris` (`STJ-IRIS 67,2k + DAPT`)** por eficiência (`-9,6%` tempo, `+7,5% docs/s` e `-13,5%` violações pré-Viterbi). Ver [`comparacao_modelos_sondagem_ner.md`](comparacao_modelos_sondagem_ner.md) e [`relatorio_final_ner_finetune.md`](relatorio_final_ner_finetune.md).


