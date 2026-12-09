# M3 — Desdobramento 3: Modelos Fundação Jurídicos, Salvamento por Fase e Reuso em Cascata

Este documento detalha o padrão arquitetural de **salvamento por fase com modelos fundação auto-contidos** (*Phase-Checkpoint Foundation Pipeline*) adotado em [`resumo_experimentos/base_comum/dapt_bert/`](../../../estatisticas/m3_dapt/dapt_bert/modelo_stj/receita_treino.json) e mapeia todos os ramos downstream em M4 e M5 que reaproveitam `modelo_stj`, `modelo_bert` e o controle `modelo_stj_desotimizado` diretamente pelo diretório em disco.

---

## 1. Estratégia de Modelos Fundação por Fase (*Model Registry* em Disco)

Em contraste com ajustes por adaptador isolado (LoRA), os modelos balanceados do M3 executaram **pré-treino integral sobre 100% dos parâmetros** (`trainable_parameters = total_parameters`: `372.781.708` em `modelo_stj` e `372.595.158` em `modelo_bert`), gravando em [`--saida`](../../../experimentos/m3_dapt/dapt_bert/workspace/novos_experimentos/base_comum/dapt_bert/treinar_dapt_bert.py#L922-L934) todos os encoders das 24 camadas *Transformer*, a matriz expandida de embeddings e o tokenizador final no mesmo pacote auto-contido.

Conforme [00_protocolo.md](../00_protocolo.md), cada pasta de modelo fundação cumpre o contrato de *Model Registry* físico para os marcos seguintes:

| Artefato na Pasta do Modelo (`resumo_experimentos/base_comum/dapt_bert/`) | `modelo_stj/` | `modelo_bert/` | `modelo_stj_desotimizado/` | Papel Arquitetural |
|---|---|---|---|---|
| `model.safetensors` | `1.422,09 MB` | `1.421,38 MB` | `1.275,79 MB` | Pesos completos das 24 camadas + embeddings + cabeça MLM |
| `config.json` | ✅ (`vocab=67.212`) | ✅ (`vocab=67.030`) | ✅ (`vocab=29.794`) | Arquitetura `BertForMaskedLM`, `hidden_size=1024`, `max_pos=512` |
| `tokenizer.json` + `tokenizer_config.json` | ✅ (`7,24 MB`) | ✅ (`7,21 MB`) | ✅ (`662 KB`) | Vocabulário exato pareado aos pesos (`do_lower_case=False`) |
| `receita_treino.json` | ✅ (`concluido: true`) | ✅ (`concluido: true`) | ❌ *(usa `protocolo.json`)* | Contrato de linhagem: tokens novos, LR, janelas e métricas |
| `experiment_report.json` | ✅ | ✅ | ✅ | Esquema padronizado validado por `python3 -m telemetria validar` |
| `relatorio_treino.{json,md}` + `curvas_treino.{csv,jsonl,png}` | ✅ | ✅ | ❌ | Séries passo a passo (`loss`, `lr`, `grad_norm`), AUC e PPL |
| `trainer_state.json` + `training_args.bin` | ✅ | ✅ | ✅ | Auditoria original do HuggingFace `Trainer` |

---

## 2. Reuso em Cascata (`M2 → M3 DAPT → M4 TAPT → M5 Fine-Tuning`)

Seguindo o paradigma **DAPT → TAPT → Fine-Tuning** (**Gururangan et al., ACL 2020**), o investimento de ~`20,2–21,0 h` no M3 é **pago uma única vez por família** e funciona como tronco comum tanto para geração de *buckets* específicos por tarefa (`dataset_creator_bert_{ner,cls}`, `02_gerar_buckets_segmentacao.py`) quanto para TAPTs especializados (M4) e ajustes supervisionados multi-tarefa (M5):

```mermaid
flowchart LR
    BASE["Checkpoints Base: STJ-IRIS e BERTimbau-large (29.794)"] --> M2V["M2 Vocabularios Cased (67.212 / 67.030)"]
    M2B["M2 Buckets Deduplicados (455.953 / 8 buckets)"] --> M3["M3 DAPT Fundacao (2 epocas, ~20h cada)"]
    M2V --> M3
    M3 --> F1["modelo_stj (372,78M / PPL 1,671)"]
    M3 --> F2["modelo_bert (372,60M / PPL 1,639)"]
    CTRL["BC-05 Pre-Dedup (888k / 40,7h / 29.794)"] --> F3["modelo_stj_desotimizado (334,43M)"]
    F1 --> M4["M4 TAPT Classificacao (workspace_tapt_l40 / modelo_tapt_stj)"]
    F1 --> M5NER["M5 NER BIOES (ner_stjiris)"]
    F1 --> M5SEG["M5 Segmentacao 3-Estados (Viterbi)"]
    F1 --> M5RES["M5 Destilacao de Resumo"]
    F2 --> M5NER
    F2 --> M5CLS["M5 Classificacao 60 Classes"]
    F2 --> M5SEG
    M4 --> M5CLS
    F3 -. "Controle de ablacao" .-> M5NER
    F3 -. "Controle de ablacao" .-> M5CLS
    F3 -. "Controle de ablacao" .-> M5SEG
```

### Rastreabilidade Direta nos Scripts Downstream (`novos_experimentos/`)

Uma varredura estática sobre `novos_experimentos/` confirma que os diretórios de M3 são consumidos diretamente como presets em **11 scripts downstream** para `modelo_stj` e **6 scripts** para `modelo_bert` e `modelo_stj_desotimizado`:

| Marco Consumidor | Tarefa / Papel | Script Consumidor Verificado | Modelos Fundação Consumidos |
|---|---|---|---|
| **M2/M5 (Empacotamento)** | Gerador de *buckets* NER BIOES (`stride=64`) | [`dataset_creator_bert_ner.py`](../../../experimentos/m2_dataset/dataset_creator/workspace/novos_experimentos/base_comum/dataset_creator/dataset_creator_bert_ner.py) | `modelo_stj`, `modelo_bert`, `modelo_stj_desotimizado` |
| **M2/M5 (Empacotamento)** | Gerador de *buckets* Classificação (`4` *schedules* `.npy`) | [`dataset_creator_bert_cls.py`](../../../experimentos/m2_dataset/dataset_creator/workspace/novos_experimentos/base_comum/dataset_creator/dataset_creator_bert_cls.py) | `modelo_tapt_stj` *(filho do M3)*, `modelo_bert`, `modelo_stj_desotimizado` |
| **M2/M5 (Empacotamento)** | Gerador de *buckets* Segmentação (`0 → 1 → 2` chars) | [`02_gerar_buckets_segmentacao.py`](../../../experimentos/m5_segmentacao/dataset_cnj20/workspace/novos_experimentos/segmentacao/dataset_segmentacao_cnj20/02_gerar_buckets_segmentacao.py) | `modelo_stj`, `modelo_bert`, `modelo_stj_desotimizado` |
| **M4 (TAPT Especializado)** | Continual MLM no domínio específico de classificação | [`montar_workspace_tapt.py`](../../../experimentos/m4_tapt/tapt_classificacao/workspace/novos_experimentos/classificacao/tapt/montar_workspace_tapt.py), [`treinar_tapt_bert.py`](../../../experimentos/m4_tapt/tapt_classificacao/workspace/novos_experimentos/classificacao/tapt/treinar_tapt_bert.py), [`smoke_tapt_5060.py`](../../../experimentos/m4_tapt/tapt_classificacao/workspace/novos_experimentos/classificacao/tapt/smoke_tapt_5060.py) | `modelo_stj` *(pai de `modelo_tapt_stj`)* |
| **M5 (Fine-Tuning NER)** | Extração BIOES `11` classes | [`06_treinar_avaliar_ner_bioes.py`](../../../experimentos/m5_ner/finetune/workspace/novos_experimentos/ner/finetune/06_treinar_avaliar_ner_bioes.py) | `modelo_stj`, `modelo_bert`, `modelo_stj_desotimizado` |
| **M5 (Fine-Tuning CLS)** | Classificação de tipos finos (`60` classes) | [`02_treinar_avaliar_cls_tipo_fino.py`](../../../experimentos/m5_classificacao/tipo_fino/workspace/novos_experimentos/classificacao/tipo_fino/02_treinar_avaliar_cls_tipo_fino.py), [`perfil_etiquetas_finetuning.py`](../../../experimentos/m5_classificacao/tipo_fino/workspace/novos_experimentos/classificacao/tipo_fino/perfil_etiquetas_finetuning.py) | `modelo_stj` / `modelo_tapt_stj`, `modelo_bert`, `modelo_stj_desotimizado` |
| **M5 (Fine-Tuning Seg)** | Fronteiras `[CABECALHO] / [CORPO] / [ASSINATURA]` | [`05_treinar_avaliar_segmentacao.py`](../../../experimentos/m5_segmentacao/finetune/workspace/novos_experimentos/segmentacao/finetune/05_treinar_avaliar_segmentacao.py) | `modelo_stj`, `modelo_bert`, `modelo_stj_desotimizado` |
| **M5 (Sumarização)** | Destilação de resumo para `STJ-IRIS` | [`04_treinar_avaliar_stjiris_resumo.py`](../../../experimentos/m5_resumo/destilacao/workspace/novos_experimentos/resumo/destilacao/04_treinar_avaliar_stjiris_resumo.py) | `modelo_stj` |

---

## 3. Vantagens Metodológicas dessa Estratégia no TCC

1. **Ablação em Três Colunas Sem Viés de Coleta:** mantendo exatamente os mesmos *buckets* de downstream em M5, torna-se possível isolar (i) o efeito do DAPT otimizado (`modelo_stj` vs `modelo_stj_desotimizado`) e (ii) o efeito do backbone jurídico prévio vs geral (`modelo_stj` vs `modelo_bert`).
2. **Testes Modulares de TAPT e *Fine-Tuning* em Baixo Custo:** como todos os 24 blocos *Transformer* e os embeddings *cased* já incorporam o vocabulário e a sintaxe do PJe-TRF3, os ramos em M4/M5 convergem em poucas épocas sem repetir o pré-treino de 20 horas.
3. **Intercambiabilidade Total com Shards `np.memmap`:** cada modelo fundação gera e consome sua árvore binária dedicada em `dataset_creator_bert_*`, mantendo paridade exata de vocabulário (`67.212`, `67.030`, `29.794`).

---

## 4. Transparência e Lacunas Registradas em `experiment_report.json`

Em conformidade com `relatorio.md (dapt_bert)` (a fonte ficou no repositório de laboratório) e [00_protocolo.md](../00_protocolo.md), ficam registradas explicitamente as informações ausentes nesta etapa:

- **Campos `stage_2_finetuning` e latência de inferência:** permanecem `null` dentro dos relatórios do M3 porque pertencem exclusivamente ao M5.
- **TFLOPs estimados, `peak_vram_reserved_mb` e kWh:** permaneceram `null` nos logs originais (`peak_vram_allocated_mb` foi gravado para `modelo_stj` e `modelo_bert`, junto ao `total_flos` de `trainer_state.json`).
- **Semente e SHA-256 do dataset em `receita_treino.json`:** os dois balanceados gravam o caminho lógico do dataset e o total de janelas (`1.407.677` e `1.454.774`), mas não registram internamente o campo `seed` nem o hash SHA-256 dos *buckets*; essa lacuna foi rastreada e documentada em [gate.md](gate.md) e [status.md](status.md).
