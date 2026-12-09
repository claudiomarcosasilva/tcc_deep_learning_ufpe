# Relatório de Telemetria — DAPT BERT

Verificação dos três `experiment_report.json` em `resumo_experimentos/base_comum/dapt_bert/`. Todos passaram em `python3 -m telemetria validar`. Os relatórios foram reconstruídos em `Demiurgo-dev` a partir dos artefatos de treino (`trainer_state.json`, `relatorio_treino.json`, `receita_treino.json`, `protocolo.json`, `training_args.bin` e cabeçalho `model.safetensors`). Os treinos ocorreram em outras GPUs com `bf16=True`.

## 1. Arquivos verificados

| Pasta | `experiment_id` | Validação | Tamanho do peso (MB) | Parâmetros |
|---|---|---|---:|---:|
| `modelo_stj` | `dapt_bert_modelo_stj` | válido | 1.422,09 | 372.781.708 |
| `modelo_bert` | `dapt_bert_modelo_bert` | válido | 1.421,38 | 372.595.158 |
| `modelo_stj_desotimizado` | `BC-05` | válido | 1.275,79 | 334.428.258 |

Em todos os casos, `trainable_parameters` iguala `total_parameters` (treino integral, sem LoRA e sem camadas congeladas). A diferença de cerca de 38 milhões de parâmetros entre os modelos estendidos e o `BC-05` corresponde às linhas extras de embeddings do vocabulário expandido.

## 2. Configuração e corpus (`stage_1_cpt`)

| Campo | `modelo_stj` | `modelo_bert` | `modelo_stj_desotimizado` |
|---|---|---|---|
| Modelo base | STJ IRIS large estendido | BERTimbau large estendido | `stjiris/bert-large-portuguese-cased-legal-mlm` |
| Vocabulário | 67.212 | 67.030 | 29.794 |
| `max_seq_length` | 512 | 512 | 512 |
| Deduplicação | `deduplicado` | `deduplicado` | `nao_registrada` |
| Bucketing | `buckets` | `buckets` | `sem_buckets` |
| Amostragem | `mistura_apos_primeira_epoca` | `mistura_apos_primeira_epoca` | `amostra_estratificada_por_temperatura` |
| Janelas / pacotes treino | 1.407.677 | 1.454.774 | 1.938.635 (888.301 textos) |
| Janelas / pacotes validação | 75.184 | 77.999 | 102.033 |
| Épocas | 2,0 | 2,0 | 1,0 |
| Lote efetivo | 64 | 64 | 16 |
| Taxa de pico (`learning_rate`) | 2,5e-5 | 2,5e-5 | 5,0e-5 |
| Scheduler | `cosine` | `cosine` | `linear` |
| `warmup_steps` | 1.000 | 1.000 | 7.269 |
| `weight_decay` | 0,01 | 0,01 | 0,0 |
| `mask_probability` | 0,15 | 0,15 | `null` |
| Semente | 42 | 42 | 42 |

## 3. Dinâmica de treino e avaliação intrínseca

| Modelo | Época | Step | `train_loss` (janela) | `val_loss` | `cpt_perplexity` | `learning_rate` |
|---|---:|---:|---:|---:|---:|---:|
| `modelo_stj` | 1,0 | 21.995 | 1,2500 | 0,5579 | 1,7470 | 1,300e-5 |
| `modelo_stj` | 2,0 | 43.990 | 1,1391 | 0,5133 | 1,6708 | 5,611e-11 |
| `modelo_bert` | 1,0 | 22.731 | 1,1609 | 0,5361 | 1,7093 | 1,297e-5 |
| `modelo_bert` | 2,0 | 45.462 | 1,1102 | 0,4940 | 1,6389 | 5,273e-12 |
| `modelo_stj_desotimizado` | 1,0 | 121.165 | 4,3585 | 0,2531 | `null` | 7,287e-8 |

Observações registradas nas notas de cada relatório:

- Em `modelo_stj` e `modelo_bert`, o `eval_loss` final (passo 43.990 e passo 45.462) e a perplexidade vieram de `relatorio_treino.json`. A média `train_loss` acumulada pelo `Trainer` fechou em 1,4991 (`modelo_stj`) e 1,4583 (`modelo_bert`).
- Em `modelo_stj_desotimizado`, a última janela de treino logada foi 4,3585 no passo 121.000 (média do `Trainer`: 5,8182), enquanto `eval_loss` registrou 0,2531 no passo 121.165. As duas medidas estão em escalas distintas e permanecem separadas no relatório. A perplexidade ficou `null` por estar ausente nos artefatos originais.

## 4. Perfil computacional

| Campo | `modelo_stj` | `modelo_bert` | `modelo_stj_desotimizado` |
|---|---:|---:|---:|
| Tempo total (`total_wall_time_seconds`) | 72.804,46 s (~20,2 h) | 75.420,58 s (~21,0 h) | 146.510,45 s (~40,7 h) |
| `peak_vram_allocated_mb` | 20.248,66 | 20.203,84 | `null` |
| `avg_tokens_per_second` | 18.747,54 | 18.702,45 | `null` |
| `avg_samples_per_second` | `null` | `null` | 13,232 |
| `total_flos` (em `notes`) | 2,624×10¹⁸ | 2,712×10¹⁸ | 1,807×10¹⁸ |

## 5. O que ficou `null` (etapas ausentes)

- **Etapa 2 (`stage_2_finetuning`)**: `etapa_finetune_ausente` nos três relatórios. Sem treino de NER, F1 estrito/parcial, calibração (ECE/Brier), curvas ROC/PR ou matriz de confusão.
- **Acervo e tokenização**: `dataset_version_hash`, `sliding_window_stride`, `subword_fertility_avg`, `tokens` e `entities` dos splits, além de todo o split `test`, ficaram `null` porque o acervo bruto não foi relido na reconstrução.
- **Eficiência e inferência**: `peak_vram_reserved_mb`, `total_tflops_estimated`, `energy_consumption_kwh_est`, `token_top1_accuracy` e as latências de inferência (`p50`, `p95`, `p99`, `throughput_docs_per_sec`) ficaram `null`.
- **Hardware**: `hardware_and_environment_profile` registra a máquina de leitura (`Demiurgo-dev`, CPU, sem PyTorch). A GPU real do treino está sinalizada nas `notes` (`output_dir` e `host`).
