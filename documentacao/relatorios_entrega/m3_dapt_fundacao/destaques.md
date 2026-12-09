# M3 — Destaques

- BERTimbau-large e STJ-Iris, vocabulário estendido, buckets da massa deduplicada, duas épocas, perda de treino de cerca de 22 no passo 1 (cabeça nova) até cerca de 1,11–1,14 no fim. VRAM de pico 19,7 GiB.
- O STJ sem deduplicação e sem buckets é o BC-05, outra célula: 888.301 textos, vocabulário 29.794, uma época. A perda dele não se compara à dos dois balanceados.
- S5-nano: ReLoRA abortado, QLoRA sem ganho, subamostra causal deixada de lado. Sem curva neste depósito. O caminho passa a ser TAPT e fine-tuning.
