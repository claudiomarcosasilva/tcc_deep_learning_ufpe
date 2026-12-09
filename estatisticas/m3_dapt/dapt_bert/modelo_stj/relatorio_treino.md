# Relatório do DAPT BERT

- Arquitetura: large (`hidden_size` 1024).
- Lote efetivo: 64. Passos previstos: 43990.
- Learning rate de pico: 2.5e-05. Embeddings: 2.5e-05.
- Warmup: 1000 passos. Scheduler: cosine até 0.0.
- Área sob a curva de loss (loss × passo, não é AUC de classificação): 66399.8.
- Loss média ao longo dos passos: 1.51084.
- Learning rate máximo observado: 2.499991986235633e-05.
- Learning rate no último ponto: 5.610638158237702e-11.
- Queda do learning rate: 2.4999863755974747e-05.
- Perplexidade inicial: None.
- Perplexidade de validação: 1.6708352726717852.
- Tokens úteis por segundo: 1.875e+04.
- Pico de VRAM: 19.774 GiB.

Figura: `curvas_treino.png` (loss e queda do learning rate).

Série completa: `curvas_treino.csv`.

| passo | loss | learning rate |
| ---: | ---: | ---: |
| 1 | 22.0156 | 0.0 |
| 2950 | 1.91365 | 2.487342898433475e-05 |
| 5850 | 1.72285 | 2.4223395110158436e-05 |
| 8800 | 1.60595 | 2.3024235847083984e-05 |
| 11700 | 1.39208 | 2.1370106210916412e-05 |
| 14650 | 1.23335 | 1.9280768610399246e-05 |
| 17600 | 1.16235 | 1.68775209641369e-05 |
| 20500 | 1.14363 | 1.4316819949736063e-05 |
| 23450 | 1.17687 | 1.1629259070275368e-05 |
| 26350 | 1.17808 | 9.02585895068315e-06 |
| 29300 | 1.14116 | 6.537723233721969e-06 |
| 32250 | 1.17598 | 4.325606163021244e-06 |
| 35150 | 1.11629 | 2.5193471606060946e-06 |
| 38100 | 1.12638 | 1.140526172764833e-06 |
| 41000 | 1.10812 | 2.974048090268189e-07 |
| 43950 | 1.13914 | 5.610638158237702e-11 |
