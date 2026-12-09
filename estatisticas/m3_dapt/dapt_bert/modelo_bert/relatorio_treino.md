# Relatório do DAPT BERT

- Arquitetura: large (`hidden_size` 1024).
- Lote efetivo: 64. Passos previstos: 45462.
- Learning rate de pico: 2.5e-05. Embeddings: 2.5e-05.
- Warmup: 1000 passos. Scheduler: cosine até 0.0.
- Área sob a curva de loss (loss × passo, não é AUC de classificação): 66801.7.
- Loss média ao longo dos passos: 1.46982.
- Learning rate máximo observado: 2.499992508073634e-05.
- Learning rate no último ponto: 5.2733724761888645e-12.
- Queda do learning rate: 2.4999919807363863e-05.
- Perplexidade inicial: None.
- Perplexidade de validação: 1.63891006976544.
- Tokens úteis por segundo: 1.87e+04.
- Pico de VRAM: 19.730 GiB.

Figura: `curvas_treino.png` (loss e queda do learning rate).

Série completa: `curvas_treino.csv`.

| passo | loss | learning rate |
| ---: | ---: | ---: |
| 1 | 22.6962 | 0.0 |
| 3050 | 1.87982 | 2.486922432646029e-05 |
| 6050 | 1.68597 | 2.4212951497445668e-05 |
| 9100 | 1.5713 | 2.3008500650820403e-05 |
| 12100 | 1.32348 | 2.134913356195806e-05 |
| 15150 | 1.18744 | 1.9256524119998565e-05 |
| 18200 | 1.13334 | 1.6851333169240757e-05 |
| 21200 | 1.13335 | 1.428855151536429e-05 |
| 24250 | 1.16086 | 1.1601653032732927e-05 |
| 27250 | 1.1263 | 8.99868682807514e-06 |
| 30300 | 1.09589 | 6.513651647860821e-06 |
| 33350 | 1.11414 | 4.3055668295293725e-06 |
| 36350 | 1.10559 | 2.5030350193205487e-06 |
| 39400 | 1.06858 | 1.1296000580685196e-06 |
| 42400 | 1.08387 | 2.916083219706933e-07 |
| 45450 | 1.11019 | 5.2733724761888645e-12 |
