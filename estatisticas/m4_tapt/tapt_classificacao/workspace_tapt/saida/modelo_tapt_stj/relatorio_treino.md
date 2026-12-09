# Relatório do TAPT BERT (secoes.corpo)

- GPU: NVIDIA GeForce RTX 5060 Ti (VRAM total: 15.478 GiB).
- Arquitetura: large (`hidden_size` 1024).
- Otimizador: `adamw_torch_fused` | Lote efetivo: 64 | Passos previstos: 1486.
- Learning rate de pico: 1e-05. Embeddings: 1e-05.
- Warmup: 148 passos. Scheduler: cosine até 0.0.
- Duração do trecho medido: 5002.582 s | Passos executados: 1486 (3.366 s/passo).
- Tokens úteis por segundo: 5587 | ETA estimado (1 ép / 2 ép): 41.64 / 83.27 min.
- Pico de VRAM: 9.274 GiB.
- Perplexidade inicial: 2.183141463481907.
- Perplexidade de validação: 1.9735089409036306.
- Área sob a curva de loss (loss × passo): 8659.78 (média: 5.87502).

Série completa: `curvas_treino.csv`.

| passo | loss | learning rate |
| ---: | ---: | ---: |
| 1 | 7.12763 | 0.0 |
| 100 | 5.89613 | 6.689189189189191e-06 |
| 200 | 6.59534 | 9.964194572704106e-06 |
| 300 | 6.05468 | 9.689023660033956e-06 |
| 400 | 6.14334 | 9.156532591284265e-06 |
| 500 | 6.22297 | 8.395942947503874e-06 |
| 600 | 5.41597 | 7.448993704658766e-06 |
| 700 | 6.45582 | 6.367650718465379e-06 |
| 775 | 5.67656 | 5.503957759302534e-06 |
| 875 | 5.88927 | 4.332822562515156e-06 |
| 975 | 5.93409 | 3.1983001480026064e-06 |
| 1075 | 5.74365 | 2.1626498486120163e-06 |
| 1175 | 5.71892 | 1.2827051793785944e-06 |
| 1275 | 5.6769 | 6.067549773919096e-07 |
| 1375 | 5.71392 | 1.7189344905567783e-07 |
| 1475 | 5.56048 | 1.9845465393497633e-09 |
