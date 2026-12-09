# Visão geral — resumo

Resumo prata. O piso extrativo e o Qwen não usam o WordPiece do BERT.

- `prata`: Três frases, Qwen 1,5B, ablação 3B e leitura. Objetivo, expectativas e pontos ficam em `prata/`.

A ordem no servidor `192.168.15.15` está em `fluxo_ativacao.md` de cada experimento. Os números de acompanhamento não nascem aqui. O script de execução grava jsonl em `resumo_experimentos/resumo/<experimento>/`. `atualizar_acompanhamento.py` lê esse jsonl e reescreve `metricas.md`, `resultados.md` e o confronto de `resumo.md`.
