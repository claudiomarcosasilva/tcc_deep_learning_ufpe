# Visão geral — classificacao

Família e tipo fino do documento, com a avaliação do F1 macro em separado.

- `familia`: Piso majoritário e fine-tuning. Objetivo, expectativas e pontos ficam em `familia/`.
- `tipo_fino`: Fine-tuning do tipo fino. Objetivo, expectativas e pontos ficam em `tipo_fino/`.
- `avaliacao`: F1 macro de uma predição gravada. Objetivo, expectativas e pontos ficam em `avaliacao/`.

A ordem no servidor `192.168.15.15` está em `fluxo_ativacao.md` de cada experimento. Os números de acompanhamento não nascem aqui. O script de execução grava jsonl em `resumo_experimentos/classificacao/<experimento>/`. `atualizar_acompanhamento.py` lê esse jsonl e reescreve `metricas.md`, `resultados.md` e o confronto de `resumo.md`.
