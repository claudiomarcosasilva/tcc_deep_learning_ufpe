# Visão geral — segmentacao

Fronteira de seção. A marca de seção é o alvo e não entra no texto.

- `dataset_segmentacao_cnj20`: Preparação de splits disjuntos por `cnj20` (com `dapt_mlm_200000`/`250000` + `posicoes/`) e geração de buckets `np.memmap`. Documentação em `dataset_segmentacao_cnj20/`.
- `finetune`: Fine-tuning supervisionado portável para `/workspace` (3 estados + Viterbi Monotônico e ablação Label Shift de Malik et al., 2022). Documentação em `finetune/`.
- `fronteira`: Âncora, encoder e leitura da taxa. Objetivo, expectativas e pontos ficam em `fronteira/`.
- **Relatórios Consolidados (Suíte Acadêmica Final + Síntese do TCC):** [`relatorios/00_indice_relatorio_segmentacao.md`](relatorios/00_indice_relatorio_segmentacao.md).

A ordem no servidor `192.168.15.15` está em `fluxo_ativacao.md` de cada experimento. Os números de acompanhamento não nascem aqui. O script de execução grava jsonl em `resumo_experimentos/segmentacao/<experimento>/`. `atualizar_acompanhamento.py` lê esse jsonl e reescreve `metricas.md`, `resultados.md` e o confronto de `resumo.md`.
