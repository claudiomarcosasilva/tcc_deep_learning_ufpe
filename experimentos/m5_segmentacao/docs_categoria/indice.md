# segmentacao

Fronteira de seção. A marca de seção é o alvo e não entra no texto.

Esta pasta é a categoria. O experimento é a pasta seguinte.

| experimento | o que mede |
|---|---|
| [dataset_segmentacao_cnj20](../dataset_cnj20/workspace/docs/experimentos/segmentacao/dataset_segmentacao_cnj20/objetivo.md) | Splits CNJ-20 disjuntos (`dapt_mlm_*` + `posicoes/`), preservação por níveis e buckets `np.memmap`. |
| [finetune](../finetune/workspace/docs/experimentos/segmentacao/finetune/objetivo.md) | Treino supervisionado 3-estados + Viterbi Monotônico e ablação Label Shift em `/workspace`. |
| [fronteira](../fronteira/workspace/docs/experimentos/segmentacao/fronteira/objetivo.md) | Âncora, encoder e leitura da taxa. |
| [**Relatório Final Consolidado**](relatorios/00_indice_relatorio_segmentacao.md) | Suíte modular com curvas L40, teste pareado McNemar, tolerâncias `0..±160` chars e síntese transversal dos 3 pilares do TCC. |

Visão geral: [visao_geral.md](visao_geral.md).
