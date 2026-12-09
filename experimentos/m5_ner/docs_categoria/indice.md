# ner

Reconhecimento de entidades no texto do PJe. Zero-shot, fine-tuning, avaliação e o resíduo generativo são experimentos distintos dentro desta categoria.

Esta pasta é a categoria. O experimento é a pasta seguinte.

| experimento | o que mede |
|---|---|
| [zeroshot](../zeroshot/workspace/docs/experimentos/ner/zeroshot/objetivo.md) | Cabeça LeNER sem treino neste corpus. |
| [dataset_bioes_cnj20](../dataset_bioes_cnj20/workspace/docs/experimentos/ner/dataset_bioes_cnj20/objetivo.md) | Reunificação BIOES por CNJ-20, catálogo livre e buckets `np.memmap` (`bioes_buckets`, 7,7 GB). |
| [finetune](../finetune/workspace/docs/experimentos/ner/finetune/objetivo.md) | BERTimbau, STJ IRIS, Full FT pós-DAPT (`NER-14` smoke concluído; `NER-15`–`NER-17` prontos) e ablação RoBERTa. |
| [avaliacao](../avaliacao/workspace/docs/experimentos/ner/avaliacao/objetivo.md) | Fatia, soup e F1 de span. |
| [residuo](../residuo/workspace/docs/experimentos/ner/residuo/objetivo.md) | O que o encoder deixou para o modelo generativo. |

Visão geral: [visao_geral.md](visao_geral.md).
