# Objetivo

Reunificar os 279.323 documentos BIOES de `dados_experimentos/ner/bioes/segregados/` (216 arquivos), eliminar o vazamento por processo presente no split original (em que 91,2% dos processos de `validation` e 91,5% dos de `test` colidiam com `train` pelos 20 primeiros dígitos do CNJ), balancear exclusivamente o conjunto de treino e exportar o catálogo de processos CNJ-20 livres para uso sem contaminação em ciclos de adaptação.

Este experimento mede:
- isolamento estrito dos 75.310 processos CNJ-20 únicos entre `train`, `validation`, `test` e `ids_cnj20_livres.jsonl`;
- integridade da máquina de estados BIOES (`0` transições ilegais) e cobertura integral das tags observadas em avaliação (`0` tags OOV no `train_balanceado`);
- ganho de deduplicação, entropia de tipos documentais e representatividade de peças longas no `train_balanceado` (via teto por CNJ-20, deduplicação assistida por `corpus_deduplicado` e amostragem por temperatura XLM com `alpha = 0,5`).

Os dados gerados ficam em `/srv/refator/trabalho_tcc_deep/resumo_experimentos/ner/bioes_cnj20/` (`4,1 GB`) e os shards binários pré-tokenizados por família em `/srv/refator/trabalho_tcc_deep/resumo_experimentos/ner/bioes_buckets/` (`7,7 GB`). Os retornos leves de acompanhamento ficam em `/srv/refator/trabalho_tcc_deep/resumo_experimentos/ner/dataset_bioes_cnj20/`.

## Pontos

| arquivo | script |
|---|---|
| [experimento_01.md](experimento_01.md) | `novos_experimentos/ner/finetune/01_reorganizar_bioes_cnj20.py` |
| [experimento_02.md](experimento_02.md) | `novos_experimentos/base_comum/dataset_creator/dataset_creator_bert_ner.py` |

