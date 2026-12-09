# base_comum

Infraestrutura compartilhada pelos outros experimentos: vocabulário, adaptação de MLM e a grade que combina os fatores.

Esta pasta é a categoria. O experimento é a pasta seguinte.

| experimento | o que mede |
|---|---|
| [tokenizer](../../../documentacao/m2_vocabulario/tokenizer/objetivo.md) | Fertilidade, extensão e WordPiece do PJe. |
| [adaptacao](../../../documentacao/m3_dapt/adaptacao/objetivo.md) | Amostra, piloto de MLM, vistas da tarefa e pré-treino causal. |
| [comutacao](../../../documentacao/transversal/comutacao/README.md) | Grade de um fator por célula. |
| [dataset_creator](../../../documentacao/m2_dataset/dataset_creator/objetivo.md) | Profiling, deduplicação, corpora de CPT e buckets MLM. |
| [dapt_bert](../../../documentacao/m3_dapt/dapt_bert/objetivo.md) | Treino do encoder a partir desses buckets. |

Visão geral: [visao_geral.md](visao_geral.md). Fechamento do tokenizer: [tokenizer.md](../../../documentacao/m2_vocabulario/tokenizer/relatorio_finalizacao.md).
