# Experimentos

`base_comum`, `ner`, `segmentacao`, `classificacao` e `resumo` são categorias. O experimento é a pasta seguinte. Tokenizer, por exemplo, é `base_comum/tokenizer`, não a categoria inteira.

| categoria | índice |
|---|---|
| base_comum | [indice.md](m2_vocabulario/docs_categoria/indice.md) |
| ner | [indice.md](m5_ner/docs_categoria/indice.md) |
| segmentacao | [indice.md](m5_segmentacao/docs_categoria/indice.md) |
| classificacao | [indice.md](m5_classificacao/docs_categoria/indice.md) |
| resumo | [indice.md](m5_resumo/docs_categoria/indice.md) |

Cada experimento tem `objetivo.md`, `expectativas.md`, `fluxo_ativacao.md`, `experimento_01.md` em diante, `resumo.md`, `metricas.md` e `resultados.md`. O fluxo de ativação é a ordem no servidor `192.168.15.15`, com as saídas de cada passo e a configuração do ambiente.

O depósito padrão é `$TCC_REPO/resumo_experimentos/<categoria>/<experimento>/` (com `$TCC_REPO` apontando para a raiz do `workspace` na máquina de execução). `python3 novos_experimentos/base_comum/atualizar_acompanhamento.py` lê o JSONL dali e reescreve métricas, resultados e o confronto do resumo com as expectativas.
