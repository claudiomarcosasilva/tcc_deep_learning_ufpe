# Visão geral — base_comum

Infraestrutura compartilhada pelos outros experimentos: vocabulário, adaptação de MLM e a grade que combina os fatores.

- `tokenizer`: fechado. O que segue é o WordPiece cased original (29.794 peças) e dois estendidos, `vocab_stjiris` (67.212 peças, 40.885 unidades semânticas) e `vocab_bertimbau_large` (67.030 peças, as mesmas unidades; o base repete as peças). No recorte de 1.042.000 documentos a fertilidade cased fica em 1,8305 no STJ estendido (queda 0,1099) e em 1,9008 no BERTimbau large (queda 0,0758). O juízo do jsonl, 1,3971 e queda 0,3168, é o WordPiece em minúsculas e não substitui essas taxas. Qwen, RoBERTa e S5-nano ficam fora desses arquivos. O relatório está em [tokenizer.md](../../m2_vocabulario/tokenizer/workspace/docs/experimentos/base_comum/tokenizer.md) e em [tokenizer/relatorio_finalizacao.md](../../m2_vocabulario/tokenizer/workspace/docs/experimentos/base_comum/tokenizer/relatorio_finalizacao.md).
- `adaptacao`: próximo experimento. TAPT e DAPT do STJ IRIS e do BERTimbau comparam o tokenizador original com o estendido da mesma família. O S5-nano da Maritaca, se entrar, usa o BPE que já traz. O piloto de 20.000 não libera o passe de 1.042.000. Objetivo e pontos continuam em `adaptacao/`.
- `comutacao`: grade de um fator por célula. Objetivo, expectativas e pontos ficam em `comutacao/`.
- `dataset_creator`: profiling, deduplicação, os quatro corpora em texto e o comando dos buckets MLM. A deduplicação reteve 455.953 permutações. A pasta `cache_bert_mlm_dapt_adaptativa` ainda não está no depósito. Objetivo e pontos continuam em `dataset_creator/`.
- `dapt_bert`: `treinar_dapt_bert.py` lê esses buckets. Sem o manifesto, o treino não começa. Fluxo em `dapt_bert/fluxo_ativacao.md`.

A ordem no servidor `192.168.15.15` está em `fluxo_ativacao.md` de cada experimento. Os números de acompanhamento não nascem aqui. O script de execução grava jsonl em `resumo_experimentos/base_comum/<experimento>/`. `atualizar_acompanhamento.py` lê esse jsonl e reescreve `metricas.md`, `resultados.md` e o confronto de `resumo.md`.
