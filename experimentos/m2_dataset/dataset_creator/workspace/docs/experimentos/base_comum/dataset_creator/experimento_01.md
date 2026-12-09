# BC-16 — Profiling lexical

O corpus de treino ainda não nasce aqui. Cada JSON vira uma linha de `profiling_corpus.jsonl`. Palavra é uma sequência de letras com mais de 3 caracteres. O corpo pesa 1. O cabeçalho e a assinatura pesam 0,5. A riqueza é `|V| / sqrt(N)`. A mediana entra como `ln(1 + M)`. Os expoentes são 0,6, 0,8 e 0,4.

Dentro da classe, a temperatura do documento é únicas/ocorrências vezes o tamanho relativo à mediana, no intervalo 0,1–1,5. Os quartis são `altissimo`, `alto`, `medio` e `baixo`. O jsonl fica agrupado por `tipo_documento` e, dentro do tipo, da maior temperatura de documento para a menor. Essa ordem serve para achar o topo de um tipo. Não é a ordem do treino.

`perfil_classes.json` traz `cota_mlm`, `cota_causal` e `janela` para 20.000, 80.000, 120.000, 200.000, 300.000 e 1.052.000. A cota não passa de `n_medido`. A faixa 200.000–300.000 não tem multiplicador de margem. O campo `fatores` da linha é o tier da janela (`mlm`, `causal1`, `causal2`).

## O que o depósito tem

`experimento_01.jsonl` tem seis linhas. A última, `2026-11-25T05:04:11Z`, registra 1.041.566 arquivos e 147 tipos. É esse par que o acompanhamento compara.

O perfil presente, e o que o `05_montar_dataset.py` leu, é outro arquivo:

`resumo_experimentos/base_comum/adaptacao/corpus_dapt/corpus_deduplicado/perfil_classes.json`

Criado em `2026-11-25T04:54:59Z`, com `limite` 0 e `planos_uso` `varredura_completa`. A origem é `/datasets/dados_experimentos/json_deduplicado`. A contagem é 455.953 documentos, 139 tipos, 114 tipos agrupados, 104.254 processos, 0 ilegíveis. Tokens estimados: 469.282.221,0 no MLM e 832.072.946,5 no CLM. Janelas estimadas pelo próprio profiling: 1.265.666, 488.577 e 462.270. A linha do jsonl das `2026-11-25T04:55:07Z` repete 455.953 e 139. O campo `arquivo` desse perfil ainda cita `.../corpus_dapt/profiling_corpus.jsonl`, e esse caminho não está nesta árvore. O jsonl que está é `corpus_deduplicado/profiling_corpus.jsonl`.

## Comandos

```bash
python3 novos_experimentos/base_comum/dataset_creator/03_profiling_corpus.py \
  --origem /datasets/dados_experimentos/json_deduplicado \
  --confirmar
```

No Demiurgo, só a mini e `--limite` até 20.000. Para ver o esquema sem abrir o jsonl grande, leia `profiling_corpus_mini.jsonl`.
