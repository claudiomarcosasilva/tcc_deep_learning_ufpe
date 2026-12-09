# BC-15 — Corpus de DAPT para o MLM dos encoders

O corpus nasce antes do treino. A fonte é `segmentados/json`, um arquivo por documento, com `secoes.cabecalho`, `secoes.corpo` e `secoes.assinatura_rodape`. A receita é `extrategia{N}.json`. A saída é `corpus_dapt_{N}/corpus.jsonl` e `manifesto.json`, no depósito `resumo_experimentos/base_comum/adaptacao/`.

O campo da linha é `text`. A vista é `corpo`, `cabecalho_corpo`, `corpo_assinatura`, `integral` ou, na estratégia 9, `borda`. Toda vista inclui o corpo. Corpo com menos de 40 caracteres não entra. As marcas `[CABECALHO]`, `[CORPO]` e `[ASSINATURA_RODAPE]` não são gravadas.

A estratégia 3 (70% corpo, 30% cabeçalho+corpo) é a mistura inicial dos seis pares. Trocar a mistura repete um par. A ordem `intercalada` e a ordem `bloco_por_proximidade` são outro fator: a segunda junta peças do mesmo tipo, e a literatura que embaralha ou pesa a mistura fica ao lado dessa tese até as duas ordens terem jsonl.

## Comandos

Sonda no Demiurgo, na mini:

```bash
python3 novos_experimentos/base_comum/adaptacao/09_montar_corpus_tapt.py \
  --origem /srv/refator/trabalho_tcc_deep/dados_experimentos_mini/segmentados/json \
  --estrategia 3 --limite 20000
```

Passe de 1.052.000 no servidor `192.168.15.15`:

```bash
python3 novos_experimentos/base_comum/adaptacao/09_montar_corpus_tapt.py \
  --origem /datasets/dados_experimentos/segmentados/json \
  --estrategia 3 --confirmar
```

O MLM lê esse jsonl com `--campo text`. Este ponto não treina.
