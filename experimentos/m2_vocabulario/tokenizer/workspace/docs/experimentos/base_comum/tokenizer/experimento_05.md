# Experimento 05 — transferência de embeddings

BC-10. Usa dois tokenizers. `--modelo` é o STJ, só como dono dos pesos e como tokenizer antigo: o token que já existe copia o vetor, o que não existe recebe a média dos subtokens antigos, e o resto recebe a média global. `--tokenizer-novo` é `wordpiece_pje`, o tokenizer que passa a valer e que foi gravado. A matriz é reescrita por completo. Exige `--confirmar`.

Este passo troca o vocabulário inteiro pelo WordPiece em minúsculas. O experimento 03 acrescenta grafias ao WordPiece cased. Os dois não se repetem. Do jeito que a pasta está, o 05 não fornece o modelo do ciclo. O tokenizer cased estendido do STJ é `vocab_stjiris`.

```bash
python3 novos_experimentos/base_comum/tokenizer/10_transferir_embeddings.py \
  --modelo stjiris/bert-large-portuguese-cased-legal-mlm \
  --tokenizer-novo /srv/refator/trabalho_tcc_deep/resumo_experimentos/base_comum/tokenizer/wordpiece_pje \
  --saida /srv/refator/trabalho_tcc_deep/resumo_experimentos/base_comum/tokenizer/stj_wordpiece_pje \
  --confirmar --executar
```

A corrida gravada leu o `tokenizer.json` de `wordpiece_pje/` (5 especiais), não o `vocab.txt`. `stj_wordpiece_pje/transferencia.json` registra `copiados` 5, `novos` 0 e `vocabulario` 5. `vocab_size` 5. O embedding ficou `[5, 1024]`. O encoder large continua, com 391 tensores e 1,2 GB. O retorno vai para `resumo_experimentos/base_comum/tokenizer/experimento_05.jsonl`.
