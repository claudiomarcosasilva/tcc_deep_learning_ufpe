# Experimento 04 — WordPiece do PJe

BC-09. Treina um vocabulário WordPiece do zero e grava `vocab.txt`. Não reescreve o embedding de um modelo já treinado. Não usa `vocab_bertimbau_large` nem o STJ.

`09_treinar_wordpiece.py` instancia `BertWordPieceTokenizer()` e treina nos `.txt`, com minúsculas ligadas no construtor. O tamanho pedido neste ciclo é 32.768, no piloto de 20.000, sem `--marcas-secao`. Hapax de número CNJ fica de fora pela frequência mínima. O `tokenizer.json` de `wordpiece_pje/` tem 5 peças. O vocabulário treinado está no `vocab.txt`.

O 1,3971 continua a taxa desse `vocab.txt` medida com minúsculas, no held-out do retreino. A queda 0,3168 mistura vocabulário novo com perda de caixa e acento. No acervo, `vocab_stjiris` ficou em 1,8305 e `vocab_bertimbau_large` em 1,9008. Nos 20.000, `vocab_stjiris` ficou em 1,9410 e `vocab_bertimbau_large` em 2,0347. Essas quatro taxas não substituem o 1,3971.

```bash
python3 novos_experimentos/base_comum/tokenizer/09_treinar_wordpiece.py \
  --origem /datasets/dados_experimentos/textos_limpos_total \
  --saida /srv/refator/trabalho_tcc_deep/resumo_experimentos/base_comum/tokenizer/wordpiece_pje \
  --limite 20000 --vocab-size 32768 --min-frequency 2 \
  --executar
```

O vocabulário fica em `resumo_experimentos/base_comum/tokenizer/wordpiece_pje/vocab.txt`. O retorno vai para `resumo_experimentos/base_comum/tokenizer/experimento_04.jsonl`. O experimento 05 lê esse diretório em `--tokenizer-novo`.
