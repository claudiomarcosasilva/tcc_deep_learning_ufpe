# BC-12 — Fertilidade do BPE da RoBERTa

Mede tokens por palavra do BPE que `rdenadai/BR_BERTo` já tem. Ponto separado do Qwen. Não carrega o `vocab.txt` do WordPiece PJe.

A amostra de 20.000 documentos em `fertilidade.json` registrou 2,8849 para este modelo e 2,2186 para o BERTimbau. Esse par não é a queda do BPE estendido e não preenche este retorno.

| Campo | Valor |
|---|---|
| Script | `novos_experimentos/base_comum/tokenizer/12_fertilidade_bpe_roberta.py` |
| Modelo | `rdenadai/BR_BERTo` |
| Host | `192.168.15.15` |
| Saída | `resumo_experimentos/base_comum/tokenizer/fertilidade_bpe_roberta/` |

```bash
python3 novos_experimentos/base_comum/tokenizer/12_fertilidade_bpe_roberta.py \
  --textos /datasets/dados_experimentos/textos_limpos_total \
  --saida /srv/refator/trabalho_tcc_deep/resumo_experimentos/base_comum/tokenizer/fertilidade_bpe_roberta \
  --limite 20000 --executar
```

`--ids-treino`, quando a lista existir, é o mesmo arquivo do BC-11. A fertilidade posterior repete este script com `--tokenizer` em `bpe_roberta/` e `--referencia` neste `fertilidade.json`. A queda só entra no jsonl no held-out. O retorno é `experimento_07.jsonl`.
