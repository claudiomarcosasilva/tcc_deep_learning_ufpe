# BC-11 — Fertilidade do BPE do Qwen

Mede tokens por palavra do BPE que `Qwen/Qwen2.5-1.5B-Instruct` já tem. Um modelo neste ponto. Não carrega o `vocab.txt` do WordPiece PJe.

A amostra de 20.000 documentos em `fertilidade.json` registrou 2,5178 para este modelo e 2,2186 para o BERTimbau. Esse par não é a queda do BPE estendido e não preenche este retorno. A saída daqui é outra pasta.

| Campo | Valor |
|---|---|
| Script | `novos_experimentos/base_comum/tokenizer/11_fertilidade_bpe_qwen.py` |
| Modelo | `Qwen/Qwen2.5-1.5B-Instruct` |
| Host | `192.168.15.15` |
| Saída | `resumo_experimentos/base_comum/tokenizer/fertilidade_bpe_qwen/` |

```bash
python3 novos_experimentos/base_comum/tokenizer/11_fertilidade_bpe_qwen.py \
  --textos /datasets/dados_experimentos/textos_limpos_total \
  --saida /srv/refator/trabalho_tcc_deep/resumo_experimentos/base_comum/tokenizer/fertilidade_bpe_qwen \
  --limite 20000 --executar
```

Com `ids_treino.json`, a chamada leva `--ids-treino`. O recorte é o primeiro `--limite` fora dessa lista. O acervo inteiro (`--limite 0`) não faz parte desta ativação.

A fertilidade posterior, que decide se o acréscimo segue, repete este script com `--tokenizer` em `bpe_qwen/`, `--referencia` neste `fertilidade.json` e a mesma lista de ids. A queda só entra no jsonl quando algum documento fica de fora. O retorno é `experimento_06.jsonl`.
