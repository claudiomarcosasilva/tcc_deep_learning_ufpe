# BC-17 — Pressão de janela

O script `03.1_profiling_corpus.py` lê `profiling_corpus.jsonl` uma linha por vez e grava três diagnósticos na pasta da entrada. Não reabre o acervo e não chama `gravar()`.

A linha de `experimento_02.jsonl` foi lançada em `2026-11-16T06:52:00Z` a partir da varredura de 1.041.566 documentos. `bert_profiling.json`, `qwen_causal1_profiling.json` e `qwen_causal2_profiling.json` não estão nesta árvore. O acompanhamento compara a linha.

| arquivo | janela | retorno da linha |
|---|---:|---|
| `bert_profiling.json` | 512 | 1.041.566 documentos, 2.150.347 janelas, IEOT 0,6619, desperdício de padding 0,3381 |
| `qwen_causal1_profiling.json` | 8192 | 1.052.846 janelas |
| `qwen_causal2_profiling.json` | 16384 | 1.042.464 janelas |

As janelas estimadas dentro de `corpus_deduplicado/perfil_classes.json` são de outro arquivo e de outro tamanho de acervo. Elas não substituem esta linha.

A estimativa de tokens do jsonl de profiling usa 1,35 por palavra de `split()`. O WordPiece de 67.212 peças é outra contagem. O número do jsonl de profiling é teto.

## Comando

```bash
python3 novos_experimentos/base_comum/dataset_creator/03.1_profiling_corpus.py \
  --entrada /srv/refator/trabalho_tcc_deep/resumo_experimentos/base_comum/adaptacao/corpus_dapt/profiling_corpus.jsonl
```
