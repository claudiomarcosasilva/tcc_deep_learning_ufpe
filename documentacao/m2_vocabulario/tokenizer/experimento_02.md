# BC-02 — Candidatos de vocabulário

Não alimenta a extensão com uma segunda contagem. A lista que entra no tokenizer é `vocab_extensao` do diff do 01.6. Cada palavra tratada escolhida abre `dic_corpus_corpo.json`, `dic_corpus_cabecalho.json` e `dic_corpus_assinatura_rodape.json`, e ficam as grafias que o alvo ainda não tem. `candidatos_frequentes` repete essa lista.

`02_candidatos_vocabulario.py` não varre o acervo e não grava `candidatos_vocabulario.json` a partir de `selecao_6000.json`. A seleção de 6.000 do 01.5 não é a lista da extensão. Sem `--executar`, o ponto só aponta essa lista. Com `--executar`, reabre os diffs já gravados nos três dicionários. O legado `scripts_experimentos/preparacao_modelo/01_candidatos_vocabulario.py` não é chamado por ninguém.

| Campo | Valor |
|---|---|
| Script | `novos_experimentos/base_comum/tokenizer/02_candidatos_vocabulario.py` |
| Cache | `/srv/refator/trabalho_tcc_deep/resumo_experimentos/base_comum/tokenizer/corpus_secoes/` |
| Diff do base | `bert-base-portuguese-cased_diff.json`: 15.000 tratadas, 37.236 grafias, filtrado contra `vocab_bertimbau/tokenizer.json` (29.794 mais 206 peças maiúsculas) |
| Diff do STJ | `bert-large-portuguese-cased-legal-mlm_diff.json`: 15.000 tratadas, 37.418 grafias, filtrado contra `acervo_1024000/vocab_stj_iris.txt` (29.794) |

O STJ leva as maiúsculas frequentes que o base já tinha, porque o filtro do base já as via no `tokenizer.json` de 30.000 peças e o filtro do STJ lia só as 29.794.
