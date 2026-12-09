# Objetivo

Materializar a grade em que cada célula muda um fator: estado do tokenizer, adaptação e backbone.

A grade mínima tem doze células abertas, C-NER-09 bloqueada até a cauda e C-NER-10 fora do ciclo. Tokenizer: original, estendido (média, 3 a 5 mil) e WordPiece PJe. Adaptação: nenhuma, piloto ou acervo. Backbones: BERTimbau, STJ IRIS, LeNER e a combinação. O modelo do zero não é célula aberta.

## Pontos

| arquivo | script |
|---|---|
| experimento_01.md | `novos_experimentos/base_comum/comutacao/08_grade_comutacao.py` |
