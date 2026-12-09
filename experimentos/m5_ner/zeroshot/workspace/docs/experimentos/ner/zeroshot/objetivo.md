# Objetivo

Medir o que a cabeça LeNER já faz no texto do PJe, antes de qualquer fine-tuning.

O IEEE 9776466 reporta F1 0,8398 no recorte deles. No nosso rótulo a cabeça antiga não separa papel: o F1 de papel esperado é zero. Recall de menção é o número que diz se o span aparece, mesmo com o rótulo de papel errado.

## Pontos

| arquivo | script |
|---|---|
| experimento_01.md | `novos_experimentos/ner/zeroshot/01_zeroshot_lener.py` |
| experimento_02.md | `novos_experimentos/ner/zeroshot/02_zeroshot_legal_bert.py` |
| experimento_03.md | `novos_experimentos/ner/zeroshot/02.1_zeroshot_legal_bert.py` |
