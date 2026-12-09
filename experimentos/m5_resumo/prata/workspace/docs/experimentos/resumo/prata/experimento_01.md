# RES-01 — Piso extrativo

As três primeiras frases do corpo, sem treino. O alvo prata é a ementa ou a linha “Tópico síntese do julgado”. “Em síntese” no meio do relatório não entra na montagem do dataset.

Se `rouge_score` estiver instalado, o script grava ROUGE-1, ROUGE-2 e ROUGE-L. Sem a biblioteca, grava F1 de unigrama e de bigrama e não chama isso de ROUGE.

| Campo | Valor |
|---|---|
| Script | `novos_experimentos/resumo/prata/01_piso_extrativo.py` |
| Entrada | JSONL com `texto` e `resumo` |
| Saída | `predicoes.jsonl` e `metricas.json` |

```bash
python3 novos_experimentos/resumo/prata/01_piso_extrativo.py \
  --entrada /datasets_experimentos/entrada_ner/datasets_modelos/resumo/validation.jsonl \
  --saida /tmp/res01
```

Na mini estratificada saiu um par com ementa de seção. O conjunto publicado é o subconjunto com alvo, medido no servidor ao varrer `segmentados/delimitado`, pela montagem que já está em `scripts_experimentos/resumo/`.
