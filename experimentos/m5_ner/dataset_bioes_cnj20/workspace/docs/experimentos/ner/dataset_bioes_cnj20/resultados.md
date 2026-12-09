# Resultados

Cada bloco é uma linha de retorno. O confronto com a expectativa está em `resumo.md`.

## Retorno 1

```json
{
  "categoria": "ner",
  "experimento": "dataset_bioes_cnj20",
  "ponto": "experimento_01",
  "id": "NER-12",
  "registrado_em": "2026-11-30T08:29:36Z",
  "fase": "protocolo",
  "nome": "Reunificação BIOES por CNJ-20, balanceamento do treino e catálogo de CNJ-20 livres",
  "artefato": "/srv/refator/trabalho_tcc_deep/resumo_experimentos/ner/bioes_cnj20/manifesto_bioes_cnj20.json",
  "metricas": {
    "docs_indexados": 279323,
    "cnj20_unicos_ner": 75310,
    "colisoes_cnj20_total": 0,
    "transicoes_bioes_ilegais": 0,
    "tags_oov_eval": 0,
    "docs_train_completo": 223487,
    "docs_train_balanceado": 109007,
    "cnj20_train_balanceado": 53078,
    "docs_validation": 27824,
    "docs_test": 28012,
    "docs_livres_fora_ner": 128243,
    "cnj20_livres_fora_ner": 34235,
    "pct_deduplicados_train_balanceado": 66.09,
    "pct_gt_400_tokens_train_balanceado": 43.41,
    "entropia_tipos_train_balanceado": 0.5578,
    "duracao_segundos": 109.74
  }
}
```

## Retorno 2

```json
{
  "categoria": "ner",
  "experimento": "dataset_bioes_cnj20",
  "ponto": "experimento_02",
  "id": "NER-13",
  "registrado_em": "2026-11-30T12:22:42Z",
  "fase": "protocolo",
  "nome": "Geração de buckets np.memmap NER BIOES para stjiris_desotimizado, bertimbau_large e stjiris",
  "artefato": "/srv/refator/trabalho_tcc_deep/resumo_experimentos/ner/bioes_buckets",
  "metricas": {
    "buckets_integridade_ok": 1,
    "n_labels_bioes": 40,
    "janelas_treino_stjiris_desotimizado": 365700,
    "tokens_treino_stjiris_desotimizado": 166296212,
    "janelas_treino_bertimbau_large": 341589,
    "tokens_treino_bertimbau_large": 153853284,
    "janelas_treino_stjiris": 332550,
    "tokens_treino_stjiris": 148771402,
    "reducao_pct_janelas_stjiris_vs_original": 9.08,
    "reducao_pct_tokens_stjiris_vs_original": 10.82,
    "reducao_pct_tokens_bertimbau_vs_original": 7.64,
    "duracao_total_segundos": 600.38
  }
}
```
