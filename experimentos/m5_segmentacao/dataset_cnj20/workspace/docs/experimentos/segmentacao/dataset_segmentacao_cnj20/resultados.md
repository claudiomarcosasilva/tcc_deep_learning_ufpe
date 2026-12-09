# Resultados

Cada bloco é uma linha de retorno. O confronto com a expectativa está em `resumo.md`.

## Retorno 1

```json
{
  "categoria": "segmentacao",
  "experimento": "dataset_segmentacao_cnj20",
  "ponto": "experimento_01",
  "id": "SEG-D01",
  "registrado_em": "2026-12-01T11:33:22Z",
  "fase": "resultado",
  "metricas": {
    "colisoes_cnj20_total": 0,
    "desalinhamentos_posicoes": 0,
    "tv_tipo_train_vs_test": 0.001065,
    "tv_curriculum_train_vs_test": 1e-05,
    "docs_validos_segmentacao": 250000,
    "cnj20_unicos_segmentacao": 90401,
    "docs_train_seg": 199996,
    "docs_validation_seg": 25002,
    "docs_test_seg": 25002,
    "duracao_segundos": 80.0
  },
  "nome": "Dataset de segmentacao CNJ-20 com posicoes e niveis"
}
```

## Retorno 2

```json
{
  "categoria": "segmentacao",
  "experimento": "dataset_segmentacao_cnj20",
  "ponto": "experimento_02",
  "id": "SEG-D02",
  "registrado_em": "2026-12-01T11:54:29Z",
  "fase": "resultado",
  "metricas": {
    "buckets_integridade_ok": 1,
    "modelos_gerados": 3,
    "reducao_pct_tokens_stjiris_vs_original": 7.33,
    "janelas_treino_stjiris_desotimizado": 304270,
    "janelas_treino_bertimbau_large": 293950,
    "janelas_treino_stjiris": 289298
  },
  "nome": "Buckets np.memmap de segmentacao por familia"
}
```

## Retorno 3

```json
{
  "categoria": "segmentacao",
  "experimento": "dataset_segmentacao_cnj20",
  "ponto": "experimento_02",
  "id": "SEG-D02",
  "registrado_em": "2026-12-01T14:45:48Z",
  "fase": "resultado",
  "metricas": {
    "buckets_integridade_ok": 1,
    "modelos_gerados": 1,
    "janelas_treino_stjiris": 400645
  },
  "nome": "Buckets np.memmap de segmentacao por familia"
}
```

## Retorno 4

```json
{
  "categoria": "segmentacao",
  "experimento": "dataset_segmentacao_cnj20",
  "ponto": "experimento_02",
  "id": "SEG-D02",
  "registrado_em": "2026-12-01T14:54:56Z",
  "fase": "resultado",
  "metricas": {
    "buckets_integridade_ok": 1,
    "modelos_gerados": 1,
    "janelas_treino_bertimbau_large": 409689
  },
  "nome": "Buckets np.memmap de segmentacao por familia"
}
```

## Retorno 5

```json
{
  "categoria": "segmentacao",
  "experimento": "dataset_segmentacao_cnj20",
  "ponto": "experimento_02",
  "id": "SEG-D02",
  "registrado_em": "2026-12-01T14:57:45Z",
  "fase": "resultado",
  "metricas": {
    "buckets_integridade_ok": 1,
    "modelos_gerados": 1,
    "janelas_treino_stjiris_desotimizado": 431111
  },
  "nome": "Buckets np.memmap de segmentacao por familia"
}
```
