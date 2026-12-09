# Resultados

Cada bloco é uma linha de retorno. O confronto com a expectativa está em `resumo.md`.

## Retorno 1

```json
{
  "categoria": "ner",
  "experimento": "finetune",
  "ponto": "experimento_05",
  "id": "NER-14",
  "registrado_em": "2026-11-30T11:49:53Z",
  "fase": "smoke_15k_1ep",
  "nome": "Smoke test Full FT fp32+bf16 (15k treino / 3k val / 3k test) em bertimbau_large pós-DAPT",
  "artefato": "/volume/sdb1/checkpoints_tcc/ner_smoke_modelo_bert_fp32/relatorio_avaliacao_test.json",
  "metricas": {
    "f1_polo_ativo": 0.812671,
    "f1_advogado": 0.828396,
    "f1_magistrado": 1.0,
    "f1_cauda": 0.880356,
    "f1_cauda_val": 0.890708,
    "strict_micro_f1": 0.869991,
    "strict_macro_f1": 0.85109,
    "f1_macro_raros": 0.799783,
    "transicoes_invalidas_argmax_cru": 3083,
    "transicoes_invalidas_viterbi": 0,
    "pico_vram_mb": 14770.06
  }
}
```
