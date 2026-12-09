# Resumo

Considerações depois da corrida. O bloco entre os marcadores é reescrito por `python3 novos_experimentos/base_comum/atualizar_acompanhamento.py`.

## Confronto com as expectativas

<!-- confronto:inicio -->
| id_metrica | expectativa | retorno | juízo |
|---|---|---|---|
| eval_loss_validacao | informativa | — | pendente |
| pico_vram_gib | informativa | — | pendente |
<!-- confronto:fim -->

## Considerações

O treinador está escrito e o fluxo de ativação aponta os buckets do `dataset_creator_bert_mlm.py`. Essa pasta de buckets não está no depósito, então `--conferir` ainda não tem manifesto e não há `relatorio_treino.json`. A perda de validação e o pico de VRAM seguem pendentes.
