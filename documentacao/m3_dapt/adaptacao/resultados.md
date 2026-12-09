# Resultados

Confronto das expectativas (`expectativas.md`) com os retornos reais: jsonl do protocolo e JSON de resultado de cada variante treinada/avaliada, ambos em `transf_estatisticas`. Onde há várias variantes, cada uma tem a sua linha.

Contagem: 1 pendente, 2 registrada.

## Confronto

| id_metrica | variante | expectativa | retorno | juízo | fonte |
|---|---|---|---|---|---|
| documentos | 200000 | informativa | 198677 | registrada | m3_dapt/adaptacao/200000/experimento_01.jsonl (BC-04, 2026-11-15) |
| documentos | total | informativa | 888303 | registrada | m3_dapt/adaptacao/total/experimento_01.jsonl (BC-04, 2026-11-15) |
| ids_treino | — | informativa | — | pendente | sem retorno no jsonl nem nos JSON de resultado |

## Arquivos de resultado

- [`200000/protocolo.json`](../../../transf_estatisticas/m3_dapt/adaptacao/200000/protocolo.json)
- [`corpus_dapt/corpos_125000/manifesto.json`](../../../transf_estatisticas/m3_dapt/adaptacao/corpus_dapt/corpos_125000/manifesto.json)
- [`corpus_dapt/corpus_1042000/protocolo.json`](../../../transf_estatisticas/m3_dapt/adaptacao/corpus_dapt/corpus_1042000/protocolo.json)
- [`corpus_dapt/corpus_deduplicado/protocolo.json`](../../../transf_estatisticas/m3_dapt/adaptacao/corpus_dapt/corpus_deduplicado/protocolo.json)
- [`corpus_dapt/corpus_total/protocolo.json`](../../../transf_estatisticas/m3_dapt/adaptacao/corpus_dapt/corpus_total/protocolo.json)
- [`total/protocolo.json`](../../../transf_estatisticas/m3_dapt/adaptacao/total/protocolo.json)

## Reprodução

Código autônomo: [`transf_experimentos/m3_dapt/adaptacao/workspace/COMO_RODAR.md`](../../../transf_experimentos/m3_dapt/adaptacao/workspace/COMO_RODAR.md).
