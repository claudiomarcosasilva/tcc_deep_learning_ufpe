# Resultados

Confronto das expectativas (`expectativas.md`) com os retornos reais: jsonl do protocolo e JSON de resultado de cada variante treinada/avaliada, ambos em `transf_estatisticas`. Onde há várias variantes, cada uma tem a sua linha.

Contagem: 2 alcançada, 1 não executada, 14 registrada.

## Confronto

| id_metrica | variante | expectativa | retorno | juízo | fonte |
|---|---|---|---|---|---|
| recall_mencao | — | informativa | — | não executada | NER-01 (LeNER-large) não foi executado; sem depósito |
| f1_papel | NER-10 legal-BERT | ≤ 0.05 | 0 | alcançada | m5_ner/zeroshot/ner10_zeroshot_legal_resultado/sonda.json → `papel.micro_todos.f1` |
| f1_papel | NER-11 LeNER-base | ≤ 0.05 | 0 | alcançada | m5_ner/zeroshot/ner11_zeroshot_lener_base/sonda.json → `papel.micro_todos.f1` |
| recall_mencao_overlap | NER-10 legal-BERT | informativa | 0.666275 | registrada | m5_ner/zeroshot/ner10_zeroshot_legal_resultado/sonda.json → `mencao_overlap.recall` |
| recall_mencao_overlap | NER-11 LeNER-base | informativa | 0.79965 | registrada | m5_ner/zeroshot/ner11_zeroshot_lener_base/sonda.json → `mencao_overlap.recall` |
| f1_mencao_exact | NER-10 legal-BERT | informativa | 0.125812 | registrada | m5_ner/zeroshot/ner10_zeroshot_legal_resultado/sonda.json → `f1_mencao_exact` |
| f1_mencao_exact | NER-11 LeNER-base | informativa | 0.124266 | registrada | m5_ner/zeroshot/ner11_zeroshot_lener_base/sonda.json → `f1_mencao_exact` |
| f1_lener | NER-10 legal-BERT | informativa | 0.036301 | registrada | m5_ner/zeroshot/ner10_zeroshot_legal_resultado/sonda.json → `f1_lener` |
| f1_lener | NER-11 LeNER-base | informativa | 0.034819 | registrada | m5_ner/zeroshot/ner11_zeroshot_lener_base/sonda.json → `f1_lener` |
| f1_pje | NER-10 legal-BERT | informativa | 0 | registrada | m5_ner/zeroshot/ner10_zeroshot_legal_resultado/sonda.json → `f1_pje` |
| f1_pje | NER-11 LeNER-base | informativa | 0 | registrada | m5_ner/zeroshot/ner11_zeroshot_lener_base/sonda.json → `f1_pje` |
| f1_polo_ativo | NER-10 legal-BERT | informativa | 0 | registrada | m5_ner/zeroshot/ner10_zeroshot_legal_resultado/sonda.json → `papel.por_rotulo.POLO_ATIVO.f1` |
| f1_polo_ativo | NER-11 LeNER-base | informativa | 0 | registrada | m5_ner/zeroshot/ner11_zeroshot_lener_base/sonda.json → `papel.por_rotulo.POLO_ATIVO.f1` |
| f1_advogado | NER-10 legal-BERT | informativa | 0 | registrada | m5_ner/zeroshot/ner10_zeroshot_legal_resultado/sonda.json → `papel.por_rotulo.ADVOGADO.f1` |
| f1_advogado | NER-11 LeNER-base | informativa | 0 | registrada | m5_ner/zeroshot/ner11_zeroshot_lener_base/sonda.json → `papel.por_rotulo.ADVOGADO.f1` |
| f1_magistrado | NER-10 legal-BERT | informativa | 0 | registrada | m5_ner/zeroshot/ner10_zeroshot_legal_resultado/sonda.json → `papel.por_rotulo.MAGISTRADO.f1` |
| f1_magistrado | NER-11 LeNER-base | informativa | 0 | registrada | m5_ner/zeroshot/ner11_zeroshot_lener_base/sonda.json → `papel.por_rotulo.MAGISTRADO.f1` |

## Arquivos de resultado

- [`ner10_zeroshot_legal_resultado/protocolo.json`](../../../transf_estatisticas/m5_ner/zeroshot/ner10_zeroshot_legal_resultado/protocolo.json)
- [`ner10_zeroshot_legal_resultado/realinhamento.json`](../../../transf_estatisticas/m5_ner/zeroshot/ner10_zeroshot_legal_resultado/realinhamento.json)
- [`ner10_zeroshot_legal_resultado/sonda.json`](../../../transf_estatisticas/m5_ner/zeroshot/ner10_zeroshot_legal_resultado/sonda.json)
- [`ner11_zeroshot_lener_base/protocolo.json`](../../../transf_estatisticas/m5_ner/zeroshot/ner11_zeroshot_lener_base/protocolo.json)
- [`ner11_zeroshot_lener_base/realinhamento.json`](../../../transf_estatisticas/m5_ner/zeroshot/ner11_zeroshot_lener_base/realinhamento.json)
- [`ner11_zeroshot_lener_base/sonda.json`](../../../transf_estatisticas/m5_ner/zeroshot/ner11_zeroshot_lener_base/sonda.json)

## Reprodução

Código autônomo: [`transf_experimentos/m5_ner/zeroshot/workspace/COMO_RODAR.md`](../../../transf_experimentos/m5_ner/zeroshot/workspace/COMO_RODAR.md).
