# Resumo

Considerações depois da corrida. O bloco entre os marcadores foi regenerado em `documentacao` cruzando o jsonl com os JSON de resultado (detalhe em `resultados.md`).

## Confronto com as expectativas

<!-- confronto:inicio -->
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
<!-- confronto:fim -->

## Considerações

As sondas zero-shot de referência **`NER-10`** (`dominguesm/legal-bert-ner-base-cased-ptbr`) e **`NER-11`** (`pierreguillou/ner-bert-base-cased-pt-lenerbr`) foram executadas sobre **`27.932` documentos** (`211.141` spans ouro de 11 papéis processuais) e gravadas em `resumo_experimentos/ner/{ner10_zeroshot_legal_resultado,ner11_zeroshot_lener_base}/sonda.json`:

- **Papel processual (`f1_papel`, `f1_pje`, todas as 11 classes):** **`0,0000`** em ambos os modelos (desencontro estrutural entre entidade léxica genérica e papel processual PJe; `87.727` spans ou `41,55%` do ouro nem sequer têm par ontológico no tagset LeNER).
- **Menção genérica (`mencao_overlap` / `f1_mencao_exact` / `f1_lener`):** `NER-10` obteve overlap F1 `0,4073` (`P = 0,2933 / R = 0,6663`, `2,23M` preds), exact `0,1258`, `f1_lener = 0,0363`; `NER-11` obteve overlap F1 `0,5023` (`P = 0,3661 / R = 0,7997`, `2,71M` preds), exact `0,1243`, `f1_lener = 0,0348`. Análise completa em [`../relatorios/01_zeroshot_e_arquitetura_treino.md`](../relatorios/01_zeroshot_e_arquitetura_treino.md).
