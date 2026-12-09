# Resumo

Considerações depois da corrida. O bloco entre os marcadores é reescrito por `python3 novos_experimentos/base_comum/atualizar_acompanhamento.py`.

## Confronto com as expectativas

<!-- confronto:inicio -->
| id_metrica | expectativa | retorno | juízo |
|---|---|---|---|
| recall_mencao | informativa | — | pendente |
| f1_papel | 0.05 | — | pendente |
| recall_mencao_overlap | informativa | — | pendente |
| f1_mencao_exact | informativa | — | pendente |
| f1_lener | informativa | — | pendente |
| f1_pje | informativa | — | pendente |
| f1_polo_ativo | informativa | — | pendente |
| f1_advogado | informativa | — | pendente |
| f1_magistrado | informativa | — | pendente |
<!-- confronto:fim -->

## Considerações

As sondas zero-shot de referência **`NER-10`** (`dominguesm/legal-bert-ner-base-cased-ptbr`) e **`NER-11`** (`pierreguillou/ner-bert-base-cased-pt-lenerbr`) foram executadas sobre **`27.932` documentos** (`211.141` spans ouro de 11 papéis processuais) e gravadas em `resumo_experimentos/ner/{ner10_zeroshot_legal_resultado,ner11_zeroshot_lener_base}/sonda.json`:

- **Papel processual (`f1_papel`, `f1_pje`, todas as 11 classes):** **`0,0000`** em ambos os modelos (desencontro estrutural entre entidade léxica genérica e papel processual PJe; `87.727` spans ou `41,55%` do ouro nem sequer têm par ontológico no tagset LeNER).
- **Menção genérica (`mencao_overlap` / `f1_mencao_exact` / `f1_lener`):** `NER-10` obteve overlap F1 `0,4073` (`P = 0,2933 / R = 0,6663`, `2,23M` preds), exact `0,1258`, `f1_lener = 0,0363`; `NER-11` obteve overlap F1 `0,5023` (`P = 0,3661 / R = 0,7997`, `2,71M` preds), exact `0,1243`, `f1_lener = 0,0348`. Análise completa em [`../relatorios/01_zeroshot_e_arquitetura_treino.md`](../../../../../../../../documentacao/m5_ner/relatorios/01_zeroshot_e_arquitetura_treino.md).
