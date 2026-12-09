# Resultados NER-10

Fonte esperada: `resumo_experimentos/ner/zeroshot/experimento_02.jsonl`.

Não há linha de resultado desse ponto. O juízo fica pendente.

| id_metrica | camada | retorno |
|---|---|---|
| recall_mencao_overlap | menção, overlap | pendente |
| f1_mencao_exact | menção, fronteira idêntica | pendente |
| f1_lener | ouro mapeado para o tagset da cabeça | pendente |
| f1_pje | rótulo cru | pendente |
| f1_polo_ativo | exact de POLO_ATIVO | pendente |
| f1_advogado | exact de ADVOGADO | pendente |
| f1_magistrado | exact de MAGISTRADO | pendente |

A comparação com o fine-tuning depois do DAPT também fica pendente. Esse experimento ainda não tem linha neste `base_test.jsonl`.

O que já está contado é o arquivo, em `relatorio_ner.md`: 1.000 documentos, 7.483 spans, BIOES fechado, onze rótulos de papel. Isso não é F1 da cabeça.
