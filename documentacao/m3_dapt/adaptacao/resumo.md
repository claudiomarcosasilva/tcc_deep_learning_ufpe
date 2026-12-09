# Resumo

Considerações depois da corrida. O bloco entre os marcadores foi regenerado em `documentacao` cruzando o jsonl com os JSON de resultado (detalhe em `resultados.md`).

## Confronto com as expectativas

<!-- confronto:inicio -->
| id_metrica | variante | expectativa | retorno | juízo | fonte |
|---|---|---|---|---|---|
| documentos | 200000 | informativa | 198677 | registrada | m3_dapt/adaptacao/200000/experimento_01.jsonl (BC-04, 2026-11-15) |
| documentos | total | informativa | 888303 | registrada | m3_dapt/adaptacao/total/experimento_01.jsonl (BC-04, 2026-11-15) |
| ids_treino | — | informativa | — | pendente | sem retorno no jsonl nem nos JSON de resultado |
<!-- confronto:fim -->

## Considerações

O protocolo de adaptação está escrito. A perda de MLM só entra no confronto quando o jsonl do servidor de execução trouxer o número.
