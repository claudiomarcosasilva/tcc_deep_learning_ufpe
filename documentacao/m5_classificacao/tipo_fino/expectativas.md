# Expectativas

Os números abaixo são previsão operacional para o classificador de tipo fino (`secoes.corpo`, `taxonomia_v1`, `60` classes, `cabeca_cauda=512`). A medição real entra em `metricas.md` quando o treino gravar o JSONL em `resumo_experimentos/classificacao/tipo_fino/*.jsonl`.
A tabela abaixo é lida por `atualizar_acompanhamento.py`; texto fora da tabela não entra no juízo.

| id_metrica | operador | limiar | referencia |
|---|---|---|---|
| f1_macro | informativa |  | Macro-F1 global nas 60 classes no conjunto `teste_60.jsonl` (métrica primária para cauda longa). |
| f1_macro_md5_inedito | informativa |  | Macro-F1 restrito aos `41,19%` de documentos em `teste_60.jsonl` cujo template (`md5`) não apareceu no treino (mede generalização semântica real sem memorização de boilerplate). |
| f1_weighted | informativa |  | F1 ponderado por suporte no `teste_60.jsonl`. |
| accuracy | informativa |  | Acurácia global no `teste_60.jsonl`. |

`informativa` apenas registra o retorno. Após estabelecer o baseline (`STJ IRIS` pós-DAPT sem TAPT), novos pontos podem usar `maior_que:experimento_01_dapt` para validar ganho estatístico de TAPT, currículo por PPL e recalibração cRT.
