# Expectativas

Critérios de aceitação do fine-tuning supervisionado de segmentação estrutural (`SEG-05` a `SEG-08`). A tabela é lida por `atualizar_acompanhamento.py`.

| id_metrica | operador | limiar | referencia |
|---|---|---|---|
| taxa_fronteira_corpo | maior_ou_igual | 0.90 | Acerto da fronteira CABECALHO->CORPO dentro de +-80 caracteres no teste cego. |
| taxa_fronteira_assinatura | maior_ou_igual | 0.95 | Acerto da fronteira CORPO->ASSINATURA dentro de +-80 caracteres no teste cego. |
| taxa_ambas_fronteiras_80 | maior_ou_igual | 0.88 | Ambas as fronteiras acertadas a +-80 chars no mesmo documento. |
| violacoes_monotonicas | menor_ou_igual | 0 | Zero transicoes ilegais (0->2, 1->0, 2->1, 2->0) com Viterbi Monotonico. |
| iou_macro | maior_ou_igual | 0.92 | IoU medio nas tres secoes (CABECALHO, CORPO, ASSINATURA). |
| ece_token | menor_ou_igual | 0.03 | Erro de calibracao esperado (ECE) abaixo de 3%. |
| macro_f1_token | informativa |  | Macro F1 em nivel de token nas 3 classes. |
| roc_auc_macro_ovr | informativa |  | AUC-ROC macro One-vs-Rest nos subtokens validos. |
| duracao_treino_segundos | informativa |  | Tempo total do treino supervisionado na GPU. |

`informativa` apenas registra o valor medido após retorno oficial em `resumo_experimentos/segmentacao/finetune/experimento_*.jsonl`.

