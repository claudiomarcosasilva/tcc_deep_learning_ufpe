# SEG-08 — Ablação multitarefa com cabeça *Label Shift* (Malik et al., NLLP/EMNLP 2022)

Avalia o ganho específico da cabeça auxiliar binária de detecção de fronteira (`--usar-label-shift`, somando $\lambda_{\text{shift}}\cdot L_{\text{BCE}}$ na perda e `peso_shift_viterbi` nos arcos $0\to 1$ e $1\to 2$ do Viterbi Monotônico) sobre o modelo base `modelo_stj`.

| Campo | Valor |
|---|---|
| ID de retorno | `SEG-08` (`experimento_04.jsonl`) |
| Script | [`05_treinar_avaliar_segmentacao.py`](../../../../novos_experimentos/segmentacao/finetune/05_treinar_avaliar_segmentacao.py) `--usar-label-shift` |
| Parâmetros da cabeça | `lambda_shift = 0,5`, `pos_weight_shift = 15,0`, `peso_shift_viterbi = 1,0` |
| Status | **Opcional / não executada neste ciclo** |

Após a conclusão de `SEG-05`, `SEG-06` e `SEG-07` na L40, a ablação tornou-se cientificamente dispensável no escopo atual porque: (1) `ASSINATURA` já atingiu `1,00000` (`0` erros em `25.002/25.002` peças); (2) `CORPO ±80` já atingiu `0,99656–0,99688` (`>99,0%` no caractere exato); e (3) `56` dos `78–98` erros residuais ocorrem simultaneamente nos três backbones distintos. Ver justificativa completa em [`../relatorios/01_fronteira_e_arquitetura_treino.md`](../../../../../../../../documentacao/m5_segmentacao/relatorios/01_fronteira_e_arquitetura_treino.md#44-posição-técnica-sobre-a-ablação-label-shift-seg-08-malik-et-al-2022).

