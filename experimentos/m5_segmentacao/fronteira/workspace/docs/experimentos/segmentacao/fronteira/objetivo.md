# Objetivo

Marcar a fronteira de seção. O piso é a âncora. O encoder precisa superar a taxa da âncora no mesmo conjunto. A marca de seção não entra no texto de entrada: ela é o alvo, e vazaria o rótulo se fosse token.

## Pontos

| arquivo | script |
|---|---|
| experimento_01.md | `novos_experimentos/segmentacao/fronteira/01_baseline_ancoras.py` |
| experimento_02.md | `novos_experimentos/segmentacao/fronteira/02_finetune_encoder.py` |
| experimento_03.md | `novos_experimentos/segmentacao/fronteira/03_finetune_pos_dapt.py` |
| experimento_04.md | `novos_experimentos/segmentacao/fronteira/04_avaliar_fronteira.py` |
