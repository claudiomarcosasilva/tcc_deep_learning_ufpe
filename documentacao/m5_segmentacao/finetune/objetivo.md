# Objetivo — `segmentacao/finetune`

Treinar e avaliar o micro-modelo de **segmentação estrutural de peças jurídicas (`CABECALHO`, `CORPO`, `ASSINATURA`)** usando os *buckets* `np.memmap` gerados por [dataset_segmentacao_cnj20](../dataset_cnj20/objetivo.md), de forma **100% portável em `/workspace`** (GPU alugada ou Neuron).

## Desenho arquitetural — **Rotulagem Densa em 3 Estados Contíguos com Decodificação Viterbi Monotônica (`3-Estados Denso`)**

1. **Entrada:** texto plano limpo sem marcações de seção (`0 = CABECALHO`, `1 = CORPO`, `2 = ASSINATURA`, `-100` nos especiais).
2. **Treino:** **Rotulagem Densa em 3 Estados Contíguos** (*Dense 3-State Sequence Labeling* / `3-Estados Denso`) via `AutoModelForTokenClassification` (`CrossEntropyLoss`) em BF16 + pesos FP32 + SDPA, com agrupamento por bucket e *Dynamic Padding* múltiplo de 8.
3. **Inferência:** reconciliação triangular das janelas sobrepostas (`stride=64`) por `(char_start, char_end)` + **Viterbi Monotônico (`0 → 1 → 2`)**, devolvendo offsets exatos em caracteres e garantindo **0** violações estruturais.
4. **Ablação controlada (Malik et al., NLLP/EMNLP 2022):** `--usar-label-shift` adiciona cabeça auxiliar binária de *Label Shift* para comparar diretamente ganho de fronteira a `±80` caracteres contra o 3-estados puro.

## Pontos

| arquivo | script / modelo | ID |
|---|---|---|
| [experimento_01.md](experimento_01.md) | `05_treinar_avaliar_segmentacao.py` (`modelo_stj`, DAPT 67k) | `SEG-05` |
| [experimento_02.md](experimento_02.md) | `05_treinar_avaliar_segmentacao.py` (`modelo_bert`, DAPT 67k) | `SEG-06` |
| [experimento_03.md](experimento_03.md) | `05_treinar_avaliar_segmentacao.py` (`modelo_stj_desotimizado`, 29k) | `SEG-07` |
| experimento_04.md (documento descartado — ver `CONSOLIDADO.md`) | `05_treinar_avaliar_segmentacao.py --usar-label-shift` (ablation) | `SEG-08` |

### Documentação Analítica Final (`segmentacao/finetune/`)

| Documento | Escopo |
|---|---|
| [**`relatorio_final_segmentacao_finetune.md`**](relatorio_final_segmentacao_finetune.md) | Relatório final unificado: cronologia, literatura do **`3-Estados Denso`** + Viterbi Monotônico, distribuição dos `buckets_cnj20`, placar L40, curvas ROC/PR/ECE, McNemar e seleção de **`seg_stjiris`**. |
| [**`comparacao_modelos_sondagem_seg.md`**](comparacao_modelos_sondagem_seg.md) | Estudo de sondagens (*Smoke v1 `old/` → Smoke v2*), **prova matemática de extrapolação (`35×` tokens)** e **análise da dispersão inter-modelos**. |

