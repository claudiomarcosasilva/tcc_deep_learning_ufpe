# Objetivo — `dataset_segmentacao_cnj20`

Construir o dataset canônico e os *buckets* pré-tokenizados (`np.memmap`) para o **treino e avaliação de segmentação estrutural de peças do PJe/TRF3** (`CABECALHO`, `CORPO`, `ASSINATURA`), combinando:

1. A subamostragem fiel e deduplicada em `resumo_experimentos/base_comum/dataset_creator/dapt_mlm_200000/` (ou `dapt_mlm_250000/`), cujo campo `text` preserva integralmente o texto limpo original em `textos_limpos_total`;
2. O gabarito pós-reparo em `dados_experimentos/segmentados/posicoes/{id}.json` (pós-correção de 49.886 cabeçalhos e exclusão de 1.338 outliers).

Este experimento substitui o uso do antigo `datasets_treino/bio/` (de 2/nov, que apagava `\n`, perdia offsets exatos de caractere e misturava processos entre treino e teste) e mede:

- **Isolamento estrito por processo (`cnj20`):** zero colisão dos 20 primeiros dígitos do CNJ entre `train`, `validation` (no modo 3 splits) e `test`;
- **Integridade geométrica:** alinhamento exato `0 <= corpo_start < assinatura_start <= tamanho_chars` sem vazamento de marcas `[CABECALHO]`/`[CORPO]`/`[ASSINATURA_RODAPE]` no texto de entrada;
- **Preservação estratificada por níveis:** equilíbrio simultâneo de `tipo_documento`, `faixa_curriculum` e `classe_densidade` entre os splits (`TV <= 0,02`);
- **Eficiência e integridade dos *buckets* `np.memmap`:** 3 estados derivados via `offset_mapping`, preservando `char_starts`, `char_ends`, `doc_idx`, `win_idx` e `tem_fronteira` para decodificação com **Viterbi Monotônico** (`0 → 1 → 2`).

## Pontos

| arquivo | script |
|---|---|
| [experimento_01.md](experimento_01.md) | `novos_experimentos/segmentacao/dataset_segmentacao_cnj20/01_preparar_dataset_segmentacao_cnj20.py` |
| [experimento_02.md](experimento_02.md) | `novos_experimentos/segmentacao/dataset_segmentacao_cnj20/02_gerar_buckets_segmentacao.py` |

