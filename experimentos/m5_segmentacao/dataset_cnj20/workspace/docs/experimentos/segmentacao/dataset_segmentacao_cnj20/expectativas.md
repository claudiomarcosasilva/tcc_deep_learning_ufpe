# Expectativas

Os critérios abaixo validam a geração do dataset CNJ-20 disjunto de segmentação (`SEG-D01`) e dos *buckets* `np.memmap` (`SEG-D02`) a partir de `resumo_experimentos/segmentacao/dataset_segmentacao_cnj20/experimento_*.jsonl`. A tabela é lida por `atualizar_acompanhamento.py`.

| id_metrica | operador | limiar | referencia |
|---|---|---|---|
| colisoes_cnj20_total | menor_ou_igual | 0 | Zero colisão nos 20 primeiros dígitos do CNJ entre train, validation e test. |
| desalinhamentos_posicoes | menor_ou_igual | 0 | Zero violações geométricas entre texto integral e spans de `posicoes/`. |
| tv_tipo_train_vs_test | menor_ou_igual | 0.02 | Preservação estratificada da mistura de `tipo_documento` entre treino e teste. |
| tv_curriculum_train_vs_test | menor_ou_igual | 0.02 | Preservação da proporção de níveis `faixa_curriculum` entre treino e teste. |
| docs_validos_segmentacao | informativa |  | Total de documentos da subamostra alinhados com `posicoes/`. |
| cnj20_unicos_segmentacao | informativa |  | Quantidade total de processos CNJ-20 distintos nos splits gerados. |
| docs_train_seg | informativa |  | Quantidade de documentos no split de treino. |
| docs_validation_seg | informativa |  | Quantidade de documentos na validação (0 se `--modo-split 2`). |
| docs_test_seg | informativa |  | Quantidade de documentos no split de teste cego. |
| buckets_integridade_ok | maior_ou_igual | 1 | Todos os shards .bin/.len/.labels/.char_starts/.char_ends/.doc_idx/.win_idx/.tem_fronteira validados em bytes. |
| reducao_pct_tokens_stjiris_vs_original | maior_ou_igual | 10 | Economia de tokens do vocabulário estendido stjiris vs original nos splits de segmentação. |
| janelas_treino_stjiris | informativa |  | Total de janelas (max_length=512, stride=64) em buckets_treino para stjiris. |
| janelas_treino_bertimbau_large | informativa |  | Total de janelas em buckets_treino para bertimbau_large. |
| janelas_treino_stjiris_desotimizado | informativa |  | Total de janelas em buckets_treino para stjiris_desotimizado. |

`informativa` apenas registra o valor medido após execução oficial com `--confirmar`.

