# M5 — Objetivo

Concluir o proêmio de obtenção e saneamento de rótulos, executar o ajuste fino supervisionado (*fine-tuning*) de cada tarefa sobre o ramo correto de M3/M4 com isolamento estrito por processo (`CNJ-20` / `processo_id`), publicar a bateria comparativa em teste cego e entregar os quatro micro-modelos campeões prontos para orquestração e inferência em [M6](../m6_orquestracao_artefato/relatorio.md).

- **Segmentação Estrutural (`seg_stjiris`):** sobre o DAPT congelado de M3 (`modelo_stj`), rotulagem densa em `3` estados contíguos (`CABECALHO / CORPO / ASSINATURA`) em texto plano sem marcas sintéticas `[CABECALHO]`/`[CORPO]`/`[ASSINATURA_RODAPE]` + decodificação **Viterbi Monotônica ($0 \to 1 \to 2$)**.
- **NER Jurídico (`ner_stjiris`):** sobre o DAPT congelado de M3 (`modelo_stj`), classificação `BIOES` (`40` tags, `11` classes PJe incluindo `POLO_ATIVO`, `POLO_PASSIVO`, `ADVOGADO`, `MAGISTRADO`) + **ViterbiBIOES** com pesos mestres `fp32` + `autocast bf16`, superando o `F1-pje = 0,0000` do zero-shot.
- **Classificação de Tipo Fino (`stjiris_tapt`):** sobre o TAPT de M4 (`modelo_tapt_stj`, `secoes.corpo`), classificação funcional em **`60` classes (`taxonomia_v1`)** após *kill-switch* do recorte DataJud (`< 150k`), com currículo por Pseudo-Perplexidade (`curriculo_ppl_suave`), *Mega-Batch Length Bucketing*, `LLRD = 0,95` e calibração *Logit Adjustment* (sem camada MCR isolada).
- **Resumo Abstrativo (`s5-nano-pje-resumo`):** destilação *Teacher–Student* em LoRA BF16 (`maritaca-ai/S5-nano`) sobre `secoes.corpo` pareado de `resumo_maior/`, fusão BF16 e quantização `GGUF Q4_K_M`, comparada ao piso extrativo *Head+Tail* e ao zero-shot com significância por *bootstrap* pareado.

Detalhamento técnico nos desdobramentos [00_proemio_obtencao_rotulos_4_trilhas.md](00_proemio_obtencao_rotulos_4_trilhas.md), [01_finetune_segmentacao_e_ner.md](01_finetune_segmentacao_e_ner.md) e [02_finetune_classificacao_e_resumo.md](02_finetune_classificacao_e_resumo.md).
