# M5 — Gate

Estado: **Satisfeito e Fechado** em **2026-12-07**. Todos os requisitos exigidos para liberar a abertura de **M6** foram medidos, auditados e gravados em disco com isolamento estrito de processo (`CNJ-20` / `processo_id`).

| Critério do Gate | Resultado Entregue e Medido | Status |
| --- | --- | :---: |
| **Métrica em val/teste + semente + pai M3/M4** | Todas as `4` tarefas gravaram `seed = 42`, identificação explícita de pai (`modelo_stj` para Seg/NER, `modelo_tapt_stj` para CLS, `maritaca-ai/S5-nano` para Resumo) e curvas em validação e teste cego disjunto | **OK** |
| **Segmentação acima da âncora sem tags** | `seg_stjiris`: `CORPO ±80 = 0,99656`, `ASSINATURA = 1,00000` (`0` chars erro), `Span F1 = 0,99363` em texto plano sem marcas `[CABECALHO]`/`[CORPO]`/`[ASSINATURA_RODAPE]`, superando o piso `SEG-01` (`CORPO ±80 = 0,3220`; `Span F1 = 0,1490`) | **OK** |
| **NER acima do zero-shot (`0,0000`)** | `ner_stjiris` (`BIOES` + `ViterbiBIOES`): `f1_cauda = 0,9486`, `MAGISTRADO = 1,0000`, `ADVOGADO = 0,9270`, `POLO_ATIVO = 0,9189`, `dedup = 0,9788` contra `0,0000` de papel no zero-shot | **OK** |
| **Classificação e regra DataJud / MCR** | Antiga subtarefa DataJud (`< 150k`) abortada pelo *kill-switch*; substituída pela `taxonomia_v1` (`60` classes, `248.641` docs). `stjiris_tapt` entregou `F1-Macro = 0,8115` (`+0,64 pp` global e `+5,15 pp` `> 512` tok vs. `desotimizado`), sem necessidade de camada MCR isolada (e com dispensa documentada no gate) | **OK** |
| **Resumo aluno vs. piso extrativo e zero-shot** | `s5_lora_30k`: `ROUGE-L = 0,6866` (`+0,4192` vs. extrativo *Head+Tail* `0,2674`, *bootstrap* `p = 0,0000`; `+0,2456` vs. zero-shot `0,4410`), `Ancoragem Num. = 98,41%` (`98,97%` global), `Dispositivo Acc = 89,54%` (medidos em BF16), fusão BF16 + `GGUF Q4_K_M` (`2,55 GiB`) | **OK** |
| **VRAM e eficiência medidos na bateria** | RTX 5060 Ti medida em Classificação (`14,44 GiB`, `53,24 docs/s`); NVIDIA L40 medida em Segmentação (`339,9 min`, `39,24 docs/s`), NER (`312,3 min` wall, `52,13 docs/s`, `21,26 GiB` / `21,77 GB`); NVIDIA L40S em Resumo (`16,29 h`, `38,32 GiB` aloc. / `39.235,6 MB`), com regressão contra controles (`desotimizado` e zero-shot) | **OK** |
| **Model Soup (`07_soup_tres_sementes.py`)** | Opcional pós-bateria; dispensado no ciclo atual por superação direta das metas com `seed = 42` | **Dispensado** |
