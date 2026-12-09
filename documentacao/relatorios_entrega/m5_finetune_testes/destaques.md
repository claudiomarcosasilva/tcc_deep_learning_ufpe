# M5 — Destaques

- **Segmentação (`seg_stjiris`):** salto do piso heurístico `SEG-01` (`Span F1 = 0,1490`; `CORPO ±80 = 0,3220`) para `Span F1 = 0,99363`, `CORPO ±80 = 0,99656`, `ASSINATURA = 1,00000` e `0` violações pós-Viterbi (`287 → 0`), empatando no teto estatístico com o controle `29,8k` (`p = 0,2912`) em `-8,77%` de tempo na `L40`.
- **NER (`ner_stjiris`):** salto de `F1-PJe = 0,0000` (zero-shot) para `f1_cauda = 0,9486`, `strict_macro = 0,9526` e `dedup = 0,9788` (`0` violações pós-ViterbiBIOES, `ECE = 0,00279`), empatando no teto com `desotimizado` (`0,9506`) em `-9,63%` de tempo e com `-13,5%` violações pré-Viterbi.
- **Classificação (`stjiris_tapt`, `60` classes):** `F1-Macro = 0,8115`, `Acc = 84,09%`, liderança em `45` de `60` classes vs. `14` do controle e `+5,15 pp` (`0,7004` vs. `0,6489`) em peças longas truncadas `> 512` tokens na `RTX 5060 Ti`.
- **Resumo (`S5-nano` LoRA BF16 `30k`):** `ROUGE-L = 0,6866` (`+0,4192` sobre extrativo, `p = 0,0000`), `Dispositivo Acc = 89,54%` e `Ancoragem = 98,41%` (`98,97%` global) medidos em `BF16` (`N = 2.500`), com artefato `GGUF Q4_K_M` (`2,55 GiB`) para *serving*.
- **Limites documentados:** rótulos *silver* sem auditoria humana estratificada em escala e reavaliação pareada `N = 2.500` em `Q4_K_M` pendente.
