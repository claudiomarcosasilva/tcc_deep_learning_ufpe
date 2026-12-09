# M1 — Destaques

- Coleta integral na Consulta Pública do PJe TRF3 (`1.045.341` HTMLs e `114.175` processos `CNJ-20`), mostrando que peças operacionais (`Ato Ordinatório` `26,34%`, `Despacho` `16,83%`, `Certidão` `13,90%`) somam `57,07%` do acervo, contra `10,29%` de sentenças e `3,75%` de acórdãos.
- Purga de casca HTML/JSF reduziu o tamanho médio dos arquivos em `78%` em disco (`1.042.907` textos limpos), e o motor de segmentação tripartite `V1 + V2` reteve `1.041.566` de `1.042.904` peças (`99,87%`).
- Pseudo-rótulos determinísticos de NER (*silver*) extraídos de payloads Base64 (`data-polo`/`data-mostrar` em `279.326` docs), com promoção de `21.150 / 26.510` parciais e exportação multi-formato em `279.323` documentos (`11` classes PJe, `BIOES`).
- Sondagem zero-shot em escala total (`198.048` docs, `1.725.971` entidades *silver*) comprovou `F1-PJe = 0,0000` em `LeNER-base`, `LeNER-large` e `legal-BERT-NER` por descasamento ontológico, motivando o ajuste fino supervisionado em M5.
