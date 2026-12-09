# M1 — Gate

Estado: **satisfeito** em `2026-11-17`, confirmado nesta pasta em `2026-11-28` e consolidado documentalmente em `2026-12-07`.

O memorial pede base bruta consolidada e rastreável. O acervo e sua documentação em [relatorio.md](relatorio.md) (desdobrados em [01_arquitetura_e_sistemas_coleta.md](01_arquitetura_e_sistemas_coleta.md), [02_tratamento_limpeza_profiling_segmentacao.md](02_tratamento_limpeza_profiling_segmentacao.md) e [03_ner_pseudo_labels_batimento_zeroshot.md](03_ner_pseudo_labels_batimento_zeroshot.md)) atendem integralmente:

- Sistemas de captação documentados (workers PJe TRF3 com SOCKS5h/JSF, orquestrador async DataJud CNJ e clientes/dicionários TPU).
- Coleta pública nomeada no 1º IEEE, com N de documentos (`1.045.341`) e N de processos (`114.175`).
- Texto limpo no censo (`1.042.907` arquivos, `541.301.369` palavras), com N próprio e reconciliado.
- Segmentação heurística em texto plano (V1+V2) com retenção da regra (`1.041.566` / `99,87%`), isolados contados (`1.338`) e viabilidade SBERT/BERTopic documentada.
- Pseudo-rótulo Base64 e batimento com cinco universos separados, cada um com fonte (`135.774`, `26.510`, `279.326`, `198.048` zero-shot, `279.323` multi-formato).
- Massas de treino de NER (5 formatos) e de segmentação (`bio` e `chatml`) materializadas em `dados_experimentos/`.

**O que este gate abre:** M2 pode usar esse acervo. M2 não pede recolecta nem regeneração de batimento.  
**O que este gate não libera:** DAPT estratégico. Esse passe espera o manifesto de deduplicação, vocabulário e currículo de M2 ([../m2_retokenizacao_dataset/gate.md](../m2_retokenizacao_dataset/gate.md)).
