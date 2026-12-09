# M4 — Destaques

- Curadoria via `TemplateMaskerAgressivo` comprimiu `250.000` peças em `122.087` moldes únicos (`51,17%`), selecionando `50.000` documentos (`48.154` MD5s) para **`modelo_tapt_stj`** com exclusão estrita dos `17.963` processos de validação/teste (`zero_leakage = true`, `seed = 42`).
- Mudança deliberada para **texto real de `secoes.corpo`** (nunca o texto mascarado), empacotamento `doc_sentences` estrito e corte `cabeca_cauda` (`50%/50%`), reduzindo a perplexidade de validação de `2,1831` para `1,8857` (Ép. 1) e `1,9735` (Ép. 2) em `83,38 min` na `RTX 5060 Ti`.
- Dispensas formais documentadas para `NER` e `Segmentação`: ausência de *format shift* entre DAPT e SFT, supervisão densa por token em janelas deslizantes e empate estatístico no teto em regime *high-resource*.
- Ramos Sequencial (`cadeias CNJ`) e Contrastivo explícito permanecem delimitados para o ciclo futuro pós-TCC.
