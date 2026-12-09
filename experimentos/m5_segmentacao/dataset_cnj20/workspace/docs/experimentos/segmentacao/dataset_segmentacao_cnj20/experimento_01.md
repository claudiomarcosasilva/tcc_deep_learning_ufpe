# SEG-D01 — Dataset de segmentação CNJ-20 com `posicoes/` e níveis

Constrói `train.jsonl`, `validation.jsonl` (opcional, no `--modo-split 3`), `test.jsonl`, `mapa_cnj20_splits.json` e `manifesto_segmentacao_cnj20.json` cruzando o `corpus.jsonl` + `profiling_corpus.jsonl` de uma subamostragem fiel (`dapt_mlm_200000` ou `dapt_mlm_250000`) com os offsets em `dados_experimentos/segmentados/posicoes/`.

## Decisões de engenharia

- **Fonte textual intacta:** lê o texto plano integral do campo `text` do `corpus.jsonl` (originado diretamente de `textos_limpos_total/{stem}.txt`), preservando quebras de linha `\n` e nunca inserindo marcas `[CABECALHO]`, `[CORPO]` ou `[ASSINATURA_RODAPE]` na entrada.
- **Formato canônico por linha:** grava `id`, `cnj20`, `tipo_documento`, `eh_deduplicado`, `tamanho_chars`, `faixa_curriculum`, `classe_densidade`, `bucket_mlm_64`, `score_dificuldade`, `tokens_estimados_mlm`, `texto`, `spans` (`CABECALHO`, `CORPO`, `ASSINATURA`) e `fronteiras_char` (`corpo`, `assinatura`). Já entra diretamente no piso `01_baseline_ancoras.py` (**SEG-01**).
- **Split disjunto e estratificado por níveis:** cada grupo `cnj20` é atribuído integralmente a um único split (`2` partes: `85%/15%` ou frações explícitas; `3` partes: `80%/10%/10%`) minimizando o desvio simultâneo em volume, `tipo_documento`, `faixa_curriculum` e `classe_densidade`.
- **Ordenação por níveis (`--ordem-treino`):** suporta `intercalada` (padrão, balanceando `(faixa_curriculum, classe_densidade, tipo_documento)` ao longo do arquivo), `curriculum` (`facil → intermediario → dificil`) ou `aleatoria`.

## Execução

Ver instruções em [fluxo_ativacao.md](fluxo_ativacao.md). Pendente de execução integral no Neuron (`192.168.15.15`) com `--confirmar`.

