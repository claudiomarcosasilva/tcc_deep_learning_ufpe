# Protocolo de atualização

Data de abertura: **2026-11-28** · Última revisão de governança: **2026-12-09**.

Esta pasta é a base do relatório de entrega final. Ela não substitui o diário `docs/relatorios_tcc_entregas/` nem a documentação de ponto em `docs/experimentos/`.

## O que entra como resultado

Um número só entra em `relatorio.md` ou em `00_estado.md` quando a fonte nomeia o universo: coleta, censo, batimento, zero-shot, tokenizer, profiling, treino ou avaliação em teste cego. A fonte é o `.tex` IEEE, um arquivo de `docs/relatorios_tcc_entregas/`, um relatório de `docs/experimentos/` ou um JSON/JSONL auditado de `resumo_experimentos/`.

O memorial de 25 de novembro de 2026 descreveu o desenho inicial; na revisão de **2026-12-09**, todos os marcos de M1 a M6 possuem execução fechada documentada em [00_estado.md](00_estado.md), permanecendo em aberto apenas verificações complementares e itens de ciclo futuro explicitamente delimitados (ramos Sequencial/Contrastivo de M4, micro-RAG diferencial e gêmeo digital pós-M6, auditoria humana estratificada em escala e reavaliação `N=2.500` em `Q4_K_M`).

Uma conclusão muda um fator de cada vez — e comparações entre experimentos que variam simultaneamente massa, lote, vocabulário e hardware (como DAPT otimizado vs. controle `BC-05`) devem explicitar que comparam regimes distintos em tempo de parede, sem inferência causal isolada.

## Como atualizar

1. Ler o depósito do ponto em `resumo_experimentos/<categoria>/<experimento>/` e o confronto já escrito em `docs/experimentos/`.
2. Atualizar `status.md` e `relatorio.md` da milestona que recebeu a medida.
3. Atualizar a linha correspondente em [00_estado.md](00_estado.md) e, se o risco mudou de estado, a coluna da [00_matriz_riscos.md](00_matriz_riscos.md).
4. Manter o bloco histórico anterior quando útil, marcando-o explicitamente como arquivado/superado quando substituído por fechamento posterior.

Não regenerar descoberta, pseudo-label nem batimento para fechar um item daqui. Para inspeção rápida de esquema, usar `profiling_corpus_mini.jsonl` e os agregados `bert_profiling.json`, `qwen_causal1_profiling.json`, `qwen_causal2_profiling.json` e `perfil_classes.json`.

## Gate entre marcos (Situação no Fechamento)

Um marco só abre o seguinte quando o gate do anterior existe em arquivo, com identificação clara de corpus e linhagem. O texto detalhado de cada critério está em `gate.md` da milestona:

- **M1 → M2 (Atendido):** acervo rastreável até documento e processo (`1.045.341` HTMLs, `1.041.566` segmentados, `279.323` NER *silver*).
- **M2 → M3 (Atendido):** massa deduplicada abaixo de `500 mil` (`455.953` docs via `Drain + TF-IDF`), fertilidade antes/depois, expansão de vocabulário (`67.212` / `67.030`), ordem de currículo e `8` *shards* `np.memmap`.
- **M3 → M4/M5 (Atendido com ressalva):** diretórios auto-contidos `modelo_stj` / `modelo_bert` com `concluido: true` (linhagem assegurada pelo caminho lógico e contagem de janelas; inclusão explícita de `seed`/SHA-256 em `receita_treino.json` registrada como melhoria futura).
- **M4 → M5 (Atendido):** checkpoint próprio `modelo_tapt_stj` (`seed = 42`, `zero_leakage = true`) para Classificação e dispensas formais documentadas para NER e Segmentação.
- **M5 → M6 (Atendido):** métricas completas por tarefa em teste cego disjunto (`CNJ-20`), regressão contra controles e medição de VRAM/latência.
- **M6 (Encerrado no escopo TCC):** emissão do elemento JSON estruturado canônico em `run_150k/resposta.jsonl` (`44.298` documentos válidos, `0` erros); micro-RAG diferencial e gêmeo digital reservados para etapa seguinte.

## Restrições de integridade

Esta pasta não altera `docs/relatorio_incremental_ieee.tex`, `docs/relatorio_incremental_2_ieee.tex`, `docs/proposta.tex`, `docs/experimentos/` nem arquivos brutos/treinos em `resumo_experimentos/`. Os artefatos finais de entrega coexistem com a mesma linha de evidências nos três documentos revisados (`relatorio_consolidado`, `nota_tecnica_sintetica_tcc_imp`, `nota_tecnica_expandida_tcc` e `relatorio_final_tcc_ieee`).
