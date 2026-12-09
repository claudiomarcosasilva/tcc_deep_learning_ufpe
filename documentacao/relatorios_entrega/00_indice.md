# Entrega final por milestonas

Base da consolidação que fecha o ciclo incremental IEEE. O diário até 17 de novembro de 2026 permanece em `docs/relatorios_tcc_entregas/` (a fonte ficou no repositório de laboratório). Os pontos experimentais permanecem no repositório de laboratório (`docs/experimentos/`). Esta pasta cruza o que já foi medido com o memorial de 25 de novembro de 2026.

Snapshot desta montagem: **2026-12-09 (Revisão Auditada)**.

## Síntese

Os relatórios IEEE fecham a engenharia do acervo. O memorial de 25 de novembro redireciona o que ainda pode ser treinado: cascata BERT → BERTimbau → STJ-Iris → DAPT previdenciário do PJe TRF3, massa densa abaixo de 500 mil documentos, um artefato DAPT congelado, TAPTs em ramos isolados e, no fim, o artefato do que mudou. O gêmeo de processo fica para a tese seguinte.

| Marco                      | Estado  | Relatório                                                                      |
| -------------------------- | ------- | ------------------------------------------------------------------------------ |
| [M1 Captação e ingestão](m1_captacao_ingestao/relatorio.md)     | **Fechado** | [m1_captacao_ingestao/relatorio.md](m1_captacao_ingestao/relatorio.md)         |
| [M2 Retokenização e dataset](m2_retokenizacao_dataset/relatorio.md) | **Fechado** *(2026-12-07)* | [m2_retokenizacao_dataset/relatorio.md](m2_retokenizacao_dataset/relatorio.md) |
| [M3 DAPT e artefato fundação](m3_dapt_fundacao/relatorio.md) | **Fechado** *(2026-12-07)* | [m3_dapt_fundacao/relatorio.md](m3_dapt_fundacao/relatorio.md) |
| [M4 TAPTs isolados](m4_taps/relatorio.md) | **Concluído (CLS) + Dispensas** *(2026-12-07)* | [m4_taps/relatorio.md](m4_taps/relatorio.md) |
| [M5 Fine-tuning e bateria](m5_finetune_testes/relatorio.md) | **Fechado** *(2026-12-07)* | [m5_finetune_testes/relatorio.md](m5_finetune_testes/relatorio.md) |
| [M6 Orquestração e artefato final](m6_orquestracao_artefato/relatorio.md) | **Fechado (Escopo TCC)** *(2026-12-07)* | [m6_orquestracao_artefato/relatorio.md](m6_orquestracao_artefato/relatorio.md) |

A massa depois da deduplicação e as subamostras estão em [tratamento_dados/00_indice.md](tratamento_dados/00_indice.md), e o quadro único de entregas está em [00_estado.md](00_estado.md).

## Arquivos da raiz

| Arquivo                                                  | Uso                                                                  |
| -------------------------------------------------------- | -------------------------------------------------------------------- |
| [00_protocolo.md](00_protocolo.md)                       | Regras de governança, atualização e critérios de gate entre marcos   |
| [00_mapa_ieee.md](00_mapa_ieee.md)                       | Evolução agosto → Draft 4 e o deslocamento de 25/11                  |
| [00_memoria_arquitetural.md](00_memoria_arquitetural.md) | Cascata, vocabulário, deduplicação, DAPT/TAPT e fronteira no delta   |
| [00_matriz_riscos.md](00_matriz_riscos.md)               | Risco, controle e estado no repositório                              |
| [00_estado.md](00_estado.md)                             | Uma linha por marco                                                  |
| [estatisticas_treino.md](estatisticas_treino.md)         | Telemetria consolidada de treino, períodos e hardware (DAPT → Resumo)|
| [telemetria_geral.ipynb](notebooks/telemetria_geral.ipynb)| Notebook Colab autossuficiente com tabelas e gráficos de telemetria  |
| [referencias_tecnicas.md](referencias_tecnicas.md)       | Base metodológica unificada: obras, autores e adaptações por fase    |
| [links_download_cadernos.md](links_download_cadernos.md)| Links Google Drive/Colab de modelos, massa 40k e todos os cadernos   |
| [indice_materiais_colab.ipynb](notebooks/indice_materiais_colab.ipynb) | Índice Colab dos mesmos 19 arquivos, com nome de uso e download por chave |
| [relatorio_consolidado.md](relatorio_consolidado.md)    | Documento único consolidado reunindo todas as 72 páginas (00 → M1..M6 → anexos)|
| [relatorio_consolidado.pdf](relatorio_consolidado.pdf)  | Versão PDF compilada (143 págs. A4) com sumário, tabelas ajustadas e todas as 30 figuras |
| [nota_tecnica_sintetica_tcc.md](nota_tecnica_sintetica_tcc.md) | Nota de Referência Técnica Sintética (M1–M6, CPT hierárquico, contrato canônico e síntese executiva) |
| [nota_tecnica_sintetica_tcc.pdf](nota_tecnica_sintetica_tcc.pdf) | Versão PDF da Nota de Referência Técnica Sintética (13 págs. A4, 10 figuras 300 DPI e 36 referências 1:1) |
| [nota_tecnica_sintetica_tcc_imp.pdf](nota_tecnica_sintetica_tcc_imp.pdf) | Revisão: tempo de parede do DAPT sem equivalência de perda, eval Ép. 1 (`trainer_state`) + Ép. 2 (`relatorio_treino`), preenchimento de 33,8% e subamostras `dapt_mlm_*` |
| [nota_tecnica_expandida_tcc.pdf](nota_tecnica_expandida_tcc.pdf) | Versão expandida alinhada a `nota_tecnica_sintetica_tcc_imp.pdf` (16 págs. A4, matrizes numéricas M1–M6, leitura de erros, 8 figuras 300 DPI e 49 referências 1:1) |
| [relatorio_final_tcc_ieee.tex](entrega_final_ieee/relatorio_final_tcc_ieee.tex) | Artigo final de entrega no template oficial `IEEEtran` (autocontido com `IEEEtran.cls` e `figuras/`) |
| [relatorio_final_tcc_ieee.pdf](entrega_final_ieee/relatorio_final_tcc_ieee.pdf) | Versão PDF final no template `IEEEtran` (10 págs. 2 colunas, diagrama TikZ, 8 figuras 300 DPI e 43 referências 1:1) |
| [relatorio_final_tcc_imp.pdf](entrega_final_ieee/relatorio_final_tcc_imp.pdf) | Revisão do artigo, com a leitura qualitativa dos erros (abstenção, papéis fracos, resumo fiel e resumo cortado) |

Cada milestona guarda `objetivo.md`, `evidencias.md`, `gate.md`, `status.md`, `relatorio.md` e `destaques.md`.

## Fontes

Estes arquivos não foram copiados. A fonte ficou no repositório de laboratório.

- 1º incremental: `docs/relatorio_incremental_ieee.tex` (agosto de 2026).
- 2º incremental, Draft 4: `docs/relatorio_incremental_2_ieee.tex` (17 de novembro de 2026). O arquivo `relatorio_incremental_1_ieee.tex` é a mesma entrega, com um typo. Não existe `relatorio_incremental_3_ieee.tex`.
- Diário: `docs/relatorios_tcc_entregas/`, snapshot de 17 de novembro de 2026.
- Diretrizes de perfil arquitetural e memorial de redirecionamento de 25 de novembro de 2026 adaptados em [00_memoria_arquitetural.md](00_memoria_arquitetural.md).
