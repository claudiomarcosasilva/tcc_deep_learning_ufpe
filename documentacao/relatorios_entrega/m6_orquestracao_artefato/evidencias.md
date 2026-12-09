# M6 — Evidências

| Afirmação | Estatuto | Fonte |
| :--- | :--- | :--- |
| Orquestrador único ponta a ponta dos 4 micro-modelos campeões | **Implementado e validado** em GPU única (`Neuron`) + versão Colab com UI Gradio | [`01_pipeline_4_modelos_pje.py`](../../../novos_experimentos/pipeline_completo/01_pipeline_4_modelos_pje.py) · [`pipeline_completo_4_modelos_colab.ipynb`](../../../novos_experimentos/pipeline_completo/pipeline_completo_4_modelos_colab.ipynb) |
| Seleção determinística de processos distintos CNJ-20 (`seed=42`) | **Executado**: `1.042.907` arquivos varridos $\to$ `114.168` CNJ-20 distintos | [`selecao_processos.meta.json`](../../../resumo_experimentos/pipeline_completo/run_150k/selecao_processos.meta.json) |
| Execução em escala gerando JSON estruturado canônico por documento | **Medido**: `44.298` documentos CNJ-20 válidos (`132,44 MB`), `0` erros, `0` vazios/fallbacks, `450` (`1,02%`) abstenções, `383` (`0,86%`) resumos `Q4_K_M` sem pontuação final | [`run_150k/resposta.jsonl`](../../../resumo_experimentos/pipeline_completo/run_150k/resposta.jsonl) · [`erros.jsonl`](../../../resumo_experimentos/pipeline_completo/run_150k/erros.jsonl) |
| Linhagem completa de checkpoints e artefatos de entrega | **Documentado**: `seg_stjiris`, `ner_stjiris`, `stjiris_tapt`, `s5-nano-pje-resumo-Q4_K_M.gguf` + links Google Drive | [`relatorio.md`](relatorio.md) · [`estatisticas_treino.md`](../estatisticas_treino.md) · [`links_download_cadernos.md`](../links_download_cadernos.md) |
| Micro-RAG diferencial ($t$ vs. $t-1$), campo de 4 domínios e gêmeo digital | **Delimitação de escopo futuro** *(fora da entrega atual do TCC)* | [`00_memoria_arquitetural.md`](../00_memoria_arquitetural.md) · [`referencias_tecnicas.md`](../referencias_tecnicas.md) |
