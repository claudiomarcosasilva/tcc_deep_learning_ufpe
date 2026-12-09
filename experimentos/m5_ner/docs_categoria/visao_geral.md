# Visão geral — ner

Reconhecimento de entidades no texto do PJe. Zero-shot, fine-tuning, avaliação e o resíduo generativo são experimentos distintos dentro desta categoria.

- `relatorios`: **Suíte consolidada de relatórios finais do NER** ([`relatorios/00_indice_relatorio_ner.md`](relatorios/00_indice_relatorio_ner.md)) cobrindo Zero-Shot, arquitetura `BIOES`/Viterbi, curvas na L40, duelo completo dos 3 modelos e análise de fronteiras.
- `zeroshot`: Cabeças LeNER sem treino neste corpus (`NER-10` e `NER-11` avaliados em `27.932` docs: `f1_papel = 0,0000`, `f1_lener = 0,0363 / 0,0348`, `mencao_overlap = 0,4073 / 0,5023`). Objetivo, expectativas e pontos ficam em `zeroshot/`.
- `dataset_bioes_cnj20`: Reunificação BIOES por CNJ-20 (`4,1 GB` em `resumo_experimentos/ner/bioes_cnj20/`), catálogo de processos livres (`128.243` docs) e shards binários `np.memmap` por família (`7,7 GB` em `resumo_experimentos/ner/bioes_buckets/`). Objetivo, expectativas e pontos ficam em `dataset_bioes_cnj20/`.
- `finetune`: Trilha LoRA inicial (`experimento_01..04`) e trilha oficial Full Fine-Tuning pós-DAPT (`06_treinar_avaliar_ner_bioes.py`), com smoke `NER-14` + prévia L40 e **3 treinos oficiais completos concluídos na L40 (`109.007 × 3 ép`, teste integral `28.012` docs)**: `ner_stjiris` (`f1_cauda=0,9486`, `strict_macro=0,9526`, **`312,3 min`**, `-9,6%` tempo), `ner_bert` (`0,9480`, `strict_macro=0,9531`, `raros=0,9587`) e `ner_stjiris_desotimizado` (`0,9506`, `ece=0,00196`, `345,6 min`). Objetivo, expectativas e pontos ficam em `finetune/`.
- `avaliacao`: Fatia, soup e F1 de span. Objetivo, expectativas e pontos ficam em `avaliacao/`.
- `residuo`: O que o encoder deixou para o modelo generativo. Objetivo, expectativas e pontos ficam em `residuo/`.

A ordem no servidor `192.168.15.15` está em `fluxo_ativacao.md` de cada experimento. Os números de acompanhamento não nascem aqui. O script de execução grava jsonl em `resumo_experimentos/ner/<experimento>/`. `atualizar_acompanhamento.py` lê esse jsonl e reescreve `metricas.md`, `resultados.md` e o confronto de `resumo.md`.
