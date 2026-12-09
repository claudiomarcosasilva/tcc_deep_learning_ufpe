# M5 — Status

## Atualização — `2026-12-07` (Revisão 6 — Análise Profunda de Classificação: PPL `K=4`, `curriculo_ppl_suave`, `stjiris_tapt` vs. `desotimizado` e Notebook Colab)

- Criados o sub-relatório **[06_analise_profunda_classificacao_ppl_tapt_e_60_classes.md](06_analise_profunda_classificacao_ppl_tapt_e_60_classes.md)**, 6 figuras de alta resolução em `figuras_cls/` (`01` a `06`) e o notebook autocontido **[analise_classificacao_finetune_colab.ipynb](../notebooks/analise_classificacao_finetune_colab.ipynb)** (todas as células executadas sem erros), cobrindo o perfil `121.735` MD5s (`k=4`), o rebalanceamento em dois níveis (`8` shards + `curriculo_ppl_suave` + *Mega-Batch* `97,59%` econ. `[PAD]`), a escada `smoke_5060 → smoke_xl → treino_completo_5060`, o duelo **`stjiris_tapt` (`0,8115`, `45 × 14`, `+5,15 pp` `>512`)** vs. `stjiris_desotimizado` (`0,8051`), *Logit Adjustment* (`τ*=0,25`), confusões e box plots.
- Atualizados [relatorio.md](relatorio.md), [02_finetune_classificacao_e_resumo.md](02_finetune_classificacao_e_resumo.md) e [evidencias.md](evidencias.md), fechando todas as 4 frentes de aprofundamento técnico e notebooks Colab do M5.

---

## Atualização — `2026-12-07` (Revisão 5 — Análise Profunda de Resumo: Destilação *Black-Box Teacher–Student* em LoRA BF16 `30k`, Fusão, `GGUF Q4_K_M` e Notebook Colab)

- Criados o sub-relatório **[05_analise_profunda_resumo_destilacao_lora_fusao_e_gguf.md](05_analise_profunda_resumo_destilacao_lora_fusao_e_gguf.md)**, 6 figuras de alta resolução em `figuras_resumo/` (`01` a `06`) e o notebook autocontido **[analise_resumo_finetune_colab.ipynb](../notebooks/analise_resumo_finetune_colab.ipynb)** (todas as células executadas sem erros), detalhando a destilação *black-box Teacher–Student* (`DeepSeek-V4-Flash-0731 → S5-nano` em LoRA BF16 `r=32`, `1,54%` treinável sobre `30.000` peças), a engenharia de *smokes* (`b=2` `120m` → `b=4` OOM → `b=4+GC` `40,3m`, `2,98×`), a fusão `res_03_s5_fundido_bf16` (`7,83 GiB`, `tie_word_embeddings=true`), a compressão `GGUF Q4_K_M` (`2,55 GiB` = `32,54%` / `3,073×` ≈ `1/3`), box plots por Top-8 tipos e `99,08%` de vitórias pareadas no `RES-05` (`N = 2.500`).
- Atualizados [relatorio.md](relatorio.md), [02_finetune_classificacao_e_resumo.md](02_finetune_classificacao_e_resumo.md) e [evidencias.md](evidencias.md).

---

## Atualização — `2026-12-07` (Revisão 4 — Análise Profunda de Segmentação: `np.memmap`, Reacerto de *Buckets* `v1 → v2`, Viterbi Monotônico $0 \to 1 \to 2$ e Notebook Colab)

- Criados o sub-relatório **[04_analise_profunda_segmentacao_viterbi_buckets_e_ablacoes.md](04_analise_profunda_segmentacao_viterbi_buckets_e_ablacoes.md)**, 6 figuras de alta resolução em `figuras_seg/` (`01` a `06`) e o notebook autocontido **[analise_segmentacao_finetune_colab.ipynb](../notebooks/analise_segmentacao_finetune_colab.ipynb)** (todas as células executadas sem erros), detalhando o formato binário `np.memmap` (`8` vetores por shard), o diagnóstico e correção do truncamento silencioso nos *buckets* (`v1 old/ → v2` com `--min-cobertura-assinatura 0.98`, economia `-9,83%` em tokens no `stjiris`), a recorrência $O(T)$ do **Viterbi Monotônico ($0 \to 1 \to 2$)** (`287–327 → 0` violações), testes de McNemar exatos (`n = 25.002`), `56` erros consensuais e box plots (`Top-15 tipos`, `7` fatias e `tok/s`).
- Atualizados [relatorio.md](relatorio.md), [01_finetune_segmentacao_e_ner.md](01_finetune_segmentacao_e_ner.md) e [evidencias.md](evidencias.md).

---

## Atualização — `2026-12-07` (Revisão 3 — Análise Profunda NER: Zero-Shot como Decalque Ontológico, Ablações Full, Smokes e Notebook Colab)

- Criados o sub-relatório **[03_analise_profunda_ner_finetune_ablacoes_e_smokes.md](03_analise_profunda_ner_finetune_ablacoes_e_smokes.md)**, 6 figuras de alta resolução em `figuras_ner/` (`01` a `06`) e o notebook autocontido **[analise_ner_finetune_colab.ipynb](../notebooks/analise_ner_finetune_colab.ipynb)** (testado integralmente com todas as 9 células de código executando sem erros), confrontando `NER-10` / `NER-11` / `NER-01` (decalques zero-shot LeNER com `F1 Papel PJe = 0,0`), os 3 modelos SFT Full (`ner_stjiris`, `ner_bert`, `ner_stjiris_desotimizado`) e seus pares `Smoke` (`smoke_stjiris`, `smoke_bertimbau`, `smoke_stjiris_desotimizado`) por entidade, fatia, calibração (`ECE`), ROC/PR, curvas de treino e box plots (`IQR`).
- Atualizados [relatorio.md](relatorio.md), [01_finetune_segmentacao_e_ner.md](01_finetune_segmentacao_e_ner.md) e [evidencias.md](evidencias.md) com referências cruzadas e matriz de artefatos verificada.

---

## Atualização — `2026-12-07` (Revisão 2 — Precisões sobre `prospecta_api/` e Pipeline Externo de Resumo `DeepSeek-V4-Flash-0731`)

- Explicitado em [00_proemio_obtencao_rotulos_4_trilhas.md](00_proemio_obtencao_rotulos_4_trilhas.md), [relatorio.md](relatorio.md) e [evidencias.md](evidencias.md) que a rotulagem via [`novos_experimentos/classificacao/prospecta_api/`](../../../experimentos/m5_classificacao/prospecta_api/workspace/novos_experimentos/classificacao/prospecta_api/README.md) obteve duplo ganho com os templates validados (redução de `51,17%` nas chamadas pagas + ofuscação prévia de nomes e dados sensíveis antes do envio à API), e retificado que a massa Teacher de resumo (`resumo_maior/`, `107.183` arquivos) foi produzida por pipeline externo dedicado (`resumir_pecas.py` + `PROMPT.txt`, `deepseek-ai/DeepSeek-V4-Flash-0731`, `--reasoning-effort none`).

---

## Atualização — `2026-12-07`

**Fechado nos 4 Micro-Modelos de Produção.** A documentação de M5 foi consolidada com o mapeamento integral dos pipelines de obtenção de rótulos (`.py`) e os resultados completos de fine-tuning em teste cego:

- **Relatório e desdobramentos criados:** [relatorio.md](relatorio.md), [00_proemio_obtencao_rotulos_4_trilhas.md](00_proemio_obtencao_rotulos_4_trilhas.md), [01_finetune_segmentacao_e_ner.md](01_finetune_segmentacao_e_ner.md) e [02_finetune_classificacao_e_resumo.md](02_finetune_classificacao_e_resumo.md).
- **Proêmio documentado nas 4 frentes:** algoritmos legados de segmentação (`V1 → V2` com retenção `99,87%` e trava de assinatura `v2`), pipeline multi-fase de NER (`Base64` em `279.326` docs, resolução `dict/list`, regex acessórias limpas, resolução de colisões e diagnóstico zero-shot `LeNER` `recall=0,8398` / `f1_papel=0`), rotulagem por Template Agressivo (`60` classes `taxonomia_v1`) e curadoria Teacher–Student de resumo (`107.183 → 93.120` pares).
- **Campeões validados para M6:** `seg_stjiris` (`Span F1 = 0,99363`), `ner_stjiris` (`f1_cauda = 0,9486`), `stjiris_tapt` (`F1-Macro = 0,8115`) e `s5-nano-pje-resumo` (`ROUGE-L = 0,6866`, `Dispositivo = 89,54%` em BF16; `GGUF Q4_K_M` `2,55 GiB`).
- **Governança atualizada:** [objetivo.md](objetivo.md), [evidencias.md](evidencias.md), [gate.md](gate.md) e [destaques.md](destaques.md).

---

> **Registro Histórico Arquivado (`2026-11-28`, superado pelo fechamento de `2026-12-07` acima):** naquela data apenas o diagnóstico zero-shot estava concluído e restavam em aberto cabeças treinadas, QLoRA/LoRA do resumo, batimento e bateria com VRAM — todos encerrados nas revisões acima (com exceção da camada MCR isolada, formalmente dispensada, e do re-teste `N=2.500` em `Q4_K_M`, listado como limitação).
