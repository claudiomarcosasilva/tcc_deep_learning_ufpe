# Experimentos da entrega

Repositório independente e autossuficiente com o código-fonte, dependências (`requirements.txt`), bibliotecas comuns e documentação de **todos os 24 módulos experimentais** do TCC, organizados por marco (M2 a M6).

## Como executar qualquer experimento em máquina alvo (`/workspace`)

Cada subpasta `<fase>/<experimento>/workspace` é uma unidade autônoma que pode ser copiada isoladamente para `/workspace` (ou executada direto após clonar este repositório):

```bash
cp -r <fase>/<experimento>/workspace /workspace
cd /workspace
export TCC_REPO=/workspace
export TCC_ACERVO=/datasets/dados_experimentos
export TCC_DEPOSITO=/volume/sdb1/tcc
git init -q && git add -A && git -c user.name=tcc -c user.email=tcc@local commit -qm "workspace"   # a telemetria grava o hash do commit
python3 -m pip install -r requirements.txt
```

Todos os scripts CLI (`.py` com `#!/usr/bin/env python3` e `.sh`) já possuem permissão de execução (`chmod +x`) e resolvem caminhos a partir de `$TCC_REPO` (com fallback automático para a raiz do próprio `workspace/` quando executado diretamente).

> **Observação:** Pesos de modelos, *buckets* `np.memmap` e *corpora* brutos não são incluídos neste repositório de código; os resultados estatísticos consolidados (`<= 12 MB`) ficam em `../estatisticas/`.
>
> Cada workspace tem um `INSUMOS.md` com o que ele lê de outro experimento ou do acervo, o argumento que aponta para cada insumo e a pasta de `estatisticas/` com o resultado original para conferir.

## Índice de Fases e Workspaces (24 módulos)

| Fase | Experimento (`workspace/`) | Escopo |
|---|---|---|
| `m2_vocabulario` | `tokenizer/workspace` | Análise de fertilidade, candidatos OOV e expansão de vocabulário (`67,2k`) |
| `m2_dataset` | `dataset_creator/workspace` | Profiling, deduplicação exata/TF-IDF, currículo e geração de *buckets* |
| `m3_dapt` | `adaptacao/workspace` | Curadoria e balanço de corpus para pré-treino adaptativo |
| `m3_dapt` | `dapt_bert/workspace` | DAPT MLM para encoders BERT (`stjiris`, `bertimbau_large`, `stjiris_desotimizado`) |
| `m3_dapt` | `dapt_s5_clm/workspace` | CLM/LoRA BF16 e estudo de viabilidade do `maritaca-ai/S5-nano` |
| `m4_tapt` | `tapt_classificacao/workspace` | TAPT MLM focado em `secoes.corpo` com *zero leakage* |
| `transversal` | `comutacao/workspace` | Grade transversal de comutação de etapas/modelos |
| `m5_ner` | `zeroshot/workspace` | Avaliação *zero-shot* NER (`LeNER`, `Legal-BERT`) e realinhamento |
| `m5_ner` | `dataset_bioes_cnj20/workspace` | Preparação do dataset **BIOES** disjunto por `cnj20` |
| `m5_ner` | `finetune/workspace` | Fine-tuning NER (Linear + Cross-Entropy + Viterbi BIOES) e telemetria |
| `m5_ner` | `avaliacao/workspace` | Avaliação de spans, parciais e *model soup* de sementes |
| `m5_ner` | `residuo/workspace` | Auditoria residual de entidades via LLM |
| `m5_ner` | `amostra_colab/workspace` | Amostra demonstrativa do pipeline NER |
| `m5_classificacao` | `preparacao/workspace` | Splits disjuntos por `processo_id` e template da taxonomia |
| `m5_classificacao` | `prospecta_api/workspace` | Rotulagem funcional e reclassificação da cauda longa (`taxonomia_v1`) |
| `m5_classificacao` | `familia/workspace` | Baseline majoritário e classificação por família |
| `m5_classificacao` | `tipo_fino/workspace` | Treino/avaliação de **60 classes** (`Mega-Batch`, LLRD, Logit Adjustment) |
| `m5_classificacao` | `avaliacao/workspace` | Avaliação consolidada em `F1-Macro` |
| `m5_segmentacao` | `dataset_cnj20/workspace` | Dataset *stand-off* (`dataset_cnj20`) e *buckets* **3-Estados Denso** (`SEG-D02`) |
| `m5_segmentacao` | `finetune/workspace` | Treino/avaliação **3-Estados + Viterbi Monotônico** (`0 → 1 → 2`) |
| `m5_segmentacao` | `fronteira/workspace` | Baseline de âncoras regex e avaliador unificado de fronteiras |
| `m5_resumo` | `prata/workspace` | Pipeline legado de ementas prata + ablações Qwen 1.5B/3B |
| `m5_resumo` | `destilacao/workspace` | Destilação `107k` (`RES-01..05`): pisos, `S5-nano` LoRA BF16 e `STJ-IRIS` |
| `m6_orquestracao` | `pipeline/workspace` | Orquestração ponta a ponta dos 4 micro-modelos |

Consulte [`MAPA_FASES.md`](MAPA_FASES.md) e [`00_indice_documentacao.md`](00_indice_documentacao.md) para navegação detalhada.
