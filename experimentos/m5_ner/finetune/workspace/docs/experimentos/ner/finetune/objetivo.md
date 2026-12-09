# Objetivo

Treinar a cabeça de NER em quatro condições, uma por ponto, sem mudar dois fatores ao mesmo tempo.

O experimento 01 é BERTimbau. O 02 é STJ IRIS. O 03 continua de um MLM já adaptado e recusa o diretório placeholder. O 04 é a ablação RoBERTa e só roda com `--confirmar`. A comparação que decide o tokenizer é o delta na cauda, nas classes POLO_ATIVO, ADVOGADO e MAGISTRADO: meio ponto (0,005) não é efeito prático. Essa comparação usa o mesmo script com modelos diferentes, então o juízo automático fica informativo até as duas linhas existirem.

## Pontos

### Trilha inicial (LoRA / `scripts_experimentos`)

| arquivo | script |
|---|---|
| experimento_01.md | `novos_experimentos/ner/finetune/02_finetune_bertimbau.py` |
| experimento_02.md | `novos_experimentos/ner/finetune/03_finetune_stj_iris.py` |
| experimento_03.md | `novos_experimentos/ner/finetune/04_finetune_pos_dapt.py` |
| experimento_04.md | `novos_experimentos/ner/finetune/05_ablacao_roberta.py` |

### Trilha pós-DAPT em Full Fine-Tuning (`bioes_cnj20` / `bioes_buckets`)

Com a convergência dos dois encoders balanceados no DAPT (`modelo_bert` `ppl=1,6389` e `modelo_stj` `ppl=1,6708` sobre o mesmo subdomínio PJe/TRF3) e a disponibilidade de massa supervisionada *high-resource* sem colisão de CNJ-20 (`109.007` documentos no `train_balanceado.jsonl`), o ramo TAPT funcional de NER foi formalmente dispensado para o ciclo inicial, seguindo diretamente para o ajuste fino supervisionado com janela deslizante (`512`, `stride=64`), pesos mestres `fp32` + `bf16` autocast, `ViterbiBIOES` e avaliação `IOBES strict` em [dataset_bioes_cnj20](../dataset_bioes_cnj20/objetivo.md).

| arquivo | script | modelo / condição |
|---|---|---|
| [experimento_05.md](experimento_05.md) | `novos_experimentos/ner/finetune/06_treinar_avaliar_ner_bioes.py` | `NER-14` · Smoke `15k/3k/3k` em `bertimbau_large` (**concluído**) |
| [experimento_06.md](experimento_06.md) | `novos_experimentos/ner/finetune/06_treinar_avaliar_ner_bioes.py` | `NER-15` · Oficial 3 ep. em `bertimbau_large` (`bioes_buckets`) |
| [experimento_07.md](experimento_07.md) | `novos_experimentos/ner/finetune/06_treinar_avaliar_ner_bioes.py` | `NER-16` · Oficial 3 ep. em `stjiris` (`bioes_buckets`) |
| [experimento_08.md](experimento_08.md) | `novos_experimentos/ner/finetune/06_treinar_avaliar_ner_bioes.py` | `NER-17` · Controle BC-05 3 ep. em `stjiris_desotimizado` (`bioes_buckets`) |

### Documentação Analítica Final (`ner/finetune/`)

| Documento | Escopo |
|---|---|
| [**`relatorio_final_ner_finetune.md`**](relatorio_final_ner_finetune.md) | Relatório final completo: cronologia, `BIOES` + `ViterbiBIOES`, distribuição dos `bioes_buckets`, placar L40, curvas ROC/PR/ECE/matriz de confusão e decisão pelo `ner_stjiris`. |
| [**`comparacao_modelos_sondagem_ner.md`**](comparacao_modelos_sondagem_ner.md) | Estudo de sondagem (*smoke* `15k×1`), prova matemática de extrapolação (`22,2×` tokens) e análise da contração da dispersão (*spread*) entre modelos. |
