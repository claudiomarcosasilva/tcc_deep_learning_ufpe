> Registro original da ordem de execução no servidor `192.168.15.15`. Para rodar de forma autônoma, use [`COMO_RODAR.md`](../../../transf_experimentos/m5_segmentacao/finetune/workspace/COMO_RODAR.md) do workspace.

# Fluxo de ativação — `segmentacao/finetune` (`/workspace`)

## Estrutura esperada em `/workspace` (GPU alugada / servidor externo)

Copie apenas **três pastas** para o servidor GPU:

```text
/workspace/
├── finetune/                 <- novos_experimentos/segmentacao/finetune/
│   ├── 05_treinar_avaliar_segmentacao.py
│   ├── telemetria_segmentacao.py
│   └── requirements_segmentacao.txt
├── modelos/                  <- resumo_experimentos/base_comum/dapt_bert/
│   ├── modelo_stj/
│   ├── modelo_bert/
│   └── modelo_stj_desotimizado/
├── buckets_cnj20/            <- resumo_experimentos/segmentacao/buckets_cnj20/
│   ├── stjiris/
│   ├── bertimbau_large/
│   └── stjiris_desotimizado/
└── saidas/
```

Instale as dependências mínimas (sem precisar do restante do repositório TCC):

```bash
pip install -r /workspace/finetune/requirements_segmentacao.txt
```

## Passo 1 — Conferência sem GPU (`--conferir`)

```bash
python3 /workspace/finetune/05_treinar_avaliar_segmentacao.py --conferir \
  --modelo /workspace/modelos/modelo_stj \
  --buckets /workspace/buckets_cnj20/stjiris \
  --saida /workspace/saidas/seg_stjiris
```

## Passo 2 — Smoke test rápido (`15k` treino / `3k` val, `1` época)

```bash
python3 /workspace/finetune/05_treinar_avaliar_segmentacao.py --smoke --avaliar-teste \
  --modelo /workspace/modelos/modelo_stj \
  --buckets /workspace/buckets_cnj20/stjiris \
  --saida /workspace/saidas/seg_smoke_stjiris \
  --batch 16 --accum 2 --batch-eval 64 --workers 6 \
  --sem-gradient-checkpointing
```

## Passo 3 — Treinos oficiais (`3` épocas + avaliação no teste cego)

### SEG-05 (`modelo_stj`)

```bash
python3 /workspace/finetune/05_treinar_avaliar_segmentacao.py \
  --treinar --confirmar --avaliar-teste \
  --modelo /workspace/modelos/modelo_stj \
  --buckets /workspace/buckets_cnj20/stjiris \
  --saida /workspace/saidas/seg_stjiris \
  --ponto-id SEG-05 --ponto-arquivo experimento_01 \
  --nome-experimento seg_stjiris_3ep \
  --epocas 3 --batch 16 --accum 2 --batch-eval 64 --workers 6 \
  --sem-gradient-checkpointing
```

### SEG-06 (`modelo_bert`)

```bash
python3 /workspace/finetune/05_treinar_avaliar_segmentacao.py \
  --treinar --confirmar --avaliar-teste \
  --modelo /workspace/modelos/modelo_bert \
  --buckets /workspace/buckets_cnj20/bertimbau_large \
  --saida /workspace/saidas/seg_bertimbau_large \
  --ponto-id SEG-06 --ponto-arquivo experimento_02 \
  --nome-experimento seg_bertimbau_large_3ep \
  --epocas 3 --batch 16 --accum 2 --batch-eval 64 --workers 6 \
  --sem-gradient-checkpointing
```

### SEG-07 (`modelo_stj_desotimizado`)

```bash
python3 /workspace/finetune/05_treinar_avaliar_segmentacao.py \
  --treinar --confirmar --avaliar-teste \
  --modelo /workspace/modelos/modelo_stj_desotimizado \
  --buckets /workspace/buckets_cnj20/stjiris_desotimizado \
  --saida /workspace/saidas/seg_stjiris_desotimizado \
  --ponto-id SEG-07 --ponto-arquivo experimento_03 \
  --nome-experimento seg_stjiris_desotimizado_3ep \
  --epocas 3 --batch 16 --accum 2 --batch-eval 64 --workers 6 \
  --sem-gradient-checkpointing
```

### SEG-08 — Ablação com Label Shift (Malik et al., NLLP/EMNLP 2022)

```bash
python3 /workspace/finetune/05_treinar_avaliar_segmentacao.py \
  --treinar --confirmar --avaliar-teste --usar-label-shift \
  --modelo /workspace/modelos/modelo_stj \
  --buckets /workspace/buckets_cnj20/stjiris \
  --saida /workspace/saidas/seg_stjiris_label_shift \
  --ponto-id SEG-08 --ponto-arquivo experimento_04 \
  --nome-experimento seg_stjiris_label_shift_3ep \
  --epocas 3 --batch 16 --accum 2 --batch-eval 64 --workers 6 \
  --sem-gradient-checkpointing
```

## Passo 4 — Confronto direto com o piso `SEG-01` (`04_avaliar_fronteira.py`)

Como `predicoes_test.jsonl` grava `spans` e `spans_pred` no contrato exato de `SEG-04`, você pode auditar no próprio repositório com:

```bash
python3 novos_experimentos/segmentacao/fronteira/04_avaliar_fronteira.py \
  --predicoes /workspace/saidas/seg_stjiris/predicoes_test.jsonl \
  --saida /volume/sdb1/checkpoints_tcc/seg04_stjiris
```

