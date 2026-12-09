> Registro original da ordem de execução no servidor `192.168.15.15`. Para rodar de forma autônoma, use [`COMO_RODAR.md`](../../../transf_experimentos/m5_ner/finetune/workspace/COMO_RODAR.md) do workspace.

# Fluxo de ativação — finetune

## Ambiente

Os passos abaixo rodam no servidor de execução `192.168.15.15`. O Demiurgo-dev (`192.168.15.27`, RTX 3060 de 6 GB) não executa este fluxo: `recusar_treino_no_demiurgo()` encerra o treino lá.

Confira o host e os discos antes de gravar:

```bash
hostname -s
ip -4 -br addr show scope global
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python3 -c "import torch; print(torch.__version__, torch.cuda.get_device_name(0), torch.cuda.is_bf16_supported())"
findmnt -T /srv/refator/trabalho_tcc_deep/resumo_experimentos -o TARGET,SOURCE,OPTIONS
findmnt -T /datasets -o TARGET,SOURCE,OPTIONS
findmnt -T /volume/sdb1 -o TARGET,SOURCE,OPTIONS
df -hT / /datasets /volume/sdb1 /srv/refator/trabalho_tcc_deep/resumo_experimentos
```

O que precisa estar de pé:

| peça | valor neste host |
|---|---|
| GPU | RTX 5060 Ti, cerca de 15,5 GB, bf16 |
| Python | 3.14.4, PyTorch 2.13.0+cu130 |
| checkout | `/srv/refator/trabalho_tcc_deep` (`protocolo.REPO`; os treinadores saem de `scripts_experimentos/`) |
| leitura | `/datasets/dados_experimentos/` |
| checkpoint | `/volume/sdb1/checkpoints_tcc/` |
| depósito | `/srv/refator/trabalho_tcc_deep/resumo_experimentos/<categoria>/<experimento>/` |

```bash
cd /srv/refator/trabalho_tcc_deep
python3 -c "import transformers, tokenizers, peft; print('ok')"
```

O cache do Hugging Face fica no disco `/`. Não aponte cache, checkpoint nem temporário para `/volume/sdb2` nem para `/datasets`. Encoder usa bf16, `num_workers=8` e `pin_memory`. Qwen usa QLoRA nf4 em 4-bit. O pré-treino causal tenta FlashAttention-2 e cai para a atenção padrão se o pacote não carregar. O fine-tuning de resumo exige FlashAttention-2.

Pacotes que o import pede, se o comando acima falhar: `torch`, `transformers`, `tokenizers`, `peft`, `bitsandbytes`. Não instale outra CUDA por cima da 13.0.

No fim:

```bash
python3 novos_experimentos/base_comum/atualizar_acompanhamento.py
```

Esse comando lê `/srv/refator/trabalho_tcc_deep/resumo_experimentos/` e reescreve `metricas.md`, `resultados.md` e o confronto de `resumo.md` no checkout em que rodou.

## Ordem

Cada passo muda um fator. A semente padrão é 42. As sementes 19 e 43 só entram depois, no soup do vencedor, e não fazem parte desta ativação.

Entrada comum:

- treino: `/datasets_experimentos/entrada_ner/datasets_modelos/ner/train.jsonl`
- validação: `/datasets_experimentos/entrada_ner/datasets_modelos/ner/validation.jsonl`

O treinador grava adaptador LoRA (`adapter_config.json`, pesos), tokenizer e `trainer_state.json`. Não grava F1 por classe. Esse número continua pendente até `ner/avaliacao`.

### 1. BERTimbau — experimento 01

```bash
python3 novos_experimentos/ner/finetune/02_finetune_bertimbau.py \
  --train /datasets_experimentos/entrada_ner/datasets_modelos/ner/train.jsonl \
  --validation /datasets_experimentos/entrada_ner/datasets_modelos/ner/validation.jsonl \
  --saida /volume/sdb1/checkpoints_tcc/ner_bertimbau_s42 \
  --executar
```

Retorno: `/srv/refator/trabalho_tcc_deep/resumo_experimentos/ner/finetune/experimento_01.jsonl`.

### 2. STJ IRIS — experimento 02

```bash
python3 novos_experimentos/ner/finetune/03_finetune_stj_iris.py \
  --train /datasets_experimentos/entrada_ner/datasets_modelos/ner/train.jsonl \
  --validation /datasets_experimentos/entrada_ner/datasets_modelos/ner/validation.jsonl \
  --saida /volume/sdb1/checkpoints_tcc/ner_stj_s42 \
  --seed 42 --executar
```

Retorno: `/srv/refator/trabalho_tcc_deep/resumo_experimentos/ner/finetune/experimento_02.jsonl`.

### 3. Continuação do MLM — experimento 03

Só com o checkpoint de `base_comum/adaptacao` passo 2. O marcador `DIRETORIO_DO_BC05` não é caminho.

```bash
python3 novos_experimentos/ner/finetune/04_finetune_pos_dapt.py \
  --modelo /volume/sdb1/checkpoints_tcc/dapt_stj_iris \
  --train /datasets_experimentos/entrada_ner/datasets_modelos/ner/train.jsonl \
  --validation /datasets_experimentos/entrada_ner/datasets_modelos/ner/validation.jsonl \
  --saida /volume/sdb1/checkpoints_tcc/ner_pos_dapt_s42 \
  --confirmar --executar
```

Retorno: `/srv/refator/trabalho_tcc_deep/resumo_experimentos/ner/finetune/experimento_03.jsonl`.

### 4. Ablação RoBERTa — experimento 04

Fora da grade mínima. Exige `--confirmar`.

```bash
python3 novos_experimentos/ner/finetune/05_ablacao_roberta.py \
  --modelo rdenadai/BR_BERTo \
  --train /datasets_experimentos/entrada_ner/datasets_modelos/ner/train.jsonl \
  --validation /datasets_experimentos/entrada_ner/datasets_modelos/ner/validation.jsonl \
  --saida /volume/sdb1/checkpoints_tcc/ner_roberta_s42 \
  --confirmar --executar
```

Retorno: `/srv/refator/trabalho_tcc_deep/resumo_experimentos/ner/finetune/experimento_04.jsonl`.

---

## Trilha oficial pós-DAPT (`06_treinar_avaliar_ner_bioes.py` + `bioes_buckets`)

Entrada pré-tokenizada gerada por `dataset_creator_bert_ner.py` em `/srv/refator/trabalho_tcc_deep/resumo_experimentos/ner/bioes_buckets/` (`max_length=512`, `stride=64`, 40 tags BIOES, Dynamic Padding múltiplo de 8, `SDPA` e decodificador `ViterbiBIOES`).

### 5. Smoke `bertimbau_large` — experimento 05 (NER-14 — concluído)

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
/srv/virtual_env/tcc/bin/python3 /srv/refator/trabalho_tcc_deep/novos_experimentos/ner/finetune/06_treinar_avaliar_ner_bioes.py \
  --smoke \
  --avaliar-teste --limite-test 3000 \
  --modelo /srv/refator/trabalho_tcc_deep/resumo_experimentos/base_comum/dapt_bert/modelo_bert \
  --dados /srv/refator/trabalho_tcc_deep/resumo_experimentos/ner/bioes_cnj20 \
  --saida /volume/sdb1/checkpoints_tcc/ner_smoke_modelo_bert_fp32 \
  --batch 16 --accum 2 --batch-eval 64 --workers 6 \
  --sem-gradient-checkpointing
```

Retorno: `/srv/refator/trabalho_tcc_deep/resumo_experimentos/ner/finetune/experimento_05.jsonl` (`f1_cauda=0,8804` no teste cego de 3.000 docs).

### 6. Oficial `bertimbau_large` — experimento 06 (NER-15)

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
/srv/virtual_env/tcc/bin/python3 /srv/refator/trabalho_tcc_deep/novos_experimentos/ner/finetune/06_treinar_avaliar_ner_bioes.py \
  --treinar --confirmar --avaliar-teste \
  --modelo bertimbau_large \
  --buckets /srv/refator/trabalho_tcc_deep/resumo_experimentos/ner/bioes_buckets/bertimbau_large \
  --saida /volume/sdb1/checkpoints_tcc/ner_full_bertimbau_large_s42 \
  --epocas 3 --batch 16 --accum 2 --batch-eval 64 --workers 6 \
  --sem-gradient-checkpointing --registrar-ponto NER-15
```

### 7. Oficial `stjiris` — experimento 07 (NER-16)

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
/srv/virtual_env/tcc/bin/python3 /srv/refator/trabalho_tcc_deep/novos_experimentos/ner/finetune/06_treinar_avaliar_ner_bioes.py \
  --treinar --confirmar --avaliar-teste \
  --modelo stjiris \
  --buckets /srv/refator/trabalho_tcc_deep/resumo_experimentos/ner/bioes_buckets/stjiris \
  --saida /volume/sdb1/checkpoints_tcc/ner_full_stjiris_s42 \
  --epocas 3 --batch 16 --accum 2 --batch-eval 64 --workers 6 \
  --sem-gradient-checkpointing --registrar-ponto NER-16
```

### 8. Controle BC-05 `stjiris_desotimizado` — experimento 08 (NER-17)

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
/srv/virtual_env/tcc/bin/python3 /srv/refator/trabalho_tcc_deep/novos_experimentos/ner/finetune/06_treinar_avaliar_ner_bioes.py \
  --treinar --confirmar --avaliar-teste \
  --modelo stjiris_desotimizado \
  --buckets /srv/refator/trabalho_tcc_deep/resumo_experimentos/ner/bioes_buckets/stjiris_desotimizado \
  --saida /volume/sdb1/checkpoints_tcc/ner_full_stjiris_desotimizado_s42 \
  --epocas 3 --batch 16 --accum 2 --batch-eval 64 --workers 6 \
  --sem-gradient-checkpointing --registrar-ponto NER-17
```

*(Caso algum lote longo oscile próximo do limite da RTX 5060 Ti com `--batch 16`, reduza para `--batch 8 --accum 4 --sem-gradient-checkpointing`, preservando `batch_efetivo=32`.)*
