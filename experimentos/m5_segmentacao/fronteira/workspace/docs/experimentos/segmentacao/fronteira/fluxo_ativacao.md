# Fluxo de ativação — fronteira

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

A marca de seção é o alvo. Nenhum passo deste fluxo passa `--marcas-secao` nem coloca `[CABECALHO]`, `[CORPO]` ou `[ASSINATURA_RODAPE]` no texto de entrada.

### 1. Âncora — experimento 01

```bash
python3 novos_experimentos/segmentacao/fronteira/01_baseline_ancoras.py \
  --entrada /datasets_experimentos/entrada_ner/datasets_modelos/segmentacao/validation.jsonl \
  --saida /volume/sdb1/checkpoints_tcc/seg01
```

| saída | caminho |
|---|---|
| predições da âncora | `/volume/sdb1/checkpoints_tcc/seg01/predicoes.jsonl` |
| taxas | `.../seg01/metricas.json` |
| retorno | `/srv/refator/trabalho_tcc_deep/resumo_experimentos/segmentacao/fronteira/experimento_01.jsonl` |

### 2. Encoder — experimento 02

LoRA, bf16, sequência 512.

```bash
python3 novos_experimentos/segmentacao/fronteira/02_finetune_encoder.py \
  --train /datasets_experimentos/entrada_ner/datasets_modelos/segmentacao/train.jsonl \
  --validation /datasets_experimentos/entrada_ner/datasets_modelos/segmentacao/validation.jsonl \
  --saida /volume/sdb1/checkpoints_tcc/seg_bertimbau_s42 \
  --executar
```

| saída | caminho |
|---|---|
| adaptador LoRA e tokenizer | `/volume/sdb1/checkpoints_tcc/seg_bertimbau_s42/` |
| retorno | `/srv/refator/trabalho_tcc_deep/resumo_experimentos/segmentacao/fronteira/experimento_02.jsonl` |

Este passo não grava `predicoes.jsonl`. A taxa do encoder só entra no passo 4 quando esse jsonl existir.

### 3. Continuação do MLM — experimento 03

Só com `/volume/sdb1/checkpoints_tcc/dapt_stj_iris` já gravado por `base_comum/adaptacao`.

```bash
python3 novos_experimentos/segmentacao/fronteira/03_finetune_pos_dapt.py \
  --modelo /volume/sdb1/checkpoints_tcc/dapt_stj_iris \
  --train /datasets_experimentos/entrada_ner/datasets_modelos/segmentacao/train.jsonl \
  --validation /datasets_experimentos/entrada_ner/datasets_modelos/segmentacao/validation.jsonl \
  --saida /volume/sdb1/checkpoints_tcc/seg_pos_dapt_s42 \
  --confirmar --executar
```

Retorno: `/srv/refator/trabalho_tcc_deep/resumo_experimentos/segmentacao/fronteira/experimento_03.jsonl`.

### 4. Leitura da taxa — experimento 04

O comando abaixo lê a âncora. Para o encoder, troque `--predicoes` pelo jsonl de inferência correspondente.

```bash
python3 novos_experimentos/segmentacao/fronteira/04_avaliar_fronteira.py \
  --predicoes /volume/sdb1/checkpoints_tcc/seg01/predicoes.jsonl \
  --saida /volume/sdb1/checkpoints_tcc/seg04
```

| saída | caminho |
|---|---|
| taxas de CORPO e ASSINATURA | `/volume/sdb1/checkpoints_tcc/seg04/metricas.json` |
| retorno | `/srv/refator/trabalho_tcc_deep/resumo_experimentos/segmentacao/fronteira/experimento_04.jsonl` |
