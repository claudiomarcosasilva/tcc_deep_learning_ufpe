# Fluxo de ativação — avaliacao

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

A fatia e a leitura de spans não treinam. O soup espera três checkpoints do mesmo vencedor, com sementes 42, 19 e 43. Repetir a semente 42 três vezes não serve.

### 1. Fatia dos parciais — experimento 01

```bash
python3 novos_experimentos/ner/avaliacao/06_fatia_parciais.py \
  --dataset /datasets_experimentos/entrada_ner/datasets_modelos/ner/test.jsonl \
  --ids CAMINHO_IDS \
  --saida /srv/refator/trabalho_tcc_deep/resumo_experimentos/ner/avaliacao
```

| saída | caminho |
|---|---|
| documentos mantidos | `/srv/refator/trabalho_tcc_deep/resumo_experimentos/ner/avaliacao/parciais.jsonl` |
| protocolo, com `mantidos` | `/srv/refator/trabalho_tcc_deep/resumo_experimentos/ner/avaliacao/protocolo.json` |
| retorno | `/srv/refator/trabalho_tcc_deep/resumo_experimentos/ner/avaliacao/experimento_01.jsonl` |

`--ids` é um arquivo já existente, um id por linha. O fluxo não inventa essa lista.

### 2. Soup — experimento 02

Só no vencedor de `ner/finetune`, depois de três corridas com `--seed 42`, `--seed 19` e `--seed 43`. O exemplo abaixo é o STJ IRIS; troque os diretórios se outro backbone vencer.

```bash
python3 novos_experimentos/ner/avaliacao/07_soup_tres_sementes.py \
  --checkpoint /volume/sdb1/checkpoints_tcc/ner_stj_s42 \
  --checkpoint /volume/sdb1/checkpoints_tcc/ner_stj_s19 \
  --checkpoint /volume/sdb1/checkpoints_tcc/ner_stj_s43 \
  --saida /volume/sdb1/checkpoints_tcc/ner_soup
```

| saída | caminho |
|---|---|
| média dos tensores e tokenizer copiado | `/volume/sdb1/checkpoints_tcc/ner_soup/` |
| retorno | `/srv/refator/trabalho_tcc_deep/resumo_experimentos/ner/avaliacao/experimento_02.jsonl` |

### 3. F1 de span — experimento 03

O jsonl de predição é o do zero-shot ou o de uma inferência do checkpoint. O fine-tuning não grava esse jsonl.

```bash
python3 novos_experimentos/ner/avaliacao/08_avaliar_spans.py \
  --predicoes /volume/sdb1/checkpoints_tcc/ner01_zeroshot/predicoes.jsonl \
  --saida /volume/sdb1/checkpoints_tcc/ner08_zeroshot
```

| saída | caminho |
|---|---|
| F1 por vista | `/volume/sdb1/checkpoints_tcc/ner08_zeroshot/f1_por_vista.json` |
| retorno | `/srv/refator/trabalho_tcc_deep/resumo_experimentos/ner/avaliacao/experimento_03.jsonl` |
