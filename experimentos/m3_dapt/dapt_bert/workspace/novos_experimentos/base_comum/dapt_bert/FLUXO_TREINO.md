# Fluxo do DAPT BERT

Um processo, uma GPU. O script é `treinar_dapt_bert.py`. Ele lê os buckets do `dataset_creator_bert_mlm` e grava o modelo, o tokenizador e as curvas em `--saida`.

O learning rate não vai fixo em 5e-5. Sem `--lr`, o compilador usa 2,5e-5 para BERT-large no lote efetivo 64 e escala pela raiz quadrada do lote, com teto de 4e-5. O scheduler é cosseno até zero. A primeira época segue a ordem dos buckets.

Em GPU de até 40 GB (A100 40 GB, e também L40S ou RTX 6000 Ada, que têm 48 GB) o ponto de partida é o mesmo: batch 8, accum 8, workers 4, checkpoint de gradiente ligado. Esse lote efetivo é 64, o referencial do pico 2,5e-5.

## 1. Conferir no Demiurgo, antes de alugar

O Demiurgo só confere. `--executar` recusa a GPU de 6 GB.

O manifesto precisa existir. Se `--conferir` disser que falta `receita_manifesto.json`, o dataset ainda não foi gerado: rode o `dataset_creator_bert_mlm.py` no Neuron e volte a este fluxo. Não gere o corpus aqui.

```bash
cd /srv/refator/trabalho_tcc_deep

python3 novos_experimentos/base_comum/dapt_bert/treinar_dapt_bert.py \
  --tokenizador /srv/refator/trabalho_tcc_deep/resumo_experimentos/base_comum/tokenizer/vocab_stjiris \
  --tokenizador-base /srv/refator/trabalho_tcc_deep/resumo_experimentos/base_comum/tokenizer/tokenizadores/stj_iris/original \
  --modelo /srv/refator/trabalho_tcc_deep/resumo_experimentos/base_comum/tokenizer/vocab_stjiris \
  --dataset /srv/refator/trabalho_tcc_deep/resumo_experimentos/base_comum/dataset_creator/cache_bert_mlm_dapt_adaptativa \
  --cache-checkpoint /srv/refator/trabalho_tcc_deep/resumo_experimentos/base_comum/dapt_bert/checkpoints_stj \
  --saida /srv/refator/trabalho_tcc_deep/resumo_experimentos/base_comum/dapt_bert/modelo_stj \
  --vocab-estendido --epocas 1 --batch 8 --accum 8 --workers 4 --conferir
```

No JSON, confira:

- `arquitetura` = `large` e `hidden_size` = 1024
- `batch_efetivo` = 64
- `learning_rate` = 2.5e-5 e `learning_rate_embeddings` igual, com `mult_embeddings` = 1
- `lr_scheduler_type` = `cosine` e `lr_minimo` = 0
- `warmup_steps` no máximo 1000
- `amostra_learning_rate`: o passo 0 está em zero, o passo do warmup está no pico, o último passo está em zero
- `checkpoint_tem_cabeca_mlm` = false para o `vocab_stjiris` (a cabeça MLM nasce no treino)
- `prefixo_de_ids_estavel` = true e `tokens_novos` na casa de 37 mil

`--mult-embeddings` fica em 1. A média dos subtokens já posiciona as linhas novas. Um multiplicador maior acelera o tensor inteiro, inclusive as linhas antigas.

## 2. O que copiar para a máquina de treino

Três pastas e dois arquivos. Os dois arquivos Python bastam; o script não importa o resto do repositório.

| Origem | Papel |
| --- | --- |
| `resumo_experimentos/base_comum/tokenizer/vocab_stjiris/` | tokenizador expandido e pesos `model.safetensors` |
| `resumo_experimentos/base_comum/tokenizer/tokenizadores/stj_iris/original/` | vocabulário anterior, para a inicialização |
| `resumo_experimentos/base_comum/dataset_creator/cache_bert_mlm_dapt_adaptativa/` | buckets, com `receita_manifesto.json` |
| `novos_experimentos/base_comum/dapt_bert/treinar_dapt_bert.py` | treino |
| `novos_experimentos/base_comum/dapt_bert/nucleo.py` | leitura dos buckets, sem torch |

Reserve cerca de 100 GB no disco que sobrevive ao desligamento da GPU. O corpus cabe em poucos GB. Cada checkpoint do BERT-large com o AdamW fica na casa de 4 a 6 GB, e o script guarda dois.

Na máquina alugada, deixe assim:

```text
/workspace/dapt/codigo/treinar_dapt_bert.py
/workspace/dapt/codigo/nucleo.py
/workspace/dapt/tokenizador/          vocab_stjiris
/workspace/dapt/tokenizador_base/     original
/workspace/dapt/dataset/              manifesto e buckets
/workspace/dapt/checkpoints/
/workspace/dapt/saida/
```

No Neuron o repositório já está em `/srv/refator/trabalho_tcc_deep`. Use os caminhos do passo 1 e pule a cópia.

## 3. Pacotes na GPU

Python 3.11 a 3.14. Se `torch.cuda.is_available()` for verdadeiro, não reinstale o torch: o pip troca o build com CUDA por um build de CPU.

```bash
python3 --version
python3 -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
python3 -m pip install --upgrade "numpy>=1.26" "transformers>=4.36" safetensors matplotlib
```

`matplotlib` só desenha `curvas_treino.png`. O CSV e o Markdown saem sem ele.

```bash
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TOKENIZERS_PARALLELISM=false
```

## 4. Sonda de memória

Uma GPU só. Não use `torchrun` nem DeepSpeed: o learning rate deste script conta um processo.

```bash
cd /workspace/dapt/codigo

python3 treinar_dapt_bert.py \
  --tokenizador /workspace/dapt/tokenizador \
  --tokenizador-base /workspace/dapt/tokenizador_base \
  --modelo /workspace/dapt/tokenizador \
  --dataset /workspace/dapt/dataset \
  --cache-checkpoint /workspace/dapt/checkpoints \
  --saida /workspace/dapt/saida \
  --vocab-estendido --epocas 1 --batch 8 --accum 8 --workers 2 \
  --limite-janelas 64 --avaliar-inicio 2 --executar
```

Noutro terminal: `nvidia-smi`. O pico também fica em `relatorio_treino.json`, campo `pico_vram_gib`.

- Se estourar memória, repita com `--batch 4 --accum 16`. O lote efetivo continua 64 e o learning rate não muda.
- Se sobrar bastante memória, o treino longo pode ir para `--batch 16 --accum 4`, ainda com lote 64. `--sem-grad-checkpointing` só entra se essa sonda, com checkpoint ligado, tiver ficado folgada. Na dúvida, deixe o checkpoint ligado.

`--limite-janelas` não avalia a época inteira. `--avaliar-inicio 2` mede a perplexidade em dois lotes de validação e registra o número.

## 5. Treino

Rode dentro de `tmux` ou com `nohup`. O script grava o relatório e um checkpoint ao receber SIGTERM ou Ctrl+C. Um segundo Ctrl+C sai na hora. `nohup` ignora o SIGHUP, e o script preserva esse ignorar: fechar o SSH sem tmux, estando sob `nohup`, não mata o processo.

```bash
tmux new -s dapt

cd /workspace/dapt/codigo
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TOKENIZERS_PARALLELISM=false

python3 treinar_dapt_bert.py \
  --tokenizador /workspace/dapt/tokenizador \
  --tokenizador-base /workspace/dapt/tokenizador_base \
  --modelo /workspace/dapt/tokenizador \
  --dataset /workspace/dapt/dataset \
  --cache-checkpoint /workspace/dapt/checkpoints \
  --saida /workspace/dapt/saida \
  --vocab-estendido --epocas 1 --batch 8 --accum 8 --workers 4 \
  --executar
```

Saia do tmux com `Ctrl+B` e depois `D`. Volte com `tmux attach -t dapt`.

O mesmo comando, sem mudar flags, retoma o último `checkpoint-*` completo de `--cache-checkpoint`. Checkpoint a cada 500 passos. O modelo final vai para `--saida`.

Durante o treino, a cada log, a pasta de saída ganha:

| Arquivo | Conteúdo |
| --- | --- |
| `curvas_treino.csv` | passo, loss, learning rate, grad_norm, perplexidade |
| `curvas_treino.png` | as duas curvas, no fechamento |
| `relatorio_treino.md` | tabela, área sob a curva de loss, queda do LR, tokens úteis por segundo, pico de VRAM |
| `relatorio_treino.json` | a mesma conta, com a série |
| `receita_treino.json` | plano compilado e, no fim, os números fechados |

A área sob a curva é o trapézio da loss de treino ao longo dos passos. Não é AUC de classificação. A queda do learning rate é o pico observado menos o último ponto. A curva planejada, antes do treino, está em `amostra_learning_rate` no JSON do `--conferir`.

## 6. RunCrate

Uma GPU, template `ubuntu-train` (PyTorch e Transformers). O volume fica em `/workspace` e sobrevive ao `instances delete`.

O nome da GPU sai da lista. Peça uma placa, não duas. Uma de cerca de 40 GB, ou uma L40S / RTX 6000 Ada de 48 GB, começa com os mesmos flags do passo 5.

```bash
runcrate volumes regions
runcrate volumes create --name dapt-bert --size 100
runcrate instances types
runcrate instances create --name dapt-bert --gpu NOME_DE_UMA_GPU --template ubuntu-train --storage dapt-bert
runcrate instances status dapt-bert
```

Se o CLI recusar `--storage`, crie a instância no painel com o volume `dapt-bert` marcado. A documentação de volume também aceita o campo no formulário de launch.

Quando a instância estiver no ar, o template termina de instalar o Python de treino com:

```bash
runcrate ssh dapt-bert -- "systemctl start runcrate-python"
runcrate ssh dapt-bert -- "nvidia-smi"
```

Envie o código e os dados uma vez. Os caminhos locais são os do laboratório:

```bash
runcrate ssh dapt-bert -- "mkdir -p /workspace/dapt/codigo /workspace/dapt/checkpoints /workspace/dapt/saida"

runcrate cp novos_experimentos/base_comum/dapt_bert/treinar_dapt_bert.py dapt-bert:/workspace/dapt/codigo/
runcrate cp novos_experimentos/base_comum/dapt_bert/nucleo.py dapt-bert:/workspace/dapt/codigo/
runcrate cp -r resumo_experimentos/base_comum/tokenizer/vocab_stjiris dapt-bert:/workspace/dapt/tokenizador
runcrate cp -r resumo_experimentos/base_comum/tokenizer/tokenizadores/stj_iris/original dapt-bert:/workspace/dapt/tokenizador_base
runcrate cp -r resumo_experimentos/base_comum/dataset_creator/cache_bert_mlm_dapt_adaptativa dapt-bert:/workspace/dapt/dataset
```

Siga os passos 3, 4 e 5 dentro de `runcrate ssh dapt-bert`. No fim:

```bash
runcrate cp -r dapt-bert:/workspace/dapt/saida ./modelo_stj
runcrate instances delete dapt-bert
```

O volume `dapt-bert` continua com checkpoints e saída. A próxima instância, criada de novo com `--storage dapt-bert`, enxerga os mesmos arquivos em `/workspace`. Apagar a instância para de cobrar a GPU.

## 7. RunPod

1. Em Credentials, cole a chave pública SSH (a linha `ssh-ed25519 ...`, não o fingerprint SHA256).
2. Deploy de um Pod: template oficial Runpod PyTorch, **1** GPU de cerca de 40 GB ou uma L40S / RTX 6000 Ada. Disco do container e volume com pelo menos 100 GB. IP público, para o SCP.
3. Na aba Connect, use **SSH over exposed TCP**. O SSH básico por `ssh.runpod.io` não copia arquivo.
4. O comando tem a forma `ssh root@ENDERECO -p PORTA -i ~/.ssh/id_ed25519`.
5. Copie as mesmas cinco peças para `/workspace/dapt/`, com `scp -P PORTA -r ... root@ENDERECO:/workspace/dapt/`.
6. Siga os passos 3, 4 e 5.
7. Traga `saida/` de volta com `scp` e pare o Pod. Pod parado não gasta GPU. O disco de volume, se você marcou um, guarda o checkpoint para o próximo start.

Não rode em mais de uma GPU. O script não reparte o lote.

## 8. Neuron

```bash
ssh 192.168.15.15
cd /srv/refator/trabalho_tcc_deep
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TOKENIZERS_PARALLELISM=false
tmux new -s dapt
```

Use o comando do passo 1 trocando `--conferir` por `--executar`, com `--batch 8 --accum 8 --workers 4`. A sonda do passo 4 vale aqui também, na primeira vez desta GPU.

Checkpoints e modelo final ficam em `resumo_experimentos/base_comum/dapt_bert/`. Esse caminho é o NFS compartilhado com o Demiurgo.
