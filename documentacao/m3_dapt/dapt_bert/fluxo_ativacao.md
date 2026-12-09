> Registro original da ordem de execução no servidor `192.168.15.15`. Para rodar de forma autônoma, use [`COMO_RODAR.md`](../../../transf_experimentos/m3_dapt/dapt_bert/workspace/COMO_RODAR.md) do workspace.

# Fluxo de ativação — dapt_bert

## Ambiente

Um processo, uma GPU. O Demiurgo-dev (`192.168.15.27`, RTX 3060 de 6 GB) só roda `--conferir`. `--executar` é recusado nesse host. O treino fica no `192.168.15.15` ou numa GPU alugada de cerca de 40 GB.

Confira o host antes de gravar peso:

```bash
hostname -s
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python3 -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'sem cuda')"
df -hT /volume/sdb1 /srv/refator/trabalho_tcc_deep/resumo_experimentos
```

O dataset precisa existir antes deste fluxo. Se `--conferir` disser que falta `receita_manifesto.json`, rode o passo 6 de `docs/experimentos/base_comum/dataset_creator/fluxo_ativacao.md` e volte aqui.

| peça | caminho |
|---|---|
| tokenizador | `resumo_experimentos/base_comum/tokenizer/vocab_stjiris/` |
| vocabulário anterior | `resumo_experimentos/base_comum/tokenizer/tokenizadores/stj_iris/original/` |
| buckets | `resumo_experimentos/base_comum/dataset_creator/cache_bert_mlm_dapt_adaptativa/` |
| checkpoint | `/volume/sdb1/checkpoints_tcc/dapt_bert/` |
| modelo | `resumo_experimentos/base_comum/dapt_bert/modelo_stj/` |
| retorno | `resumo_experimentos/base_comum/dapt_bert/experimento_01.jsonl` |

Pacotes: Python 3.11 a 3.14, `torch`, `transformers`, `safetensors`. Se `torch.cuda.is_available()` já for verdadeiro, não reinstale o torch. `matplotlib` só desenha `curvas_treino.png`.

```bash
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TOKENIZERS_PARALLELISM=false
```

No fim de uma corrida que grave jsonl:

```bash
python3 novos_experimentos/base_comum/atualizar_acompanhamento.py
```

## Ordem

Um fator por passo. Este fluxo não gera o corpus.

### 1. Conferir

```bash
python3 novos_experimentos/base_comum/dapt_bert/treinar_dapt_bert.py \
  --tokenizador /srv/refator/trabalho_tcc_deep/resumo_experimentos/base_comum/tokenizer/vocab_stjiris \
  --tokenizador-base /srv/refator/trabalho_tcc_deep/resumo_experimentos/base_comum/tokenizer/tokenizadores/stj_iris/original \
  --modelo /srv/refator/trabalho_tcc_deep/resumo_experimentos/base_comum/tokenizer/vocab_stjiris \
  --dataset /srv/refator/trabalho_tcc_deep/resumo_experimentos/base_comum/dataset_creator/cache_bert_mlm_dapt_adaptativa \
  --cache-checkpoint /volume/sdb1/checkpoints_tcc/dapt_bert \
  --saida /srv/refator/trabalho_tcc_deep/resumo_experimentos/base_comum/dapt_bert/modelo_stj \
  --vocab-estendido --epocas 1 --batch 8 --accum 8 --workers 4 --conferir
```

No JSON, confira `arquitetura` large, `hidden_size` 1024, `batch_efetivo` 64, `learning_rate` 2.5e-5, cosseno até zero e `checkpoint_tem_cabeca_mlm` falso para o `vocab_stjiris`.

### 2. Treinar

O mesmo comando, com `--executar` no lugar de `--conferir`. Uma GPU. Sem `torchrun`. Checkpoint a cada 500 passos. O mesmo comando, sem mudar flags, retoma o último `checkpoint-*` completo.

| saída | caminho |
|---|---|
| curvas | `--saida/curvas_treino.csv` |
| relatório | `--saida/relatorio_treino.json` e `relatorio_treino.md` |
| receita | `--saida/receita_treino.json` |
| pesos | `--saida/` |

`eval_loss_validacao` e `pico_vram_gib` saem do `relatorio_treino.json`. Ainda não há esse arquivo no depósito, e o jsonl deste experimento não existe. As duas expectativas ficam pendentes.

A nota de cópia para uma máquina alugada, com caminhos `/workspace/dapt/`, está em `novos_experimentos/base_comum/dapt_bert/FLUXO_TREINO.md`. No Neuron os caminhos desta página dispensam essa cópia.
