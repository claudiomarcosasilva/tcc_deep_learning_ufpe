> Registro original da ordem de execução no servidor `192.168.15.15`. Para rodar de forma autônoma, use [`COMO_RODAR.md`](../../../transf_experimentos/m3_dapt/adaptacao/workspace/COMO_RODAR.md) do workspace.

# Fluxo de ativação — adaptacao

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

Um fator por passo. O piloto de 20.000 não libera o passe nos 1.042.000.

O passo 5 não monta mais o profiling. O profiling e a ordem do dataset estão em `docs/experimentos/base_comum/dataset_creator/`. O corpus materializado, quando a estratégia for confirmada, continua neste depósito.

### 1. Amostra estratificada — experimento 01

```bash
python3 novos_experimentos/base_comum/dataset_creator/04_amostra_estratificada.py \
  --origem /datasets/dados_experimentos/textos_limpos_total \
  --saida /srv/refator/trabalho_tcc_deep/resumo_experimentos/base_comum/adaptacao \
  --limite 20000 --temperatura 2 --seed 42
```

| saída | caminho |
|---|---|
| massa do MLM | `/srv/refator/trabalho_tcc_deep/resumo_experimentos/base_comum/adaptacao/amostra_estratificada.jsonl` |
| protocolo | `/srv/refator/trabalho_tcc_deep/resumo_experimentos/base_comum/adaptacao/protocolo.json` |
| retorno | `/srv/refator/trabalho_tcc_deep/resumo_experimentos/base_comum/adaptacao/experimento_01.jsonl` |

### 2. MLM piloto — experimento 02

Uma época no STJ IRIS. O comando não passa `--usar-lora`, então grava o modelo inteiro. Se a VRAM estourar, a repetição com `--usar-lora` é outro protocolo e precisa ficar escrita no `protocolo.json`.

O jsonl não entra na RAM: as janelas ficam em `cache_mlm/` dentro de `--saida`. Cada arquivo termina com `[SEP]`. O checkpoint sai a cada 500 passos. Se a sessão cair, o mesmo comando retoma o `checkpoint-*` mais novo. A corrida que morreu em 93% sem pasta `checkpoint-*` não tem de onde voltar.

```bash
python3 novos_experimentos/base_comum/adaptacao/05_dapt_mlm.py \
  --entrada /srv/refator/trabalho_tcc_deep/resumo_experimentos/base_comum/adaptacao/amostra_estratificada.jsonl \
  --saida /volume/sdb1/checkpoints_tcc/dapt_stj_iris \
  --executar
```

| saída | caminho |
|---|---|
| checkpoint | `/volume/sdb1/checkpoints_tcc/dapt_stj_iris/` (`trainer_state.json`, pesos, tokenizer) |
| retorno | `/srv/refator/trabalho_tcc_deep/resumo_experimentos/base_comum/adaptacao/experimento_02.jsonl` |

Esse diretório é o `--modelo` do NER e da segmentação pós-adaptação.

### 3. Vistas da tarefa — experimento 03

Ablação. Não substitui o passo 2.

```bash
python3 novos_experimentos/base_comum/adaptacao/06_tapt_mlm.py \
  --entrada /datasets_experimentos/entrada_ner/datasets_modelos/ner/train.jsonl \
  --saida /volume/sdb1/checkpoints_tcc/tapt_stj_iris \
  --executar
```

| saída | caminho |
|---|---|
| checkpoint | `/volume/sdb1/checkpoints_tcc/tapt_stj_iris/` |
| retorno | `/srv/refator/trabalho_tcc_deep/resumo_experimentos/base_comum/adaptacao/experimento_03.jsonl` |

### 4. Pré-treino causal do Qwen — experimento 04

Condicional. Exige `--confirmar`. Não herda o WordPiece do BERT.

```bash
python3 novos_experimentos/base_comum/adaptacao/07_pretreino_causal_qwen.py \
  --entrada /srv/refator/trabalho_tcc_deep/resumo_experimentos/base_comum/adaptacao/amostra_estratificada.jsonl \
  --saida /volume/sdb1/checkpoints_tcc/qwen_causal \
  --confirmar --executar
```

| saída | caminho |
|---|---|
| adaptador QLoRA | `/volume/sdb1/checkpoints_tcc/qwen_causal/` |
| retorno | `/srv/refator/trabalho_tcc_deep/resumo_experimentos/base_comum/adaptacao/experimento_04.jsonl` |

O profiling do acervo saiu deste fluxo. Está em `dataset_creator`, experimentos 01 e 02. Os arquivos continuam em `corpus_dapt/`.

### 5. Corpus de DAPT — experimento 06

BC-15. Lê `segmentados/json` e grava a estratégia confirmada. A mistura inicial nomeada é a 3: 70% corpo e 30% cabeçalho+corpo, campo `text`, corpo com pelo menos 40 caracteres, sem as marcas `[CABECALHO]`, `[CORPO]` e `[ASSINATURA_RODAPE]`. Este passo não treina. A mistura seguinte, ou a ordem `bloco_por_proximidade`, é outro fator e repete um par, não os seis.

No Demiurgo a sonda usa a mini e `--limite 20000`. O comando abaixo é o passe de 1.052.000 no servidor de treino.

```bash
python3 novos_experimentos/base_comum/adaptacao/09_montar_corpus_tapt.py \
  --origem /datasets/dados_experimentos/segmentados/json \
  --estrategia 3 --confirmar
```

| saída | caminho |
|---|---|
| receita | `/srv/refator/trabalho_tcc_deep/resumo_experimentos/base_comum/adaptacao/extrategia3.json` |
| corpus | `/srv/refator/trabalho_tcc_deep/resumo_experimentos/base_comum/adaptacao/corpus_dapt_3/corpus.jsonl` |
| manifesto | `/srv/refator/trabalho_tcc_deep/resumo_experimentos/base_comum/adaptacao/corpus_dapt_3/manifesto.json` |
