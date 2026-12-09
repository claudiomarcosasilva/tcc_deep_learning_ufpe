> Registro original da ordem de execução no servidor `192.168.15.15`. Para rodar de forma autônoma, use [`COMO_RODAR.md`](../../../transf_experimentos/m5_ner/zeroshot/workspace/COMO_RODAR.md) do workspace.

# Fluxo de ativação — zeroshot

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

### 1. Cabeça LeNER — experimento 01

```bash
python3 novos_experimentos/ner/zeroshot/01_zeroshot_lener.py \
  --entrada /datasets_experimentos/entrada_ner/datasets_modelos/ner/validation.jsonl \
  --saida /volume/sdb1/checkpoints_tcc/ner01_zeroshot \
  --limite 0 --executar
```

| saída | caminho |
|---|---|
| spans | `/volume/sdb1/checkpoints_tcc/ner01_zeroshot/predicoes.jsonl` |
| recall de menção e F1 de papel | `.../ner01_zeroshot/metricas.json` |
| protocolo | `.../ner01_zeroshot/protocolo.json` |
| retorno | `/srv/refator/trabalho_tcc_deep/resumo_experimentos/ner/zeroshot/experimento_01.jsonl` |

O jsonl de retorno leva `recall_mencao` e `f1_papel`. `f1_papel` acima de 0,05 muda a hipótese de que a cabeça antiga não separa papel. `predicoes.jsonl` é a entrada de `ner/avaliacao`.

### 2. Cabeça legal-BERT-NER — experimento 02

O arquivo lido na compatibilidade é o recorte menor. No Neuron esse acervo está em `/datasets/dados_experimentos/`. Se o caminho do repositório não existir, o script usa esse disco. Na pasta cheia `bioes/` o teste se chama `test.jsonl`. `--limite 0` percorre o arquivo inteiro.

```bash
python3 novos_experimentos/ner/zeroshot/02_zeroshot_legal_bert.py \
  --servidor neuron \
  --entrada /srv/refator/trabalho_tcc_deep/dados_experimentos/ner/bioes_menor/base_test.jsonl \
  --saida /volume/sdb1/checkpoints_tcc/ner10_zeroshot_legal \
  --limite 0 --executar
```

| saída | caminho |
|---|---|
| spans | `/volume/sdb1/checkpoints_tcc/ner10_zeroshot_legal/predicoes.jsonl` |
| três camadas | `.../ner10_zeroshot_legal/metricas.json` |
| protocolo | `.../ner10_zeroshot_legal/protocolo.json` |
| retorno | `/srv/refator/trabalho_tcc_deep/resumo_experimentos/ner/zeroshot/experimento_02.jsonl` |

O batch gravado no protocolo é 8, janelas do encoder base, bf16 quando a GPU aceita. A cabeça é `dominguesm/legal-bert-ner-base-cased-ptbr`. O retorno leva `recall_mencao_overlap`, `f1_mencao_exact`, `f1_lener`, `f1_pje`, `f1_polo_ativo`, `f1_advogado` e `f1_magistrado`. Essas métricas são informativas. A comparação com o fine-tuning depois do DAPT espera uma linha desse ponto no mesmo JSONL.

O realinhamento lê o `predicoes.jsonl` já gravado. Uma entidade do BIOES de teste acerta quando algum span previsto a toca, com qualquer nome. Erra quando nenhum span a toca.

```bash
python3 novos_experimentos/ner/zeroshot/03_realinhar_mencao.py \
  --entrada /srv/refator/trabalho_tcc_deep/dados_experimentos/ner/bioes_menor/base_test.jsonl \
  --predicoes /volume/sdb1/checkpoints_tcc/ner10_zeroshot_legal/predicoes.jsonl \
  --saida /volume/sdb1/checkpoints_tcc/ner10_zeroshot_legal
```

| saída | caminho |
|---|---|
| conta | `.../ner10_zeroshot_legal/realinhamento.json` |
| BIOES com nome MENCAO | `.../ner10_zeroshot_legal/realinhado.jsonl` |

### 3. Cabeça LeNER-base — experimento 03

O mesmo comando do experimento 02, com `pierreguillou/ner-bert-base-cased-pt-lenerbr`. A saída é outra pasta.

```bash
python3 novos_experimentos/ner/zeroshot/02.1_zeroshot_legal_bert.py \
  --servidor neuron \
  --entrada /srv/refator/trabalho_tcc_deep/dados_experimentos/ner/bioes/test.jsonl \
  --saida /volume/sdb1/checkpoints_tcc/ner11_zeroshot_lener_base \
  --limite 0 --executar
```

| saída | caminho |
|---|---|
| spans | `/volume/sdb1/checkpoints_tcc/ner11_zeroshot_lener_base/predicoes.jsonl` |
| retorno | `/srv/refator/trabalho_tcc_deep/resumo_experimentos/ner/zeroshot/experimento_03.jsonl` |
