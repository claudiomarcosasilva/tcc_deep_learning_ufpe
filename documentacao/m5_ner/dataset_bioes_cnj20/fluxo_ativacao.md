> Registro original da ordem de execução no servidor `192.168.15.15`. Para rodar de forma autônoma, use [`COMO_RODAR.md`](../../../transf_experimentos/m5_ner/dataset_bioes_cnj20/workspace/COMO_RODAR.md) do workspace.

# Fluxo de ativação — dataset_bioes_cnj20

## Ambiente

O passe integral de 2,6 GB (`dados_experimentos/ner/bioes/segregados`) roda no servidor de execução `192.168.15.15` (Neuron). No Demiurgo-dev (`192.168.15.27`), o script permite apenas sonda em `dados_experimentos/ner/bioes_menor`.

Antes de executar no Neuron, confira os pontos de montagem e o espaço livre em disco (as saídas ocupam ~4,1 GB em `/resumo_experimentos/ner/bioes_cnj20/`):

```bash
hostname -s
ip -4 -br addr show scope global
findmnt -T /srv/refator/trabalho_tcc_deep/resumo_experimentos -o TARGET,SOURCE,OPTIONS
findmnt -T /datasets -o TARGET,SOURCE,OPTIONS
df -hT / /datasets /srv/refator/trabalho_tcc_deep/resumo_experimentos
```

Sonda opcional no Demiurgo-dev (não grava no depósito oficial):

```bash
python3 /srv/refator/trabalho_tcc_deep/novos_experimentos/ner/finetune/01_reorganizar_bioes_cnj20.py \
  --origem /srv/refator/trabalho_tcc_deep/dados_experimentos/ner/bioes_menor \
  --fonte raiz --sem-profiling-total --saida /tmp/teste_bioes_cnj20 \
  --cap-cnj-treino 3 --alpha-tipo 0.5 --seed 42
```

## Ordem

### 1. Reorganização BIOES por CNJ-20 e balanceamento — experimento 01 (NER-12)

Comando executado no servidor Neuron (`192.168.15.15`):

```bash
python3 /srv/refator/trabalho_tcc_deep/novos_experimentos/ner/finetune/01_reorganizar_bioes_cnj20.py \
  --origem /srv/refator/trabalho_tcc_deep/dados_experimentos/ner/bioes \
  --fonte segregados \
  --saida /srv/refator/trabalho_tcc_deep/resumo_experimentos/ner/bioes_cnj20 \
  --cap-cnj-treino 3 \
  --alpha-tipo 0.5 \
  --ordem-treino intercalada \
  --seed 42 \
  --confirmar
```

- Saída dos datasets e manifesto: `/srv/refator/trabalho_tcc_deep/resumo_experimentos/ner/bioes_cnj20/`
- Retorno de protocolo (lido pelo atualizador): `/srv/refator/trabalho_tcc_deep/resumo_experimentos/ner/dataset_bioes_cnj20/experimento_01.jsonl`

### 2. Geração dos buckets `np.memmap` por modelo — experimento 02 (NER-13)

Comando executado no servidor Neuron (`192.168.15.15`):

```bash
/srv/virtual_env/tcc/bin/python3 /srv/refator/trabalho_tcc_deep/novos_experimentos/base_comum/dataset_creator/dataset_creator_bert_ner.py \
  --modelo todos \
  --dados /srv/refator/trabalho_tcc_deep/resumo_experimentos/ner/bioes_cnj20 \
  --saida /srv/refator/trabalho_tcc_deep/resumo_experimentos/ner/bioes_buckets \
  --confirmar
```

- Saída dos buckets e `receita_manifesto.json`: `/srv/refator/trabalho_tcc_deep/resumo_experimentos/ner/bioes_buckets/{stjiris_desotimizado,bertimbau_large,stjiris}/`
- Retorno de protocolo: `/srv/refator/trabalho_tcc_deep/resumo_experimentos/ner/dataset_bioes_cnj20/experimento_02.jsonl`

## Pós-execução

Atualizar `metricas.md`, `resultados.md` e o bloco de confronto de `resumo.md`:

```bash
python3 novos_experimentos/base_comum/atualizar_acompanhamento.py
```

