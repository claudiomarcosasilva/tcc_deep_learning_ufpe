> Registro original da ordem de execução no servidor `192.168.15.15`. Para rodar de forma autônoma, use [`COMO_RODAR.md`](../../../transf_experimentos/m5_segmentacao/dataset_cnj20/workspace/COMO_RODAR.md) do workspace.

# Fluxo de ativação — `dataset_segmentacao_cnj20`

## Ambiente

- **Demiurgo-dev (`192.168.15.27`):** apenas sondas pequenas em `/tmp/...` com `--limite <= 20000` (e `--conferir` no `02_gerar_buckets_segmentacao.py`, pois o ambiente local não possui `transformers`).
- **Neuron (`192.168.15.15`, `/srv/virtual_env/tcc/bin/python3`):** execução integral sobre `dapt_mlm_200000` (ou `dapt_mlm_250000`), gravação no depósito `resumo_experimentos/segmentacao/` e geração dos *buckets* `np.memmap`.

## Sonda rápida no Demiurgo-dev (não grava no depósito oficial)

```bash
python3 novos_experimentos/segmentacao/dataset_segmentacao_cnj20/01_preparar_dataset_segmentacao_cnj20.py \
  --massa-dir resumo_experimentos/base_comum/dataset_creator/dapt_mlm_200000 \
  --modo-split 3 --limite 2000 --seed 42 \
  --saida /tmp/teste_seg_cnj20
```

## Ordem oficial no servidor Neuron (`192.168.15.15`)

### 1. Preparação dos splits CNJ-20 disjuntos — `SEG-D01`

Modo padrão com 3 splits (`train` `80%`, `validation` `10%`, `test` `10%`) sobre `dapt_mlm_200000` (troque para `dapt_mlm_250000` se quiser usar a subamostra de 250 mil):

```bash
/srv/virtual_env/tcc/bin/python3 novos_experimentos/segmentacao/dataset_segmentacao_cnj20/01_preparar_dataset_segmentacao_cnj20.py \
  --massa-dir resumo_experimentos/base_comum/dataset_creator/dapt_mlm_200000 \
  --posicoes-dir dados_experimentos/segmentados/posicoes \
  --modo-split 3 --frac-train 0.80 --frac-val 0.10 --frac-test 0.10 \
  --ordem-treino intercalada --seed 42 \
  --saida /srv/refator/trabalho_tcc_deep/resumo_experimentos/segmentacao/dataset_cnj20 \
  --confirmar
```

*(Para gerar apenas 2 splits `train` + `test` 85%/15%, use `--modo-split 2`. Se desejar excluir os processos de avaliação do NER, adicione `--excluir-cnj20-json resumo_experimentos/ner/bioes_cnj20/mapa_cnj20_splits.json --excluir-splits validation,test`.)*

### 2. Geração dos *buckets* `np.memmap` por família — `SEG-D02`

Conferência sem tokenizar:

```bash
/srv/virtual_env/tcc/bin/python3 novos_experimentos/segmentacao/dataset_segmentacao_cnj20/02_gerar_buckets_segmentacao.py \
  --modelo todos \
  --dados /srv/refator/trabalho_tcc_deep/resumo_experimentos/segmentacao/dataset_cnj20 \
  --staging-dir /tmp/seg_staging \
  --conferir
```

Execução integral segura (anti-travamento) no Neuron dentro do `tmux`:

```bash
tmux new -s buckets_seg
```

Dentro da sessão `tmux`:

```bash
cd /srv/refator/trabalho_tcc_deep
mkdir -p /tmp/seg_staging

export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export RAYON_NUM_THREADS=4
export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
export MKL_NUM_THREADS=4

for MOD in stjiris bertimbau_large stjiris_desotimizado; do
  echo "=== [$(date '+%F %T')] Iniciando $MOD ===" | tee -a /tmp/buckets_seg.log
  nice -n 10 ionice -c 2 -n 7 \
    /srv/virtual_env/tcc/bin/python3 \
    novos_experimentos/segmentacao/dataset_segmentacao_cnj20/02_gerar_buckets_segmentacao.py \
    --modelo "$MOD" \
    --dados /srv/refator/trabalho_tcc_deep/resumo_experimentos/segmentacao/dataset_cnj20 \
    --saida /srv/refator/trabalho_tcc_deep/resumo_experimentos/segmentacao/buckets_cnj20 \
    --staging-dir /tmp/seg_staging \
    --lote-tokenizacao 64 \
    --threads-tokenizer 4 \
    --agrupamento por_comprimento --num-buckets-treino 8 --num-buckets-eval 2 \
    --max-janelas-miolo-treino 2 \
    --log-cada 10000 \
    --confirmar 2>&1 | tee -a /tmp/buckets_seg.log
  echo "=== [$(date '+%F %T')] Finalizado $MOD (exit=${PIPESTATUS[0]}) ===" | tee -a /tmp/buckets_seg.log
done
```

Verificação pós-execução (garantir que não houve truncamento silencioso em 512 tokens e que todas as assinaturas estão presentes):

```bash
/srv/virtual_env/tcc/bin/python3 -c '
import json
from pathlib import Path
base = Path("/srv/refator/trabalho_tcc_deep/resumo_experimentos/segmentacao/buckets_cnj20")
for mod in ("stjiris", "bertimbau_large", "stjiris_desotimizado"):
    man = json.loads((base / mod / "receita_manifesto.json").read_text())
    print("=== MODELO:", mod, "===")
    for sp, info in man["totais"].items():
        print(sp, "docs:", info["n_documentos"], "janelas:", info["n_janelas"],
              "max_jan_doc:", info.get("max_janelas_doc"),
              "cob_cab:", info.get("cobertura_cabecalho"),
              "cob_ass:", info.get("cobertura_assinatura"),
              "ok:", info["integridade_ok"])
'
```

### 3. Piso de âncoras `SEG-01` no mesmo `test.jsonl`

```bash
/srv/virtual_env/tcc/bin/python3 novos_experimentos/segmentacao/fronteira/01_baseline_ancoras.py \
  --entrada /srv/refator/trabalho_tcc_deep/resumo_experimentos/segmentacao/dataset_cnj20/test.jsonl \
  --saida /volume/sdb1/checkpoints_tcc/seg01_cnj20
```

## Pós-execução

```bash
python3 novos_experimentos/base_comum/atualizar_acompanhamento.py
```

