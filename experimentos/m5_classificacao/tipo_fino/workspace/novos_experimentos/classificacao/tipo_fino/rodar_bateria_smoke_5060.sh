#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
TREINADOR="$SCRIPT_DIR/02_treinar_avaliar_cls_tipo_fino.py"
SAIDA_RAIZ="${SAIDA_RAIZ:-$REPO_ROOT/resumo_experimentos/classificacao/tipo_fino/smoke_5060}"

if [ -z "${PYTHON_BIN:-}" ]; then
  if [ -x "/srv/virtual_env/tcc/bin/python3" ]; then
    PYTHON_BIN="/srv/virtual_env/tcc/bin/python3"
  else
    PYTHON_BIN="python3"
  fi
fi

MODELOS="${MODELOS:-stjiris_tapt stjiris_dapt stjiris_desotimizado bertimbau_dapt}"
SCHEDULE="${SCHEDULE:-curriculo_ppl_suave}"
VISAO="${VISAO:-60}"
BATCH="${BATCH:-8}"
ACCUM="${ACCUM:-8}"
BATCH_EVAL="${BATCH_EVAL:-64}"
WORKERS="${WORKERS:-4}"
SMOKE_TRAIN_DOCS="${SMOKE_TRAIN_DOCS:-15000}"
SMOKE_VAL_DOCS="${SMOKE_VAL_DOCS:-3000}"
SMOKE_TEST_DOCS="${SMOKE_TEST_DOCS:-3000}"
EXTRA_ARGS="${EXTRA_ARGS:-}"

if [ "$#" -gt 0 ]; then
  MODELOS="$*"
fi

export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export TOKENIZERS_PARALLELISM=false

mkdir -p "$SAIDA_RAIZ"

for mod in $MODELOS; do
  echo "=================================================================="
  echo "[bateria_smoke_5060] Modelo: $mod | Schedule: $SCHEDULE | Visao: $VISAO"
  echo "=================================================================="
  # shellcheck disable=SC2086
  "$PYTHON_BIN" "$TREINADOR" \
    --modelo "$mod" \
    --saida "$SAIDA_RAIZ/$mod" \
    --visao "$VISAO" \
    --schedule "$SCHEDULE" \
    --smoke \
    --avaliar-teste \
    --sem-salvar-checkpoint \
    --smoke-train-docs "$SMOKE_TRAIN_DOCS" \
    --smoke-val-docs "$SMOKE_VAL_DOCS" \
    --smoke-test-docs "$SMOKE_TEST_DOCS" \
    --batch "$BATCH" \
    --accum "$ACCUM" \
    --batch-eval "$BATCH_EVAL" \
    --workers "$WORKERS" \
    $EXTRA_ARGS
done

echo "=================================================================="
echo "[bateria_smoke_5060] Gerando comparativo unificado em $SAIDA_RAIZ"
echo "=================================================================="
"$PYTHON_BIN" "$TREINADOR" --comparar-raiz "$SAIDA_RAIZ" --saida "$SAIDA_RAIZ"
