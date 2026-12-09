#!/usr/bin/env bash
# Duelo XL na RTX 5060 Ti (15,48 GiB): stjiris_tapt vs. stjiris_desotimizado
# Escala: 40.000 docs x 2 epocas = 80.000 passagens (~5,33x maior que o smoke padrao; ~1.250 passos),
# com validacao/teste de 6.000 docs, sem gradient_checkpointing, sem torch.compile
# (evita overhead de ~2 GiB e thrashing do CUDACachingAllocator) e com folga explicita de VRAM.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
TREINADOR="$SCRIPT_DIR/02_treinar_avaliar_cls_tipo_fino.py"
SAIDA_RAIZ="${SAIDA_RAIZ:-$REPO_ROOT/resumo_experimentos/classificacao/tipo_fino/smoke_xl_duelo_5060}"

if [ -z "${PYTHON_BIN:-}" ]; then
  if [ -x "/srv/virtual_env/tcc/bin/python3" ]; then
    PYTHON_BIN="/srv/virtual_env/tcc/bin/python3"
  else
    PYTHON_BIN="python3"
  fi
fi

MODELOS="${MODELOS:-stjiris_tapt stjiris_desotimizado}"
SCHEDULE="${SCHEDULE:-curriculo_ppl_suave}"
VISAO="${VISAO:-60}"
EPOCAS="${EPOCAS:-2}"

SMOKE_TRAIN_DOCS="${SMOKE_TRAIN_DOCS:-40000}"
SMOKE_VAL_DOCS="${SMOKE_VAL_DOCS:-6000}"
SMOKE_TEST_DOCS="${SMOKE_TEST_DOCS:-6000}"
EVAL_CADA_FRAC="${EVAL_CADA_FRAC:-0.5}"

AUTO_BATCH="${AUTO_BATCH:-1}"
LOTE_EFETIVO="${LOTE_EFETIVO:-64}"
VRAM_ALVO_FRAC="${VRAM_ALVO_FRAC:-0.86}"
VRAM_FOLGA_GIB="${VRAM_FOLGA_GIB:-1.25}"
BATCH="${BATCH:-14}"
ACCUM="${ACCUM:-5}"
BATCH_EVAL="${BATCH_EVAL:-64}"
WORKERS="${WORKERS:-6}"
SEM_GRAD_CKPT="${SEM_GRAD_CKPT:-1}"
TORCH_COMPILE="${TORCH_COMPILE:-0}"
EXTRA_ARGS="${EXTRA_ARGS:-}"

if [ "$#" -gt 0 ]; then
  MODELOS="$*"
fi

export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export TOKENIZERS_PARALLELISM=false

TURBO_ARGS=()
if [ "$SEM_GRAD_CKPT" = "1" ]; then
  TURBO_ARGS+=(--sem-gradient-checkpointing)
fi
if [ "$AUTO_BATCH" = "1" ]; then
  TURBO_ARGS+=(
    --auto-batch-vram
    --lote-efetivo-alvo "$LOTE_EFETIVO"
    --vram-alvo-frac "$VRAM_ALVO_FRAC"
    --vram-folga-gib "$VRAM_FOLGA_GIB"
  )
else
  TURBO_ARGS+=(--batch "$BATCH" --accum "$ACCUM")
fi
if [ "$TORCH_COMPILE" = "1" ]; then
  TURBO_ARGS+=(--torch-compile)
fi

mkdir -p "$SAIDA_RAIZ"

for mod in $MODELOS; do
  echo "=================================================================="
  echo "[smoke_xl_duelo_5060] Modelo: $mod | Epocas: $EPOCAS | Train: $SMOKE_TRAIN_DOCS | Val/Test: $SMOKE_VAL_DOCS/$SMOKE_TEST_DOCS | FolgaVRAM: ${VRAM_FOLGA_GIB}GiB"
  echo "=================================================================="
  # shellcheck disable=SC2086
  "$PYTHON_BIN" "$TREINADOR" \
    --modelo "$mod" \
    --saida "$SAIDA_RAIZ/$mod" \
    --visao "$VISAO" \
    --schedule "$SCHEDULE" \
    --epocas "$EPOCAS" \
    --eval-cada-frac-epoca "$EVAL_CADA_FRAC" \
    --smoke \
    --avaliar-teste \
    --sem-salvar-checkpoint \
    --smoke-train-docs "$SMOKE_TRAIN_DOCS" \
    --smoke-val-docs "$SMOKE_VAL_DOCS" \
    --smoke-test-docs "$SMOKE_TEST_DOCS" \
    --batch-eval "$BATCH_EVAL" \
    --workers "$WORKERS" \
    "${TURBO_ARGS[@]}" \
    $EXTRA_ARGS
done

echo "=================================================================="
echo "[smoke_xl_duelo_5060] Gerando comparativo unificado em $SAIDA_RAIZ"
echo "=================================================================="
"$PYTHON_BIN" "$TREINADOR" --comparar-raiz "$SAIDA_RAIZ" --saida "$SAIDA_RAIZ"
