#!/usr/bin/env bash
# Treino completo (198.755 docs) + avaliacao total (24.845 val / 24.851 teste)
# para UM modelo por vez na RTX 5060 Ti, preservando a mesma telemetria rica
# e configuracoes de VRAM do Smoke XL (sem --smoke).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
TREINADOR="$SCRIPT_DIR/02_treinar_avaliar_cls_tipo_fino.py"
SAIDA_RAIZ="${SAIDA_RAIZ:-$REPO_ROOT/resumo_experimentos/classificacao/tipo_fino/treino_completo_5060}"

if [ -z "${PYTHON_BIN:-}" ]; then
  if [ -x "/srv/virtual_env/tcc/bin/python3" ]; then
    PYTHON_BIN="/srv/virtual_env/tcc/bin/python3"
  else
    PYTHON_BIN="python3"
  fi
fi

uso() {
  cat <<EOF
Uso:
  bash $0 <modelo>
  MODELO=<modelo> bash $0

Presets validos (apenas UM modelo por vez):
  - stjiris_tapt          (workspace_tapt_l40/saida/modelo_tapt_stj)
  - stjiris_dapt          (dapt_bert/modelo_stj)
  - stjiris_desotimizado  (dapt_bert/modelo_stj_desotimizado)
  - bertimbau_dapt        (dapt_bert/modelo_bert)
  - ou caminho de pasta de modelo autocontida

Variaveis de ambiente opcionais:
  EPOCAS=3 (padrao) | SCHEDULE=curriculo_ppl_suave | VISAO=60
  AUTO_BATCH=1 | LOTE_EFETIVO=64 | VRAM_ALVO_FRAC=0.86 | VRAM_FOLGA_GIB=1.25
  SALVAR_CHECKPOINT=1 | SALVAR_ULTIMO=0 (pula ultimo_checkpoint, economiza ~1,4 GiB)
  CONFERIR=1 (executa apenas --conferir sem treinar nem criar pastas)
  SAIDA_RAIZ=... | NOME_SAIDA=... | EXTRA_ARGS="..."
EOF
}

if [ "$#" -gt 1 ]; then
  echo "Erro: informe apenas UM modelo por vez." >&2
  uso >&2
  exit 1
elif [ "$#" -eq 1 ]; then
  case "$1" in
    -h|--help)
      uso
      exit 0
      ;;
    *)
      MODELO="$1"
      ;;
  esac
elif [ -z "${MODELO:-}" ]; then
  echo "Erro: nenhum modelo informado." >&2
  uso >&2
  exit 1
fi

MODELO_NORM="${MODELO%/}"
NOME_SAIDA="${NOME_SAIDA:-$(basename "$MODELO_NORM")}"
PASTA_SAIDA="$SAIDA_RAIZ/$NOME_SAIDA"

SCHEDULE="${SCHEDULE:-curriculo_ppl_suave}"
VISAO="${VISAO:-60}"
EPOCAS="${EPOCAS:-3}"
EVAL_CADA_FRAC="${EVAL_CADA_FRAC:-0.5}"

AUTO_BATCH="${AUTO_BATCH:-1}"
LOTE_EFETIVO="${LOTE_EFETIVO:-64}"
VRAM_ALVO_FRAC="${VRAM_ALVO_FRAC:-0.86}"
VRAM_FOLGA_GIB="${VRAM_FOLGA_GIB:-1.25}"
BATCH="${BATCH:-16}"
ACCUM="${ACCUM:-4}"
BATCH_EVAL="${BATCH_EVAL:-64}"
WORKERS="${WORKERS:-6}"
SEM_GRAD_CKPT="${SEM_GRAD_CKPT:-1}"
TORCH_COMPILE="${TORCH_COMPILE:-0}"
SALVAR_CHECKPOINT="${SALVAR_CHECKPOINT:-1}"
SALVAR_ULTIMO="${SALVAR_ULTIMO:-0}"
CONFERIR="${CONFERIR:-0}"
EXTRA_ARGS="${EXTRA_ARGS:-}"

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

CKPT_ARGS=()
if [ "$SALVAR_CHECKPOINT" = "0" ]; then
  CKPT_ARGS+=(--sem-salvar-checkpoint)
elif [ "$SALVAR_ULTIMO" = "0" ]; then
  CKPT_ARGS+=(--sem-salvar-ultimo-checkpoint)
fi

if [ "$CONFERIR" = "1" ]; then
  # shellcheck disable=SC2086
  "$PYTHON_BIN" "$TREINADOR" \
    --modelo "$MODELO" \
    --saida "$PASTA_SAIDA" \
    --visao "$VISAO" \
    --schedule "$SCHEDULE" \
    --epocas "$EPOCAS" \
    --eval-cada-frac-epoca "$EVAL_CADA_FRAC" \
    --batch-eval "$BATCH_EVAL" \
    --workers "$WORKERS" \
    --conferir \
    "${TURBO_ARGS[@]}" \
    $EXTRA_ARGS
  exit 0
fi

mkdir -p "$SAIDA_RAIZ"

if [ "$SALVAR_CHECKPOINT" = "1" ]; then
  if [ "$SALVAR_ULTIMO" = "1" ]; then
    MIN_DISK_KB=3600000
    NECESSARIO_DESC="~3,4 GiB (melhor_checkpoint + ultimo_checkpoint)"
  else
    MIN_DISK_KB=2200000
    NECESSARIO_DESC="~2,1 GiB (apenas melhor_checkpoint)"
  fi
  LIVRE_KB="$(df -Pk "$SAIDA_RAIZ" | awk 'NR==2 {print $4}')"
  if [ -n "$LIVRE_KB" ] && [ "$LIVRE_KB" -lt "$MIN_DISK_KB" ]; then
    LIVRE_GIB="$(awk -v kb="$LIVRE_KB" 'BEGIN {printf "%.2f", kb/1048576}')"
    echo "Erro: espaco livre insuficiente em '$SAIDA_RAIZ' (${LIVRE_GIB} GiB livres; minimo exigido ${NECESSARIO_DESC})." >&2
    echo "Sugestoes:" >&2
    echo "  1) Libere espaco no disco antes de iniciar;" >&2
    echo "  2) Defina SAIDA_RAIZ=/outro/volume/com_folga;" >&2
    echo "  3) Ou rode apenas com telemetria/metricas sem salvar pesos: SALVAR_CHECKPOINT=0 bash $0 $MODELO" >&2
    exit 1
  fi
fi

echo "=================================================================="
echo "[treino_completo_5060] Modelo: $MODELO | Epocas: $EPOCAS | Schedule: $SCHEDULE | Visao: $VISAO | FolgaVRAM: ${VRAM_FOLGA_GIB}GiB"
echo "[treino_completo_5060] Saida: $PASTA_SAIDA"
echo "=================================================================="

# shellcheck disable=SC2086
"$PYTHON_BIN" "$TREINADOR" \
  --modelo "$MODELO" \
  --saida "$PASTA_SAIDA" \
  --visao "$VISAO" \
  --schedule "$SCHEDULE" \
  --epocas "$EPOCAS" \
  --eval-cada-frac-epoca "$EVAL_CADA_FRAC" \
  --treinar \
  --confirmar \
  --avaliar-teste \
  --logit-adjustment \
  --batch-eval "$BATCH_EVAL" \
  --workers "$WORKERS" \
  "${CKPT_ARGS[@]}" \
  "${TURBO_ARGS[@]}" \
  $EXTRA_ARGS

echo "=================================================================="
echo "[treino_completo_5060] Atualizando comparativo unificado em $SAIDA_RAIZ"
echo "=================================================================="
"$PYTHON_BIN" "$TREINADOR" --comparar-raiz "$SAIDA_RAIZ" --saida "$SAIDA_RAIZ"
