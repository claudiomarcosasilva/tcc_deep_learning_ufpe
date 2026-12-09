#!/usr/bin/env bash
set -euo pipefail
hostname -s
ip -4 -br addr show scope global 2>/dev/null || true
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
fi
PYTHON_BIN="${PYTHON_BIN:-}"
if [ -z "$PYTHON_BIN" ]; then
  if [ -x "/srv/virtual_env/tcc/bin/python3" ]; then
    PYTHON_BIN="/srv/virtual_env/tcc/bin/python3"
  else
    PYTHON_BIN="python3"
  fi
fi
"$PYTHON_BIN" -c "import torch; print(torch.__version__, torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu', torch.cuda.is_bf16_supported() if torch.cuda.is_available() else False)" 2>/dev/null || true
WS_ROOT="${TCC_REPO:-$(cd "$(dirname "$0")/../.." && pwd)}"
df -hT "$WS_ROOT"
