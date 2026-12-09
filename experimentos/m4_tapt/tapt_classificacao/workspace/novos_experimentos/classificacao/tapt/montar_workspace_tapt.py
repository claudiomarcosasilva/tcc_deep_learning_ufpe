#!/usr/bin/env python3
"""Monta um workspace autônomo do TAPT BERT pronto para RTX 5060 (smoke) e L40 (treino).

Usa `hardlink` por padrão para não duplicar `model.safetensors` (~1,43 GiB) nem os
buckets `.bin` (~190 MiB) no filesystem local, mantendo arquivos regulares transparentes
para `scp`, `rsync`, `tar` e `runcrate cp`.
"""

from __future__ import annotations


def _ligar_tcc():
    import sys
    from pathlib import Path as _Path
    for pai in _Path(__file__).resolve().parents:
        host = pai / "scripts_experimentos" / "_comum" / "hosts.py"
        if host.is_file():
            raiz = str(pai / "scripts_experimentos")
            if raiz not in sys.path:
                sys.path.insert(0, raiz)
            from _comum.hosts import acervo as _acervo, adiado as _adiado, deposito as _deposito
            return _acervo, _deposito, _adiado
    raise SystemExit("Defina a variável TCC_ACERVO.")


def acervo(*partes):
    return _ligar_tcc()[0](*partes)


def deposito(*partes):
    return _ligar_tcc()[1](*partes)


def adiado(fabrica):
    return _ligar_tcc()[2](fabrica)


import argparse
import os
import shutil
import stat
from pathlib import Path

_AQUI = Path(__file__).resolve().parent
REPO = _AQUI.parent.parent.parent

ORIGEM_MODELO_PADRAO = adiado(lambda: deposito('m3_dapt', 'dapt_bert', 'modelo_stj'))
ORIGEM_DATASET_PADRAO = adiado(lambda: deposito('m4_tapt', 'tapt_classificacao'))
DESTINO_PADRAO = adiado(lambda: deposito('m4_tapt', 'tapt_classificacao'))
NUCLEO_ORIGEM = REPO / "novos_experimentos" / "base_comum" / "dapt_bert" / "nucleo.py"

ARQUIVOS_MODELO = (
    "config.json",
    "model.safetensors",
    "tokenizer.json",
    "tokenizer_config.json",
)
PROIBIDOS = ("dados_experimentos", "/datasets", "/volume/sdb2")


def validar_destino(destino: Path) -> None:
    resolvido = str(destino.resolve())
    for item in PROIBIDOS:
        if item in resolvido:
            raise SystemExit(f"Destino proibido para gravação: {destino}")


def materializar_arquivo(src: Path, dst: Path, modo: str) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    if modo == "hardlink":
        os.link(src, dst)
    elif modo == "symlink":
        os.symlink(src.resolve(), dst)
    elif modo == "copia":
        shutil.copy2(src, dst)
    else:
        raise ValueError(f"Modo inválido: {modo}")


def gravar_script(caminho: Path, conteudo: str, executavel: bool = True) -> None:
    caminho.parent.mkdir(parents=True, exist_ok=True)
    tmp = caminho.with_name(f".{caminho.name}.{os.getpid()}.tmp")
    tmp.write_text(conteudo, encoding="utf-8")
    if executavel:
        os.chmod(
            tmp,
            stat.S_IRUSR
            | stat.S_IWUSR
            | stat.S_IXUSR
            | stat.S_IRGRP
            | stat.S_IXGRP
            | stat.S_IROTH
            | stat.S_IXOTH,
        )
    os.replace(tmp, caminho)


def _scripts_conteudo() -> dict[str, str]:
    conferir_sh = """#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
if [ -z "${PYTHON_BIN:-}" ]; then
  if [ -x "/srv/virtual_env/tcc/bin/python3" ]; then
    PYTHON_BIN="/srv/virtual_env/tcc/bin/python3"
  else
    PYTHON_BIN="python3"
  fi
fi

"$PYTHON_BIN" "$ROOT/codigo/treinar_tapt_bert.py" \\
  --tokenizador "$ROOT/modelo_base" \\
  --modelo "$ROOT/modelo_base" \\
  --dataset "$ROOT/dataset" \\
  --cache-checkpoint "$ROOT/checkpoints" \\
  --saida "$ROOT/saida/modelo_tapt_stj" \\
  --epocas 2 --batch 16 --accum 4 --lr 1e-5 --workers 4 \\
  --conferir "$@"
"""

    smoke_sh = """#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
if [ -z "${PYTHON_BIN:-}" ]; then
  if [ -x "/srv/virtual_env/tcc/bin/python3" ]; then
    PYTHON_BIN="/srv/virtual_env/tcc/bin/python3"
  else
    PYTHON_BIN="python3"
  fi
fi

export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export TOKENIZERS_PARALLELISM=false

"$PYTHON_BIN" "$ROOT/codigo/smoke_tapt_5060.py" \\
  --modelo "$ROOT/modelo_base" \\
  --dataset "$ROOT/dataset" \\
  --saida-relatorio "$ROOT/saida/smoke_5060" \\
  "$@"
"""

    tapt_5060_sh = """#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
if [ -z "${PYTHON_BIN:-}" ]; then
  if [ -x "/srv/virtual_env/tcc/bin/python3" ]; then
    PYTHON_BIN="/srv/virtual_env/tcc/bin/python3"
  else
    PYTHON_BIN="python3"
  fi
fi

BATCH="${BATCH:-2}"
ACCUM="${ACCUM:-32}"
OPTIM="${OPTIM:-adamw_torch_fused}"
WORKERS="${WORKERS:-2}"
EPOCAS="${EPOCAS:-2}"
LR="${LR:-1e-5}"
SAVE_STEPS="${SAVE_STEPS:-250}"
EXTRA_ARGS="${EXTRA_ARGS:-}"

export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export TOKENIZERS_PARALLELISM=false

# shellcheck disable=SC2086
"$PYTHON_BIN" "$ROOT/codigo/treinar_tapt_bert.py" \\
  --tokenizador "$ROOT/modelo_base" \\
  --modelo "$ROOT/modelo_base" \\
  --dataset "$ROOT/dataset" \\
  --cache-checkpoint "$ROOT/checkpoints/tapt_5060" \\
  --saida "$ROOT/saida/modelo_tapt_stj" \\
  --epocas "$EPOCAS" \\
  --batch "$BATCH" \\
  --accum "$ACCUM" \\
  --lr "$LR" \\
  --optim "$OPTIM" \\
  --workers "$WORKERS" \\
  --save-steps "$SAVE_STEPS" \\
  --avaliar-inicio 8 \\
  --executar $EXTRA_ARGS "$@"
"""

    tapt_l40_sh = """#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
if [ -z "${PYTHON_BIN:-}" ]; then
  if [ -x "/srv/virtual_env/tcc/bin/python3" ]; then
    PYTHON_BIN="/srv/virtual_env/tcc/bin/python3"
  else
    PYTHON_BIN="python3"
  fi
fi

BATCH="${BATCH:-16}"
ACCUM="${ACCUM:-4}"
WORKERS="${WORKERS:-4}"
EPOCAS="${EPOCAS:-2}"
LR="${LR:-1e-5}"
SAVE_STEPS="${SAVE_STEPS:-250}"
EXTRA_ARGS="${EXTRA_ARGS:-}"

export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export TOKENIZERS_PARALLELISM=false

# shellcheck disable=SC2086
"$PYTHON_BIN" "$ROOT/codigo/treinar_tapt_bert.py" \\
  --tokenizador "$ROOT/modelo_base" \\
  --modelo "$ROOT/modelo_base" \\
  --dataset "$ROOT/dataset" \\
  --cache-checkpoint "$ROOT/checkpoints/tapt_l40" \\
  --saida "$ROOT/saida/modelo_tapt_stj" \\
  --epocas "$EPOCAS" \\
  --batch "$BATCH" \\
  --accum "$ACCUM" \\
  --lr "$LR" \\
  --workers "$WORKERS" \\
  --save-steps "$SAVE_STEPS" \\
  --avaliar-inicio 8 \\
  --executar $EXTRA_ARGS "$@"
"""

    return {
        "conferir.sh": conferir_sh,
        "rodar_smoke_5060.sh": smoke_sh,
        "rodar_tapt_5060.sh": tapt_5060_sh,
        "rodar_tapt_l40.sh": tapt_l40_sh,
    }


def _readme_workspace() -> str:
    return """# Workspace TAPT BERT — STJ IRIS (`secoes.corpo`)

Pacote autônomo para adaptação TAPT MLM (2 épocas, `lr=1e-5`, lote efetivo 64,
`doc_sentences`, `cabeca_cauda`, WWM 15%) antes do fine-tuning do classificador.

## 1. Estrutura

- `codigo/`: `treinar_tapt_bert.py`, `smoke_tapt_5060.py`, `nucleo.py`
- `modelo_base/`: checkpoint pós-DAPT `modelo_stj` (`BertForMaskedLM`, `vocab=67.212`)
- `dataset/`: `receita_manifesto.json`, `buckets_treino/` (`47.538` janelas) e `buckets_validacao/` (`2.327` janelas)
- `scripts/`: `conferir.sh`, `rodar_smoke_5060.sh`, `rodar_tapt_5060.sh`, `rodar_tapt_l40.sh`
- `checkpoints/` e `saida/`: saídas e checkpoints retomáveis

## 2. Teste rápido (Smoke na RTX 5060)

```bash
bash scripts/conferir.sh
bash scripts/rodar_smoke_5060.sh
```

O smoke testa perfis crescentes (`8x8`, `4x16`, `2x32`, `1x64`, `2x32 adafactor`),
mede VRAM de pico e calcula o ETA real de 1 e 2 épocas sem gravar modelo final.
Se aprovar com folga (`>= 1,0 GiB` livre e ETA aceitável), o próprio relatório
imprime o comando `BATCH=... ACCUM=... OPTIM=... bash scripts/rodar_tapt_5060.sh`.

## 3. Envio e execução na L40 (48 GB — RunCrate / RunPod)

O pacote inteiro sem checkpoints pesa ~1,62 GiB.

### RunCrate
```bash
runcrate ssh tapt-l40 -- "mkdir -p /workspace"
runcrate cp -r resumo_experimentos/classificacao/workspace_tapt_l40 tapt-l40:/workspace/tapt
```

### RunPod / SSH TCP exposto
```bash
scp -P PORTA -i ~/.ssh/id_ed25519 -r \\
  resumo_experimentos/classificacao/workspace_tapt_l40 \\
  root@ENDERECO:/workspace/tapt
```

### Na máquina L40
```bash
cd /workspace/tapt
python3 -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
python3 -m pip install --upgrade "numpy>=1.26" "transformers>=4.36" safetensors matplotlib

bash scripts/conferir.sh
tmux new -s tapt
bash scripts/rodar_tapt_l40.sh
```

- Retomada automática: se o processo parar, rodar `bash scripts/rodar_tapt_l40.sh` retoma do último `checkpoint-*` em `checkpoints/tapt_l40/`.
- Saída final para o classificador: `/workspace/tapt/saida/modelo_tapt_stj/` (~1,43 GiB + curvas em `curvas_treino.png` e `relatorio_treino.md`).
"""


def montar_workspace(
    *,
    modelo_origem: Path,
    dataset_origem: Path,
    destino: Path,
    modo: str,
) -> dict[str, int]:
    validar_destino(destino)
    if not modelo_origem.is_dir():
        raise SystemExit(f"Modelo base não encontrado: {modelo_origem}")
    if not dataset_origem.is_dir():
        raise SystemExit(f"Dataset TAPT não encontrado: {dataset_origem}")
    if not NUCLEO_ORIGEM.is_file():
        raise SystemExit(f"nucleo.py não encontrado: {NUCLEO_ORIGEM}")

    for nome_arq in ARQUIVOS_MODELO:
        if not (modelo_origem / nome_arq).is_file():
            raise SystemExit(f"Arquivo obrigatório ausente no modelo_base: {modelo_origem / nome_arq}")
    if not (dataset_origem / "receita_manifesto.json").is_file():
        raise SystemExit(f"receita_manifesto.json ausente em {dataset_origem}")

    (destino / "codigo").mkdir(parents=True, exist_ok=True)
    (destino / "modelo_base").mkdir(parents=True, exist_ok=True)
    (destino / "dataset" / "buckets_treino").mkdir(parents=True, exist_ok=True)
    (destino / "dataset" / "buckets_validacao").mkdir(parents=True, exist_ok=True)
    (destino / "scripts").mkdir(parents=True, exist_ok=True)
    (destino / "checkpoints").mkdir(parents=True, exist_ok=True)
    (destino / "saida").mkdir(parents=True, exist_ok=True)

    # 1. Código Python autônomo (cópia pequena < 100 KiB)
    for src in (
        _AQUI / "treinar_tapt_bert.py",
        _AQUI / "smoke_tapt_5060.py",
        NUCLEO_ORIGEM,
    ):
        if not src.is_file():
            raise SystemExit(f"Script ausente: {src}")
        shutil.copy2(src, destino / "codigo" / src.name)

    # 2. Modelo base (hardlink por padrão)
    bytes_modelo = 0
    for nome_arq in ARQUIVOS_MODELO:
        src = modelo_origem / nome_arq
        materializar_arquivo(src, destino / "modelo_base" / nome_arq, modo)
        bytes_modelo += src.stat().st_size

    # 3. Dataset TAPT (apenas manifesto e buckets, sem profiling_tapt/indices)
    bytes_dataset = 0
    man_src = dataset_origem / "receita_manifesto.json"
    materializar_arquivo(man_src, destino / "dataset" / "receita_manifesto.json", modo)
    bytes_dataset += man_src.stat().st_size

    n_arquivos_buckets = 0
    for sub in ("buckets_treino", "buckets_validacao"):
        src_sub = dataset_origem / sub
        if not src_sub.is_dir():
            raise SystemExit(f"Subpasta obrigatória ausente no dataset: {src_sub}")
        for arq in sorted(src_sub.iterdir()):
            if not arq.is_file():
                continue
            materializar_arquivo(arq, destino / "dataset" / sub / arq.name, modo)
            bytes_dataset += arq.stat().st_size
            n_arquivos_buckets += 1

    # 4. Scripts bash + README
    for nome, conteudo in _scripts_conteudo().items():
        gravar_script(destino / "scripts" / nome, conteudo, executavel=True)
    gravar_script(destino / "README_WORKSPACE.md", _readme_workspace(), executavel=False)

    return {
        "arquivos_modelo": len(ARQUIVOS_MODELO),
        "arquivos_buckets": n_arquivos_buckets,
        "bytes_modelo": bytes_modelo,
        "bytes_dataset": bytes_dataset,
        "bytes_totais_transferencia": bytes_modelo + bytes_dataset,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Monta workspace autônomo TAPT BERT para RTX 5060 / L40."
    )
    parser.add_argument("--modelo-origem", type=Path, default=ORIGEM_MODELO_PADRAO)
    parser.add_argument("--dataset-origem", type=Path, default=ORIGEM_DATASET_PADRAO)
    parser.add_argument("--destino", type=Path, default=DESTINO_PADRAO)
    parser.add_argument(
        "--modo",
        choices=("hardlink", "symlink", "copia"),
        default="hardlink",
        help="hardlink não ocupa disco extra e preserva arquivos regulares para scp/runcrate.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    resumo = montar_workspace(
        modelo_origem=args.modelo_origem,
        dataset_origem=args.dataset_origem,
        destino=args.destino,
        modo=args.modo,
    )
    gib = resumo["bytes_totais_transferencia"] / (1024 ** 3)
    mib_ds = resumo["bytes_dataset"] / (1024 ** 2)
    mib_mod = resumo["bytes_modelo"] / (1024 ** 2)
    print(
        f"[workspace_tapt] Montado em {args.destino} (modo={args.modo})\n"
        f"  modelo_base: {resumo['arquivos_modelo']} arquivos ({mib_mod:.1f} MiB)\n"
        f"  dataset:     {resumo['arquivos_buckets']} arquivos de bucket + manifesto ({mib_ds:.1f} MiB)\n"
        f"  total para transferência (L40): {gib:.2f} GiB"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
