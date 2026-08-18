"""
Mini profiling sobre amostra_dataset (subpastas por tipo, ~200 docs/tipo).

Uso rápido:
  python -m processamento.mini_perfil_estrutura
  python -m processamento.mini_perfil_estrutura --n-por-tipo 30 --workers 4
  python -m processamento.mini_perfil_estrutura --full
  python -m processamento.mini_perfil_estrutura --listar-tipos
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Optional, Sequence

from processamento.cli_perfil_estrutura import rodar_profiling
from processamento.index_filenames import AMOSTRAS_DEFAULT, PROJETO_ROOT, listar_tipos

SAIDA_DEFAULT = PROJETO_ROOT / "corpus_processado" / "relatorios" / "mini"


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=(
            "Mini profiling estrutural em amostra_dataset "
            "(todos os tipos das subpastas)."
        )
    )
    p.add_argument(
        "--raiz",
        type=Path,
        default=AMOSTRAS_DEFAULT,
        help=f"Default: {AMOSTRAS_DEFAULT}",
    )
    p.add_argument(
        "--saida",
        type=Path,
        default=SAIDA_DEFAULT,
        help=f"Default: {SAIDA_DEFAULT}",
    )
    p.add_argument(
        "--n-por-tipo",
        type=int,
        default=20,
        help="Docs por tipo no modo sample (default 20)",
    )
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument(
        "--tipos",
        nargs="*",
        default=None,
        help="Subset de tipos; default = todos descobertos na amostra",
    )
    p.add_argument(
        "--full",
        action="store_true",
        help="Processa todos os arquivos da amostra (não só n-por-tipo)",
    )
    p.add_argument(
        "--listar-tipos",
        action="store_true",
        help="Lista tipos/contagens da amostra e sai",
    )
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    raiz = Path(args.raiz)
    if not raiz.is_dir():
        print(f"[mini] ERRO: amostra não encontrada: {raiz}", file=sys.stderr)
        return 2

    if args.listar_tipos:
        tipos = listar_tipos(raiz, layout="subpastas")
        print(f"[mini] {len(tipos)} tipos em {raiz}")
        for t, n in tipos:
            print(f"{n:6d}\t{t}")
        return 0

    tipos = args.tipos if args.tipos else None
    modo = "full" if args.full else "sample"
    print(
        f"[mini] raiz={raiz} modo={modo} n_por_tipo={args.n_por_tipo} "
        f"tipos={'TODOS' if tipos is None else tipos}",
        flush=True,
    )

    try:
        out = rodar_profiling(
            raiz,
            args.saida,
            modo=modo,
            tipos=tipos,
            n_por_tipo=args.n_por_tipo,
            seed=args.seed,
            workers=args.workers,
            checkpoint_name="fingerprints_mini.jsonl",
            layout="subpastas",
        )
    except Exception as exc:  # noqa: BLE001
        print(f"[mini] ERRO: {exc}", file=sys.stderr)
        return 1

    meta = out.get("meta") or {}
    print(
        f"[mini] ok tipos={meta.get('n_tipos')} "
        f"paths={meta.get('n_paths_selecionados')} "
        f"padroes={len(out.get('padroes') or [])}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
