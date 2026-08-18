"""CLI de profiling estrutural HTML PJe (amostra ou full com checkpoint)."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from processamento.index_filenames import (
    AMOSTRAS_DEFAULT,
    amostrar_por_tipo,
    contar_tipos,
    detectar_layout,
    filtrar_pendentes,
    indexar_por_tipo,
    carregar_paths_checkpoint,
)
from processamento.perfil_estrutura import (
    agregar_por_tipo,
    descobrir_padroes,
    fingerprint_documento,
    relatorio_markdown,
)


def _ts() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def _fingerprint_worker(path_str: str) -> Dict[str, Any]:
    return fingerprint_documento(path_str)


def _append_jsonl(path: Path, rows: Sequence[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    if not path.is_file():
        return rows
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return rows


def _processar_paths(
    paths: Sequence[Path],
    *,
    checkpoint: Path,
    workers: int,
    batch_flush: int = 32,
) -> List[Dict[str, Any]]:
    done = carregar_paths_checkpoint(checkpoint)
    pendentes = filtrar_pendentes(paths, done)
    print(
        f"[profiling] já feitos={len(done)} pendentes={len(pendentes)} workers={workers}",
        flush=True,
    )

    if not pendentes:
        return _load_jsonl(checkpoint)

    if workers <= 1:
        buf: List[Dict[str, Any]] = []
        for i, p in enumerate(pendentes, 1):
            fp = fingerprint_documento(p)
            buf.append(fp)
            if len(buf) >= batch_flush:
                _append_jsonl(checkpoint, buf)
                buf.clear()
            if i % 25 == 0 or i == len(pendentes):
                print(f"[profiling] progresso {i}/{len(pendentes)}", flush=True)
        if buf:
            _append_jsonl(checkpoint, buf)
    else:
        buf: List[Dict[str, Any]] = []
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futs = {pool.submit(_fingerprint_worker, str(p)): p for p in pendentes}
            done_n = 0
            for fut in as_completed(futs):
                fp = fut.result()
                buf.append(fp)
                done_n += 1
                if len(buf) >= batch_flush:
                    _append_jsonl(checkpoint, buf)
                    buf.clear()
                if done_n % 25 == 0 or done_n == len(pendentes):
                    print(f"[profiling] progresso {done_n}/{len(pendentes)}", flush=True)
            if buf:
                _append_jsonl(checkpoint, buf)

    return _load_jsonl(checkpoint)


def rodar_profiling(
    raiz: Path,
    saida: Path,
    *,
    modo: str = "sample",
    tipos: Optional[Sequence[str]] = None,
    n_por_tipo: int = 80,
    seed: int = 42,
    workers: Optional[int] = None,
    checkpoint_name: str = "fingerprints.jsonl",
    layout: str = "auto",
    recursivo: Optional[bool] = None,
) -> Dict[str, Any]:
    raiz = Path(raiz).resolve()
    saida = Path(saida).resolve()
    if not raiz.is_dir():
        raise NotADirectoryError(f"--raiz inválido: {raiz}")
    if saida == raiz or str(saida).startswith(str(raiz) + os.sep):
        raise ValueError("--saida não pode estar dentro de --raiz")

    saida.mkdir(parents=True, exist_ok=True)
    if workers is None:
        workers = min(8, os.cpu_count() or 2)

    layout_efetivo = detectar_layout(raiz) if layout == "auto" else layout
    if recursivo is None:
        recursivo = layout_efetivo == "subpastas"

    t0 = time.time()
    print(
        f"[profiling] indexando {raiz} layout={layout_efetivo} recursivo={recursivo} ...",
        flush=True,
    )
    index = indexar_por_tipo(
        raiz, tipos=tipos, recursivo=recursivo, layout=layout_efetivo
    )
    contagens = contar_tipos(index)
    tipos_efetivos = list(tipos) if tipos else sorted(index.keys())
    print(
        f"[profiling] tipos={len(contagens)} indexados: "
        f"{dict(list(contagens.items())[:12])}{'...' if len(contagens) > 12 else ''}",
        flush=True,
    )

    if modo == "sample":
        paths = amostrar_por_tipo(
            index, n_por_tipo=n_por_tipo, seed=seed, tipos=tipos_efetivos
        )
    elif modo == "full":
        paths = [p for t in tipos_efetivos for p in index.get(t, [])]
    else:
        raise ValueError(f"modo inválido: {modo}")

    stamp = _ts()
    checkpoint = saida / checkpoint_name
    if modo == "sample" and checkpoint_name == "fingerprints.jsonl":
        checkpoint = saida / f"fingerprints_sample_{stamp}.jsonl"

    fps = _processar_paths(paths, checkpoint=checkpoint, workers=workers)

    if modo == "sample":
        wanted = {str(p) for p in paths}
        fps_use = [f for f in fps if f.get("path") in wanted]
        if not fps_use:
            fps_use = fps
    else:
        fps_use = fps

    agregado = agregar_por_tipo(fps_use)
    padroes = descobrir_padroes(agregado)

    meta = {
        "raiz": str(raiz),
        "saida": str(saida),
        "modo": modo,
        "layout": layout_efetivo,
        "recursivo": recursivo,
        "tipos": tipos_efetivos,
        "n_tipos": len(tipos_efetivos),
        "n_por_tipo": n_por_tipo if modo == "sample" else None,
        "seed": seed if modo == "sample" else None,
        "workers": workers,
        "checkpoint": str(checkpoint),
        "n_paths_selecionados": len(paths),
        "contagens_index": contagens,
        "elapsed_s": round(time.time() - t0, 2),
        "timestamp_utc": stamp,
    }

    out_json = {
        "meta": meta,
        "agregado": agregado,
        "padroes": padroes,
    }
    json_path = saida / f"profiling_estrutura_{stamp}.json"
    md_path = saida / f"profiling_estrutura_{stamp}.md"
    json_path.write_text(
        json.dumps(out_json, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    md_path.write_text(
        relatorio_markdown(agregado, padroes, meta=meta),
        encoding="utf-8",
    )

    print(f"[profiling] JSON → {json_path}", flush=True)
    print(f"[profiling] MD   → {md_path}", flush=True)
    print(
        f"[profiling] padrões={len(padroes)} tipos={len(tipos_efetivos)} "
        f"elapsed={meta['elapsed_s']}s",
        flush=True,
    )
    return out_json


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Profiling/discovery estrutural de HTML PJe por tipo de peça.",
    )
    p.add_argument(
        "--raiz",
        type=Path,
        default=None,
        help=f"Pasta com HTML (default: {AMOSTRAS_DEFAULT} se existir)",
    )
    p.add_argument("--saida", required=True, type=Path, help="Pasta de relatórios")
    p.add_argument(
        "--modo",
        choices=("sample", "full"),
        default="sample",
        help="sample=amostra estratificada; full=todos com checkpoint",
    )
    p.add_argument(
        "--tipos",
        nargs="*",
        default=None,
        help="Tipos a incluir. Default: TODOS os tipos encontrados no --raiz",
    )
    p.add_argument("--n-por-tipo", type=int, default=80)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--workers",
        type=int,
        default=None,
        help="ProcessPool size (default min(8, cpu))",
    )
    p.add_argument(
        "--checkpoint",
        default="fingerprints.jsonl",
        help="Nome do JSONL de fingerprints em --saida",
    )
    p.add_argument(
        "--layout",
        choices=("auto", "plano", "subpastas"),
        default="auto",
        help="plano=txt na raiz; subpastas=amostra_dataset; auto=detecta",
    )
    p.add_argument(
        "--recursivo",
        action="store_true",
        help="Força walk em subpastas (implícito em layout=subpastas)",
    )
    p.add_argument(
        "--listar-tipos",
        action="store_true",
        help="Só lista tipos/contagens do --raiz e sai",
    )
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)

    raiz = args.raiz
    if raiz is None:
        if AMOSTRAS_DEFAULT.is_dir():
            raiz = AMOSTRAS_DEFAULT
            print(f"[profiling] --raiz omitido; usando {raiz}", flush=True)
        else:
            print(
                "[profiling] ERRO: informe --raiz (amostra_dataset não encontrada)",
                file=sys.stderr,
            )
            return 2

    if args.listar_tipos:
        from processamento.index_filenames import listar_tipos

        tipos = listar_tipos(raiz, layout=args.layout)
        print(f"[profiling] {len(tipos)} tipos em {raiz}")
        for t, n in tipos:
            print(f"{n:6d}\t{t}")
        return 0

    tipos = args.tipos  # None => todos os tipos indexados
    if tipos is not None and len(tipos) == 0:
        tipos = None

    try:
        rodar_profiling(
            raiz,
            args.saida,
            modo=args.modo,
            tipos=tipos,
            n_por_tipo=args.n_por_tipo,
            seed=args.seed,
            workers=args.workers,
            checkpoint_name=args.checkpoint,
            layout=args.layout,
            recursivo=True if args.recursivo else None,
        )
    except Exception as exc:  # noqa: BLE001
        print(f"[profiling] ERRO: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
