"""
Gera pasta profiling_estrutura/ com fingerprints, templates XXXXX e cobertura.

Uso:
  python -m processamento.gerar_profiling_estrutura
  python -m processamento.gerar_profiling_estrutura --n-por-tipo 80 --seed 42
  python -m processamento.gerar_profiling_estrutura --full
"""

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

from processamento.cli_perfil_estrutura import rodar_profiling
from processamento.index_filenames import (
    AMOSTRAS_DEFAULT,
    PROJETO_ROOT,
    amostrar_por_tipo,
    contar_tipos,
    indexar_por_tipo,
    listar_tipos,
)
from processamento.template_estrutura import (
    LIMIAR_QUASE,
    LIMIAR_TIPO,
    LIMIAR_TIPO_CORE,
    LIMIAR_UNIVERSAL,
    MASK,
    agregar_cobertura,
    divergencias,
    escolher_representante,
    filtrar_tokens,
    resumo_diagnostico,
    salvar_cobertura_json,
    template_html_geral,
    tokens_documento,
)

SAIDA_DEFAULT = PROJETO_ROOT / "profiling_estrutura"


def _ts() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def _worker(path_str: str) -> Dict[str, Any]:
    return tokens_documento(path_str)


def _processar_tokens(
    paths: Sequence[Path],
    *,
    workers: int,
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    if workers <= 1:
        for i, p in enumerate(paths, 1):
            rows.append(tokens_documento(p))
            if i % 50 == 0 or i == len(paths):
                print(f"[templates] tokens {i}/{len(paths)}", flush=True)
        return rows

    with ProcessPoolExecutor(max_workers=workers) as pool:
        futs = {pool.submit(_worker, str(p)): p for p in paths}
        done = 0
        for fut in as_completed(futs):
            rows.append(fut.result())
            done += 1
            if done % 50 == 0 or done == len(paths):
                print(f"[templates] tokens {done}/{len(paths)}", flush=True)
    return rows


def _slug_tipo(tipo: str) -> str:
    return tipo.replace("/", "_").replace(" ", "_")


def gerar(
    raiz: Path,
    saida: Path,
    *,
    modo: str = "sample",
    n_por_tipo: int = 80,
    seed: int = 42,
    workers: int = 4,
    pular_profiling: bool = False,
) -> Dict[str, Any]:
    raiz = Path(raiz).resolve()
    saida = Path(saida).resolve()
    if not raiz.is_dir():
        raise NotADirectoryError(raiz)
    if saida == raiz or str(saida).startswith(str(raiz) + os.sep):
        raise ValueError("--saida não pode estar dentro de --raiz")

    saida.mkdir(parents=True, exist_ok=True)
    (saida / "por_tipo").mkdir(exist_ok=True)
    (saida / "stats").mkdir(exist_ok=True)
    (saida / "cobertura").mkdir(exist_ok=True)

    t0 = time.time()
    stamp = _ts()

    print(f"[gerar] indexando {raiz} ...", flush=True)
    index = indexar_por_tipo(raiz, layout="subpastas", recursivo=True)
    contagens = contar_tipos(index)
    tipos_efetivos = sorted(index.keys())
    print(f"[gerar] tipos={len(tipos_efetivos)} arquivos_indexados={sum(contagens.values())}", flush=True)

    if modo == "sample":
        paths = amostrar_por_tipo(index, n_por_tipo=n_por_tipo, seed=seed)
    else:
        paths = [p for t in tipos_efetivos for p in index.get(t, [])]

    print(
        f"[gerar] modo={modo} paths={len(paths)} n_por_tipo={n_por_tipo if modo=='sample' else 'ALL'} seed={seed}",
        flush=True,
    )

    # 1) Profiling fingerprints (SPEC)
    profiling_out: Dict[str, Any] = {}
    if not pular_profiling:
        print("[gerar] rodando profiling fingerprints → stats/", flush=True)
        profiling_out = rodar_profiling(
            raiz,
            saida / "stats",
            modo=modo,
            tipos=None,
            n_por_tipo=n_por_tipo,
            seed=seed,
            workers=workers,
            checkpoint_name=f"fingerprints_{stamp}.jsonl",
            layout="subpastas",
        )
    else:
        stats_dir = saida / "stats"
        cands = sorted(stats_dir.glob("profiling_estrutura_*.json")) if stats_dir.is_dir() else []
        if cands:
            profiling_out = json.loads(cands[-1].read_text(encoding="utf-8"))
            print(f"[gerar] reusando padrões de {cands[-1].name}", flush=True)

    # 2) Tokens / templates
    print("[gerar] extraindo tokens estruturais ...", flush=True)
    docs = _processar_tokens(paths, workers=workers)
    paths_by_str = {str(p): p for p in paths}

    # por tipo
    por_tipo_docs: Dict[str, List[Dict[str, Any]]] = {}
    for d in docs:
        tipo = "desconhecido"
        p = d.get("path") or ""
        # infer from path via index reverse is heavy; use parent folder / filename
        from processamento.index_filenames import inferir_tipo_path

        tipo = inferir_tipo_path(p)
        por_tipo_docs.setdefault(tipo, []).append(d)

    cov_global = agregar_cobertura(docs)
    salvar_cobertura_json(saida / "cobertura" / "cobertura_global.json", cov_global)

    # template geral (100% e quase)
    toks_univ = filtrar_tokens(cov_global, limiar=LIMIAR_UNIVERSAL)
    toks_quase = filtrar_tokens(cov_global, limiar=LIMIAR_QUASE)
    rep = escolher_representante(docs, paths_by_str)

    (saida / "template_geral.html").write_text(
        template_html_geral(
            toks_univ,
            rep,
            titulo="GERAL (interseção 100%)",
            criterio=(
                f"elementos com suporte == {LIMIAR_UNIVERSAL:.0%} nos "
                f"{cov_global['n_docs']} docs da amostra; valores variáveis → {MASK}"
            ),
        ),
        encoding="utf-8",
    )
    (saida / "template_geral_quase95.html").write_text(
        template_html_geral(
            toks_quase,
            rep,
            titulo="GERAL (quase-universal ≥95%)",
            criterio=(
                f"elementos com suporte ≥ {LIMIAR_QUASE:.0%} nos "
                f"{cov_global['n_docs']} docs; valores → {MASK}"
            ),
        ),
        encoding="utf-8",
    )

    # tokens lists
    (saida / "cobertura" / "tokens_universal_100.json").write_text(
        json.dumps(cov_global.get("tokens_universal") or [], ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (saida / "cobertura" / "tokens_quase_95.json").write_text(
        json.dumps(cov_global.get("tokens_quase") or [], ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    padroes = (profiling_out.get("padroes") or []) if profiling_out else []
    padroes_por_tipo: Dict[str, List[Dict[str, Any]]] = {}
    for p in padroes:
        padroes_por_tipo.setdefault(p.get("tipo") or "*", []).append(p)

    cov_tipos_meta: Dict[str, Dict[str, Any]] = {}
    diverg_all: Dict[str, List[Dict[str, Any]]] = {}

    for tipo in sorted(por_tipo_docs.keys(), key=lambda t: (-len(por_tipo_docs[t]), t)):
        docs_t = por_tipo_docs[tipo]
        cov_t = agregar_cobertura(docs_t)
        cov_tipos_meta[tipo] = cov_t
        slug = _slug_tipo(tipo)
        dest = saida / "por_tipo" / slug
        dest.mkdir(parents=True, exist_ok=True)

        salvar_cobertura_json(dest / "cobertura.json", cov_t)
        toks_core = filtrar_tokens(cov_t, limiar=LIMIAR_TIPO_CORE)
        rep_t = escolher_representante(docs_t, paths_by_str)

        (dest / "template.html").write_text(
            template_html_geral(
                toks_core,
                rep_t,
                titulo=f"TIPO={tipo} (core ≥{LIMIAR_TIPO_CORE:.0%})",
                criterio=(
                    f"elementos com suporte ≥ {LIMIAR_TIPO_CORE:.0%} entre "
                    f"{cov_t['n_docs']} docs do tipo; variáveis → {MASK}"
                ),
            ),
            encoding="utf-8",
        )
        (dest / "tokens_core.json").write_text(
            json.dumps(
                [r for r in (cov_t.get("tokens") or []) if r["suporte"] >= LIMIAR_TIPO_CORE],
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        (dest / "tokens_maioria.json").write_text(
            json.dumps(
                [r for r in (cov_t.get("tokens") or []) if r["suporte"] >= LIMIAR_TIPO][:200],
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )

        divs = divergencias(cov_global, cov_t)
        diverg_all[tipo] = divs
        (dest / "divergencias.json").write_text(
            json.dumps(divs, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        hashes = cov_t.get("shallow_sig_hash") or []
        pads = padroes_por_tipo.get(tipo) or []
        lines = [
            f"# {tipo}",
            "",
            f"- docs na amostra: **{cov_t['n_docs']}**",
            f"- erros: {cov_t['n_erros']}",
            f"- seletor: `{next(iter(cov_t.get('selector_teor') or {}), 'n/a')}`",
            f"- template: `template.html` (core ≥{LIMIAR_TIPO_CORE:.0%})",
            "",
            "## Cluster assinatura (top)",
        ]
        if not hashes:
            lines.append("_sem hash_")
        else:
            for h in hashes[:5]:
                lines.append(
                    f"- `{h['hash']}` suporte={h['suporte']:.0%} (n={h['count']})"
                )
        lines.extend(["", "## Padrões profiling (marcador/titulo/classe/assinatura)"])
        if not pads:
            lines.append("_nenhum acima dos limiares da SPEC_")
        else:
            for p in pads[:12]:
                ev = str(p.get("evidencia", ""))[:100]
                lines.append(
                    f"- `{p.get('kind')}`: `{ev}` "
                    f"(suporte {p.get('suporte', 0):.0%}, espec. {p.get('especificidade', 0):.2f})"
                )
        lines.extend(["", "## Discriminativos estruturais (HTML)"])
        top_div = divs[:8]
        if not top_div:
            lines.append(
                "_Tipo heterogêneo no HTML: poucos tokens acima do limiar discriminativo; "
                "usar marcadores textuais / clusters de assinatura._"
            )
        else:
            for d in top_div:
                lines.append(
                    f"- `{d['item']}` tipo={d['suporte_tipo']:.0%} "
                    f"global={d['suporte_global']:.0%} Δ={d['delta']:.2f}"
                )
        lines.append("")
        (dest / "README.md").write_text("\n".join(lines), encoding="utf-8")

    # RELATORIO.md
    diag = resumo_diagnostico(cov_global, cov_tipos_meta, padroes)
    # enriquecer com divergências top
    extra = ["## Achados discriminativos por tipo (top)", ""]
    for tipo, divs in sorted(diverg_all.items(), key=lambda kv: -len(por_tipo_docs.get(kv[0], [])))[:20]:
        if not divs:
            continue
        extra.append(f"### {tipo}")
        for d in divs[:5]:
            extra.append(
                f"- `{d['item']}` (tipo {d['suporte_tipo']:.0%} / global {d['suporte_global']:.0%})"
            )
        extra.append("")
    relatorio = _montar_relatorio(
        stamp=stamp,
        raiz=raiz,
        saida=saida,
        modo=modo,
        n_por_tipo=n_por_tipo,
        seed=seed,
        contagens=contagens,
        n_paths=len(paths),
        cov_global=cov_global,
        n_tipos=len(tipos_efetivos),
        elapsed=round(time.time() - t0, 2),
        diagnostico=diag + "\n".join(extra),
        toks_univ=toks_univ,
        toks_quase=toks_quase,
    )
    (saida / "RELATORIO.md").write_text(relatorio, encoding="utf-8")
    (saida / "README.md").write_text(
        _montar_readme(n_tipos=len(tipos_efetivos), n_paths=len(paths), modo=modo),
        encoding="utf-8",
    )

    meta = {
        "timestamp_utc": stamp,
        "raiz": str(raiz),
        "saida": str(saida),
        "modo": modo,
        "n_por_tipo": n_por_tipo if modo == "sample" else None,
        "seed": seed if modo == "sample" else None,
        "n_tipos": len(tipos_efetivos),
        "n_paths": len(paths),
        "contagens_index": contagens,
        "n_tokens_universal": len(toks_univ),
        "n_tokens_quase95": len(toks_quase),
        "elapsed_s": round(time.time() - t0, 2),
        "limiares": {
            "universal": LIMIAR_UNIVERSAL,
            "quase": LIMIAR_QUASE,
            "tipo_core": LIMIAR_TIPO_CORE,
            "tipo_maioria": LIMIAR_TIPO,
            "mask": MASK,
        },
    }
    (saida / "meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (saida / "cobertura" / "divergencias_por_tipo.json").write_text(
        json.dumps(diverg_all, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print(
        f"[gerar] OK → {saida} tipos={len(tipos_efetivos)} docs={len(paths)} "
        f"univ={len(toks_univ)} quase95={len(toks_quase)} elapsed={meta['elapsed_s']}s",
        flush=True,
    )
    return meta


def _montar_readme(*, n_tipos: int, n_paths: int, modo: str) -> str:
    return f"""# profiling_estrutura

Análises estruturais dos HTML PJe em `amostra_dataset/`.

- Tipos: **{n_tipos}**
- Documentos na corrida: **{n_paths}** (modo `{modo}`)
- Máscara de valores variáveis: `{MASK}`

## Layout

```
profiling_estrutura/
  README.md
  RELATORIO.md              # critério + Diagnóstico→Segmentação
  meta.json
  template_geral.html       # interseção 100%
  template_geral_quase95.html
  cobertura/                # tokens / suporte
  stats/                    # fingerprints + profiling SPEC
  por_tipo/<TIPO>/
    template.html
    cobertura.json
    tokens_core.json
    divergencias.json
    README.md
```

Ver `RELATORIO.md` para critérios de “elemento compartilhado”.

Reexecução:

```bash
python -m processamento.gerar_profiling_estrutura --n-por-tipo 80 --seed 42
```
"""


def _montar_relatorio(
    *,
    stamp: str,
    raiz: Path,
    saida: Path,
    modo: str,
    n_por_tipo: int,
    seed: int,
    contagens: Dict[str, int],
    n_paths: int,
    cov_global: Dict[str, Any],
    n_tipos: int,
    elapsed: float,
    diagnostico: str,
    toks_univ: Sequence[str],
    toks_quase: Sequence[str],
) -> str:
    lines = [
        "# RELATÓRIO — Profiling estrutural (`profiling_estrutura`)",
        "",
        f"- Gerado (UTC): `{stamp}`",
        f"- Raiz: `{raiz}`",
        f"- Saída: `{saida}`",
        f"- Modo: `{modo}` · n_por_tipo={n_por_tipo if modo=='sample' else 'ALL'} · seed={seed}",
        f"- Tipos indexados: **{n_tipos}** · arquivos no índice: **{sum(contagens.values())}**",
        f"- Documentos analisados nesta corrida: **{n_paths}**",
        f"- Erros: **{cov_global.get('n_erros', 0)}**",
        f"- Tempo: **{elapsed}s**",
        "",
        "## Critério de “elemento compartilhado”",
        "",
        "| Escopo | Limiar | Significado | Artefato |",
        "|---|---:|---|---|",
        f"| Template geral (estrito) | **{LIMIAR_UNIVERSAL:.0%}** | presente em **todos** os docs da amostra | `template_geral.html` |",
        f"| Template geral (quase) | **{LIMIAR_QUASE:.0%}** | grande maioria | `template_geral_quase95.html` |",
        f"| Template por tipo (core) | **{LIMIAR_TIPO_CORE:.0%}** | estável dentro do tipo | `por_tipo/<TIPO>/template.html` |",
        f"| Maioria por tipo | **{LIMIAR_TIPO:.0%}** | lista auxiliar | `tokens_maioria.json` |",
        "",
        f"Valores que **variam** (Base64, CNJ, IDs `j_id*`, hashes, timestamps, UUIDs, "
        f"textos longos de teor, `data-polo` / `data-mostrar`, ViewState, etc.) são "
        f"substituídos por `{MASK}` no skeleton.",
        "",
        "Um **token** é uma unidade estrutural (`el:tag#id.classes@attr`, `class:`, "
        "`tag:`, `selector:`, `ui:`, `attr:`). Cobertura = fração de documentos em que "
        "o token aparece ≥1 vez.",
        "",
        "## Contagens por tipo (índice completo da raiz)",
        "",
        "| n | tipo |",
        "|---:|---|",
    ]
    for tipo, n in sorted(contagens.items(), key=lambda kv: (-kv[1], kv[0])):
        lines.append(f"| {n} | {tipo} |")
    lines.append("")
    lines.append("## Tokens universais (100%) — amostra desta corrida")
    lines.append("")
    for t in toks_univ:
        if t.startswith(("selector:", "ui:", "attr:", "class:folha", "el:div")):
            lines.append(f"- `{t}`")
    lines.append("")
    lines.append(f"Total tokens a {LIMIAR_UNIVERSAL:.0%}: **{len(toks_univ)}** · "
                 f"a {LIMIAR_QUASE:.0%}: **{len(toks_quase)}**")
    lines.append("")
    lines.append(diagnostico)
    lines.append("")
    lines.append("## Ligação com SPECs")
    lines.append("")
    lines.append("- Extração: seletor `div.folha` → `SPEC-extracao-texto`")
    lines.append("- Segmentação: marcadores/assinaturas por tipo → `SPEC-segmentacao`")
    lines.append("- Fingerprints agregados: `stats/profiling_estrutura_*.md`")
    lines.append("")
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Gera profiling_estrutura/ (templates XXXXX + cobertura + stats)."
    )
    p.add_argument("--raiz", type=Path, default=AMOSTRAS_DEFAULT)
    p.add_argument("--saida", type=Path, default=SAIDA_DEFAULT)
    p.add_argument("--n-por-tipo", type=int, default=80)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--full", action="store_true", help="Todos os arquivos da amostra")
    p.add_argument(
        "--pular-profiling",
        action="store_true",
        help="Só templates/cobertura (sem fingerprints SPEC)",
    )
    p.add_argument("--listar-tipos", action="store_true")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    if args.listar_tipos:
        tipos = listar_tipos(args.raiz, layout="subpastas")
        print(f"[gerar] {len(tipos)} tipos")
        for t, n in tipos:
            print(f"{n:6d}\t{t}")
        return 0
    try:
        gerar(
            args.raiz,
            args.saida,
            modo="full" if args.full else "sample",
            n_por_tipo=args.n_por_tipo,
            seed=args.seed,
            workers=args.workers,
            pular_profiling=args.pular_profiling,
        )
    except Exception as exc:  # noqa: BLE001
        print(f"[gerar] ERRO: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
