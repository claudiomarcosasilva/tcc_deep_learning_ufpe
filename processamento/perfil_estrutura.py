"""Fingerprint estrutural e discovery de padrões por tipo de peça HTML PJe."""

from __future__ import annotations

import hashlib
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from bs4 import BeautifulSoup

from processamento.index_filenames import inferir_tipo_path

MARCADORES_DEFAULT = (
    "Vistos",
    "DECIDO",
    "Decido",
    "INTIME-SE",
    "Intime-se",
    "Int.",
    "Publique-se",
    "Cumpra-se",
    "CERTIFICO",
    "Certifico",
    "ACORDAM",
    "Relatório",
    "FUNDAMENTO",
    "DISPOSITIVO",
    "Homologo",
    "Defiro",
    "Indefiro",
)

TITULO_ESPACADO_RE = re.compile(
    r"\b(?:[A-ZÀ-Ü]\s+){3,}[A-ZÀ-Ü]\b",
    re.UNICODE,
)
BASE64_RE = re.compile(r"data:[a-z]+/[a-z0-9.+-]+;base64,", re.I)
UI_TAIL_MARKERS = (
    "ID do documento:",
    "Imprimir",
    "Gerar PDF",
)

TAG_SIG_KEEP = ("p", "div", "table", "h1", "h2", "h3", "ol", "ul", "li")


def carregar_documento_bruto(path: Path | str) -> str:
    path = Path(path)
    raw = path.read_bytes()
    for enc in ("utf-8", "utf-8-sig", "latin-1", "cp1252"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


def _make_soup(html: str) -> BeautifulSoup:
    try:
        return BeautifulSoup(html, "lxml")
    except Exception:
        return BeautifulSoup(html, "html.parser")


def _isolat_teor(soup: BeautifulSoup) -> Tuple[Any, str]:
    folha = soup.select_one("div.folha")
    if folha is not None:
        return folha, "div.folha"
    jid = soup.select_one("#j_id26")
    if jid is not None:
        return jid, "#j_id26"
    if soup.body is not None:
        return soup.body, "body"
    return soup, "none"


def _depth_max(node) -> Optional[int]:
    if node is None or not getattr(node, "name", None):
        return None
    max_d = 0

    def walk(n, d: int) -> None:
        nonlocal max_d
        if d > max_d:
            max_d = d
        for ch in getattr(n, "children", []):
            if getattr(ch, "name", None):
                walk(ch, d + 1)

    walk(node, 0)
    return max_d


def _shallow_sig(folha, max_depth: int = 3, max_items: int = 60) -> List[str]:
    sig: List[str] = []
    for el in folha.find_all(TAG_SIG_KEEP, recursive=True):
        depth = 0
        cur = el
        while cur is not None and cur is not folha:
            cur = cur.parent
            depth += 1
            if depth > max_depth + 5:
                break
        if depth > max_depth:
            continue
        cls = tuple((el.get("class") or [])[:2])
        token = f"{el.name}:{','.join(cls) if cls else '-'}"
        sig.append(token)
        if len(sig) >= max_items:
            break
    return sig


def _normalizar_sig(sig: Sequence[str]) -> str:
    if not sig:
        return ""
    parts: List[str] = []
    prev = sig[0]
    run = 1
    for tok in sig[1:]:
        if tok == prev:
            run += 1
        else:
            parts.append(prev if run == 1 else f"{prev}*{run}")
            prev = tok
            run = 1
    parts.append(prev if run == 1 else f"{prev}*{run}")
    return "|".join(parts)


def _hash_sig(norm: str) -> str:
    if not norm:
        return "empty"
    return hashlib.sha1(norm.encode("utf-8")).hexdigest()[:12]


def _titulo_espacado(texto: str) -> Optional[str]:
    m = TITULO_ESPACADO_RE.search(texto)
    if not m:
        return None
    return re.sub(r"\s+", " ", m.group(0)).strip()


def _marcadores_presentes(texto: str, marcadores: Sequence[str]) -> List[str]:
    low = texto.lower()
    found: List[str] = []
    for m in marcadores:
        if m.lower() in low:
            found.append(m)
    return found


def _cortar_cauda_ui(texto: str) -> str:
    cut = len(texto)
    for marker in UI_TAIL_MARKERS:
        idx = texto.find(marker)
        if idx != -1:
            cut = min(cut, idx)
    return texto[:cut]


def fingerprint_documento(
    path: Path | str,
    *,
    marcadores: Sequence[str] = MARCADORES_DEFAULT,
) -> Dict[str, Any]:
    path = Path(path)
    fp: Dict[str, Any] = {
        "path": str(path),
        "tipo_filename": inferir_tipo_path(path),
        "size_bytes": 0,
        "has_html": False,
        "has_base64": False,
        "selector_teor": "none",
        "tag_counts": {},
        "class_counts": {},
        "n_p": 0,
        "n_br": 0,
        "n_table": 0,
        "depth_max": None,
        "shallow_sig": [],
        "shallow_sig_norm": "",
        "shallow_sig_hash": "empty",
        "titulo_espacado": None,
        "marcadores": [],
        "n_chars_teor": 0,
        "razao_teor_html": 0.0,
        "avg_para_len": 0.0,
        "erro": None,
    }
    try:
        fp["size_bytes"] = path.stat().st_size
        html = carregar_documento_bruto(path)
    except Exception as exc:  # noqa: BLE001
        fp["erro"] = f"read:{exc}"
        return fp

    head = html[:2000].lower()
    fp["has_html"] = "<html" in head or "<!doctype" in head
    fp["has_base64"] = bool(BASE64_RE.search(html))

    try:
        soup = _make_soup(html)
        for noise in soup(["script", "style"]):
            noise.decompose()
        teor, selector = _isolat_teor(soup)
        fp["selector_teor"] = selector

        tag_counts = Counter(t.name for t in teor.find_all(True))
        class_counts: Counter = Counter()
        for t in teor.find_all(True):
            for c in t.get("class") or []:
                class_counts[c] += 1

        fp["tag_counts"] = dict(tag_counts.most_common(40))
        fp["class_counts"] = dict(class_counts.most_common(40))
        fp["n_p"] = tag_counts.get("p", 0)
        fp["n_br"] = tag_counts.get("br", 0)
        fp["n_table"] = tag_counts.get("table", 0)
        fp["depth_max"] = _depth_max(teor)

        sig = _shallow_sig(teor)
        norm = _normalizar_sig(sig)
        fp["shallow_sig"] = sig
        fp["shallow_sig_norm"] = norm
        fp["shallow_sig_hash"] = _hash_sig(norm)

        texto = teor.get_text("\n", strip=True)
        texto_util = _cortar_cauda_ui(texto)
        fp["titulo_espacado"] = _titulo_espacado(texto_util)
        fp["marcadores"] = _marcadores_presentes(texto_util, marcadores)

        paras = [re.sub(r"\s+", " ", ln.strip()) for ln in texto_util.split("\n") if ln.strip()]
        fp["n_chars_teor"] = len(texto_util)
        fp["razao_teor_html"] = (len(texto_util) / len(html)) if html else 0.0
        fp["avg_para_len"] = (
            round(sum(map(len, paras)) / len(paras), 2) if paras else 0.0
        )
    except Exception as exc:  # noqa: BLE001
        fp["erro"] = f"parse:{exc}"
    return fp


def _quantis(valores: List[float]) -> Dict[str, float]:
    if not valores:
        return {"p50": 0.0, "p90": 0.0, "p99": 0.0, "mean": 0.0}
    xs = sorted(valores)
    n = len(xs)

    def q(p: float) -> float:
        idx = min(n - 1, max(0, int(round((p / 100.0) * (n - 1)))))
        return float(xs[idx])

    return {
        "p50": q(50),
        "p90": q(90),
        "p99": q(99),
        "mean": round(sum(xs) / n, 2),
    }


def agregar_por_tipo(fingerprints: Iterable[Dict[str, Any]]) -> Dict[str, Any]:
    por_tipo: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    total = 0
    erros = 0
    for fp in fingerprints:
        total += 1
        if fp.get("erro"):
            erros += 1
        por_tipo[fp.get("tipo_filename") or "desconhecido"].append(fp)

    tipos_out: Dict[str, Any] = {}
    for tipo, fps in sorted(por_tipo.items(), key=lambda kv: (-len(kv[1]), kv[0])):
        n = len(fps)
        sel = Counter(f.get("selector_teor") for f in fps)
        hashes = Counter(f.get("shallow_sig_hash") for f in fps)
        titulos = Counter(f.get("titulo_espacado") for f in fps if f.get("titulo_espacado"))
        marc_c: Counter = Counter()
        class_doc: Counter = Counter()
        tag_sum: Counter = Counter()
        for f in fps:
            for m in f.get("marcadores") or []:
                marc_c[m] += 1
            for c, cnt in (f.get("class_counts") or {}).items():
                if cnt:
                    class_doc[c] += 1
            for t, cnt in (f.get("tag_counts") or {}).items():
                tag_sum[t] += cnt

        tipos_out[tipo] = {
            "n": n,
            "fracao_base64": round(sum(1 for f in fps if f.get("has_base64")) / n, 4),
            "fracao_html": round(sum(1 for f in fps if f.get("has_html")) / n, 4),
            "selector_teor": {
                k: {"count": v, "suporte": round(v / n, 4)} for k, v in sel.most_common()
            },
            "top_shallow_sig_hash": [
                {
                    "hash": h,
                    "count": c,
                    "suporte": round(c / n, 4),
                    "exemplo_norm": next(
                        (
                            f.get("shallow_sig_norm")
                            for f in fps
                            if f.get("shallow_sig_hash") == h
                        ),
                        "",
                    ),
                }
                for h, c in hashes.most_common(10)
            ],
            "titulos_espacados": [
                {"titulo": t, "count": c, "suporte": round(c / n, 4)}
                for t, c in titulos.most_common(15)
            ],
            "marcadores": [
                {"marcador": m, "count": c, "suporte": round(c / n, 4)}
                for m, c in marc_c.most_common(30)
            ],
            "classes_doc_freq": [
                {"classe": c, "docs": d, "suporte": round(d / n, 4)}
                for c, d in class_doc.most_common(25)
            ],
            "tags_media": {
                t: round(s / n, 2) for t, s in tag_sum.most_common(20)
            },
            "quantis_n_chars_teor": _quantis([float(f.get("n_chars_teor") or 0) for f in fps]),
            "quantis_n_p": _quantis([float(f.get("n_p") or 0) for f in fps]),
            "quantis_depth_max": _quantis(
                [float(f["depth_max"]) for f in fps if f.get("depth_max") is not None]
            ),
        }

    # seletor global
    all_fps = [f for fps in por_tipo.values() for f in fps]
    n_all = len(all_fps) or 1
    sel_global = Counter(f.get("selector_teor") for f in all_fps)

    return {
        "n_fingerprints": total,
        "n_erros": erros,
        "selector_teor_global": {
            k: {"count": v, "suporte": round(v / n_all, 4)} for k, v in sel_global.most_common()
        },
        "tipos": tipos_out,
    }


def descobrir_padroes(agregado: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Regras v1 de discovery (suporte × especificidade)."""
    padroes: List[Dict[str, Any]] = []
    tipos = agregado.get("tipos") or {}
    if not tipos:
        return padroes

    sel_g = agregado.get("selector_teor_global") or {}
    folha = sel_g.get("div.folha") or {}
    if folha.get("suporte", 0) >= 0.95:
        padroes.append(
            {
                "tipo": "*",
                "kind": "selector",
                "evidencia": "div.folha",
                "suporte": folha["suporte"],
                "especificidade": 1.0,
                "uso_sugerido": "extracao",
            }
        )

    # suporte de feature por tipo
    def _suportes_marcador(marcador: str) -> Dict[str, float]:
        return {
            t: next(
                (m["suporte"] for m in info.get("marcadores", []) if m["marcador"] == marcador),
                0.0,
            )
            for t, info in tipos.items()
        }

    def _suportes_classe(classe: str) -> Dict[str, float]:
        return {
            t: next(
                (c["suporte"] for c in info.get("classes_doc_freq", []) if c["classe"] == classe),
                0.0,
            )
            for t, info in tipos.items()
        }

    def _suportes_titulo(titulo: str) -> Dict[str, float]:
        return {
            t: next(
                (x["suporte"] for x in info.get("titulos_espacados", []) if x["titulo"] == titulo),
                0.0,
            )
            for t, info in tipos.items()
        }

    def _add_discriminativo(
        tipo: str,
        kind: str,
        evidencia: str,
        suporte: float,
        outros: Dict[str, float],
        uso: str,
    ) -> None:
        max_outros = max((v for k, v in outros.items() if k != tipo), default=0.0)
        if suporte >= 0.60 and max_outros <= 0.20:
            padroes.append(
                {
                    "tipo": tipo,
                    "kind": kind,
                    "evidencia": evidencia,
                    "suporte": suporte,
                    "especificidade": round(1.0 - max_outros, 4),
                    "uso_sugerido": uso,
                }
            )

    # marcadores: âncora (>=30%) e discriminativo
    vistos_marc: set = set()
    for tipo, info in tipos.items():
        for m in info.get("marcadores", []):
            nome = m["marcador"]
            suporte = m["suporte"]
            if suporte >= 0.30:
                key = (tipo, nome)
                if key not in vistos_marc:
                    vistos_marc.add(key)
                    padroes.append(
                        {
                            "tipo": tipo,
                            "kind": "marcador",
                            "evidencia": nome,
                            "suporte": suporte,
                            "especificidade": round(
                                1.0
                                - max(
                                    (
                                        _suportes_marcador(nome)[t]
                                        for t in tipos
                                        if t != tipo
                                    ),
                                    default=0.0,
                                ),
                                4,
                            ),
                            "uso_sugerido": "segmentacao",
                        }
                    )
            outros = _suportes_marcador(nome)
            _add_discriminativo(
                tipo, "marcador", nome, suporte, outros, "segmentacao"
            )

    # títulos espaçados discriminativos
    for tipo, info in tipos.items():
        for titem in info.get("titulos_espacados", []):
            titulo = titem["titulo"]
            _add_discriminativo(
                tipo,
                "titulo",
                titulo,
                titem["suporte"],
                _suportes_titulo(titulo),
                "inventario",
            )

    # classes discriminativas (ignorar shell comum)
    shell_skip = {
        "folha",
        "container-fluid",
        "content",
        "impresso",
        "scroll-y",
        "btn",
        "btn-default",
        "btn-sm",
        "component",
        "user",
        "text-center",
        "bold-smaller",
    }
    for tipo, info in tipos.items():
        for citem in info.get("classes_doc_freq", []):
            classe = citem["classe"]
            if classe in shell_skip:
                continue
            _add_discriminativo(
                tipo,
                "classe",
                classe,
                citem["suporte"],
                _suportes_classe(classe),
                "extracao",
            )

    # clusters de assinatura
    for tipo, info in tipos.items():
        for hitem in info.get("top_shallow_sig_hash", []):
            if hitem["suporte"] >= 0.15 and hitem["hash"] != "empty":
                padroes.append(
                    {
                        "tipo": tipo,
                        "kind": "assinatura",
                        "evidencia": f"{hitem['hash']} :: {hitem.get('exemplo_norm', '')[:120]}",
                        "suporte": hitem["suporte"],
                        "especificidade": 0.0,
                        "uso_sugerido": "segmentacao",
                    }
                )

    # dedup aproximado
    uniq: List[Dict[str, Any]] = []
    seen: set = set()
    for p in padroes:
        key = (p["tipo"], p["kind"], p["evidencia"])
        if key in seen:
            continue
        seen.add(key)
        uniq.append(p)

    uniq.sort(key=lambda p: (-p.get("especificidade", 0), -p.get("suporte", 0), p["tipo"]))
    return uniq


def relatorio_markdown(
    agregado: Dict[str, Any],
    padroes: Sequence[Dict[str, Any]],
    *,
    meta: Optional[Dict[str, Any]] = None,
) -> str:
    lines: List[str] = []
    lines.append("# Profiling estrutural — HTML PJe")
    lines.append("")
    if meta:
        lines.append("## Meta")
        for k, v in meta.items():
            lines.append(f"- **{k}**: `{v}`")
        lines.append("")

    lines.append("## Visão geral")
    lines.append(f"- Fingerprints: **{agregado.get('n_fingerprints', 0)}**")
    lines.append(f"- Erros: **{agregado.get('n_erros', 0)}**")
    lines.append("")
    lines.append("### Seletor de teor (global)")
    for sel, info in (agregado.get("selector_teor_global") or {}).items():
        lines.append(f"- `{sel}`: {info['count']} ({info['suporte']:.1%})")
    lines.append("")

    rec = next((p for p in padroes if p["kind"] == "selector"), None)
    if rec:
        lines.append(
            f"**Seletor recomendado para extração:** `{rec['evidencia']}` "
            f"(suporte {rec['suporte']:.1%})"
        )
        lines.append("")

    lines.append("## Padrões descobertos")
    if not padroes:
        lines.append("_Nenhum padrão acima dos limiares._")
    else:
        lines.append("| tipo | kind | evidencia | suporte | espec. | uso |")
        lines.append("|---|---|---|---:|---:|---|")
        for p in padroes:
            ev = str(p["evidencia"]).replace("|", "\\|")
            if len(ev) > 80:
                ev = ev[:77] + "..."
            lines.append(
                f"| {p['tipo']} | {p['kind']} | `{ev}` | {p['suporte']:.2f} | "
                f"{p['especificidade']:.2f} | {p['uso_sugerido']} |"
            )
    lines.append("")

    lines.append("## Por tipo")
    for tipo, info in (agregado.get("tipos") or {}).items():
        lines.append(f"### {tipo} (n={info['n']})")
        lines.append(
            f"- base64: {info['fracao_base64']:.1%} · html: {info['fracao_html']:.1%}"
        )
        lines.append(
            f"- chars teor (p50/p90): "
            f"{info['quantis_n_chars_teor']['p50']:.0f} / "
            f"{info['quantis_n_chars_teor']['p90']:.0f}"
        )
        tops = info.get("titulos_espacados") or []
        if tops:
            lines.append(
                "- títulos: "
                + ", ".join(f"`{t['titulo']}` ({t['suporte']:.0%})" for t in tops[:5])
            )
        marcs = info.get("marcadores") or []
        if marcs:
            lines.append(
                "- marcadores: "
                + ", ".join(f"`{m['marcador']}` ({m['suporte']:.0%})" for m in marcs[:8])
            )
        hashes = info.get("top_shallow_sig_hash") or []
        if hashes:
            h0 = hashes[0]
            lines.append(
                f"- cluster top: `{h0['hash']}` ({h0['suporte']:.0%}) "
                f"`{h0.get('exemplo_norm', '')[:100]}`"
            )
        lines.append("")

    lines.append("## Uso sugerido")
    lines.append("- `selector` / `classe` → estratégia `bs4_main_content` na extração")
    lines.append("- `marcador` / `assinatura` → `detectar_blocos_estrutura` na segmentação")
    lines.append("- `titulo` → inventário / rótulo fraco auxiliar")
    lines.append("")
    return "\n".join(lines)
