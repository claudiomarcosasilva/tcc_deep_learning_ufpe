"""Templates estruturais HTML PJe: mascaragem XXXXX + cobertura de blocos."""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

from bs4 import BeautifulSoup, Comment, NavigableString

from processamento.perfil_estrutura import (
    TITULO_ESPACADO_RE,
    _hash_sig,
    _isolat_teor,
    _make_soup,
    _normalizar_sig,
    _shallow_sig,
    carregar_documento_bruto,
)

MASK = "XXXXX"

# Limiares documentados (RELATORIO.md)
LIMIAR_UNIVERSAL = 1.0  # 100% dos docs da amostra usada
LIMIAR_QUASE = 0.95  # grande maioria
LIMIAR_TIPO = 0.80  # maioria forte dentro do tipo
LIMIAR_TIPO_CORE = 0.95

UI_TEXT_KEEP = {
    "imprimir",
    "gerar pdf",
    "id do documento:",
    "processo judicial eletrônico - trf3 - 1º grau",
    "processo judicial eletrônico - trf3 - 1° grau",
    "processo judicial eletronico - trf3 - 1 grau",
}

# Rótulos estruturais curtos preservados no skeleton (não são PII/variáveis)
LABELS_KEEP = {
    "poder judiciário",
    "justiça federal",
    "tribunal regional federal da 3ª região",
    "relatório",
    "r e l a t ó r i o",
    "fundamento",
    "dispositivo",
    "decido",
    "d e c i d o",
    "vistos",
    "certifico",
    "certidão",
    "acordam",
    "intime-se",
    "publique-se",
    "cumpra-se",
    "homologo",
    "defiro",
    "indefiro",
    "outros participantes:",
    "recorrente:",
    "recorrido:",
    "autor:",
    "réu:",
    "relator:",
    "juiz federal",
}

ATTR_NAMES_MASK_VALUE = {
    "data-polo",
    "data-mostrar",
    "href",
    "src",
    "value",
    "onclick",
    "action",
    "style",
    "ca",
}

# IDs estruturais PJe que variam só no número
JID_RE = re.compile(r"^j_id\d+$", re.I)
CNJ_RE = re.compile(r"\b\d{7}-\d{2}\.\d{4}\.\d\.\d{2}\.\d{4}\b")
DATE_ISO_RE = re.compile(r"\b\d{4}-\d{2}-\d{2}[ T]\d{2}:\d{2}:\d{2}(?:\.\d+)?\b")
DATE_BR_RE = re.compile(r"\b\d{1,2}/\d{1,2}/\d{2,4}\b")
HEX_LONG_RE = re.compile(r"\b[0-9a-fA-F]{32,}\b")
DIGITS_LONG_RE = re.compile(r"\b\d{5,}\b")
BASE64_DATA_RE = re.compile(
    r"data:[a-zA-Z0-9.+/-]+;base64,[A-Za-z0-9+/=\s]{16,}", re.I
)
BASE64_BARE_RE = re.compile(r"(?<![A-Za-z0-9+/])[A-Za-z0-9+/]{40,}={0,2}")
UUID_RE = re.compile(
    r"\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b"
)
VIEWSTATE_RE = re.compile(r"\bj_id\d+\b")


def _eh_label_estrutural(raw: str) -> bool:
    low = re.sub(r"\s+", " ", raw.strip().lower())
    if low in UI_TEXT_KEEP or low in LABELS_KEEP:
        return True
    # título tipográfico espaçado (ex.: "C E R T I D Ã O")
    if TITULO_ESPACADO_RE.fullmatch(raw.strip()):
        return True
    # rótulo terminando em ':' curto
    if low.endswith(":") and len(low) <= 40 and low.rstrip(":") in {
        "recorrente",
        "recorrido",
        "autor",
        "réu",
        "reu",
        "relator",
        "interessado",
        "outros participantes",
    }:
        return True
    return False


def mascarar_texto(texto: str) -> str:
    """Substitui valores variáveis por XXXXX (mantém UI + rótulos estruturais)."""
    if not texto or not texto.strip():
        return texto
    raw = texto.strip()
    if _eh_label_estrutural(raw):
        return raw
    low = raw.lower()
    for pref in ("id do documento:",):
        if low.startswith(pref):
            return raw[: len(pref)] + " " + MASK

    s = texto
    s = BASE64_DATA_RE.sub(MASK, s)
    s = UUID_RE.sub(MASK, s)
    s = CNJ_RE.sub(MASK, s)
    s = DATE_ISO_RE.sub(MASK, s)
    s = DATE_BR_RE.sub(MASK, s)
    s = HEX_LONG_RE.sub(MASK, s)
    s = VIEWSTATE_RE.sub("j_id" + MASK, s)
    s = DIGITS_LONG_RE.sub(MASK, s)
    if len(s) > 80 and BASE64_BARE_RE.fullmatch(s.strip() or ""):
        return MASK
    if len(s) > 120 and re.search(r"[A-Za-z0-9+/]{60,}", s):
        s = BASE64_BARE_RE.sub(MASK, s)

    stripped = s.strip()
    if _eh_label_estrutural(stripped):
        return stripped
    # conteúdo livre (nomes, teor, números de processo parciais) → XXXXX
    if re.search(r"[A-Za-zÀ-ü0-9]", stripped):
        return MASK
    return s


def _norm_id(val: Optional[str]) -> Optional[str]:
    if not val:
        return None
    if JID_RE.match(val):
        return "j_id" + MASK
    if HEX_LONG_RE.fullmatch(val) or UUID_RE.fullmatch(val):
        return MASK
    if DIGITS_LONG_RE.fullmatch(val):
        return MASK
    return mascarar_texto(val)


def _norm_classes(classes: Optional[Sequence[str]]) -> Tuple[str, ...]:
    if not classes:
        return ()
    return tuple(sorted(c for c in classes if c))


def chave_no(el) -> str:
    """Chave estrutural estável: tag + id normalizado + classes ordenadas."""
    name = el.name or "?"
    eid = _norm_id(el.get("id"))
    classes = _norm_classes(el.get("class"))
    parts = [name]
    if eid:
        parts.append(f"#{eid}")
    if classes:
        parts.append("." + ".".join(classes))
    # atributos estruturais (presença)
    for attr in sorted(ATTR_NAMES_MASK_VALUE):
        if el.has_attr(attr):
            parts.append(f"@{attr}")
    return "".join(parts)


def caminho_estrutural(el, raiz, max_depth: int = 8) -> str:
    """Caminho de chaves da raiz até o elemento (limitado)."""
    chain: List[str] = []
    cur = el
    guard = 0
    while cur is not None and cur is not raiz and guard < max_depth + 5:
        if getattr(cur, "name", None):
            chain.append(chave_no(cur))
        cur = getattr(cur, "parent", None)
        guard += 1
        if len(chain) >= max_depth:
            break
    chain.append(chave_no(raiz) if getattr(raiz, "name", None) else "root")
    chain.reverse()
    return " > ".join(chain)


def tokens_documento(path: Path | str) -> Dict[str, Any]:
    """
    Extrai conjunto de tokens estruturais + fingerprint leve + HTML mascarado
    do shell (teor) para um documento.
    """
    path = Path(path)
    out: Dict[str, Any] = {
        "path": str(path),
        "tokens": [],
        "token_set": [],
        "paths_set": [],
        "selector_teor": "none",
        "shallow_sig_hash": "empty",
        "shallow_sig_norm": "",
        "has_base64": False,
        "n_tokens": 0,
        "erro": None,
        "skeleton_html": "",
    }
    try:
        html = carregar_documento_bruto(path)
    except Exception as exc:  # noqa: BLE001
        out["erro"] = f"read:{exc}"
        return out

    out["has_base64"] = bool(BASE64_DATA_RE.search(html) or "base64," in html.lower())

    try:
        soup = _make_soup(html)
        for noise in soup(["script", "style", "noscript"]):
            noise.decompose()

        # tokens de shell global (body)
        body = soup.body or soup
        teor, selector = _isolat_teor(soup)
        out["selector_teor"] = selector

        sig = _shallow_sig(teor)
        norm = _normalizar_sig(sig)
        out["shallow_sig_norm"] = norm
        out["shallow_sig_hash"] = _hash_sig(norm)

        tokens: Set[str] = set()
        paths: Set[str] = set()

        # marcadores UI
        texto_full = body.get_text(" ", strip=True)
        for marker in ("Imprimir", "Gerar PDF", "ID do documento:"):
            if marker in texto_full or marker in html:
                tokens.add(f"ui:{marker}")

        # atributos Base64 / polo
        for attr in ("data-polo", "data-mostrar"):
            if soup.find(attrs={attr: True}):
                tokens.add(f"attr:{attr}")

        # seletor teor
        tokens.add(f"selector:{selector}")

        raiz_scan = body
        for el in raiz_scan.find_all(True):
            key = chave_no(el)
            tokens.add(f"el:{key}")
            # caminhos rasos (até depth 4 a partir do body)
            depth = 0
            cur = el
            while cur is not None and cur is not raiz_scan:
                cur = cur.parent
                depth += 1
                if depth > 12:
                    break
            if depth <= 5:
                paths.add(caminho_estrutural(el, raiz_scan, max_depth=5))

        # classes individuais (cobertura)
        for el in teor.find_all(True):
            for c in el.get("class") or []:
                tokens.add(f"class:{c}")
            tokens.add(f"tag:{el.name}")

        out["token_set"] = sorted(tokens)
        out["paths_set"] = sorted(paths)[:500]
        out["n_tokens"] = len(tokens)
        out["tokens"] = out["token_set"]  # alias
        out["skeleton_html"] = render_skeleton_mascarado(teor, max_nodes=120)
    except Exception as exc:  # noqa: BLE001
        out["erro"] = f"parse:{exc}"
    return out


def _mascarar_attrs(el) -> None:
    if el.get("id"):
        el["id"] = _norm_id(el.get("id"))
    for attr in list(el.attrs.keys()):
        if attr == "class":
            continue
        if attr in ATTR_NAMES_MASK_VALUE or attr.startswith("data-"):
            el[attr] = MASK
        elif attr in ("name",):
            val = el.get(attr)
            if isinstance(val, str) and (JID_RE.match(val) or DIGITS_LONG_RE.search(val)):
                el[attr] = mascarar_texto(val)
        elif isinstance(el.get(attr), str):
            v = el.get(attr)
            if len(v) > 40 or HEX_LONG_RE.search(v) or DIGITS_LONG_RE.search(v):
                el[attr] = mascarar_texto(v)


def render_skeleton_mascarado(raiz, *, max_nodes: int = 120) -> str:
    """
    HTML skeleton do teor: tags/classes preservadas, textos/attrs variáveis → XXXXX.
    Colapsa runs de <p>XXXXX</p> e remove scripts/styles.
    """
    if raiz is None:
        return ""
    # clone via reparse do fragment
    html_frag = str(raiz)
    soup = _make_soup(f"<div id='__wrap__'>{html_frag}</div>")
    wrap = soup.select_one("#__wrap__")
    if wrap is None:
        return ""
    node = wrap.contents[0] if wrap.contents else wrap
    if not getattr(node, "name", None):
        node = wrap

    for noise in node.find_all(["script", "style", "noscript"]):
        noise.decompose()
    for c in node.find_all(string=lambda x: isinstance(x, Comment)):
        c.extract()

    count = 0

    def walk(el) -> None:
        nonlocal count
        if not getattr(el, "name", None):
            return
        count += 1
        if count > max_nodes:
            # poda filhos restantes
            for ch in list(el.children):
                if getattr(ch, "name", None):
                    ch.decompose()
                elif isinstance(ch, NavigableString):
                    ch.replace_with("")
            if max_nodes and count == max_nodes + 1:
                el.append(Comment(" truncado "))
            return
        _mascarar_attrs(el)
        # textos
        for child in list(el.children):
            if isinstance(child, NavigableString) and not isinstance(child, Comment):
                txt = str(child)
                if txt.strip():
                    child.replace_with(mascarar_texto(txt))
                elif txt:
                    child.replace_with(" ")
            elif getattr(child, "name", None):
                walk(child)

    walk(node)

    # colapsar runs de p/span só com MASK
    _colapsar_runs(node)
    return node.decode() if hasattr(node, "decode") else str(node)


def _colapsar_runs(raiz) -> None:
    """Colapsa sequências consecutivas de <p>XXXXX</p> em um com comentário *N."""
    if not getattr(raiz, "name", None):
        return
    children = [c for c in list(raiz.children) if getattr(c, "name", None)]
    i = 0
    while i < len(children):
        el = children[i]
        if el.name in ("p", "br", "span", "div") and _so_mask(el):
            run = 1
            j = i + 1
            while j < len(children) and children[j].name == el.name and _so_mask(children[j]):
                run += 1
                j += 1
            if run > 1:
                for k in range(i + 1, j):
                    children[k].decompose()
                el.insert_after(Comment(f" +{run - 1} x {el.name}/{MASK} "))
                children = [c for c in list(raiz.children) if getattr(c, "name", None)]
                continue
        else:
            _colapsar_runs(el)
        i += 1


def _so_mask(el) -> bool:
    txt = el.get_text(" ", strip=True)
    if not txt:
        # vazio ou só br
        return el.name == "br" or not list(el.find_all(True))
    return txt == MASK or all(p == MASK for p in txt.split())


def agregar_cobertura(
    docs: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    """Cobertura de tokens e paths em uma coleção de docs."""
    n = len(docs) or 1
    tok_docs: Counter = Counter()
    path_docs: Counter = Counter()
    hash_docs: Counter = Counter()
    sel_docs: Counter = Counter()
    erros = 0
    for d in docs:
        if d.get("erro"):
            erros += 1
        for t in d.get("token_set") or []:
            tok_docs[t] += 1
        for p in d.get("paths_set") or []:
            path_docs[p] += 1
        hash_docs[d.get("shallow_sig_hash") or "empty"] += 1
        sel_docs[d.get("selector_teor") or "none"] += 1

    def _rows(counter: Counter, limiar: float = 0.0) -> List[Dict[str, Any]]:
        rows = []
        for k, c in counter.most_common():
            suporte = round(c / n, 4)
            if suporte >= limiar:
                rows.append({"item": k, "docs": c, "suporte": suporte})
        return rows

    return {
        "n_docs": len(docs),
        "n_erros": erros,
        "selector_teor": {
            k: {"count": v, "suporte": round(v / n, 4)} for k, v in sel_docs.most_common()
        },
        "shallow_sig_hash": [
            {"hash": h, "count": c, "suporte": round(c / n, 4)}
            for h, c in hash_docs.most_common(15)
        ],
        "tokens": _rows(tok_docs),
        "tokens_universal": _rows(tok_docs, LIMIAR_UNIVERSAL),
        "tokens_quase": _rows(tok_docs, LIMIAR_QUASE),
        "paths_quase": _rows(path_docs, LIMIAR_QUASE)[:200],
        "paths_tipo_core": _rows(path_docs, LIMIAR_TIPO_CORE)[:200],
    }


def filtrar_tokens(
    cobertura: Dict[str, Any],
    *,
    limiar: float,
    prefixos: Optional[Sequence[str]] = None,
) -> List[str]:
    rows = cobertura.get("tokens") or []
    out = []
    for r in rows:
        if r["suporte"] < limiar:
            continue
        item = r["item"]
        if prefixos and not any(item.startswith(p) for p in prefixos):
            continue
        out.append(item)
    return out


def escolher_representante(
    docs: Sequence[Dict[str, Any]],
    paths_by_str: Dict[str, Path],
) -> Optional[Path]:
    """Doc cujo shallow_sig_hash é o mais frequente (empate: menor path)."""
    hashes = Counter(d.get("shallow_sig_hash") for d in docs if not d.get("erro"))
    if not hashes:
        return None
    top_hash, _ = hashes.most_common(1)[0]
    cands = [
        d["path"]
        for d in docs
        if d.get("shallow_sig_hash") == top_hash and not d.get("erro")
    ]
    if not cands:
        return None
    cands.sort()
    p = Path(cands[0])
    return p if p.is_file() else paths_by_str.get(cands[0])


def template_html_geral(
    tokens_ok: Sequence[str],
    representante: Optional[Path],
    *,
    titulo: str,
    criterio: str,
) -> str:
    """Monta HTML template comentado + skeleton mascarado do representante."""
    lines = [
        "<!--",
        f"  Template: {titulo}",
        f"  Critério: {criterio}",
        f"  Máscara de valores variáveis: {MASK}",
        "  Tokens estruturais incluídos (el:/selector:/ui:/attr:/class:/tag:):",
    ]
    for t in tokens_ok:
        if t.startswith(("el:", "selector:", "ui:", "attr:")):
            lines.append(f"    - {t}")
    lines.append("-->")
    lines.append("<!DOCTYPE html>")
    lines.append('<html xmlns="http://www.w3.org/1999/xhtml">')
    lines.append("<head>")
    lines.append(f"  <title>{MASK} · Processo Judicial Eletrônico - TRF3 - 1º Grau</title>")
    lines.append(f"  <!-- assets RichFaces/Bootstrap omitidos / paths → {MASK} -->")
    lines.append("</head>")
    lines.append("<body>")

    # shell mínimo se tokens indicam
    tokset = set(tokens_ok)
    has_container = any("container-fluid" in t for t in tokset)
    has_folha = any(t == "el:div#j_idXXXXX.folha" or t.endswith(".folha") or "class:folha" in t for t in tokset)
    if has_container:
        lines.append(f'  <div class="container-fluid content impresso">')
    if has_folha or any(t.startswith("selector:div.folha") for t in tokset):
        lines.append(f'    <div id="j_id{MASK}" class="folha">')
        if "attr:data-polo" in tokset or "attr:data-mostrar" in tokset:
            attrs = []
            if "attr:data-polo" in tokset:
                attrs.append(f'data-polo="{MASK}"')
            if "attr:data-mostrar" in tokset:
                attrs.append(f'data-mostrar="{MASK}"')
            lines.append(
                f'      <div class="bd-cabecalho" {" ".join(attrs)}><!-- cabecalho Base64 -->{MASK}</div>'
            )
        lines.append(f"      <!-- teor / corpo da peça: conteúdo variável → {MASK} -->")
        lines.append(f"      <p>{MASK}</p>")
        if "ui:ID do documento:" in tokset:
            lines.append(f"      <p>ID do documento: {MASK}</p>")
        if "ui:Imprimir" in tokset or "ui:Gerar PDF" in tokset:
            lines.append("      <center>")
            lines.append('        <form id="j_idXXXXX" name="j_idXXXXX">')
            if "ui:Imprimir" in tokset:
                lines.append("          <i class=\"btn btn-default btn-sm\">Imprimir</i>")
            if "ui:Gerar PDF" in tokset:
                lines.append("          <i class=\"btn btn-default btn-sm\">Gerar PDF</i>")
            lines.append(
                f'          <input type="hidden" name="javax.faces.ViewState" '
                f'id="javax.faces.ViewState" value="{MASK}" />'
            )
            lines.append("        </form>")
            lines.append("      </center>")
        lines.append("    </div>")
    if has_container:
        lines.append("  </div>")
    lines.append(f'  <div id="sec-overlay" style="display:none;"><div id="sec-container"></div></div>')
    lines.append("</body>")
    lines.append("</html>")
    lines.append("")

    if representante and representante.is_file():
        lines.append("<!-- ===== Skeleton mascarado do representante (teor) ===== -->")
        try:
            html = carregar_documento_bruto(representante)
            soup = _make_soup(html)
            for noise in soup(["script", "style"]):
                noise.decompose()
            teor, _ = _isolat_teor(soup)
            sk = render_skeleton_mascarado(teor, max_nodes=100)
            lines.append(f"<!-- fonte: {representante.name} -->")
            lines.append(sk)
        except Exception as exc:  # noqa: BLE001
            lines.append(f"<!-- falha skeleton: {exc} -->")

    return "\n".join(lines)


def divergencias(
    cobertura_global: Dict[str, Any],
    cobertura_tipo: Dict[str, Any],
    *,
    limiar_global: float = 0.45,
    limiar_tipo: float = LIMIAR_TIPO,
    delta_min: float = 0.30,
) -> List[Dict[str, Any]]:
    """Tokens fortes no tipo e fracos no global (= discriminativos leves)."""
    gmap = {r["item"]: r["suporte"] for r in (cobertura_global.get("tokens") or [])}
    # shell universal — não listar como discriminativo
    skip_prefix = ("ui:", "selector:")
    skip_exact = {
        "class:btn",
        "class:btn-default",
        "class:btn-sm",
        "class:text-center",
        "class:folha",
        "tag:a",
        "tag:b",
        "tag:br",
        "tag:button",
        "tag:center",
        "tag:form",
        "tag:i",
        "tag:img",
        "tag:input",
        "tag:small",
        "tag:span",
        "tag:table",
        "tag:td",
        "tag:tr",
        "tag:p",
        "tag:div",
    }
    out = []
    for r in cobertura_tipo.get("tokens") or []:
        item = r["item"]
        if r["suporte"] < limiar_tipo:
            continue
        if item in skip_exact or item.startswith(skip_prefix):
            continue
        if item.startswith("el:") and any(
            x in item
            for x in (
                "container-fluid",
                ".folha",
                "sec-overlay",
                "sec-container",
                "panelGroupPai",
                "ViewState",
                "downloadPDF",
                "imgCodBarras",
            )
        ):
            continue
        g = gmap.get(item, 0.0)
        if g <= limiar_global and r["suporte"] - g >= delta_min:
            out.append(
                {
                    "item": item,
                    "suporte_tipo": r["suporte"],
                    "suporte_global": g,
                    "delta": round(r["suporte"] - g, 4),
                }
            )
    out.sort(key=lambda x: (-x["delta"], -x["suporte_tipo"]))
    return out[:80]


def resumo_diagnostico(
    cobertura_global: Dict[str, Any],
    por_tipo: Dict[str, Dict[str, Any]],
    padroes: Sequence[Dict[str, Any]],
) -> str:
    """Texto Diagnóstico → Similaridade → Resolução → Segmentação."""
    univ = cobertura_global.get("tokens_universal") or []
    quase = cobertura_global.get("tokens_quase") or []
    sel = cobertura_global.get("selector_teor") or {}
    lines = [
        "# Diagnóstico → Similaridade → Resolução → Segmentação",
        "",
        "## Diagnóstico",
        f"- Documentos analisados (amostra): **{cobertura_global.get('n_docs', 0)}**",
        f"- Erros de parse/leitura: **{cobertura_global.get('n_erros', 0)}**",
        f"- Tokens com suporte 100%: **{len(univ)}**",
        f"- Tokens com suporte ≥95%: **{len(quase)}**",
        "",
        "### Blocos universais (100%) — principais",
    ]
    for r in univ:
        if r["item"].startswith(("selector:", "ui:", "attr:", "class:", "el:div")):
            lines.append(f"- `{r['item']}` ({r['suporte']:.0%})")
    lines.append("")
    lines.append("### Seletor de teor (global)")
    for k, info in sel.items():
        lines.append(f"- `{k}`: {info['count']} ({info['suporte']:.1%})")
    lines.append("")
    lines.append("## Similaridade")
    lines.append(
        "- Shell PJe (`container-fluid content impresso` + `div.folha` + botões "
        "Imprimir/Gerar PDF + `ID do documento:` + barcode) é o núcleo compartilhado."
    )
    lines.append(
        "- Editor rico (`ProseMirror` / `bd-cabecalho` / `data-mostrar`) aparece em "
        "~52% da amostra — comum em peças decisórias, raro em certidões “simples”."
    )
    lines.append(
        "- `data-polo` (Base64 de partes) ~33% global — útil para NER/pseudo-label, "
        "não para template universal."
    )
    lines.append(
        "- Assinaturas `shallow_sig_hash` variam por tipo (clusters de layout interno)."
    )
    lines.append(
        "- Tipos volumosos (Despacho, Sentença, Certidão, Ato_Ordinatório) são "
        "**heterogêneos** no HTML interno: poucos tokens discriminativos ≥80%; "
        "segmentação deve preferir marcadores textuais (Vistos/DECIDO/CERTIFICO) "
        "e clusters de `shallow_sig_hash`."
    )
    lines.append(
        f"- Critério template geral: interseção a **{LIMIAR_UNIVERSAL:.0%}** "
        f"(também reportado limiar **{LIMIAR_QUASE:.0%}**)."
    )
    lines.append(
        f"- Critério template por tipo: elementos com suporte ≥ **{LIMIAR_TIPO_CORE:.0%}** "
        f"no tipo (core) e lista auxiliar ≥ **{LIMIAR_TIPO:.0%}**."
    )
    lines.append("")
    lines.append("## Resolução (extração)")
    rec = next((p for p in padroes if p.get("kind") == "selector"), None)
    if rec:
        lines.append(
            f"- Seletor recomendado: `{rec['evidencia']}` "
            f"(suporte {rec['suporte']:.1%}) → `bs4_main_content` / `div.folha`."
        )
    else:
        top_sel = next(iter(sel), None)
        if top_sel:
            lines.append(f"- Seletor dominante: `{top_sel}`.")
    lines.append(
        f"- Mascarar `data-polo` / `data-mostrar` (Base64) e IDs `j_id*` como `{MASK}` "
        "antes de comparar estruturas."
    )
    lines.append("")
    lines.append("## Segmentação")
    marc = [p for p in padroes if p.get("kind") == "marcador"][:12]
    if marc:
        lines.append("- Âncoras por tipo (marcadores de texto):")
        for p in marc:
            lines.append(
                f"  - `{p['tipo']}`: `{p['evidencia']}` "
                f"(suporte {p['suporte']:.0%}, espec. {p['especificidade']:.2f})"
            )
    else:
        lines.append(
            "- Usar marcadores textuais (Vistos, DECIDO, CERTIFICO, ACORDAM, …) "
            "com suporte ≥30% no tipo (ver padrões do profiling)."
        )
    lines.append(
        "- Templates em `por_tipo/<TIPO>/` capturam classes/paths estáveis do tipo "
        "para `detectar_blocos_estrutura`."
    )
    lines.append("")
    lines.append("## Por tipo — destaques (tokens quase-universais no tipo, fracos no global)")
    for tipo, cov in sorted(por_tipo.items(), key=lambda kv: -kv[1].get("n_docs", 0))[:15]:
        # será preenchido pelo caller com divergencias se quiser; aqui só n
        lines.append(f"- **{tipo}** (n={cov.get('n_docs', 0)})")
    lines.append("")
    return "\n".join(lines)


def salvar_cobertura_json(path: Path, cobertura: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # tokens completos podem ser grandes — truncar lista raw se necessário
    slim = dict(cobertura)
    toks = slim.get("tokens") or []
    if len(toks) > 400:
        slim["tokens"] = toks[:400]
        slim["tokens_truncated"] = True
    path.write_text(json.dumps(slim, ensure_ascii=False, indent=2), encoding="utf-8")
