"""
Compara clusters/tópicos (BERTopic ou fallback TF-IDF+NMF/KMeans) com os
segmentos determinísticos de `valida_parser_documento.segmenta_documento`.

Unidades = parágrafos (blocos separados por linha em branco no texto formatado).
Cada unidade recebe o rótulo gold do segmento com maior overlap de caracteres.

Uso:
  .venv_bertopic/bin/python -m processamento.compara_bertopic_segmentos
  python -m processamento.compara_bertopic_segmentos --n-por-tipo 10 --seed 42
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from processamento.index_filenames import (
    AMOSTRAS_DEFAULT,
    PROJETO_ROOT,
    amostrar_por_tipo,
    indexar_por_tipo,
)
from valida_parser_documento.segmenta_documento import (
    StatusSegmentacao,
    _carregar_html,
    segmentar,
)

SEGMENTS = ("cabecalho", "corpo", "assinatura", "footer")
TIPOS_PREF = (
    "Despacho",
    "Sentença",
    "Certidão",
    "Ato_Ordinatório",
    "Acórdão",
    "Decisão",
    "Sentença_tipo_A",
    "Despacho_de_Inspeção",
)

SAIDA_DEFAULT = PROJETO_ROOT / "profiling_estrutura" / "bertopic_vs_segmentos"
MIN_UNIT_CHARS = 15
MODEL_CANDIDATES = (
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
    "neuralmind/bert-base-portuguese-cased",
)


def _ts() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def span_of_segment(texto: str, trecho: str) -> Optional[Tuple[int, int]]:
    """Localiza trecho no texto completo (primeira ocorrência)."""
    if not trecho or not trecho.strip():
        return None
    idx = texto.find(trecho)
    if idx < 0:
        # tenta versão colapsada de espaços
        compact = re.sub(r"\s+", " ", trecho.strip())
        compact_full = re.sub(r"\s+", " ", texto)
        j = compact_full.find(compact)
        if j < 0:
            return None
        # aproximação: mapeia de volta pelo prefixo
        return (0, 0)  # sinaliza falha parcial — tratado abaixo
    return (idx, idx + len(trecho))


def localize_segments(texto: str, seg) -> Dict[str, Tuple[int, int]]:
    """
    Constrói spans gold no texto_completo na ordem canônica
    cabeçalho → corpo → assinatura → footer (preenchimento sequencial).
    """
    spans: Dict[str, Tuple[int, int]] = {}
    cursor = 0
    for name in SEGMENTS:
        trecho = getattr(seg, name) or ""
        if not trecho.strip():
            continue
        # procura a partir do cursor (ordem documental)
        idx = texto.find(trecho, cursor)
        if idx < 0:
            idx = texto.find(trecho.strip(), cursor)
        needle = trecho
        if idx < 0:
            needle = trecho.strip()
            idx = texto.find(needle, cursor)
        if idx < 0:
            idx = texto.find(needle)
        if idx < 0:
            continue
        end = idx + len(needle)
        spans[name] = (idx, end)
        cursor = end
    return spans


def partition_paragraphs(texto: str) -> List[Tuple[int, int, str]]:
    """
    Unidades = parágrafos (blocos separados por \\n\\n), com fallback por linhas
    longas se o texto tiver poucas quebras duplas.
    Retorna lista (start, end, unit_text).
    """
    units: List[Tuple[int, int, str]] = []
    # normaliza só \r
    texto = texto.replace("\r\n", "\n").replace("\r", "\n")
    parts = re.split(r"\n\s*\n", texto)
    if len(parts) < 4:
        # fallback: linhas não vazias como unidades (agrupa 2–3 linhas curtas)
        lines = texto.split("\n")
        buf: List[str] = []
        buf_start = 0
        pos = 0
        for line in lines:
            line_start = pos
            pos += len(line) + 1
            if not line.strip():
                if buf:
                    chunk = "\n".join(buf)
                    units.append((buf_start, buf_start + len(chunk), chunk))
                    buf = []
                continue
            if not buf:
                buf_start = line_start
            buf.append(line)
            if sum(len(x) for x in buf) >= 80 or len(buf) >= 3:
                chunk = "\n".join(buf)
                units.append((buf_start, buf_start + len(chunk), chunk))
                buf = []
        if buf:
            chunk = "\n".join(buf)
            units.append((buf_start, buf_start + len(chunk), chunk))
        return [(a, b, t) for a, b, t in units if len(t.strip()) >= MIN_UNIT_CHARS]

    # reconstruir offsets com split
    pos = 0
    for i, part in enumerate(parts):
        # encontra part a partir de pos
        idx = texto.find(part, pos) if part else pos
        if idx < 0:
            idx = pos
        end = idx + len(part)
        if len(part.strip()) >= MIN_UNIT_CHARS:
            units.append((idx, end, part))
        pos = end
        # avança separador
        while pos < len(texto) and texto[pos] in "\n\t ":
            pos += 1
    return units


def gold_label_for_unit(
    start: int, end: int, spans: Dict[str, Tuple[int, int]]
) -> str:
    """Segmento gold com maior overlap de caracteres; 'outro' se vazio."""
    best = "outro"
    best_ov = 0
    for name, (a, b) in spans.items():
        ov = max(0, min(end, b) - max(start, a))
        if ov > best_ov:
            best_ov = ov
            best = name
    if best_ov == 0:
        return "outro"
    return best


def purity_table(
    topics: Sequence[int], golds: Sequence[str]
) -> Dict[str, Any]:
    """Contagem tópico × gold + purity por tópico e por gold."""
    pair = Counter(zip(topics, golds))
    by_topic: Dict[str, Dict[str, int]] = defaultdict(lambda: defaultdict(int))
    by_gold: Dict[str, Dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for (t, g), c in pair.items():
        by_topic[str(t)][g] += c
        by_gold[g][str(t)] += c

    topic_purity = {}
    for t, dist in by_topic.items():
        total = sum(dist.values()) or 1
        maj = max(dist.values()) / total
        topic_purity[t] = {
            "n": total,
            "purity": round(maj, 4),
            "majority_gold": max(dist, key=dist.get),
            "dist": dict(dist),
        }

    gold_purity = {}
    for g, dist in by_gold.items():
        total = sum(dist.values()) or 1
        maj = max(dist.values()) / total
        gold_purity[g] = {
            "n": total,
            "purity": round(maj, 4),
            "majority_topic": max(dist, key=dist.get),
            "dist": dict(dist),
        }

    # tabela completa
    topics_sorted = sorted(by_topic.keys(), key=lambda x: int(x) if x.lstrip("-").isdigit() else x)
    table = []
    for t in topics_sorted:
        row = {"topic": t, **{g: by_topic[t].get(g, 0) for g in list(SEGMENTS) + ["outro"]}}
        row["purity"] = topic_purity[t]["purity"]
        row["majority_gold"] = topic_purity[t]["majority_gold"]
        table.append(row)

    return {
        "topic_x_gold": table,
        "purity_por_topico": topic_purity,
        "purity_por_gold": gold_purity,
    }


def clustering_metrics(topics: Sequence[int], golds: Sequence[str]) -> Dict[str, float]:
    from sklearn.metrics import (
        adjusted_rand_score,
        completeness_score,
        homogeneity_score,
        normalized_mutual_info_score,
        v_measure_score,
    )

    # filtra outliers BERTopic (-1) para métricas opcionais, mas reporta ambos
    labels = list(topics)
    y = list(golds)
    out = {
        "homogeneity": float(homogeneity_score(y, labels)),
        "completeness": float(completeness_score(y, labels)),
        "v_measure": float(v_measure_score(y, labels)),
        "nmi": float(normalized_mutual_info_score(y, labels)),
        "ari": float(adjusted_rand_score(y, labels)),
    }
    mask = [t != -1 for t in labels]
    if sum(mask) >= 5 and len(set(t for t, m in zip(labels, mask) if m)) >= 2:
        y2 = [g for g, m in zip(y, mask) if m]
        l2 = [t for t, m in zip(labels, mask) if m]
        out["homogeneity_no_outlier"] = float(homogeneity_score(y2, l2))
        out["completeness_no_outlier"] = float(completeness_score(y2, l2))
        out["v_measure_no_outlier"] = float(v_measure_score(y2, l2))
        out["nmi_no_outlier"] = float(normalized_mutual_info_score(y2, l2))
        out["ari_no_outlier"] = float(adjusted_rand_score(y2, l2))
    return {k: round(v, 4) for k, v in out.items()}


def sequence_score_per_doc(
    doc_unit_topics: Dict[str, List[int]],
    doc_unit_golds: Dict[str, List[str]],
    topic_to_gold: Dict[int, str],
) -> Dict[str, Any]:
    """
    Verifica se a sequência majoritária de tópicos mapeados segue
    cabecalho → corpo → assinatura → footer (ordem não-decrescente no eixo canônico).
    """
    order = {s: i for i, s in enumerate(SEGMENTS)}
    ok = 0
    total = 0
    details = []
    for doc_id, topics in doc_unit_topics.items():
        golds = doc_unit_golds[doc_id]
        if len(topics) < 2:
            continue
        mapped = [topic_to_gold.get(t, "outro") for t in topics]
        # sequência gold real
        gold_idx = [order[g] for g in golds if g in order]
        map_idx = [order[m] for m in mapped if m in order]
        total += 1
        # monotonicidade aproximada: violações de ordem
        viol_g = sum(1 for i in range(1, len(gold_idx)) if gold_idx[i] < gold_idx[i - 1])
        viol_m = sum(1 for i in range(1, len(map_idx)) if map_idx[i] < map_idx[i - 1])
        # emerge se violações mapeadas <= gold+1 e cobre >=2 segmentos distintos
        emerges = (
            len(set(map_idx)) >= 2
            and viol_m <= max(1, viol_g + 1)
            and (map_idx[-1] >= map_idx[0] if map_idx else False)
        )
        if emerges:
            ok += 1
        details.append(
            {
                "doc": doc_id,
                "n_units": len(topics),
                "gold_seq": golds[:12],
                "topic_seq": topics[:12],
                "mapped_seq": mapped[:12],
                "violations_mapped": viol_m,
                "emerges_order": emerges,
            }
        )
    return {
        "docs_avaliados": total,
        "docs_ordem_emerge": ok,
        "taxa_ordem": round(ok / total, 4) if total else 0.0,
        "exemplos": details[:8],
    }


def chrome_teor_mix(
    topics: Sequence[int], golds: Sequence[str], topic_to_gold: Dict[int, str]
) -> Dict[str, Any]:
    """Casos em que tópico majoritário de chrome (cab/assin/footer) mistura unidades de corpo."""
    cases = []
    by_topic: Dict[int, Counter] = defaultdict(Counter)
    for t, g in zip(topics, golds):
        by_topic[t][g] += 1
    for t, dist in by_topic.items():
        maj = dist.most_common(1)[0][0]
        if maj in ("cabecalho", "assinatura", "footer") and dist.get("corpo", 0) > 0:
            total = sum(dist.values())
            cases.append(
                {
                    "topic": t,
                    "majority": maj,
                    "corpo_count": dist["corpo"],
                    "n": total,
                    "frac_corpo": round(dist["corpo"] / total, 4),
                    "dist": dict(dist),
                }
            )
    return {"n_topicos_mistura_chrome_teor": len(cases), "casos": cases}


def try_bertopic(docs: List[str], seed: int) -> Tuple[Optional[List[int]], Dict[str, Any]]:
    meta: Dict[str, Any] = {"backend": None}
    try:
        from bertopic import BERTopic
        from sentence_transformers import SentenceTransformer
    except ImportError as e:
        meta["bertopic_import_error"] = str(e)
        return None, meta

    model_name = None
    embedder = None
    last_err = None
    for cand in MODEL_CANDIDATES:
        try:
            print(f"[bertopic] carregando embeddings: {cand}", flush=True)
            embedder = SentenceTransformer(cand)
            model_name = cand
            break
        except Exception as exc:  # noqa: BLE001
            last_err = str(exc)
            print(f"[bertopic] falha {cand}: {exc}", flush=True)
    if embedder is None:
        meta["embedder_error"] = last_err
        return None, meta

    # HDBSCAN params amigáveis a amostras pequenas
    try:
        from hdbscan import HDBSCAN
        from umap import UMAP

        umap_model = UMAP(
            n_neighbors=min(15, max(5, len(docs) // 20)),
            n_components=5,
            min_dist=0.0,
            metric="cosine",
            random_state=seed,
        )
        hdbscan_model = HDBSCAN(
            min_cluster_size=max(5, min(15, len(docs) // 30)),
            metric="euclidean",
            cluster_selection_method="eom",
            prediction_data=True,
        )
        topic_model = BERTopic(
            embedding_model=embedder,
            umap_model=umap_model,
            hdbscan_model=hdbscan_model,
            calculate_probabilities=False,
            verbose=False,
        )
    except Exception:
        topic_model = BERTopic(embedding_model=embedder, verbose=False)

    print(f"[bertopic] fit em {len(docs)} unidades ...", flush=True)
    topics, _ = topic_model.fit_transform(docs)
    info = topic_model.get_topic_info()
    topic_words = {}
    for t in sorted(set(topics)):
        if t == -1:
            continue
        words = topic_model.get_topic(t) or []
        topic_words[str(t)] = [w for w, _ in words[:8]]
    meta.update(
        {
            "backend": "bertopic",
            "embedding_model": model_name,
            "n_topics": int(len([t for t in set(topics) if t != -1])),
            "n_outliers": int(sum(1 for t in topics if t == -1)),
            "topic_words": topic_words,
            "topic_info_top": info.head(15).to_dict(orient="records") if hasattr(info, "head") else [],
        }
    )
    return list(map(int, topics)), meta


def fallback_tfidf_nmf(
    docs: List[str], seed: int, n_topics: int = 6
) -> Tuple[List[int], Dict[str, Any]]:
    from sklearn.cluster import KMeans
    from sklearn.decomposition import NMF
    from sklearn.feature_extraction.text import TfidfVectorizer

    print(f"[fallback] TF-IDF + NMF({n_topics}) + KMeans ...", flush=True)
    vec = TfidfVectorizer(
        max_features=8000,
        ngram_range=(1, 2),
        min_df=2,
        max_df=0.9,
    )
    X = vec.fit_transform(docs)
    k = min(n_topics, max(2, X.shape[0] // 20))
    nmf = NMF(n_components=k, random_state=seed, max_iter=400, init="nndsvda")
    W = nmf.fit_transform(X)
    km = KMeans(n_clusters=k, random_state=seed, n_init=10)
    labels = km.fit_predict(W)
    feature_names = np.array(vec.get_feature_names_out())
    topic_words = {}
    H = nmf.components_
    for t in range(k):
        top_idx = H[t].argsort()[-8:][::-1]
        topic_words[str(t)] = feature_names[top_idx].tolist()
    meta = {
        "backend": "tfidf_nmf_kmeans",
        "embedding_model": None,
        "n_topics": int(k),
        "n_outliers": 0,
        "topic_words": topic_words,
        "note": "Fallback sem BERTopic/sentence-transformers",
    }
    return list(map(int, labels)), meta


def build_corpus(
    paths: Sequence[Path],
) -> Tuple[List[str], List[str], List[str], List[Dict[str, Any]], Dict[str, List[int]], Dict[str, List[str]]]:
    """
    Retorna texts, golds, doc_ids, unit_meta, doc_unit_topics_placeholder indices.
    """
    texts: List[str] = []
    golds: List[str] = []
    doc_ids: List[str] = []
    metas: List[Dict[str, Any]] = []
    doc_unit_idx: Dict[str, List[int]] = defaultdict(list)
    doc_unit_golds: Dict[str, List[str]] = defaultdict(list)
    status_count = Counter()

    for p in paths:
        html = _carregar_html(p)
        seg = segmentar(html)
        status_count[seg.status.value] += 1
        texto = seg.texto_completo or ""
        if len(texto.strip()) < 40:
            continue
        spans = localize_segments(texto, seg)
        units = partition_paragraphs(texto)
        doc_key = p.name
        for start, end, utext in units:
            g = gold_label_for_unit(start, end, spans)
            idx = len(texts)
            texts.append(utext.strip())
            golds.append(g)
            doc_ids.append(doc_key)
            metas.append(
                {
                    "path": str(p),
                    "start": start,
                    "end": end,
                    "status_doc": seg.status.value,
                    "gold": g,
                }
            )
            doc_unit_idx[doc_key].append(idx)
            doc_unit_golds[doc_key].append(g)

    print(
        f"[corpus] docs={len(doc_unit_idx)} units={len(texts)} "
        f"status_docs={dict(status_count)} gold={dict(Counter(golds))}",
        flush=True,
    )
    return texts, golds, doc_ids, metas, doc_unit_idx, doc_unit_golds


def interpret(
    metrics: Dict[str, float],
    purity: Dict[str, Any],
    seq: Dict[str, Any],
    mix: Dict[str, Any],
    backend: str,
) -> Dict[str, Any]:
    """Conclusão honesta: SIM / NAO / PARCIAL."""
    nmi = metrics.get("nmi", 0.0)
    ari = metrics.get("ari", 0.0)
    gp = purity.get("purity_por_gold") or {}
    weighted = 0.0
    tot = 0
    for g, info in gp.items():
        if g == "outro":
            continue
        weighted += info["purity"] * info["n"]
        tot += info["n"]
    mean_purity_gold = weighted / tot if tot else 0.0

    tp = purity.get("purity_por_topico") or {}
    tw = 0.0
    tt = 0
    for t, info in tp.items():
        if t == "-1":
            continue
        tw += info["purity"] * info["n"]
        tt += info["n"]
    mean_purity_topic = tw / tt if tt else 0.0

    taxa_ordem = seq.get("taxa_ordem", 0.0)
    n_mix = mix.get("n_topicos_mistura_chrome_teor", 0)
    chrome_topics = [
        (t, info)
        for t, info in tp.items()
        if t != "-1"
        and info.get("majority_gold") in ("assinatura", "cabecalho", "footer")
        and info.get("purity", 0) >= 0.85
    ]

    if (
        nmi >= 0.45
        and mean_purity_topic >= 0.75
        and mean_purity_gold >= 0.55
        and taxa_ordem >= 0.5
        and n_mix <= 2
    ):
        veredito = "SIM"
        msg = (
            "Tópicos recuperam razoavelmente os 4 cortes; útil como validação "
            "fraca do segmentador."
        )
    elif nmi >= 0.25 or mean_purity_topic >= 0.70 or len(chrome_topics) >= 3:
        veredito = "PARCIAL"
        msg = (
            "Clusters puros de assinatura/cabeçalho emergem (chrome PJe) e a ordem "
            "documental costuma aparecer; porém cada segmento gold espalha-se em "
            "vários tópicos (baixa completeness) e há mistura cabeçalho↔corpo. "
            "Não substitui âncoras DOM."
        )
    else:
        veredito = "NAO"
        msg = (
            "Alinhamento fraco: BERTopic/clustering no texto total não chega ao "
            "segmentador determinístico."
        )

    return {
        "veredito": veredito,
        "mensagem": msg,
        "mean_purity_gold": round(mean_purity_gold, 4),
        "mean_purity_topic": round(mean_purity_topic, 4),
        "n_chrome_topics_purity_ge_85": len(chrome_topics),
        "nmi": nmi,
        "ari": ari,
        "taxa_ordem_docs": taxa_ordem,
        "n_mix_chrome_teor": n_mix,
        "backend": backend,
        "substitui_ancoras_dom": False,
        "papel_recomendado": (
            "validação/exploração auxiliar"
            if veredito in ("SIM", "PARCIAL")
            else "não recomendado para segmentação operacional"
        ),
    }


def escrever_relatorio_md(out: Dict[str, Any], path: Path) -> None:
    m = out["metrics"]
    concl = out["conclusao"]
    lines = [
        "# BERTopic × segmentador determinístico",
        "",
        f"- Gerado (UTC): `{out['meta']['timestamp_utc']}`",
        f"- Backend: **{out['meta']['backend']}**",
        f"- Embedding: `{out['meta'].get('embedding_model')}`",
        f"- Docs: **{out['meta']['n_docs']}** · Unidades (parágrafos): **{out['meta']['n_units']}** · Tópicos: **{out['meta']['n_topics']}**",
        f"- Seed: `{out['meta']['seed']}` · n_por_tipo: `{out['meta']['n_por_tipo']}`",
        f"- Unidade de análise: **parágrafo** (split `\\n\\n`; fallback linhas agrupadas)",
        "",
        "## Diagnóstico → Similaridade → Resolução → Segmentação",
        "",
        "### Diagnóstico",
        f"- Veredito: **{concl['veredito']}** — {concl['mensagem']}",
        f"- Substitui âncoras DOM? **{'não' if not concl['substitui_ancoras_dom'] else 'sim'}**",
        f"- Papel recomendado: {concl['papel_recomendado']}",
        "",
        "### Similaridade (métricas)",
        f"- Homogeneity: `{m.get('homogeneity')}`",
        f"- Completeness: `{m.get('completeness')}`",
        f"- V-measure: `{m.get('v_measure')}`",
        f"- NMI: `{m.get('nmi')}`",
        f"- ARI: `{m.get('ari')}`",
        f"- Purity média **por tópico** (clusters puros?): `{concl.get('mean_purity_topic')}`",
        f"- Purity média **por gold** (1 tópico por segmento?): `{concl['mean_purity_gold']}` "
        f"— baixa se um segmento (ex. assinatura) fragmenta-se em vários tópicos",
        f"- Tópicos chrome com purity≥0.85: `{concl.get('n_chrome_topics_purity_ge_85')}`",
        f"- Docs com ordem cabeçalho→…→footer emergente: "
        f"`{out['sequencia']['docs_ordem_emerge']}/{out['sequencia']['docs_avaliados']}` "
        f"({concl['taxa_ordem_docs']:.1%})",
        f"- Tópicos misturando chrome×teor: `{concl['n_mix_chrome_teor']}`",
        "",
        "### Purity por segmento gold",
        "",
        "| gold | n | purity | majority_topic |",
        "|---|---:|---:|---|",
    ]
    for g in list(SEGMENTS) + ["outro"]:
        info = (out["purity"].get("purity_por_gold") or {}).get(g)
        if not info:
            continue
        lines.append(
            f"| {g} | {info['n']} | {info['purity']:.2f} | {info['majority_topic']} |"
        )
    lines.extend(
        [
            "",
            "### Tabela tópico × gold (top)",
            "",
            "| topic | cabecalho | corpo | assinatura | footer | outro | purity | majority |",
            "|---|---:|---:|---:|---:|---:|---:|---|",
        ]
    )
    for row in (out["purity"].get("topic_x_gold") or [])[:20]:
        lines.append(
            f"| {row['topic']} | {row.get('cabecalho',0)} | {row.get('corpo',0)} | "
            f"{row.get('assinatura',0)} | {row.get('footer',0)} | {row.get('outro',0)} | "
            f"{row['purity']:.2f} | {row['majority_gold']} |"
        )
    tw = out["meta"].get("topic_words") or {}
    if tw:
        lines.extend(["", "### Palavras por tópico", ""])
        for t, words in list(tw.items())[:12]:
            lines.append(f"- **T{t}**: {', '.join(words)}")
    if out.get("mix", {}).get("casos"):
        lines.extend(["", "### Mistura chrome × teor", ""])
        for c in out["mix"]["casos"][:8]:
            lines.append(
                f"- Tópico {c['topic']} (maj={c['majority']}): "
                f"{c['corpo_count']}/{c['n']} unidades de corpo ({c['frac_corpo']:.0%})"
            )
    lines.extend(
        [
            "",
            "### Resolução",
            "- Segmentador determinístico continua a fonte operacional (DOM + âncoras).",
            "- Clustering no texto total serve no máximo como **auditoria** de "
            "separabilidade semântica dos blocos.",
            "",
            "### Segmentação",
            "- Cortes gold: `segmentar()` → cabeçalho / corpo / assinatura / footer.",
            "- BERTopic/NMF não usam HTML; só texto — logo não veem brasão/`imgSign`.",
            "",
            "## Limitações",
            "- Amostra pequena; HDBSCAN/NMF instáveis com poucos docs.",
            "- Overlap gold por `str.find` sequencial — docs PARCIAL com cabeçalho vazio enviesam.",
            "- Parágrafos curtos de UI podem colapsar com assinatura.",
            "",
            f"Reexecução: `python -m processamento.compara_bertopic_segmentos "
            f"--n-por-tipo {out['meta']['n_por_tipo']} --seed {out['meta']['seed']}`",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def run(
    *,
    raiz: Path,
    saida: Path,
    n_por_tipo: int = 10,
    seed: int = 42,
    force_fallback: bool = False,
) -> Dict[str, Any]:
    t0 = time.time()
    saida.mkdir(parents=True, exist_ok=True)
    index = indexar_por_tipo(raiz, layout="subpastas", recursivo=True)
    tipos = [t for t in TIPOS_PREF if t in index]
    paths = amostrar_por_tipo(index, n_por_tipo=n_por_tipo, seed=seed, tipos=tipos)
    print(f"[run] tipos={tipos} paths={len(paths)}", flush=True)

    texts, golds, doc_ids, unit_metas, doc_unit_idx, doc_unit_golds = build_corpus(paths)
    if len(texts) < 20:
        raise RuntimeError(f"poucas unidades ({len(texts)}); aumente --n-por-tipo")

    topics = None
    meta_fit: Dict[str, Any] = {}
    if not force_fallback:
        topics, meta_fit = try_bertopic(texts, seed)
    if topics is None:
        topics, meta_fit = fallback_tfidf_nmf(texts, seed, n_topics=6)

    purity = purity_table(topics, golds)
    metrics = clustering_metrics(topics, golds)

    # mapeamento tópico → gold majoritário
    topic_to_gold = {
        int(t): info["majority_gold"]
        for t, info in purity["purity_por_topico"].items()
        if str(t).lstrip("-").isdigit()
    }

    doc_topics: Dict[str, List[int]] = {}
    for doc, idxs in doc_unit_idx.items():
        doc_topics[doc] = [topics[i] for i in idxs]

    seq = sequence_score_per_doc(doc_topics, doc_unit_golds, topic_to_gold)
    mix = chrome_teor_mix(topics, golds, topic_to_gold)
    conclusao = interpret(metrics, purity, seq, mix, meta_fit.get("backend") or "?")

    out = {
        "meta": {
            "timestamp_utc": _ts(),
            "raiz": str(raiz),
            "saida": str(saida),
            "seed": seed,
            "n_por_tipo": n_por_tipo,
            "tipos": tipos,
            "n_docs": len(doc_unit_idx),
            "n_paths_amostra": len(paths),
            "n_units": len(texts),
            "n_topics": meta_fit.get("n_topics"),
            "n_outliers": meta_fit.get("n_outliers"),
            "backend": meta_fit.get("backend"),
            "embedding_model": meta_fit.get("embedding_model"),
            "topic_words": meta_fit.get("topic_words"),
            "unit_definition": "paragrafo(\\n\\n) com fallback linhas agrupadas",
            "elapsed_s": round(time.time() - t0, 2),
            "gold_dist": dict(Counter(golds)),
            "fit_extra": {
                k: meta_fit[k]
                for k in ("bertopic_import_error", "embedder_error", "note", "topic_info_top")
                if k in meta_fit
            },
        },
        "metrics": metrics,
        "purity": purity,
        "sequencia": seq,
        "mix": mix,
        "conclusao": conclusao,
    }

    stamp = out["meta"]["timestamp_utc"]
    json_path = saida / f"bertopic_vs_segmentos_{stamp}.json"
    md_path = saida / f"bertopic_vs_segmentos_{stamp}.md"
    latest_json = saida / "bertopic_vs_segmentos_latest.json"
    latest_md = saida / "RELATORIO_bertopic_vs_segmentos.md"

    payload = json.dumps(out, ensure_ascii=False, indent=2)
    json_path.write_text(payload, encoding="utf-8")
    latest_json.write_text(payload, encoding="utf-8")
    escrever_relatorio_md(out, md_path)
    escrever_relatorio_md(out, latest_md)

    # amostra de unidades para auditoria
    sample_units = []
    rng = np.random.default_rng(seed)
    for g in SEGMENTS:
        idxs = [i for i, lab in enumerate(golds) if lab == g]
        if not idxs:
            continue
        pick = rng.choice(idxs, size=min(2, len(idxs)), replace=False)
        for i in pick:
            sample_units.append(
                {
                    "gold": g,
                    "topic": topics[i],
                    "mapped": topic_to_gold.get(topics[i], "outro"),
                    "text": texts[i][:240],
                    "doc": doc_ids[i][:80],
                }
            )
    (saida / "sample_units.json").write_text(
        json.dumps(sample_units, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print(f"[run] JSON → {json_path}", flush=True)
    print(f"[run] MD   → {md_path}", flush=True)
    print(
        f"[run] veredito={conclusao['veredito']} nmi={metrics['nmi']} "
        f"purity={conclusao['mean_purity_gold']} ordem={conclusao['taxa_ordem_docs']}",
        flush=True,
    )
    return out


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Compara BERTopic/clustering com segmentos determinísticos PJe"
    )
    p.add_argument("--raiz", type=Path, default=AMOSTRAS_DEFAULT)
    p.add_argument("--saida", type=Path, default=SAIDA_DEFAULT)
    p.add_argument("--n-por-tipo", type=int, default=10)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--force-fallback",
        action="store_true",
        help="Força TF-IDF+NMF+KMeans (ignora BERTopic)",
    )
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        run(
            raiz=args.raiz,
            saida=args.saida,
            n_por_tipo=args.n_por_tipo,
            seed=args.seed,
            force_fallback=args.force_fallback,
        )
    except Exception as exc:  # noqa: BLE001
        print(f"[compara] ERRO: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
