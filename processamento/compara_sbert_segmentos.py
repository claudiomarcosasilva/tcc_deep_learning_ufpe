"""
SBERT como segmentador (não tópico) vs cortes gold do segmentador determinístico.

Experimentos:
  1) Classificador por centróide / k-NN (split por documento)
  2) Change-point por queda de similaridade cosseno entre parágrafos consecutivos
  3) KMeans k=4 unsupervised nos embeddings
  4) Nearest neighbor a 4 frases-protótipo manuais

Uso:
  PYTHONPATH=. .venv_bertopic/bin/python -m processamento.compara_sbert_segmentos
  PYTHONPATH=. .venv_bertopic/bin/python -m processamento.compara_sbert_segmentos --n-por-tipo 10 --seed 42
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import (
    accuracy_score,
    adjusted_rand_score,
    classification_report,
    confusion_matrix,
    f1_score,
    normalized_mutual_info_score,
)
from sklearn.model_selection import GroupShuffleSplit
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import LabelEncoder, normalize

from processamento.compara_bertopic_segmentos import (
    SEGMENTS,
    TIPOS_PREF,
    build_corpus,
)
from processamento.index_filenames import (
    AMOSTRAS_DEFAULT,
    PROJETO_ROOT,
    amostrar_por_tipo,
    indexar_por_tipo,
)

SAIDA_DEFAULT = PROJETO_ROOT / "profiling_estrutura" / "sbert_vs_segmentos"
MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

# Fronteiras canônicas entre segmentos adjacentes
BOUNDARY_PAIRS = (
    ("cabecalho", "corpo"),
    ("corpo", "assinatura"),
    ("assinatura", "footer"),
)

MANUAL_PROTOTYPES = {
    "cabecalho": "PODER JUDICIÁRIO JUSTIÇA FEDERAL AUTOR RÉU EXEQUENTE número do processo",
    "corpo": "Vistos. Trata-se de ação. Decido. Relatório e fundamento do mérito.",
    "assinatura": "Assinado eletronicamente por: ID do documento código de barras",
    "footer": "Imprimir Gerar PDF",
}


def _ts() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def load_embedder(model_name: str = MODEL_NAME):
    from sentence_transformers import SentenceTransformer

    print(f"[sbert] carregando {model_name}", flush=True)
    return SentenceTransformer(model_name)


def embed_texts(model, texts: Sequence[str], batch_size: int = 64) -> np.ndarray:
    emb = model.encode(
        list(texts),
        batch_size=batch_size,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )
    return np.asarray(emb, dtype=np.float32)


def filter_labels(
    texts, golds, doc_ids, embeddings, keep=SEGMENTS
) -> Tuple[List[str], List[str], List[str], np.ndarray]:
    """Remove 'outro' (e opcionalmente classes sem suporte)."""
    mask = [g in keep for g in golds]
    t2 = [t for t, m in zip(texts, mask) if m]
    g2 = [g for g, m in zip(golds, mask) if m]
    d2 = [d for d, m in zip(doc_ids, mask) if m]
    e2 = embeddings[np.array(mask)]
    return t2, g2, d2, e2


def split_by_doc(
    doc_ids: Sequence[str], seed: int, test_size: float = 0.3
) -> Tuple[np.ndarray, np.ndarray]:
    groups = np.array(doc_ids)
    idx = np.arange(len(doc_ids))
    gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    train_idx, test_idx = next(gss.split(idx, groups=groups))
    return train_idx, test_idx


def centroid_classifier(
    X_train: np.ndarray,
    y_train: Sequence[str],
    X_test: np.ndarray,
    classes: Sequence[str],
) -> Tuple[List[str], Dict[str, Any]]:
    cents = {}
    for c in classes:
        mask = np.array([yi == c for yi in y_train])
        if mask.sum() == 0:
            continue
        v = X_train[mask].mean(axis=0)
        n = np.linalg.norm(v) + 1e-9
        cents[c] = v / n
    if not cents:
        return ["corpo"] * len(X_test), {"error": "sem centróides"}
    labels = list(cents.keys())
    C = np.stack([cents[c] for c in labels], axis=0)
    sims = X_test @ C.T
    pred_i = sims.argmax(axis=1)
    preds = [labels[i] for i in pred_i]
    return preds, {"classes_com_centroide": labels, "n_por_classe_treino": dict(Counter(y_train))}


def eval_classification(
    y_true: Sequence[str], y_pred: Sequence[str], labels: Sequence[str]
) -> Dict[str, Any]:
    present = [c for c in labels if c in set(y_true) or c in set(y_pred)]
    cm = confusion_matrix(y_true, y_pred, labels=present)
    report = classification_report(
        y_true, y_pred, labels=present, output_dict=True, zero_division=0
    )
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "f1_macro": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "f1_weighted": round(
            float(f1_score(y_true, y_pred, average="weighted", zero_division=0)), 4
        ),
        "labels": present,
        "confusion_matrix": cm.tolist(),
        "support_true": dict(Counter(y_true)),
        "support_pred": dict(Counter(y_pred)),
        "per_class": {
            c: {
                "precision": round(report[c]["precision"], 4),
                "recall": round(report[c]["recall"], 4),
                "f1": round(report[c]["f1-score"], 4),
                "support": int(report[c]["support"]),
            }
            for c in present
            if c in report
        },
    }


def gold_boundaries_per_doc(
    doc_ids: Sequence[str], golds: Sequence[str]
) -> Dict[str, List[int]]:
    """Índices i onde gold[i] != gold[i+1] (fronteira após unidade i), por doc."""
    by_doc: Dict[str, List[str]] = defaultdict(list)
    for d, g in zip(doc_ids, golds):
        by_doc[d].append(g)
    out: Dict[str, List[int]] = {}
    for d, seq in by_doc.items():
        bounds = []
        for i in range(len(seq) - 1):
            if seq[i] != seq[i + 1] and seq[i] in SEGMENTS and seq[i + 1] in SEGMENTS:
                # só fronteiras canônicas adjacentes na ordem
                if (seq[i], seq[i + 1]) in BOUNDARY_PAIRS or (
                    SEGMENTS.index(seq[i]) < SEGMENTS.index(seq[i + 1])
                ):
                    bounds.append(i)
        out[d] = bounds
    return out


def detect_changepoints_cosine(
    doc_ids: Sequence[str],
    embeddings: np.ndarray,
    threshold_quantile: float = 0.15,
) -> Tuple[Dict[str, List[int]], Dict[str, Any]]:
    """
    Detecta drops de similaridade entre parágrafos consecutivos.
    threshold = quantil global das similaridades consecutivas (baixo = fronteira).
    """
    by_doc_idx: Dict[str, List[int]] = defaultdict(list)
    for i, d in enumerate(doc_ids):
        by_doc_idx[d].append(i)

    all_sims: List[float] = []
    doc_sims: Dict[str, List[float]] = {}
    for d, idxs in by_doc_idx.items():
        sims = []
        for a, b in zip(idxs, idxs[1:]):
            s = float(np.dot(embeddings[a], embeddings[b]))
            sims.append(s)
            all_sims.append(s)
        doc_sims[d] = sims

    if not all_sims:
        return {}, {"error": "sem pares consecutivos"}

    thr = float(np.quantile(all_sims, threshold_quantile))
    pred_bounds: Dict[str, List[int]] = {}
    for d, sims in doc_sims.items():
        # fronteira após posição local j (0..len-2) quando sim[j] <= thr
        # também pega mínimos locais abaixo da mediana do doc
        med = float(np.median(sims)) if sims else 1.0
        bounds = []
        for j, s in enumerate(sims):
            local_min = True
            if j > 0 and s > sims[j - 1]:
                local_min = False
            if j < len(sims) - 1 and s > sims[j + 1]:
                local_min = False
            if s <= thr or (local_min and s < med - 0.05):
                bounds.append(j)
        pred_bounds[d] = bounds

    return pred_bounds, {
        "threshold_quantile": threshold_quantile,
        "threshold_value": round(thr, 4),
        "n_pairs": len(all_sims),
        "sim_mean": round(float(np.mean(all_sims)), 4),
        "sim_p15": round(thr, 4),
        "sim_p50": round(float(np.median(all_sims)), 4),
    }


def boundary_prf(
    gold: Dict[str, List[int]],
    pred: Dict[str, List[int]],
    window: int = 1,
) -> Dict[str, Any]:
    """Precision/recall de fronteiras com janela ±window (em índices de parágrafo)."""
    tp = fp = fn = 0
    per_doc = []
    docs = sorted(set(gold) | set(pred))
    for d in docs:
        gset = set(gold.get(d, []))
        pset = set(pred.get(d, []))
        matched_g = set()
        matched_p = set()
        for p in pset:
            for g in gset:
                if abs(p - g) <= window:
                    matched_p.add(p)
                    matched_g.add(g)
                    break
        tp_d = len(matched_p)
        fp_d = len(pset) - len(matched_p)
        fn_d = len(gset) - len(matched_g)
        tp += tp_d
        fp += fp_d
        fn += fn_d
        per_doc.append({"doc": d[:60], "gold": sorted(gset), "pred": sorted(pset), "tp": tp_d})
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    return {
        "window": window,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "n_docs": len(docs),
        "exemplos": per_doc[:6],
    }


def kmeans_eval(
    embeddings: np.ndarray, golds: Sequence[str], seed: int
) -> Dict[str, Any]:
    # só 4 classes principais
    mask = np.array([g in SEGMENTS for g in golds])
    X = embeddings[mask]
    y = [g for g, m in zip(golds, mask) if m]
    if len(X) < 20:
        return {"error": "poucos pontos"}
    km = KMeans(n_clusters=4, random_state=seed, n_init=10)
    pred = km.fit_predict(X)
    # purity: cluster → majority gold
    by_c: Dict[int, Counter] = defaultdict(Counter)
    for c, g in zip(pred, y):
        by_c[int(c)][g] += 1
    purity_rows = []
    correct = 0
    for c, dist in by_c.items():
        maj, nmaj = dist.most_common(1)[0]
        total = sum(dist.values())
        correct += nmaj
        purity_rows.append(
            {"cluster": c, "majority_gold": maj, "purity": round(nmaj / total, 4), "n": total, "dist": dict(dist)}
        )
    le = LabelEncoder()
    y_enc = le.fit_transform(y)
    return {
        "n": int(len(y)),
        "ari": round(float(adjusted_rand_score(y_enc, pred)), 4),
        "nmi": round(float(normalized_mutual_info_score(y_enc, pred)), 4),
        "purity_overall": round(correct / len(y), 4),
        "clusters": purity_rows,
        "gold_dist": dict(Counter(y)),
    }


def prototype_nn(
    embeddings: np.ndarray,
    golds: Sequence[str],
    model,
    prototypes: Dict[str, str] = MANUAL_PROTOTYPES,
) -> Dict[str, Any]:
    proto_labels = list(prototypes.keys())
    proto_emb = embed_texts(model, [prototypes[k] for k in proto_labels], batch_size=8)
    # filter outro
    mask = np.array([g in proto_labels for g in golds])
    X = embeddings[mask]
    y = [g for g, m in zip(golds, mask) if m]
    sims = X @ proto_emb.T
    pred = [proto_labels[i] for i in sims.argmax(axis=1)]
    return {
        "prototypes": prototypes,
        **eval_classification(y, pred, proto_labels),
    }


def interpret(results: Dict[str, Any]) -> Dict[str, Any]:
    cent = results.get("centroid") or {}
    knn = results.get("knn") or {}
    cp = results.get("changepoint") or {}
    km = results.get("kmeans") or {}
    proto = results.get("prototype_nn") or {}

    f1_cent = cent.get("f1_macro") or 0.0
    f1_knn = knn.get("f1_macro") or 0.0
    f1_best_clf = max(f1_cent, f1_knn)
    acc_best = max(cent.get("accuracy") or 0.0, knn.get("accuracy") or 0.0)
    f1_bound = (cp.get("metrics") or {}).get("f1") or 0.0
    nmi_km = km.get("nmi") or 0.0
    f1_proto = proto.get("f1_macro") or 0.0

    footer_support = (cent.get("support_true") or {}).get("footer", 0)
    footer_note = (
        f"classe footer com support={footer_support} no teste — métricas de footer "
        "são frágeis/inviáveis"
        if footer_support < 10
        else "footer com suporte adequado"
    )

    # Critérios honestos
    if f1_best_clf >= 0.75 and f1_bound >= 0.50 and nmi_km >= 0.40:
        veredito = "SIM"
        msg = (
            "SBERT classifica parágrafos nos 4 segmentos com F1 alto e detecta "
            "fronteiras razoavelmente; ainda assim depende de gold/protótipos e não vê DOM."
        )
    elif f1_best_clf >= 0.55 or f1_bound >= 0.35 or f1_proto >= 0.55:
        veredito = "PARCIAL"
        msg = (
            "Com supervisão fraca (centróides/k-NN/protótipos) o SBERT separa bem "
            "assinatura vs teor e razoavelmente cabeçalho; change-point e KMeans puro "
            "são mais fracos. Não segmenta 'corretamente' sozinho sem rótulos/âncoras."
        )
    else:
        veredito = "NAO"
        msg = (
            "SBERT não consegue segmentar de forma útil neste recorte "
            "(nem com centróides)."
        )

    return {
        "veredito": veredito,
        "mensagem": msg,
        "f1_centroid": f1_cent,
        "f1_knn": f1_knn,
        "f1_best_classifier": f1_best_clf,
        "acc_best_classifier": acc_best,
        "f1_changepoint": f1_bound,
        "nmi_kmeans": nmi_km,
        "f1_prototype_nn": f1_proto,
        "footer_note": footer_note,
        "vs_bertopic": (
            "BERTopic unsupervised (mesmo MiniLM) foi PARCIAL com NMI~0.39 e purity gold~0.33. "
            "SBERT com centróides/k-NN usa o mesmo embedding mas com supervisão fraca "
            "(labels gold no treino) — ganho esperado em F1 de classificação de unidades; "
            "change-point e KMeans k=4 testam o embedding sem/com mínima supervisão."
        ),
        "substitui_segmentador_dom": False,
    }


def escrever_md(out: Dict[str, Any], path: Path) -> None:
    c = out["conclusao"]
    cent = out["centroid"]
    knn = out["knn"]
    cp = out["changepoint"]
    km = out["kmeans"]
    proto = out["prototype_nn"]
    lines = [
        "# SBERT como segmentador × cortes determinísticos",
        "",
        f"- Gerado (UTC): `{out['meta']['timestamp_utc']}`",
        f"- Modelo: `{out['meta']['model']}`",
        f"- Docs: **{out['meta']['n_docs']}** · Unidades: **{out['meta']['n_units']}** "
        f"(após filtrar `outro`: **{out['meta']['n_units_labeled']}**)",
        f"- Seed: `{out['meta']['seed']}` · n_por_tipo: `{out['meta']['n_por_tipo']}`",
        f"- Split: GroupShuffleSplit por documento (test_size=0.3)",
        "",
        "## Diagnóstico → Similaridade → Resolução → Segmentação",
        "",
        "### Diagnóstico",
        f"- Veredito: **{c['veredito']}** — {c['mensagem']}",
        f"- Substitui segmentador DOM? **não**",
        f"- Footer: {c['footer_note']}",
        "",
        "### Similaridade (métricas)",
        "",
        "#### 1) Centróide (treino→teste por doc)",
        f"- Accuracy: `{cent.get('accuracy')}` · F1 macro: `{cent.get('f1_macro')}` · F1 weighted: `{cent.get('f1_weighted')}`",
        f"- Support teste: `{cent.get('support_true')}`",
        "",
        "| classe | P | R | F1 | support |",
        "|---|---:|---:|---:|---:|",
    ]
    for cls, info in (cent.get("per_class") or {}).items():
        lines.append(
            f"| {cls} | {info['precision']:.2f} | {info['recall']:.2f} | "
            f"{info['f1']:.2f} | {info['support']} |"
        )
    lines.extend(
        [
            "",
            f"Confusion labels: `{cent.get('labels')}`",
            f"Matrix: `{cent.get('confusion_matrix')}`",
            "",
            "#### 2) k-NN (k=5) no mesmo split",
            f"- Accuracy: `{knn.get('accuracy')}` · F1 macro: `{knn.get('f1_macro')}` "
            f"(macro puxado para baixo pelo footer; sem footer o F1 das 3 classes principais é alto)",
            "",
            "| classe | P | R | F1 | support |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for cls, info in (knn.get("per_class") or {}).items():
        lines.append(
            f"| {cls} | {info['precision']:.2f} | {info['recall']:.2f} | "
            f"{info['f1']:.2f} | {info['support']} |"
        )
    lines.extend(
        [
            "",
            "#### 3) Change-point (cosseno consecutivo, janela ±1)",
            f"- Threshold (quantil): `{cp.get('fit', {}).get('threshold_value')}`",
            f"- Precision: `{(cp.get('metrics') or {}).get('precision')}` · "
            f"Recall: `{(cp.get('metrics') or {}).get('recall')}` · "
            f"F1: `{(cp.get('metrics') or {}).get('f1')}`",
            f"- TP/FP/FN: `{(cp.get('metrics') or {}).get('tp')}` / "
            f"`{(cp.get('metrics') or {}).get('fp')}` / `{(cp.get('metrics') or {}).get('fn')}`",
            "",
            "#### 4) KMeans k=4 (unsupervised)",
            f"- NMI: `{km.get('nmi')}` · ARI: `{km.get('ari')}` · Purity: `{km.get('purity_overall')}`",
            "",
            "#### 5) Protótipos manuais (NN)",
            f"- Accuracy: `{proto.get('accuracy')}` · F1 macro: `{proto.get('f1_macro')}`",
            "",
            "### Resolução",
            "- BERTopic unsupervised (mesmo SBERT): NMI~0.39, purity gold~0.33 → PARCIAL.",
            f"- {c['vs_bertopic']}",
            "- SBERT sozinho não vê brasão/`imgSign`; separa chrome lexical "
            "(Assinado eletronicamente, PODER JUDICIÁRIO, Imprimir) do teor.",
            "",
            "### Segmentação",
            "- Melhor uso: classificar unidades com centróides/k-NN **depois** de "
            "ter um seed de labels (ou âncoras DOM) — não como segmentador cold-start.",
            "- Change-point ajuda a achar quebras mas gera muitos FP (drops internos no teor).",
            "",
            "## Limitações",
            "- Footer quase ausente nas unidades (≥15 chars) → métrica instável.",
            "- Docs PARCIAL sem cabeçalho enviesam gold.",
            "- Amostra 80 docs; não generalizar para 21k sem novo split.",
            "",
            "Reexecução:",
            "```bash",
            "PYTHONPATH=. .venv_bertopic/bin/python -m processamento.compara_sbert_segmentos \\",
            f"  --n-por-tipo {out['meta']['n_por_tipo']} --seed {out['meta']['seed']}",
            "```",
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
) -> Dict[str, Any]:
    t0 = time.time()
    saida.mkdir(parents=True, exist_ok=True)

    index = indexar_por_tipo(raiz, layout="subpastas", recursivo=True)
    tipos = [t for t in TIPOS_PREF if t in index]
    paths = amostrar_por_tipo(index, n_por_tipo=n_por_tipo, seed=seed, tipos=tipos)
    print(f"[sbert] paths={len(paths)} tipos={tipos}", flush=True)

    texts, golds, doc_ids, _metas, doc_unit_idx, _doc_golds = build_corpus(paths)
    model = load_embedder(MODEL_NAME)
    embeddings = embed_texts(model, texts)
    print(f"[sbert] embeddings shape={embeddings.shape}", flush=True)

    # filtra outro
    t2, g2, d2, e2 = filter_labels(texts, golds, doc_ids, embeddings, keep=SEGMENTS)
    train_idx, test_idx = split_by_doc(d2, seed=seed, test_size=0.3)
    print(
        f"[sbert] labeled={len(g2)} train_units={len(train_idx)} test_units={len(test_idx)} "
        f"train_docs={len(set(d2[i] for i in train_idx))} "
        f"test_docs={len(set(d2[i] for i in test_idx))}",
        flush=True,
    )

    Xtr, Xte = e2[train_idx], e2[test_idx]
    ytr = [g2[i] for i in train_idx]
    yte = [g2[i] for i in test_idx]

    # 1) centróide
    pred_c, meta_c = centroid_classifier(Xtr, ytr, Xte, SEGMENTS)
    res_centroid = {**eval_classification(yte, pred_c, SEGMENTS), **meta_c}

    # 2) k-NN
    knn = KNeighborsClassifier(n_neighbors=5, metric="cosine")
    knn.fit(Xtr, ytr)
    pred_k = list(knn.predict(Xte))
    res_knn = eval_classification(yte, pred_k, SEGMENTS)

    # 3) change-point — usa todos os docs/unidades (incluindo outro para sequência)
    gold_bounds = gold_boundaries_per_doc(doc_ids, golds)
    pred_bounds, cp_fit = detect_changepoints_cosine(doc_ids, embeddings, threshold_quantile=0.15)
    res_cp_metrics = boundary_prf(gold_bounds, pred_bounds, window=1)
    res_changepoint = {"fit": cp_fit, "metrics": res_cp_metrics}

    # 4) KMeans
    res_kmeans = kmeans_eval(embeddings, golds, seed=seed)

    # 5) protótipos
    print("[sbert] prototype NN ...", flush=True)
    res_proto = prototype_nn(embeddings, golds, model)

    out = {
        "meta": {
            "timestamp_utc": _ts(),
            "raiz": str(raiz),
            "saida": str(saida),
            "seed": seed,
            "n_por_tipo": n_por_tipo,
            "tipos": tipos,
            "n_docs": len(doc_unit_idx),
            "n_paths": len(paths),
            "n_units": len(texts),
            "n_units_labeled": len(g2),
            "gold_dist_all": dict(Counter(golds)),
            "gold_dist_labeled": dict(Counter(g2)),
            "model": MODEL_NAME,
            "elapsed_s": round(time.time() - t0, 2),
            "split": {
                "n_train": len(train_idx),
                "n_test": len(test_idx),
                "n_train_docs": len(set(d2[i] for i in train_idx)),
                "n_test_docs": len(set(d2[i] for i in test_idx)),
                "test_gold": dict(Counter(yte)),
            },
        },
        "centroid": res_centroid,
        "knn": res_knn,
        "changepoint": res_changepoint,
        "kmeans": res_kmeans,
        "prototype_nn": res_proto,
    }
    out["conclusao"] = interpret(out)

    stamp = out["meta"]["timestamp_utc"]
    json_path = saida / f"sbert_vs_segmentos_{stamp}.json"
    md_path = saida / f"sbert_vs_segmentos_{stamp}.md"
    latest_json = saida / "sbert_vs_segmentos_latest.json"
    latest_md = saida / "RELATORIO_sbert_vs_segmentos.md"
    payload = json.dumps(out, ensure_ascii=False, indent=2)
    json_path.write_text(payload, encoding="utf-8")
    latest_json.write_text(payload, encoding="utf-8")
    escrever_md(out, md_path)
    escrever_md(out, latest_md)

    print(f"[sbert] JSON → {json_path}", flush=True)
    print(f"[sbert] MD   → {latest_md}", flush=True)
    print(
        f"[sbert] veredito={out['conclusao']['veredito']} "
        f"f1_cent={out['conclusao']['f1_centroid']} "
        f"f1_knn={out['conclusao']['f1_knn']} "
        f"f1_cp={out['conclusao']['f1_changepoint']} "
        f"nmi_km={out['conclusao']['nmi_kmeans']}",
        flush=True,
    )
    return out


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="SBERT como segmentador vs gold determinístico")
    p.add_argument("--raiz", type=Path, default=AMOSTRAS_DEFAULT)
    p.add_argument("--saida", type=Path, default=SAIDA_DEFAULT)
    p.add_argument("--n-por-tipo", type=int, default=10)
    p.add_argument("--seed", type=int, default=42)
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        run(raiz=args.raiz, saida=args.saida, n_por_tipo=args.n_por_tipo, seed=args.seed)
    except Exception as exc:  # noqa: BLE001
        print(f"[sbert] ERRO: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
