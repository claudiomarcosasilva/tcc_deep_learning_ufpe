#!/usr/bin/env python3
"""Telemetria autocontida, avaliação multi-eixo e diagnóstico de viabilidade (Classificação).

Módulo 100% portável (stdlib + NumPy, PyTorch sob demanda). Espelha os indicadores
científicos de `telemetria_ner.py` e `telemetria_segmentacao.py` (ECE 15 bins,
Brier score, ROC-AUC macro OvR, PR-AUC macro, reliability diagram, OOV `[UNK]` rate,
VRAM e latências p50/p95/p99), estendidos com os recortes específicos da `taxonomia_v1`:
  - `md5` vistos vs. inéditos
  - quartis de pseudo-perplexidade (`Q1..Q4`)
  - origem do rótulo (`cabeca` vs. `cauda_reconvergida`)
  - arquétipos de etiquetas e truncamento `cabeca_cauda`
  - otimização de *logit adjustment* e viabilidade RTX 5060 Ti vs. L40.
"""

from __future__ import annotations

import importlib
import math
import os
import platform
import socket
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

BINS_ECE = 15


# ---------------------------------------------------------------------------
# Helpers portáteis de ambiente, hardware, modelo e latência
# ---------------------------------------------------------------------------

def _versao_modulo(nome: str) -> str:
    try:
        mod = importlib.import_module(nome)
        return str(getattr(mod, "__version__", "instalado"))
    except ImportError:
        return "ausente"


def _ler_cpu_linux() -> tuple[str, int, int]:
    modelo = platform.processor() or "desconhecido"
    fisicos: set[tuple[str, str]] = set()
    logicos = 0
    bloco: dict[str, str] = {}

    def fechar() -> None:
        nonlocal modelo, logicos
        if "processor" not in bloco:
            return
        logicos += 1
        if bloco.get("model name"):
            modelo = bloco["model name"]
        fisicos.add((bloco.get("physical id", "0"), bloco.get("core id", bloco["processor"])))

    try:
        linhas = Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines()
    except OSError:
        nucleos = os.cpu_count() or 1
        return modelo, nucleos, nucleos

    for linha in linhas:
        if not linha.strip():
            fechar()
            bloco = {}
            continue
        if ":" in linha:
            k, v = linha.split(":", 1)
            bloco[k.strip()] = v.strip()
    fechar()
    if logicos == 0:
        logicos = os.cpu_count() or 1
    return modelo, max(1, len(fisicos)), logicos


def _ler_ram_gb() -> float | None:
    try:
        for ln in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            if ln.startswith("MemTotal:"):
                kb = int(ln.split()[1])
                return round(kb / (1024 ** 2), 2)
    except OSError:
        return None
    return None


def coletar_perfil_ambiente() -> dict[str, Any]:
    cpu_nome, cpu_fisicos, cpu_logicos = _ler_cpu_linux()
    gpu_info: dict[str, Any] = {
        "disponivel": False,
        "nome": None,
        "vram_total_mb": None,
        "vram_total_gib": None,
        "compute_capability": None,
        "bf16_suportado": False,
    }
    try:
        import torch

        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            total_mb = float(props.total_memory) / (1024 ** 2)
            gpu_info = {
                "disponivel": True,
                "nome": str(torch.cuda.get_device_name(0)),
                "vram_total_mb": round(total_mb, 1),
                "vram_total_gib": round(float(props.total_memory) / (1024 ** 3), 3),
                "compute_capability": f"{props.major}.{props.minor}",
                "bf16_suportado": bool(torch.cuda.is_bf16_supported()),
            }
    except Exception:
        pass

    return {
        "hostname": socket.gethostname(),
        "os": f"{platform.system()}-{platform.release()}-{platform.machine()}",
        "python": platform.python_version(),
        "pacotes": {
            "torch": _versao_modulo("torch"),
            "transformers": _versao_modulo("transformers"),
            "numpy": _versao_modulo("numpy"),
        },
        "cpu": {
            "modelo": cpu_nome,
            "nucleos_fisicos": cpu_fisicos,
            "threads_logicas": cpu_logicos,
        },
        "ram_total_gb": _ler_ram_gb(),
        "gpu": gpu_info,
    }


def ler_vram_mb() -> dict[str, float | None]:
    try:
        import torch

        if not torch.cuda.is_available():
            return {
                "allocated_mb": None,
                "reserved_mb": None,
                "peak_allocated_mb": None,
                "peak_reserved_mb": None,
                "total_mb": None,
            }
        props = torch.cuda.get_device_properties(0)
        mib = 1024 ** 2
        return {
            "allocated_mb": round(torch.cuda.memory_allocated(0) / mib, 2),
            "reserved_mb": round(torch.cuda.memory_reserved(0) / mib, 2),
            "peak_allocated_mb": round(torch.cuda.max_memory_allocated(0) / mib, 2),
            "peak_reserved_mb": round(torch.cuda.max_memory_reserved(0) / mib, 2),
            "total_mb": round(props.total_memory / mib, 2),
        }
    except Exception:
        return {
            "allocated_mb": None,
            "reserved_mb": None,
            "peak_allocated_mb": None,
            "peak_reserved_mb": None,
            "total_mb": None,
        }


def contar_parametros(modelo: Any) -> dict[str, int]:
    total = 0
    treinaveis = 0
    emb = 0
    cabeca = 0
    for nome, p in modelo.named_parameters():
        n = int(p.numel())
        total += n
        if p.requires_grad:
            treinaveis += n
        if "embeddings" in nome:
            emb += n
        if nome.startswith("classifier") or ".classifier." in nome:
            cabeca += n
    return {
        "total": total,
        "treinaveis": treinaveis,
        "embeddings": emb,
        "encoder": max(0, total - emb - cabeca),
        "cabeca_cls": cabeca,
    }


def calcular_tamanho_pasta_mb(pasta: Path) -> float:
    p = Path(pasta)
    if not p.is_dir():
        return 0.0
    total = sum(f.stat().st_size for f in p.rglob("*") if f.is_file())
    return round(total / (1024 ** 2), 2)


def resumir_latencias_ms(latencias_ms: list[float]) -> dict[str, Any]:
    if not latencias_ms:
        return {"n": 0, "media": None, "p50": None, "p95": None, "p99": None, "min": None, "max": None}
    arr = np.sort(np.asarray(latencias_ms, dtype=np.float64))
    return {
        "n": int(arr.size),
        "media": round(float(np.mean(arr)), 3),
        "p50": round(float(np.percentile(arr, 50)), 3),
        "p95": round(float(np.percentile(arr, 95)), 3),
        "p99": round(float(np.percentile(arr, 99)), 3),
        "min": round(float(arr[0]), 3),
        "max": round(float(arr[-1]), 3),
    }


# ---------------------------------------------------------------------------
# Métricas de classificação, curvas OvR e ECE
# ---------------------------------------------------------------------------

def _softmax_estavel(logits: np.ndarray) -> np.ndarray:
    x = np.asarray(logits, dtype=np.float64)
    m = np.max(x, axis=1, keepdims=True)
    e = np.exp(x - m)
    return e / np.sum(e, axis=1, keepdims=True)


def _roc_auc_de_hist(pos_hist: np.ndarray, neg_hist: np.ndarray) -> float | None:
    tot_pos = float(np.sum(pos_hist))
    tot_neg = float(np.sum(neg_hist))
    if tot_pos <= 0 or tot_neg <= 0:
        return None
    # Scores maiores ficam nos índices maiores -> percorrer do maior bin para o menor
    tps = np.cumsum(pos_hist[::-1])
    fps = np.cumsum(neg_hist[::-1])
    tpr = np.concatenate(([0.0], tps / tot_pos))
    fpr = np.concatenate(([0.0], fps / tot_neg))
    auc = float(np.trapezoid(tpr, fpr)) if hasattr(np, "trapezoid") else float(np.trapz(tpr, fpr))
    return auc


def _pr_auc_de_hist(pos_hist: np.ndarray, neg_hist: np.ndarray) -> float | None:
    tot_pos = float(np.sum(pos_hist))
    if tot_pos <= 0:
        return None
    tps = np.cumsum(pos_hist[::-1])
    fps = np.cumsum(neg_hist[::-1])
    denom = tps + fps
    prec = np.where(denom > 0, tps / np.maximum(denom, 1.0), 1.0)
    rec = tps / tot_pos
    rec_prev = np.concatenate(([0.0], rec[:-1]))
    ap = float(np.sum((rec - rec_prev) * prec))
    return ap


def _metricas_vetor_f1(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    n_classes: int,
) -> dict[str, Any]:
    if y_true.size == 0:
        return {
            "n_docs": 0,
            "n_classes_ativas": 0,
            "f1_macro": 0.0,
            "f1_weighted": 0.0,
            "precision_macro": 0.0,
            "recall_macro": 0.0,
            "accuracy": 0.0,
        }

    tp = np.zeros(n_classes, dtype=np.int64)
    fp = np.zeros(n_classes, dtype=np.int64)
    fn = np.zeros(n_classes, dtype=np.int64)
    sup = np.bincount(y_true, minlength=n_classes).astype(np.int64)
    pred_cnt = np.bincount(y_pred, minlength=n_classes).astype(np.int64)

    acertos_mask = y_true == y_pred
    if np.any(acertos_mask):
        tp = np.bincount(y_true[acertos_mask], minlength=n_classes).astype(np.int64)
    fp = pred_cnt - tp
    fn = sup - tp

    ativos = sup > 0
    prec = np.where((tp + fp) > 0, tp / np.maximum(tp + fp, 1), 0.0)
    rec = np.where(sup > 0, tp / np.maximum(sup, 1), 0.0)
    f1 = np.where((prec + rec) > 0, 2.0 * prec * rec / np.maximum(prec + rec, 1e-12), 0.0)

    tot = int(y_true.size)
    f1_macro = float(np.mean(f1[ativos])) if np.any(ativos) else 0.0
    prec_macro = float(np.mean(prec[ativos])) if np.any(ativos) else 0.0
    rec_macro = float(np.mean(rec[ativos])) if np.any(ativos) else 0.0
    f1_weighted = float(np.sum(f1 * sup) / max(1, tot))
    acc = float(np.mean(acertos_mask))

    return {
        "n_docs": tot,
        "n_classes_ativas": int(np.count_nonzero(ativos)),
        "f1_macro": round(f1_macro, 6),
        "f1_weighted": round(f1_weighted, 6),
        "precision_macro": round(prec_macro, 6),
        "recall_macro": round(rec_macro, 6),
        "accuracy": round(acc, 6),
    }


class AcumuladorTelemetriaCls:
    """Acumulador de predições e probabilidades por lote para avaliação multi-eixo."""

    def __init__(
        self,
        *,
        id2label: dict[str, str] | dict[int, str],
        arquetipo_por_label: dict[str, str] | None = None,
        n_bins_ece: int = BINS_ECE,
        n_bins_curva: int = 200,
    ) -> None:
        self.id2label = {int(k): str(v) for k, v in id2label.items()}
        self.n_classes = len(self.id2label)
        self.arquetipo_por_label = dict(arquetipo_por_label or {})
        self.n_bins_ece = int(n_bins_ece)
        self.n_bins_curva = int(n_bins_curva)

        self._logits: list[np.ndarray] = []
        self._y_true: list[np.ndarray] = []
        self._y_pred: list[np.ndarray] = []
        self._confianca: list[np.ndarray] = []
        self._top3_hit: list[np.ndarray] = []
        self._nll: list[np.ndarray] = []
        self._brier: list[np.ndarray] = []
        self._flags: list[np.ndarray] = []
        self._ppl: list[np.ndarray] = []
        self._rank_ppl: list[np.ndarray] = []
        self._lengths: list[np.ndarray] = []
        self._indices: list[np.ndarray] = []

        self.ece_counts = np.zeros(self.n_bins_ece, dtype=np.int64)
        self.ece_conf_sum = np.zeros(self.n_bins_ece, dtype=np.float64)
        self.ece_acc_sum = np.zeros(self.n_bins_ece, dtype=np.float64)

        self.pos_hist = np.zeros((self.n_classes, self.n_bins_curva), dtype=np.int64)
        self.neg_hist = np.zeros((self.n_classes, self.n_bins_curva), dtype=np.int64)

        self.subtokens_totais = 0
        self.subtokens_unk = 0

    def atualizar(
        self,
        *,
        logits_np: np.ndarray,
        y_true_np: np.ndarray,
        flags_np: np.ndarray,
        ppl_np: np.ndarray,
        rank_ppl_np: np.ndarray,
        lengths_np: np.ndarray,
        subtokens_totais: int = 0,
        subtokens_unk: int = 0,
        indices_np: np.ndarray | None = None,
    ) -> None:
        logits = np.asarray(logits_np, dtype=np.float32)
        y_true = np.asarray(y_true_np, dtype=np.int64)
        probs = _softmax_estavel(logits)

        bs = y_true.shape[0]
        row_idx = np.arange(bs)
        y_pred = np.argmax(probs, axis=1).astype(np.int64)
        conf = probs[row_idx, y_pred]
        p_true = np.clip(probs[row_idx, y_true], 1e-12, 1.0)
        nll = -np.log(p_true)
        brier = 1.0 - 2.0 * probs[row_idx, y_true] + np.sum(probs ** 2, axis=1)

        k_top3 = min(3, self.n_classes)
        top3_idx = np.argpartition(probs, -k_top3, axis=1)[:, -k_top3:]
        top3_hit = np.any(top3_idx == y_true[:, None], axis=1)

        # ECE bins
        bin_ids = np.clip((conf * self.n_bins_ece).astype(np.int64), 0, self.n_bins_ece - 1)
        acertos = (y_pred == y_true).astype(np.float64)
        for b_id, c_val, ok_val in zip(bin_ids, conf, acertos):
            self.ece_counts[b_id] += 1
            self.ece_conf_sum[b_id] += float(c_val)
            self.ece_acc_sum[b_id] += float(ok_val)

        # Histogramas OvR por classe
        prob_bins = np.clip((probs * self.n_bins_curva).astype(np.int64), 0, self.n_bins_curva - 1)
        for c_id in range(self.n_classes):
            is_pos = y_true == c_id
            bins_c = prob_bins[:, c_id]
            if np.any(is_pos):
                self.pos_hist[c_id] += np.bincount(bins_c[is_pos], minlength=self.n_bins_curva)
            if np.any(~is_pos):
                self.neg_hist[c_id] += np.bincount(bins_c[~is_pos], minlength=self.n_bins_curva)

        self._logits.append(logits)
        self._y_true.append(y_true)
        self._y_pred.append(y_pred)
        self._confianca.append(conf.astype(np.float32))
        self._top3_hit.append(top3_hit)
        self._nll.append(nll.astype(np.float32))
        self._brier.append(brier.astype(np.float32))
        self._flags.append(np.asarray(flags_np, dtype=np.uint8))
        self._ppl.append(np.asarray(ppl_np, dtype=np.float32))
        self._rank_ppl.append(np.asarray(rank_ppl_np, dtype=np.float32))
        self._lengths.append(np.asarray(lengths_np, dtype=np.int32))
        if indices_np is not None:
            self._indices.append(np.asarray(indices_np, dtype=np.int64))

        self.subtokens_totais += int(subtokens_totais)
        self.subtokens_unk += int(subtokens_unk)

    def obter_vetores(self) -> dict[str, np.ndarray]:
        return {
            "logits": np.vstack(self._logits),
            "y_true": np.concatenate(self._y_true),
            "y_pred": np.concatenate(self._y_pred),
            "confianca": np.concatenate(self._confianca),
            "top3_hit": np.concatenate(self._top3_hit),
            "nll": np.concatenate(self._nll),
            "brier": np.concatenate(self._brier),
            "flags": np.vstack(self._flags),
            "ppl": np.concatenate(self._ppl),
            "rank_ppl": np.concatenate(self._rank_ppl),
            "lengths": np.concatenate(self._lengths),
            "indices": np.concatenate(self._indices) if self._indices else np.zeros((0,), dtype=np.int64),
        }

    def finalizar(self) -> dict[str, Any]:
        vet = self.obter_vetores()
        y_true = vet["y_true"]
        y_pred = vet["y_pred"]
        conf = vet["confianca"]
        top3_hit = vet["top3_hit"]
        nll = vet["nll"]
        brier = vet["brier"]
        flags = vet["flags"]
        ppl = vet["ppl"]
        rank_ppl = vet["rank_ppl"]
        lengths = vet["lengths"]
        n_total = int(y_true.size)

        glob = _metricas_vetor_f1(y_true, y_pred, self.n_classes)
        glob["top3_accuracy"] = round(float(np.mean(top3_hit)), 6) if n_total else 0.0
        glob["eval_loss_nll"] = round(float(np.mean(nll)), 6) if n_total else 0.0
        glob["brier_score"] = round(float(np.mean(brier)), 6) if n_total else 0.0

        ece = 0.0
        reliability = []
        for b_idx in range(self.n_bins_ece):
            cnt = int(self.ece_counts[b_idx])
            if cnt > 0:
                avg_c = float(self.ece_conf_sum[b_idx] / cnt)
                avg_a = float(self.ece_acc_sum[b_idx] / cnt)
                ece += (cnt / max(1, n_total)) * abs(avg_a - avg_c)
            else:
                avg_c = None
                avg_a = None
            reliability.append(
                {
                    "bin": b_idx,
                    "intervalo": [round(b_idx / self.n_bins_ece, 4), round((b_idx + 1) / self.n_bins_ece, 4)],
                    "count": cnt,
                    "confianca_media": round(avg_c, 6) if avg_c is not None else None,
                    "acuracia_media": round(avg_a, 6) if avg_a is not None else None,
                }
            )
        glob["expected_calibration_error_ece"] = round(float(ece), 6)

        rocs = []
        prs = []
        for c_id in range(self.n_classes):
            ra = _roc_auc_de_hist(self.pos_hist[c_id], self.neg_hist[c_id])
            pa = _pr_auc_de_hist(self.pos_hist[c_id], self.neg_hist[c_id])
            if ra is not None:
                rocs.append(ra)
            if pa is not None:
                prs.append(pa)
        glob["roc_auc_macro_ovr"] = round(float(sum(rocs) / len(rocs)), 6) if rocs else None
        glob["pr_auc_macro"] = round(float(sum(prs) / len(prs)), 6) if prs else None
        glob["oov_unk_token_rate"] = round(
            self.subtokens_unk / max(1, self.subtokens_totais), 6
        ) if self.subtokens_totais > 0 else 0.0
        glob["subtokens_totais"] = self.subtokens_totais
        glob["subtokens_unk"] = self.subtokens_unk
        glob["reliability_diagram"] = reliability

        def _recorte(mask: np.ndarray) -> dict[str, Any]:
            if not np.any(mask):
                return {"n_docs": 0}
            m = _metricas_vetor_f1(y_true[mask], y_pred[mask], self.n_classes)
            m["top3_accuracy"] = round(float(np.mean(top3_hit[mask])), 6)
            m["eval_loss_nll"] = round(float(np.mean(nll[mask])), 6)
            return m

        # 1. MD5 vistos vs inéditos (flag col 2)
        mask_ined = flags[:, 2] == 1
        rec_visto = _recorte(~mask_ined)
        rec_ined = _recorte(mask_ined)
        delta_md5 = (
            round(float(rec_visto["f1_macro"]) - float(rec_ined["f1_macro"]), 6)
            if rec_visto.get("n_docs", 0) > 0 and rec_ined.get("n_docs", 0) > 0
            else None
        )

        # 2. Quartis de PPL (rank_ppl)
        por_quartil = {
            "Q1_facil": _recorte(rank_ppl < 0.25),
            "Q2_medio_baixo": _recorte((rank_ppl >= 0.25) & (rank_ppl < 0.50)),
            "Q3_medio_alto": _recorte((rank_ppl >= 0.50) & (rank_ppl < 0.75)),
            "Q4_complexo": _recorte(rank_ppl >= 0.75),
        }

        # 3. Origem do rótulo (flag col 0)
        por_origem = {
            "cabeca": _recorte(flags[:, 0] < 2),
            "cauda_reconvergida": _recorte(flags[:, 0] == 2),
        }

        # 4. Truncamento (flag col 3)
        por_trunc = {
            "completo_ate_512": _recorte(flags[:, 3] == 0),
            "truncado_cabeca_cauda": _recorte(flags[:, 3] == 1),
        }

        # 5. Faixas de comprimento
        por_comp = {
            "001_128": _recorte(lengths <= 128),
            "129_256": _recorte((lengths > 128) & (lengths <= 256)),
            "257_384": _recorte((lengths > 256) & (lengths <= 384)),
            "385_512": _recorte(lengths > 384),
        }

        # 6. Por arquétipo de classe
        por_arquetipo: dict[str, Any] = {}
        if self.arquetipo_por_label:
            arq_por_id = {
                cid: self.arquetipo_por_label.get(lbl, "intermediaria")
                for cid, lbl in self.id2label.items()
            }
            arq_vec = np.array([arq_por_id[int(cid)] for cid in y_true], dtype=object)
            for arq_nome in sorted(set(arq_por_id.values())):
                por_arquetipo[arq_nome] = _recorte(arq_vec == arq_nome)

        # 7. Métricas detalhadas por classe + confusões
        por_classe: list[dict[str, Any]] = []
        for cid in range(self.n_classes):
            lbl = self.id2label[cid]
            sup_c = int(np.count_nonzero(y_true == cid))
            pred_c = int(np.count_nonzero(y_pred == cid))
            tp_c = int(np.count_nonzero((y_true == cid) & (y_pred == cid)))
            pr_c = tp_c / pred_c if pred_c > 0 else 0.0
            rc_c = tp_c / sup_c if sup_c > 0 else 0.0
            f1_c = (2.0 * pr_c * rc_c / (pr_c + rc_c)) if (pr_c + rc_c) > 0 else 0.0

            m_in_c = (y_true == cid) & mask_ined
            sup_in_c = int(np.count_nonzero(m_in_c))
            if sup_in_c > 0:
                pred_in_c = int(np.count_nonzero((y_pred == cid) & mask_ined))
                tp_in_c = int(np.count_nonzero(m_in_c & (y_pred == cid)))
                pr_in = tp_in_c / pred_in_c if pred_in_c > 0 else 0.0
                rc_in = tp_in_c / sup_in_c
                f1_in = (2.0 * pr_in * rc_in / (pr_in + rc_in)) if (pr_in + rc_in) > 0 else 0.0
            else:
                f1_in = None

            ppls_c = ppl[(y_true == cid) & (ppl > 0)]
            por_classe.append(
                {
                    "label_id": cid,
                    "label": lbl,
                    "arquetipo": self.arquetipo_por_label.get(lbl, "intermediaria"),
                    "support": sup_c,
                    "precision": round(pr_c, 4),
                    "recall": round(rc_c, 4),
                    "f1": round(f1_c, 4),
                    "support_md5_inedito": sup_in_c,
                    "f1_md5_inedito": round(f1_in, 4) if f1_in is not None else None,
                    "ppl_mediana": round(float(np.median(ppls_c)), 4) if ppls_c.size > 0 else None,
                }
            )

        classes_com_sup = [c for c in por_classe if c["support"] > 0]
        top10_piores = sorted(classes_com_sup, key=lambda x: (x["f1"], x["support"]))[:10]
        top10_melhores = sorted(classes_com_sup, key=lambda x: (-x["f1"], -x["support"]))[:10]

        confusoes = Counter()
        err_mask = y_true != y_pred
        for yt, yp in zip(y_true[err_mask].tolist(), y_pred[err_mask].tolist()):
            confusoes[(self.id2label[yt], self.id2label[yp])] += 1
        top30_conf = [
            {"real": r, "predito": p, "ocorrencias": q}
            for (r, p), q in confusoes.most_common(30)
        ]

        return {
            "globais": glob,
            "por_md5": {
                "md5_visto": rec_visto,
                "md5_inedito": rec_ined,
                "delta_f1_macro_visto_menos_inedito": delta_md5,
            },
            "por_quartil_ppl": por_quartil,
            "por_origem_rotulo": por_origem,
            "por_truncamento": por_trunc,
            "por_faixa_comprimento": por_comp,
            "por_arquetipo": por_arquetipo,
            "por_classe": por_classe,
            "top_10_piores_classes": top10_piores,
            "top_10_melhores_classes": top10_melhores,
            "top_30_confusoes": top30_conf,
        }

    def extrair_erros_nominais(
        self,
        *,
        docs_meta: list[dict[str, Any]] | None = None,
        limite: int = 100,
    ) -> list[dict[str, Any]]:
        vet = self.obter_vetores()
        y_true = vet["y_true"]
        y_pred = vet["y_pred"]
        conf = vet["confianca"]
        ppl = vet["ppl"]
        flags = vet["flags"]
        indices = vet["indices"]

        err_pos = np.where(y_true != y_pred)[0]
        if err_pos.size == 0:
            return []
        ordem = err_pos[np.argsort(-conf[err_pos])][:limite]

        meta_por_idx = {i: m for i, m in enumerate(docs_meta)} if docs_meta else {}
        saida = []
        for pos in ordem.tolist():
            g_idx = int(indices[pos]) if indices.size > pos else pos
            meta = meta_por_idx.get(g_idx, {})
            saida.append(
                {
                    "indice_bucket": g_idx,
                    "nome_do_arquivo": meta.get("nome_do_arquivo"),
                    "processo_id": meta.get("processo_id"),
                    "md5": meta.get("md5"),
                    "tipo_documento_pje": meta.get("tipo_documento_pje"),
                    "md5_inedito": bool(flags[pos, 2]),
                    "label_real": self.id2label[int(y_true[pos])],
                    "label_predito": self.id2label[int(y_pred[pos])],
                    "confianca_predicao": round(float(conf[pos]), 4),
                    "ppl": round(float(ppl[pos]), 4) if float(ppl[pos]) > 0 else None,
                }
            )
        return saida


# ---------------------------------------------------------------------------
# Logit Adjustment pós-treino & Diagnóstico de viabilidade / melhorias
# ---------------------------------------------------------------------------

def otimizar_logit_adjustment(
    *,
    logits_val: np.ndarray,
    y_val: np.ndarray,
    prior_log_prob_vec: np.ndarray,
    taus: tuple[float, ...] = (0.0, 0.25, 0.5, 0.75, 1.0, 1.25),
) -> dict[str, Any]:
    """Busca o melhor `tau` em `val` usando `logits - tau * log(pi_c)` (Menon et al., 2021)."""
    n_classes = int(prior_log_prob_vec.shape[0])
    tabela = []
    melhor_tau = 0.0
    melhor_f1 = -1.0
    f1_base = 0.0

    for tau in taus:
        ajustados = logits_val - (float(tau) * prior_log_prob_vec[None, :])
        y_pred = np.argmax(ajustados, axis=1)
        m = _metricas_vetor_f1(y_val, y_pred, n_classes)
        tabela.append(
            {
                "tau": float(tau),
                "f1_macro": m["f1_macro"],
                "f1_weighted": m["f1_weighted"],
                "accuracy": m["accuracy"],
            }
        )
        if abs(float(tau)) < 1e-9:
            f1_base = m["f1_macro"]
        if m["f1_macro"] > melhor_f1:
            melhor_f1 = m["f1_macro"]
            melhor_tau = float(tau)

    return {
        "tau_otimo": melhor_tau,
        "f1_macro_sem_ajuste": f1_base,
        "f1_macro_com_ajuste": melhor_f1,
        "ganho_f1_macro": round(melhor_f1 - f1_base, 6),
        "tabela_taus": tabela,
    }


def diagnosticar_viabilidade_e_melhorias(
    *,
    docs_por_seg_treino: float,
    tokens_uteis_por_seg_treino: float,
    n_docs_treino_total: int,
    n_docs_val_total: int,
    tempo_eval_val_amostra_s: float,
    n_docs_val_amostra: int,
    epocas_alvo: int,
    vram_info: dict[str, float | None],
    metricas_principais: dict[str, Any],
    economia_padding_pct: float | None,
    logit_adj_info: dict[str, Any] | None,
    gpu_nome: str | None,
    gradient_checkpointing: bool,
    batch_por_passo: int,
) -> dict[str, Any]:
    """Estima o tempo completo na RTX 5060 Ti e na L40, avalia viabilidade e sugere melhorias."""
    taxa_docs = max(1e-3, float(docs_por_seg_treino))
    seg_1ep_treino = n_docs_treino_total / taxa_docs

    if n_docs_val_amostra > 0 and tempo_eval_val_amostra_s > 0:
        taxa_eval = n_docs_val_amostra / tempo_eval_val_amostra_s
        seg_eval_val_cheia = n_docs_val_total / taxa_eval
    else:
        seg_eval_val_cheia = (n_docs_val_total / (taxa_docs * 2.5))

    # 2 avaliações por época (a cada 0.5 época) ou 1 ao fim + overhead fixo de checkpoint (~30s)
    seg_total_1ep = seg_1ep_treino + seg_eval_val_cheia + 15.0
    eta_1ep_min = round(seg_total_1ep / 60.0, 1)
    eta_2ep_min = round((2 * seg_total_1ep) / 60.0, 1)
    eta_3ep_min = round((3 * seg_total_1ep) / 60.0, 1)

    # Projeção L40 (48 GB, ~2.4x mais rápida em tensor throughput bf16 sobre RTX 5060 Ti)
    fator_l40 = 2.4
    eta_l40_3ep_min = round(eta_3ep_min / fator_l40, 1)

    vram_pico_gb = (
        float(vram_info["peak_allocated_mb"]) / 1024.0
        if vram_info.get("peak_allocated_mb") is not None
        else None
    )
    vram_tot_gb = (
        float(vram_info["total_mb"]) / 1024.0
        if vram_info.get("total_mb") is not None
        else None
    )
    margem_vram_gb = (
        round(vram_tot_gb - vram_pico_gb, 2)
        if (vram_tot_gb is not None and vram_pico_gb is not None)
        else None
    )

    if margem_vram_gb is not None and margem_vram_gb < 0.8:
        status_viab = "APERTADO_RECOMENDA_AJUSTE"
    elif eta_3ep_min > 420.0:
        status_viab = "INVIAVEL_USAR_L40"
    elif eta_3ep_min <= 240.0 and (margem_vram_gb is None or margem_vram_gb >= 1.5):
        status_viab = "VIAVEL_COM_FOLGA"
    else:
        status_viab = "VIAVEL_AJUSTADO"

    sugestoes: list[str] = []

    if margem_vram_gb is not None and margem_vram_gb >= 4.0 and gradient_checkpointing:
        sugestoes.append(
            f"Sobraram {margem_vram_gb:.2f} GiB de VRAM com gradient_checkpointing ligado: "
            "no treino completo na RTX 5060 Ti, teste `--sem-gradient-checkpointing` (ou `--batch 16 --accum 4`) "
            "para acelerar ~20–30% sem estourar 15,5 GiB."
        )
    elif margem_vram_gb is not None and margem_vram_gb < 1.2:
        sugestoes.append(
            f"Margem de VRAM justa ({margem_vram_gb:.2f} GiB livres): mantenha gradient_checkpointing ligado "
            f"e reduza `--batch {max(1, batch_por_passo // 2)} --accum {max(1, 64 // max(1, batch_por_passo // 2))}`."
        )

    glob = metricas_principais.get("globais") or {}
    md5_info = metricas_principais.get("por_md5") or {}
    delta_md5 = md5_info.get("delta_f1_macro_visto_menos_inedito")
    if delta_md5 is not None and delta_md5 >= 0.08:
        sugestoes.append(
            f"Gap relevante entre templates vistos e inéditos (delta F1-macro = {delta_md5:+.3f}): "
            "recomenda-se treinar com `--schedule curriculo_ppl_com_cap_md5` para evitar memorização de boilerplate."
        )

    q4 = (metricas_principais.get("por_quartil_ppl") or {}).get("Q4_complexo") or {}
    f1_glob = float(glob.get("f1_macro") or 0.0)
    if q4.get("f1_macro") is not None and (f1_glob - float(q4["f1_macro"])) >= 0.07:
        sugestoes.append(
            f"Queda forte no quartil mais complexo Q4 (F1-macro Q4={q4['f1_macro']:.3f} vs global={f1_glob:.3f}): "
            "use `--schedule curriculo_ppl_suave` + `label_smoothing=0.05` no treino completo."
        )

    if logit_adj_info and float(logit_adj_info.get("ganho_f1_macro") or 0.0) >= 0.008:
        sugestoes.append(
            f"Logit Adjustment pós-treino ganhou {logit_adj_info['ganho_f1_macro']:+.4f} em F1-macro "
            f"(tau={logit_adj_info['tau_otimo']}): ative `--logit-adjustment` e/ou `--crt` nas classes raras."
        )

    oov = float(glob.get("oov_unk_token_rate") or 0.0)
    if oov > 0.005:
        sugestoes.append(
            f"Taxa OOV `[UNK]` elevada ({100*oov:.2f}%): sinal de vocabulário insuficiente no tokenizador; "
            "modelos com vocabulário expandido (67k) tendem a generalizar melhor."
        )

    ece = float(glob.get("expected_calibration_error_ece") or 0.0)
    if ece > 0.06:
        sugestoes.append(
            f"ECE acima de 0,06 ({ece:.4f}): recomenda-se temperatura / calibração antes de usar limiar de confiança para rejeição."
        )

    if economia_padding_pct is not None:
        sugestoes.append(
            f"Ordenador Mega-Batch economizou {economia_padding_pct:.1f}% dos tokens de padding neste smoke."
        )

    return {
        "gpu_medida": gpu_nome,
        "status_viabilidade": status_viab,
        "throughput_medido": {
            "docs_por_seg_treino": round(taxa_docs, 2),
            "tokens_uteis_por_seg_treino": round(float(tokens_uteis_por_seg_treino), 1),
        },
        "vram_gib": {
            "pico_alocado": round(vram_pico_gb, 3) if vram_pico_gb is not None else None,
            "total": round(vram_tot_gb, 3) if vram_tot_gb is not None else None,
            "margem_livre": margem_vram_gb,
        },
        "estimativa_treino_completo_gpu_local": {
            "n_docs_treino": n_docs_treino_total,
            "n_docs_val": n_docs_val_total,
            "eta_1_epoca_min": eta_1ep_min,
            "eta_2_epocas_min": eta_2ep_min,
            "eta_3_epocas_min": eta_3ep_min,
            "eta_3_epocas_horas": round(eta_3ep_min / 60.0, 2),
        },
        "estimativa_l40_48gb_referencia": {
            "fator_aceleracao_assumido": fator_l40,
            "eta_3_epocas_min": eta_l40_3ep_min,
        },
        "sugestoes_melhoria": sugestoes,
    }
