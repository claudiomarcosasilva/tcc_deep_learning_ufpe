"""Telemetria autocontida, Viterbi Monotonico (3 estados) e avaliacao de segmentacao.

Modulo 100% portavel (depende apenas da stdlib + NumPy, com PyTorch sob demanda
para profiling de GPU/parametros), sem qualquer vinculo com o restante do
repositorio. Pode ser copiado junto com `05_treinar_avaliar_segmentacao.py` para
`/workspace` em qualquer servidor externo ou GPU alugada.
"""

from __future__ import annotations

import importlib
import math
import os
import platform
import socket
import subprocess
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

ESTADOS_SEGMENTACAO = ("CABECALHO", "CORPO", "ASSINATURA")
PONTOS_CURVA = 100
BINS_ECE = 15
_LOGIT_MAX = 14.0
_NEG_INF = -1e12


# ---------------------------------------------------------------------------
# Decodificador Viterbi Monotonico (0 -> 1 -> 2) e reconciliacao de janelas
# ---------------------------------------------------------------------------

def viterbi_monotonico_3estados(
    log_probs: np.ndarray,
    shift_bonus: np.ndarray | None = None,
    peso_shift: float = 0.0,
) -> tuple[np.ndarray, int, int, float]:
    """Resolve exatamente a particao otima monotonica CABECALHO(0) -> CORPO(1) -> ASSINATURA(2).

    Garante:
      - Estado inicial >= 0 (CABECALHO no passo t=0, ou transicao imediata se corpo=0 nao existir,
        mantendo o contrato 0 -> 1 -> 2: comeca em 0 se T>=3 ou permite b1=0..b2<=T de forma consistente).
      - Especificamente: para todo token t in [0, T-1]:
          estado = 0 se t < b1
          estado = 1 se b1 <= t < b2
          estado = 2 se t >= b2
        onde 0 <= b1 <= b2 <= T (na pratica b1 >= 1 e b2 >= b1+1 quando exigido que haja CAB/CORPO/ASS,
        ou transicao monotônica livre 0->{0,1}, 1->{1,2}, 2->{2} partindo de 0 em t=0 e terminando em 2 em t=T-1).

    Implementa DP padrao de Viterbi sobre transicoes monotonicas:
      - Inicio obrigatorio no estado 0 em t=0 (se T >= 3; se T < 3, permite 0..2 monotonico).
      - Em t > 0:
          dp[t, 0] = dp[t-1, 0] + E[t, 0]
          dp[t, 1] = max(dp[t-1, 1], dp[t-1, 0] + bonus[t]) + E[t, 1]
          dp[t, 2] = max(dp[t-1, 2], dp[t-1, 1] + bonus[t]) + E[t, 2]
      - Fim obrigatorio no estado 2 em t=T-1 (quando T >= 3; se houver menos tokens, escolhe melhor final alcancavel).

    Retorna `(estados_1d, b1_tok, b2_tok, score_total)`.
    """
    arr = np.asarray(log_probs, dtype=np.float64)
    t_len, n_cls = arr.shape
    if n_cls != 3:
        raise ValueError(f"Esperado 3 estados (CABECALHO, CORPO, ASSINATURA), recebido {n_cls}")
    if t_len == 0:
        return np.zeros((0,), dtype=np.int16), 0, 0, 0.0

    bonus = np.zeros(t_len, dtype=np.float64)
    if shift_bonus is not None and peso_shift != 0.0:
        sb = np.asarray(shift_bonus, dtype=np.float64)
        if sb.shape != (t_len,):
            raise ValueError(f"shift_bonus com shape {sb.shape}, esperado {(t_len,)}")
        bonus = float(peso_shift) * sb

    if t_len == 1:
        est = int(np.argmax(arr[0]))
        b1 = 0 if est >= 1 else 1
        b2 = 0 if est >= 2 else 1
        return np.array([est], dtype=np.int16), b1, b2, float(arr[0, est])

    dp = np.full((t_len, 3), _NEG_INF, dtype=np.float64)
    back = np.zeros((t_len, 3), dtype=np.int8)

    dp[0, 0] = arr[0, 0]
    dp[0, 1] = arr[0, 1]

    for t in range(1, t_len):
        bt = bonus[t]
        e0, e1, e2 = arr[t, 0], arr[t, 1], arr[t, 2]

        # Estado 0 -> apenas de 0
        dp[t, 0] = dp[t - 1, 0] + e0
        back[t, 0] = 0

        # Estado 1 -> de 1 (mantem) ou de 0 (transicao 0->1 com bonus)
        s01 = dp[t - 1, 0] + bt
        s11 = dp[t - 1, 1]
        if s01 > s11:
            dp[t, 1] = s01 + e1
            back[t, 1] = 0
        else:
            dp[t, 1] = s11 + e1
            back[t, 1] = 1

        # Estado 2 -> de 2 (mantem) ou de 1 (transicao 1->2 com bonus)
        s12 = dp[t - 1, 1] + bt
        s22 = dp[t - 1, 2]
        if s12 > s22:
            dp[t, 2] = s12 + e2
            back[t, 2] = 1
        else:
            dp[t, 2] = s22 + e2
            back[t, 2] = 2

    cur = int(np.argmax(dp[t_len - 1]))
    score_total = float(dp[t_len - 1, cur])

    estados = np.empty(t_len, dtype=np.int16)
    estados[t_len - 1] = cur
    for t in range(t_len - 1, 0, -1):
        cur = int(back[t, cur])
        estados[t - 1] = cur

    b1_idx = int(np.searchsorted(estados, 1, side="left"))
    b2_idx = int(np.searchsorted(estados, 2, side="left"))
    return estados, b1_idx, b2_idx, score_total


def contar_violacoes_monotonicas(estados: np.ndarray) -> int:
    """Conta transicoes decrescentes (ex.: 1->0, 2->1, 2->0) ou saltos ilegais 0->2."""
    arr = np.asarray(estados, dtype=np.int64)
    if arr.size <= 1:
        return 0
    diffs = np.diff(arr)
    # Transicoes permitidas tem diff in {0, 1}
    return int(np.count_nonzero((diffs < 0) | (diffs > 1)))


def reconciliar_janelas_segmentacao(
    janelas_doc: list[dict[str, Any]],
    tamanho_chars: int,
    peso_shift: float = 0.0,
) -> dict[str, Any]:
    """Agrega logits de janelas sobrepostas (`stride=64`) por posicao unica de caractere.

    Cada item em `janelas_doc` deve conter:
      - `logits`: ndarray (L_win, 3) em logits ou log-probs
      - `char_starts`: ndarray (L_win,) int32 (-1 para tokens especiais/pad)
      - `char_ends`: ndarray (L_win,) int32
      - `labels` (opcional): ndarray (L_win,) int16 (-100 para especiais/pad)
      - `shift_logits` (opcional): ndarray (L_win,) logits binarios de fronteira
    """
    n_janelas = len(janelas_doc)
    soma_scores: dict[tuple[int, int], np.ndarray] = {}
    soma_pesos: dict[tuple[int, int], float] = {}
    soma_shift: dict[tuple[int, int], float] = {}
    gold_por_pos: dict[tuple[int, int], int] = {}

    for j_idx, jan in enumerate(janelas_doc):
        logits = np.asarray(jan["logits"], dtype=np.float64)
        cs = np.asarray(jan["char_starts"], dtype=np.int32)
        ce = np.asarray(jan["char_ends"], dtype=np.int32)
        labels = jan.get("labels")
        shift_raw = jan.get("shift_logits")

        pos_validas = np.flatnonzero(cs >= 0)
        if pos_validas.size == 0:
            continue

        sub_logits = logits[pos_validas]
        mx = np.max(sub_logits, axis=1, keepdims=True)
        log_probs = sub_logits - mx - np.log(np.sum(np.exp(sub_logits - mx), axis=1, keepdims=True))

        if shift_raw is not None:
            sr = np.asarray(shift_raw, dtype=np.float64)[pos_validas]
            # log(sigmoid(s)) - log(1 - sigmoid(s)) = logit diretamente escalado ou log-sigmoid
            sr_clip = np.clip(sr, -15.0, 15.0)
            s_probs = 1.0 / (1.0 + np.exp(-sr_clip))
            shift_vals = np.log(np.clip(s_probs, 1e-6, 1.0 - 1e-6)) - math.log(0.5)
        else:
            shift_vals = None

        n_pos = len(pos_validas)
        ranks = np.arange(n_pos, dtype=np.float64)
        dist_esq = np.full(n_pos, float(n_pos), dtype=np.float64) if j_idx == 0 else (ranks + 1.0)
        dist_dir = (
            np.full(n_pos, float(n_pos), dtype=np.float64)
            if j_idx == n_janelas - 1
            else (n_pos - ranks)
        )
        pesos = np.maximum(1.0, np.minimum(dist_esq, dist_dir))

        for k, pos_tok in enumerate(pos_validas):
            chave = (int(cs[pos_tok]), int(ce[pos_tok]))
            w = float(pesos[k])
            if chave not in soma_scores:
                soma_scores[chave] = log_probs[k] * w
                soma_pesos[chave] = w
                soma_shift[chave] = float(shift_vals[k]) * w if shift_vals is not None else 0.0
                if labels is not None:
                    lbl_v = int(labels[pos_tok])
                    if lbl_v >= 0:
                        gold_por_pos[chave] = lbl_v
            else:
                soma_scores[chave] += log_probs[k] * w
                soma_pesos[chave] += w
                if shift_vals is not None:
                    soma_shift[chave] += float(shift_vals[k]) * w

    chaves_ord = sorted(soma_scores.keys(), key=lambda par: (par[0], par[1]))
    t_doc = len(chaves_ord)
    if t_doc == 0:
        return {
            "scores": np.zeros((0, 3), dtype=np.float64),
            "char_starts": np.zeros((0,), dtype=np.int32),
            "char_ends": np.zeros((0,), dtype=np.int32),
            "gold_labels": np.zeros((0,), dtype=np.int16),
            "pred_raw": np.zeros((0,), dtype=np.int16),
            "pred_viterbi": np.zeros((0,), dtype=np.int16),
            "fronteira_corpo_char": 0,
            "fronteira_assinatura_char": tamanho_chars,
            "spans_pred": [
                {"label": "CABECALHO", "start": 0, "end": 0},
                {"label": "CORPO", "start": 0, "end": tamanho_chars},
                {"label": "ASSINATURA", "start": tamanho_chars, "end": tamanho_chars},
            ],
        }

    scores = np.vstack([soma_scores[ch] / soma_pesos[ch] for ch in chaves_ord])
    # Renormaliza cada linha para log_probs validos
    mx = np.max(scores, axis=1, keepdims=True)
    log_probs_doc = scores - mx - np.log(np.sum(np.exp(scores - mx), axis=1, keepdims=True))

    shift_vec = np.array([soma_shift[ch] / soma_pesos[ch] for ch in chaves_ord], dtype=np.float64)
    has_shift = peso_shift != 0.0 and np.any(shift_vec != 0.0)

    pred_raw = np.argmax(log_probs_doc, axis=1).astype(np.int16)
    pred_vit, b1_tok, b2_tok, _ = viterbi_monotonico_3estados(
        log_probs_doc,
        shift_bonus=shift_vec if has_shift else None,
        peso_shift=peso_shift if has_shift else 0.0,
    )

    cs_arr = np.array([ch[0] for ch in chaves_ord], dtype=np.int32)
    ce_arr = np.array([ch[1] for ch in chaves_ord], dtype=np.int32)
    gold_arr = np.array([gold_por_pos.get(ch, -1) for ch in chaves_ord], dtype=np.int16)

    if b1_tok < t_doc:
        f_corpo = int(cs_arr[b1_tok])
    else:
        f_corpo = int(tamanho_chars)

    if b2_tok < t_doc:
        f_ass = int(cs_arr[b2_tok])
    else:
        f_ass = int(tamanho_chars)

    f_corpo = max(0, min(f_corpo, tamanho_chars))
    f_ass = max(f_corpo, min(f_ass, tamanho_chars))

    spans_pred = [
        {"label": "CABECALHO", "start": 0, "end": f_corpo},
        {"label": "CORPO", "start": f_corpo, "end": f_ass},
        {"label": "ASSINATURA", "start": f_ass, "end": int(tamanho_chars)},
    ]
    return {
        "scores": log_probs_doc,
        "char_starts": cs_arr,
        "char_ends": ce_arr,
        "gold_labels": gold_arr,
        "pred_raw": pred_raw,
        "pred_viterbi": pred_vit,
        "fronteira_corpo_char": f_corpo,
        "fronteira_assinatura_char": f_ass,
        "spans_pred": spans_pred,
    }


# ---------------------------------------------------------------------------
# Metricas em caracteres, IoU, F1 de spans e quebras estratificadas
# ---------------------------------------------------------------------------

def _iou_intervalo(s1: int, e1: int, s2: int, e2: int) -> float:
    inter = max(0, min(e1, e2) - max(s1, s2))
    uniao = max(0, (e1 - s1) + (e2 - s2) - inter)
    if uniao == 0:
        return 1.0 if s1 == s2 and e1 == e2 else 0.0
    return float(inter / uniao)


def metricas_segmentacao_documentos(
    registros: list[dict[str, Any]],
) -> dict[str, Any]:
    """Calcula metricas de fronteira em caracteres, IoU de secoes e F1 de span.

    Cada registro deve conter:
      - `ouro_corpo`, `ouro_assinatura`, `tamanho_chars`
      - `pred_corpo`, `pred_assinatura`
      - `violacoes_raw` (int), `violacoes_viterbi` (int)
      - `tipo_documento`, `faixa_curriculum`
    """
    n = len(registros)
    if n == 0:
        return {"documentos": 0}

    erros_corpo = np.array([abs(int(r["pred_corpo"]) - int(r["ouro_corpo"])) for r in registros], dtype=np.float64)
    erros_ass = np.array([abs(int(r["pred_assinatura"]) - int(r["ouro_assinatura"])) for r in registros], dtype=np.float64)

    tols = (20, 40, 80, 160)
    taxas_corpo = {f"tol_{t}_chars": round(float(np.mean(erros_corpo <= t)), 6) for t in tols}
    taxas_ass = {f"tol_{t}_chars": round(float(np.mean(erros_ass <= t)), 6) for t in tols}
    ambas_80 = float(np.mean((erros_corpo <= 80) & (erros_ass <= 80)))

    ious_cab, ious_cor, ious_ass = [], [], []
    tp_span = 0
    ouro_total_spans = 0
    pred_total_spans = 0

    for r in registros:
        tam = int(r["tamanho_chars"])
        oc, oa = int(r["ouro_corpo"]), int(r["ouro_assinatura"])
        pc, pa = int(r["pred_corpo"]), int(r["pred_assinatura"])

        ious_cab.append(_iou_intervalo(0, oc, 0, pc))
        ious_cor.append(_iou_intervalo(oc, oa, pc, pa))
        ious_ass.append(_iou_intervalo(oa, tam, pa, tam))

        ouro_set = {("CABECALHO", 0, oc), ("CORPO", oc, oa), ("ASSINATURA", oa, tam)}
        pred_set = {("CABECALHO", 0, pc), ("CORPO", pc, pa), ("ASSINATURA", pa, tam)}
        tp_span += len(ouro_set & pred_set)
        ouro_total_spans += len(ouro_set)
        pred_total_spans += len(pred_set)

    iou_cab = float(np.mean(ious_cab))
    iou_cor = float(np.mean(ious_cor))
    iou_ass = float(np.mean(ious_ass))
    iou_macro = (iou_cab + iou_cor + iou_ass) / 3.0

    prec_sp = tp_span / pred_total_spans if pred_total_spans else 0.0
    rec_sp = tp_span / ouro_total_spans if ouro_total_spans else 0.0
    f1_sp = (2 * prec_sp * rec_sp / (prec_sp + rec_sp)) if (prec_sp + rec_sp) else 0.0

    def _stats_erro(arr: np.ndarray) -> dict[str, float]:
        return {
            "medio_chars": round(float(np.mean(arr)), 2),
            "mediano_chars": round(float(np.percentile(arr, 50)), 2),
            "p90_chars": round(float(np.percentile(arr, 90)), 2),
            "p95_chars": round(float(np.percentile(arr, 95)), 2),
            "p99_chars": round(float(np.percentile(arr, 99)), 2),
        }

    # Quebras por faixa_curriculum e tipo_documento (top 15 por volume)
    por_curr: dict[str, list[dict[str, Any]]] = defaultdict(list)
    por_tipo: dict[str, list[dict[str, Any]]] = defaultdict(list)
    por_comp: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in registros:
        por_curr[str(r.get("faixa_curriculum") or "desconhecido")].append(r)
        por_tipo[str(r.get("tipo_documento") or "__sem_cat")].append(r)
        tam = int(r["tamanho_chars"])
        if tam <= 900:
            por_comp["0_900_chars"].append(r)
        elif tam <= 2400:
            por_comp["901_2400_chars"].append(r)
        elif tam <= 6000:
            por_comp["2401_6000_chars"].append(r)
        else:
            por_comp["gt_6000_chars"].append(r)

    def _resumir_grupo(grupo: list[dict[str, Any]]) -> dict[str, Any]:
        ec = np.array([abs(int(x["pred_corpo"]) - int(x["ouro_corpo"])) for x in grupo], dtype=np.float64)
        ea = np.array([abs(int(x["pred_assinatura"]) - int(x["ouro_assinatura"])) for x in grupo], dtype=np.float64)
        return {
            "documentos": len(grupo),
            "taxa_fronteira_corpo_80": round(float(np.mean(ec <= 80)), 6),
            "taxa_fronteira_assinatura_80": round(float(np.mean(ea <= 80)), 6),
            "taxa_ambas_fronteiras_80": round(float(np.mean((ec <= 80) & (ea <= 80))), 6),
            "erro_mediano_corpo_chars": round(float(np.percentile(ec, 50)), 1),
            "erro_mediano_ass_chars": round(float(np.percentile(ea, 50)), 1),
        }

    tipos_ord = sorted(por_tipo.items(), key=lambda kv: len(kv[1]), reverse=True)[:15]
    viol_raw = sum(int(r.get("violacoes_raw") or 0) for r in registros)
    viol_vit = sum(int(r.get("violacoes_viterbi") or 0) for r in registros)

    return {
        "documentos": n,
        "taxa_fronteira_corpo": taxas_corpo["tol_80_chars"],
        "taxa_fronteira_assinatura": taxas_ass["tol_80_chars"],
        "taxa_fronteira_media_80": round(0.5 * (taxas_corpo["tol_80_chars"] + taxas_ass["tol_80_chars"]), 6),
        "taxa_ambas_fronteiras_80": round(ambas_80, 6),
        "tolerancias_corpo": taxas_corpo,
        "tolerancias_assinatura": taxas_ass,
        "erro_caracteres_corpo": _stats_erro(erros_corpo),
        "erro_caracteres_assinatura": _stats_erro(erros_ass),
        "iou": {
            "cabecalho": round(iou_cab, 6),
            "corpo": round(iou_cor, 6),
            "assinatura": round(iou_ass, 6),
            "macro": round(iou_macro, 6),
        },
        "span_exato": {
            "precision": round(prec_sp, 6),
            "recall": round(rec_sp, 6),
            "f1": round(f1_sp, 6),
        },
        "violacoes_monotonicas_argmax_cru": viol_raw,
        "violacoes_monotonicas_viterbi": viol_vit,
        "por_faixa_curriculum": {k: _resumir_grupo(v) for k, v in sorted(por_curr.items())},
        "por_comprimento_chars": {k: _resumir_grupo(v) for k, v in por_comp.items()},
        "por_tipo_top15": {k: _resumir_grupo(v) for k, v in tipos_ord},
    }


# ---------------------------------------------------------------------------
# Curvas ROC / PR, ECE, Brier e Matriz 3x3 em streaming
# ---------------------------------------------------------------------------

def _interpolar_roc(
    pontos: list[tuple[float, float]], n: int = PONTOS_CURVA
) -> tuple[list[float], list[float]]:
    colapsado: list[tuple[float, float]] = []
    for fpr, tpr in pontos:
        if colapsado and abs(colapsado[-1][0] - fpr) < 1e-12:
            colapsado[-1] = (fpr, max(colapsado[-1][1], tpr))
        else:
            colapsado.append((fpr, tpr))
    if not colapsado or colapsado[0][0] > 0:
        colapsado.insert(0, (0.0, 0.0))
    if colapsado[-1][0] < 1:
        colapsado.append((1.0, colapsado[-1][1]))
    grade = [indice / (n - 1) for indice in range(n)]
    tprs: list[float] = []
    ponteiro = 0
    for alvo in grade:
        while ponteiro + 1 < len(colapsado) and colapsado[ponteiro + 1][0] < alvo - 1e-15:
            ponteiro += 1
        esquerda = colapsado[ponteiro]
        direita = colapsado[min(ponteiro + 1, len(colapsado) - 1)]
        if abs(direita[0] - esquerda[0]) < 1e-15:
            tprs.append(max(esquerda[1], direita[1]))
            continue
        peso = min(1.0, max(0.0, (alvo - esquerda[0]) / (direita[0] - esquerda[0])))
        tprs.append(esquerda[1] + peso * (direita[1] - esquerda[1]))
    return grade, tprs


def _interpolar_pr(
    pontos: list[tuple[float, float]], n: int = PONTOS_CURVA
) -> tuple[list[float], list[float]]:
    grade = [indice / (n - 1) for indice in range(n)]
    pontos_ord = sorted(pontos, key=lambda x: (x[0], x[1]))
    if not pontos_ord:
        return grade, [0.0 for _ in grade]
    sufixo_max = [0.0] * len(pontos_ord)
    mx = 0.0
    for idx in range(len(pontos_ord) - 1, -1, -1):
        if pontos_ord[idx][1] > mx:
            mx = pontos_ord[idx][1]
        sufixo_max[idx] = mx
    precisoes: list[float] = []
    ponteiro = 0
    m = len(pontos_ord)
    for alvo in grade:
        while ponteiro < m and pontos_ord[ponteiro][0] + 1e-12 < alvo:
            ponteiro += 1
        precisoes.append(sufixo_max[ponteiro] if ponteiro < m else 0.0)
    return grade, precisoes


def _media_curvas(curvas: list[list[float]]) -> list[float]:
    if not curvas:
        return []
    largura = len(curvas[0])
    return [
        round(sum(curva[indice] for curva in curvas) / len(curvas), 6)
        for indice in range(largura)
    ]


def _bin_para_prob(bin_idx: int, n_bins: int) -> float:
    logit = (bin_idx / max(n_bins - 1, 1)) * (2.0 * _LOGIT_MAX) - _LOGIT_MAX
    if logit >= 0:
        z = math.exp(-logit)
        return 1.0 / (1.0 + z)
    z = math.exp(logit)
    return z / (1.0 + z)


def _roc_de_histogramas(
    pos_hist: np.ndarray,
    neg_hist: np.ndarray,
    n_bins: int,
    pontos_curva: int,
) -> dict[str, Any]:
    n_pos = int(pos_hist.sum())
    n_neg = int(neg_hist.sum())
    if n_pos == 0 or n_neg == 0:
        return {
            "roc_auc": None,
            "fpr": [],
            "tpr": [],
            "best_threshold_youden": None,
            "tpr_at_best": None,
            "fpr_at_best": None,
        }
    tp = 0
    fp = 0
    area_pares = 0.0
    pontos: list[tuple[float, float]] = [(0.0, 0.0)]
    melhor_j = -2.0
    melhor_bin = n_bins - 1
    melhor_tpr = 0.0
    melhor_fpr = 0.0
    for b in np.flatnonzero((pos_hist > 0) | (neg_hist > 0))[::-1]:
        d_pos = int(pos_hist[b])
        d_neg = int(neg_hist[b])
        area_pares += (tp + 0.5 * d_pos) * d_neg
        tp += d_pos
        fp += d_neg
        fpr_cur = fp / n_neg
        tpr_cur = tp / n_pos
        pontos.append((fpr_cur, tpr_cur))
        j = tpr_cur - fpr_cur
        if j > melhor_j:
            melhor_j = j
            melhor_bin = int(b)
            melhor_tpr = tpr_cur
            melhor_fpr = fpr_cur
    if pontos[-1][0] < 1.0 or pontos[-1][1] < 1.0:
        pontos.append((1.0, 1.0))
    auc_val = area_pares / (float(n_pos) * float(n_neg))
    grade, tprs = _interpolar_roc(pontos, n=pontos_curva)
    return {
        "roc_auc": round(float(auc_val), 6),
        "fpr": [round(float(x), 6) for x in grade],
        "tpr": [round(float(y), 6) for y in tprs],
        "best_threshold_youden": round(_bin_para_prob(melhor_bin, n_bins), 6),
        "tpr_at_best": round(float(melhor_tpr), 6),
        "fpr_at_best": round(float(melhor_fpr), 6),
    }


def _pr_de_histogramas(
    pos_hist: np.ndarray,
    neg_hist: np.ndarray,
    n_bins: int,
    pontos_curva: int,
) -> dict[str, Any]:
    n_pos = int(pos_hist.sum())
    if n_pos == 0:
        return {
            "pr_auc": None,
            "recall": [],
            "precision": [],
            "best_f1_threshold": None,
            "best_token_f1": None,
        }
    tp = 0
    fp = 0
    recall_ant = 0.0
    area = 0.0
    pontos: list[tuple[float, float]] = []
    melhor_f1 = -1.0
    melhor_bin = n_bins - 1
    for b in np.flatnonzero((pos_hist > 0) | (neg_hist > 0))[::-1]:
        tp += int(pos_hist[b])
        fp += int(neg_hist[b])
        total_pred = tp + fp
        rec = tp / n_pos
        prec = (tp / total_pred) if total_pred > 0 else 0.0
        pontos.append((rec, prec))
        area += (rec - recall_ant) * prec
        recall_ant = rec
        if prec + rec > 0:
            f1_tok = 2.0 * prec * rec / (prec + rec)
            if f1_tok > melhor_f1:
                melhor_f1 = f1_tok
                melhor_bin = int(b)
    grade, precs = _interpolar_pr(pontos, n=pontos_curva)
    return {
        "pr_auc": round(float(area), 6),
        "recall": [round(float(r), 6) for r in grade],
        "precision": [round(float(p), 6) for p in precs],
        "best_f1_threshold": round(_bin_para_prob(melhor_bin, n_bins), 6),
        "best_token_f1": round(max(0.0, float(melhor_f1)), 6),
    }


class AcumuladorTelemetriaSegmentacao:
    """Acumulador streaming vetorizado em RAM constante para os 3 estados de segmentacao."""

    def __init__(
        self,
        estados: tuple[str, ...] = ESTADOS_SEGMENTACAO,
        n_bins_curva: int = 8192,
        bins_ece: int = BINS_ECE,
        pontos_curva: int = PONTOS_CURVA,
    ) -> None:
        self.estados = tuple(estados)
        self.n_classes = len(self.estados)
        self.n_bins_curva = int(n_bins_curva)
        self.bins_ece = int(bins_ece)
        self.pontos_curva = int(pontos_curva)

        self.confusion_raw = np.zeros((self.n_classes, self.n_classes), dtype=np.int64)
        self.pos_hist = np.zeros((self.n_classes, self.n_bins_curva), dtype=np.int64)
        self.neg_hist = np.zeros((self.n_classes, self.n_bins_curva), dtype=np.int64)

        self.ece_totais = np.zeros(self.bins_ece, dtype=np.int64)
        self.ece_soma_conf = np.zeros(self.bins_ece, dtype=np.float64)
        self.ece_soma_acc = np.zeros(self.bins_ece, dtype=np.float64)

        self.total_tokens = 0
        self.tokens_corretos = 0
        self.soma_nll = 0.0
        self.soma_brier = 0.0
        self.subtokens_totais = 0
        self.subtokens_unk = 0

    def atualizar_subtokens(
        self,
        input_ids: np.ndarray,
        attention_mask: np.ndarray,
        unk_token_id: int | None,
    ) -> None:
        validos = attention_mask > 0
        n_val = int(np.count_nonzero(validos))
        self.subtokens_totais += n_val
        if unk_token_id is not None and n_val > 0:
            self.subtokens_unk += int(np.count_nonzero(input_ids[validos] == int(unk_token_id)))

    def atualizar_documento(
        self,
        log_probs_doc: np.ndarray,
        gold_ids: np.ndarray,
        pred_ids: np.ndarray,
    ) -> None:
        # Filtra posicoes com gold valido (>= 0)
        mascara = gold_ids >= 0
        if not np.any(mascara):
            return
        lp = np.asarray(log_probs_doc[mascara], dtype=np.float64)
        g = np.asarray(gold_ids[mascara], dtype=np.int64)
        p = np.asarray(pred_ids[mascara], dtype=np.int64)
        n_tok = int(len(g))

        mx = np.max(lp, axis=1, keepdims=True)
        shifted = lp - mx
        lp_norm = shifted - np.log(np.sum(np.exp(shifted), axis=1, keepdims=True))
        probs = np.exp(lp_norm)

        rows = np.arange(n_tok)
        acertos = (p == g).astype(np.int64)
        self.total_tokens += n_tok
        self.tokens_corretos += int(acertos.sum())
        self.soma_nll -= float(lp_norm[rows, g].sum())

        p_gold = probs[rows, g]
        self.soma_brier += float(np.sum(probs * probs) - 2.0 * np.sum(p_gold) + n_tok)

        conf = probs.max(axis=1)
        faixas = np.clip((conf * self.bins_ece).astype(np.int32), 0, self.bins_ece - 1)
        self.ece_totais += np.bincount(faixas, minlength=self.bins_ece)
        self.ece_soma_conf += np.bincount(faixas, weights=conf, minlength=self.bins_ece)
        self.ece_soma_acc += np.bincount(faixas, weights=acertos.astype(np.float64), minlength=self.bins_ece)

        flat_cm = g * self.n_classes + p
        self.confusion_raw += np.bincount(flat_cm, minlength=self.n_classes * self.n_classes).reshape(
            self.n_classes, self.n_classes
        )

        clipped = np.clip(probs, 1e-7, 1.0 - 1e-7)
        logits_t = np.clip(np.log(clipped / (1.0 - clipped)), -_LOGIT_MAX, _LOGIT_MAX)
        bins_t = np.rint(
            (logits_t + _LOGIT_MAX) / (2.0 * _LOGIT_MAX) * (self.n_bins_curva - 1)
        ).astype(np.int32)

        for c_idx in range(self.n_classes):
            pos_mask = g == c_idx
            col_bins = bins_t[:, c_idx]
            if np.any(pos_mask):
                self.pos_hist[c_idx] += np.bincount(col_bins[pos_mask], minlength=self.n_bins_curva)
            if np.any(~pos_mask):
                self.neg_hist[c_idx] += np.bincount(col_bins[~pos_mask], minlength=self.n_bins_curva)

    def finalizar(self) -> dict[str, Any]:
        if self.total_tokens <= 0:
            raise ValueError("AcumuladorTelemetriaSegmentacao sem tokens avaliados.")

        eval_loss_nll = self.soma_nll / self.total_tokens
        token_accuracy = self.tokens_corretos / self.total_tokens
        brier_score = self.soma_brier / self.total_tokens

        ece_val = 0.0
        reliability: list[dict[str, Any]] = []
        for b in range(self.bins_ece):
            cnt = int(self.ece_totais[b])
            lim_inf = b / self.bins_ece
            lim_sup = (b + 1) / self.bins_ece
            if cnt > 0:
                avg_conf = float(self.ece_soma_conf[b] / cnt)
                avg_acc = float(self.ece_soma_acc[b] / cnt)
                gap = abs(avg_acc - avg_conf)
                ece_val += (cnt / self.total_tokens) * gap
            else:
                avg_conf = avg_acc = gap = None
            reliability.append(
                {
                    "bin_lower": round(lim_inf, 4),
                    "bin_upper": round(lim_sup, 4),
                    "count": cnt,
                    "avg_confidence": round(avg_conf, 6) if avg_conf is not None else None,
                    "avg_accuracy": round(avg_acc, 6) if avg_acc is not None else None,
                    "gap": round(gap, 6) if gap is not None else None,
                }
            )

        # Precision/Recall/F1 por estado a partir da matriz 3x3
        cm = self.confusion_raw
        por_estado_tok: dict[str, dict[str, Any]] = {}
        f1s_tok: list[float] = []
        for i, nome in enumerate(self.estados):
            tp = int(cm[i, i])
            fp = int(cm[:, i].sum() - tp)
            fn = int(cm[i, :].sum() - tp)
            prec = tp / (tp + fp) if (tp + fp) else 0.0
            rec = tp / (tp + fn) if (tp + fn) else 0.0
            f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
            por_estado_tok[nome] = {
                "precision": round(prec, 6),
                "recall": round(rec, 6),
                "f1": round(f1, 6),
                "support_tokens": int(cm[i, :].sum()),
            }
            f1s_tok.append(f1)

        por_classe_roc: dict[str, dict[str, Any]] = {}
        por_classe_pr: dict[str, dict[str, Any]] = {}
        rocs_validos: list[float] = []
        prs_validos: list[float] = []
        curvas_roc: list[list[float]] = []
        curvas_pr: list[list[float]] = []

        for idx, nome in enumerate(self.estados):
            roc_info = _roc_de_histogramas(
                self.pos_hist[idx], self.neg_hist[idx], n_bins=self.n_bins_curva, pontos_curva=self.pontos_curva
            )
            pr_info = _pr_de_histogramas(
                self.pos_hist[idx], self.neg_hist[idx], n_bins=self.n_bins_curva, pontos_curva=self.pontos_curva
            )
            por_classe_roc[nome] = roc_info
            por_classe_pr[nome] = pr_info
            if roc_info["roc_auc"] is not None:
                rocs_validos.append(float(roc_info["roc_auc"]))
                curvas_roc.append(roc_info["tpr"])
            if pr_info["pr_auc"] is not None:
                prs_validos.append(float(pr_info["pr_auc"]))
                curvas_pr.append(pr_info["precision"])

        roc_micro = _roc_de_histogramas(
            self.pos_hist.sum(axis=0), self.neg_hist.sum(axis=0), n_bins=self.n_bins_curva, pontos_curva=self.pontos_curva
        )
        grade = [round(i / (self.pontos_curva - 1), 6) for i in range(self.pontos_curva)]

        cm_list = cm.tolist()
        cm_norm = [
            [round(val / sum(row), 6) for val in row] if sum(row) else [0.0 for _ in row]
            for row in cm_list
        ]
        oov_rate = float(self.subtokens_unk / self.subtokens_totais) if self.subtokens_totais > 0 else 0.0

        return {
            "total_tokens_avaliados": int(self.total_tokens),
            "oov_unk_token_rate": round(oov_rate, 6),
            "subtokens_totais": int(self.subtokens_totais),
            "subtokens_unk": int(self.subtokens_unk),
            "macro_f1_token": round(sum(f1s_tok) / len(f1s_tok), 6),
            "por_estado_token": por_estado_tok,
            "calibration_and_ranking": {
                "eval_loss_nll": round(float(eval_loss_nll), 6),
                "token_accuracy": round(float(token_accuracy), 6),
                "roc_auc_macro_ovr": round(sum(rocs_validos) / len(rocs_validos), 6) if rocs_validos else None,
                "roc_auc_micro_ovr": roc_micro["roc_auc"],
                "pr_auc_macro": round(sum(prs_validos) / len(prs_validos), 6) if prs_validos else None,
                "expected_calibration_error_ece": round(float(ece_val), 6),
                "brier_score": round(float(brier_score), 6),
            },
            "reliability_diagram": reliability,
            "confusion_matrix": {
                "labels": list(self.estados),
                "raw_counts": cm_list,
                "normalized_by_true_row": cm_norm,
            },
            "curve_coordinates_downsampled": {
                "interpolation_points": self.pontos_curva,
                "roc_curve_macro": {"fpr": grade if curvas_roc else [], "tpr": _media_curvas(curvas_roc)},
                "roc_curve_micro": {"fpr": roc_micro["fpr"], "tpr": roc_micro["tpr"]},
                "pr_curve_macro": {"recall": grade if curvas_pr else [], "precision": _media_curvas(curvas_pr)},
                "por_classe_roc": por_classe_roc,
                "por_classe_pr": por_classe_pr,
            },
        }


# ---------------------------------------------------------------------------
# Helpers portaveis de ambiente, hardware e modelo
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
        n = os.cpu_count() or 1
        return modelo, n, n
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
    return modelo, len(fisicos) or logicos, logicos


def _ler_ram_gb() -> float | None:
    try:
        for linha in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            if linha.startswith("MemTotal:"):
                return round(float(linha.split()[1]) / (1024.0 ** 2), 2)
    except OSError:
        pass
    try:
        sc = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
        return round(float(sc) / (1024.0 ** 3), 2)
    except (OSError, ValueError, AttributeError):
        return None


def _hash_commit_opcional(raiz_git: Path | None = None) -> str | None:
    alvo = raiz_git or Path(__file__).resolve().parent
    try:
        out = subprocess.check_output(
            ["git", "-C", str(alvo), "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True
        ).strip()
        if len(out) == 40 and all(c in "0123456789abcdef" for c in out):
            return out
    except (subprocess.CalledProcessError, FileNotFoundError, OSError):
        pass
    return None


def coletar_perfil_ambiente(
    precision_mode: str,
    attention_backend: str,
    raiz_git: Path | None = None,
) -> dict[str, Any]:
    cpu_modelo, cpu_fisicos, cpu_logicos = _ler_cpu_linux()
    gpu_info: dict[str, Any] = {
        "device_name": "cpu",
        "vram_total_mb": 0.0,
        "compute_capability": None,
        "gpu_count": 0,
        "precision_mode": precision_mode,
        "attention_backend": attention_backend,
        "bf16_supported": False,
        "tf32_enabled": False,
    }
    cuda_ver = cudnn_ver = "ausente"
    try:
        import torch

        cuda_ver = str(torch.version.cuda or "ausente")
        cv = torch.backends.cudnn.version()
        cudnn_ver = "ausente" if cv is None else str(cv)
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            gpu_info.update(
                {
                    "device_name": torch.cuda.get_device_name(0),
                    "vram_total_mb": round(float(props.total_memory) / (1024.0 ** 2), 2),
                    "compute_capability": f"{props.major}.{props.minor}",
                    "gpu_count": int(torch.cuda.device_count()),
                    "bf16_supported": bool(torch.cuda.is_bf16_supported()),
                    "tf32_enabled": bool(torch.backends.cuda.matmul.allow_tf32),
                }
            )
    except ImportError:
        pass
    return {
        "hostname": socket.gethostname(),
        "os": platform.platform(),
        "python_version": platform.python_version(),
        "git_commit_hash": _hash_commit_opcional(raiz_git),
        "frameworks": {
            "pytorch": _versao_modulo("torch"),
            "transformers": _versao_modulo("transformers"),
            "numpy": _versao_modulo("numpy"),
            "safetensors": _versao_modulo("safetensors"),
            "tokenizers": _versao_modulo("tokenizers"),
            "peft": _versao_modulo("peft"),
            "cuda": cuda_ver,
            "cudnn": cudnn_ver,
        },
        "cpu": {"model": cpu_modelo, "physical_cores": cpu_fisicos, "logical_threads": cpu_logicos},
        "ram": {"total_gb": _ler_ram_gb()},
        "gpu": gpu_info,
    }


def ler_vram_mb() -> dict[str, float]:
    try:
        import torch
    except ImportError:
        return {"allocated_mb": 0.0, "reserved_mb": 0.0, "peak_allocated_mb": 0.0, "peak_reserved_mb": 0.0}
    if not torch.cuda.is_available():
        return {"allocated_mb": 0.0, "reserved_mb": 0.0, "peak_allocated_mb": 0.0, "peak_reserved_mb": 0.0}
    mb = 1024.0 ** 2
    return {
        "allocated_mb": round(float(torch.cuda.memory_allocated()) / mb, 2),
        "reserved_mb": round(float(torch.cuda.memory_reserved()) / mb, 2),
        "peak_allocated_mb": round(float(torch.cuda.max_memory_allocated()) / mb, 2),
        "peak_reserved_mb": round(float(torch.cuda.max_memory_reserved()) / mb, 2),
    }


def contar_parametros(model: Any) -> dict[str, Any]:
    total = treinaveis = 0
    for p in model.parameters():
        n = int(p.numel())
        total += n
        if p.requires_grad:
            treinaveis += n
    return {
        "total_parameters": total,
        "trainable_parameters": treinaveis,
        "frozen_parameters": total - treinaveis,
        "trainable_ratio": round(treinaveis / total, 6) if total > 0 else 0.0,
    }


def calcular_tamanho_pasta_mb(pasta: Path) -> float:
    if not pasta.exists():
        return 0.0
    total_bytes = sum(p.stat().st_size for p in pasta.rglob("*") if p.is_file())
    return round(float(total_bytes) / (1024.0 ** 2), 2)


def resumir_latencias_ms(tempos_ms: list[float]) -> dict[str, float]:
    if not tempos_ms:
        return {"p50_ms": 0.0, "p95_ms": 0.0, "p99_ms": 0.0, "mean_ms": 0.0, "min_ms": 0.0, "max_ms": 0.0}
    arr = np.asarray(tempos_ms, dtype=np.float64)
    return {
        "p50_ms": round(float(np.percentile(arr, 50)), 4),
        "p95_ms": round(float(np.percentile(arr, 95)), 4),
        "p99_ms": round(float(np.percentile(arr, 99)), 4),
        "mean_ms": round(float(np.mean(arr)), 4),
        "min_ms": round(float(np.min(arr)), 4),
        "max_ms": round(float(np.max(arr)), 4),
    }
