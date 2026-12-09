"""Telemetria autocontida, avaliação NER BIO/BIOES e acumulador streaming de curvas ROC/PR.

Módulo 100% portável (depende apenas da stdlib + NumPy, com PyTorch sob demanda
para profiling de GPU/parâmetros), sem qualquer vínculo com o restante do
repositório. Pode ser copiado junto com `06_treinar_avaliar_ner_bioes.py` para
qualquer servidor externo ou máquina alugada.
"""

from __future__ import annotations

import importlib
import math
import os
import platform
import socket
import subprocess
from pathlib import Path
from typing import Any

import numpy as np


PONTOS_CURVA = 100
BINS_ECE = 15
FORA = "O"
PREFIXOS = ("B", "I", "E", "S")
_LOGIT_MAX = 14.0


# ---------------------------------------------------------------------------
# Avaliação de entidades BIO / BIOES (compatível com telemetria/avaliacao.py)
# ---------------------------------------------------------------------------

def _quebrar(tag: str) -> tuple[str, str]:
    if tag == FORA:
        return "O", ""
    if "-" not in tag:
        raise ValueError(f"Rótulo fora do esquema BIO/BIOES: {tag!r}.")
    prefixo, tipo = tag.split("-", 1)
    if prefixo not in PREFIXOS or not tipo:
        raise ValueError(f"Rótulo fora do esquema BIO/BIOES: {tag!r}.")
    return prefixo, tipo


def _tipo_do_rotulo(tag: str) -> str:
    prefixo, tipo = _quebrar(tag)
    if prefixo == "O":
        return FORA
    return tipo


def entidades(tags: list[str]) -> list[tuple[str, int, int]]:
    """Entidades `(tipo, início, fim inclusivo)` no algoritmo do seqeval."""

    def extremo(anterior: str, atual: str, tipo_anterior: str, tipo_atual: str) -> bool:
        fecha = False
        if anterior in {"E", "S"}:
            fecha = True
        if anterior == "B" and atual in {"B", "S", "O"}:
            fecha = True
        if anterior == "I" and atual in {"B", "S", "O"}:
            fecha = True
        if anterior not in {"O", "."} and tipo_anterior != tipo_atual:
            fecha = True
        return fecha

    def comeco(anterior: str, atual: str, tipo_anterior: str, tipo_atual: str) -> bool:
        abre = atual in {"B", "S"}
        if anterior in {"E", "S", "O"} and atual in {"E", "I"}:
            abre = True
        if atual not in {"O", "."} and tipo_anterior != tipo_atual:
            abre = True
        return abre

    prev_tag = "O"
    prev_tipo = ""
    inicio = 0
    saida: list[tuple[str, int, int]] = []
    for indice, tag in enumerate(tags + [FORA]):
        prefixo, tipo = _quebrar(tag)
        if extremo(prev_tag, prefixo, prev_tipo, tipo):
            saida.append((prev_tipo, inicio, indice - 1))
        if comeco(prev_tag, prefixo, prev_tipo, tipo):
            inicio = indice
        prev_tag = prefixo
        prev_tipo = tipo
    return saida


def transicoes_invalidas(tags: list[str], esquema: str = "BIOES") -> int:
    """Conta rótulos previstos que quebram a gramática BIO ou BIOES."""
    if esquema not in {"BIO", "BIOES"}:
        raise ValueError("A auditoria de transição pede BIO ou BIOES.")
    invalidas = 0
    aberta: str | None = None
    for tag in tags:
        prefixo, tipo = _quebrar(tag)
        if esquema == "BIO":
            if prefixo in {"E", "S"}:
                invalidas += 1
                aberta = None
                continue
            if prefixo == "O":
                aberta = None
                continue
            if prefixo == "B":
                aberta = tipo
                continue
            if aberta != tipo:
                invalidas += 1
                aberta = None
            continue
        if prefixo == "O":
            if aberta is not None:
                invalidas += 1
                aberta = None
            continue
        if prefixo == "S":
            if aberta is not None:
                invalidas += 1
            aberta = None
            continue
        if prefixo == "B":
            if aberta is not None:
                invalidas += 1
            aberta = tipo
            continue
        if prefixo == "I":
            if aberta != tipo:
                invalidas += 1
                aberta = None
            continue
        if aberta != tipo:
            invalidas += 1
        aberta = None
    if esquema == "BIOES" and aberta is not None:
        invalidas += 1
    return invalidas


def _f1(precisao: float, recall: float) -> float:
    if precisao + recall == 0:
        return 0.0
    return 2.0 * precisao * recall / (precisao + recall)


def _trio(acertos: float, ouro: float, predito: float) -> tuple[float, float, float]:
    if ouro == 0 and predito == 0:
        return 1.0, 1.0, 1.0
    precisao = acertos / predito if predito else 0.0
    recall = acertos / ouro if ouro else 0.0
    return precisao, recall, _f1(precisao, recall)


def _sobreposicao(esquerda: tuple[str, int, int], direita: tuple[str, int, int]) -> int:
    if esquerda[0] != direita[0]:
        return 0
    inicio = max(esquerda[1], direita[1])
    fim = min(esquerda[2], direita[2])
    if fim < inicio:
        return 0
    return fim - inicio + 1


def _pares(
    ouro: list[tuple[str, int, int]], predito: list[tuple[str, int, int]]
) -> list[tuple[int, int, int]]:
    candidatos = []
    for i, span_ouro in enumerate(ouro):
        for j, span_pred in enumerate(predito):
            comum = _sobreposicao(span_ouro, span_pred)
            if comum:
                candidatos.append((comum, i, j))
    candidatos.sort(key=lambda item: (-item[0], item[1], item[2]))
    usados_ouro: set[int] = set()
    usados_pred: set[int] = set()
    pares = []
    for comum, i, j in candidatos:
        if i in usados_ouro or j in usados_pred:
            continue
        usados_ouro.add(i)
        usados_pred.add(j)
        pares.append((comum, i, j))
    return pares


def _comprimento(span: tuple[str, int, int]) -> int:
    return span[2] - span[1] + 1


def metricas_estritas(
    documentos: list[tuple[list[tuple[str, int, int]], list[tuple[str, int, int]]]]
) -> tuple[dict[str, float], dict[str, dict[str, float | int]]]:
    """Micro, macro e weighted no casamento exato de tipo e fronteira."""
    por_tipo: dict[str, dict[str, float | int]] = {}
    tipos: set[str] = set()
    tp = fp = fn = 0.0
    for ouro, predito in documentos:
        tipos.update(span[0] for span in ouro)
        tipos.update(span[0] for span in predito)
        casados = {(span[0], span[1], span[2]) for span in ouro} & {
            (span[0], span[1], span[2]) for span in predito
        }
        tp += len(casados)
        fp += len(predito) - len(casados)
        fn += len(ouro) - len(casados)
    micro_p, micro_r, micro_f = _trio(tp, tp + fn, tp + fp)
    for tipo in tipos:
        ouro_n = pred_n = acerto = 0.0
        for ouro, predito in documentos:
            ouro_tipo = [span for span in ouro if span[0] == tipo]
            pred_tipo = [span for span in predito if span[0] == tipo]
            casados = {(span[1], span[2]) for span in ouro_tipo} & {
                (span[1], span[2]) for span in pred_tipo
            }
            ouro_n += len(ouro_tipo)
            pred_n += len(pred_tipo)
            acerto += len(casados)
        precisao, recall, f1 = _trio(acerto, ouro_n, pred_n)
        por_tipo[tipo] = {
            "support": int(ouro_n),
            "precision": precisao,
            "recall": recall,
            "f1": f1,
        }
    f1s = [float(bloco["f1"]) for bloco in por_tipo.values()]
    suportes = [int(bloco["support"]) for bloco in por_tipo.values()]
    macro = sum(f1s) / len(f1s) if f1s else 1.0
    peso = sum(suportes)
    weighted = (
        sum(float(bloco["f1"]) * int(bloco["support"]) for bloco in por_tipo.values()) / peso
        if peso
        else 1.0
    )
    macros_p = [float(bloco["precision"]) for bloco in por_tipo.values()]
    macros_r = [float(bloco["recall"]) for bloco in por_tipo.values()]
    return (
        {
            "micro_precision": micro_p,
            "micro_recall": micro_r,
            "micro_f1": micro_f,
            "macro_precision": sum(macros_p) / len(macros_p) if macros_p else 1.0,
            "macro_recall": sum(macros_r) / len(macros_r) if macros_r else 1.0,
            "macro_f1": macro,
            "weighted_f1": weighted,
        },
        por_tipo,
    )


def metricas_parciais(
    documentos: list[tuple[list[tuple[str, int, int]], list[tuple[str, int, int]]]]
) -> tuple[float, float, dict[str, float]]:
    """F1 proporcional à sobreposição, F1 de tipo sem fronteira e erro de fronteira."""
    inter_pred = 0.0
    inter_ouro = 0.0
    tipos_casados = 0.0
    n_ouro = 0.0
    n_pred = 0.0
    fronteira: dict[str, list[float]] = {}
    for ouro, predito in documentos:
        n_ouro += len(ouro)
        n_pred += len(predito)
        pares = _pares(ouro, predito)
        casados_ouro = {i for _, i, _ in pares}
        for comum, i, j in pares:
            inter_pred += comum / _comprimento(predito[j])
            inter_ouro += comum / _comprimento(ouro[i])
            tipos_casados += 1.0
        for tipo in {span[0] for span in ouro}:
            fronteira.setdefault(tipo, [0.0, 0.0])
        for indice, span in enumerate(ouro):
            fronteira.setdefault(span[0], [0.0, 0.0])
            fronteira[span[0]][1] += 1.0
            exato = any(
                outro[0] == span[0] and outro[1] == span[1] and outro[2] == span[2]
                for outro in predito
            )
            if exato or indice not in casados_ouro:
                continue
            fronteira[span[0]][0] += 1.0
    if n_ouro or n_pred:
        precisao = inter_pred / n_pred if n_pred else 0.0
        recall = inter_ouro / n_ouro if n_ouro else 0.0
        parcial = _f1(precisao, recall)
        precisao_tipo = tipos_casados / n_pred if n_pred else 0.0
        recall_tipo = tipos_casados / n_ouro if n_ouro else 0.0
        tipo = _f1(precisao_tipo, recall_tipo)
    else:
        parcial = 1.0
        tipo = 1.0
    taxas = {
        nome: (erros / support if support else 0.0)
        for nome, (erros, support) in fronteira.items()
    }
    return parcial, tipo, taxas


def _micro_da_faixa(
    documentos: list[tuple[list[tuple[str, int, int]], list[tuple[str, int, int]]]]
) -> float:
    tp = fp = fn = 0.0
    for ouro, predito in documentos:
        casados = set(ouro) & set(predito)
        tp += len(casados)
        fp += len(predito) - len(casados)
        fn += len(ouro) - len(casados)
    _, _, f1 = _trio(tp, tp + fn, tp + fp)
    return f1


def metricas_por_faixa_comprimento(
    pares_entidades: list[tuple[list[tuple[str, int, int]], list[tuple[str, int, int]]]],
    comprimentos: list[int],
) -> dict[str, float | None]:
    """Micro-F1 estrito por faixa de comprimento do documento em palavras."""
    faixas: dict[str, list[tuple[list, list]]] = {
        "0_128_tokens_f1": [],
        "129_256_tokens_f1": [],
        "257_512_tokens_f1": [],
        "gt_512_tokens_f1": [],
    }
    for par, comp in zip(pares_entidades, comprimentos):
        if comp <= 128:
            faixas["0_128_tokens_f1"].append(par)
        elif comp <= 256:
            faixas["129_256_tokens_f1"].append(par)
        elif comp <= 512:
            faixas["257_512_tokens_f1"].append(par)
        else:
            faixas["gt_512_tokens_f1"].append(par)
    return {
        nome: (round(_micro_da_faixa(grupo), 6) if grupo else None)
        for nome, grupo in faixas.items()
    }


# ---------------------------------------------------------------------------
# Curvas ROC / PR e Acumulador Streaming Vetorizado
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
        peso = (alvo - esquerda[0]) / (direita[0] - esquerda[0])
        peso = min(1.0, max(0.0, peso))
        tprs.append(esquerda[1] + peso * (direita[1] - esquerda[1]))
    return grade, tprs


def _interpolar_pr(
    pontos: list[tuple[float, float]], n: int = PONTOS_CURVA
) -> tuple[list[float], list[float]]:
    grade = [indice / (n - 1) for indice in range(n)]
    precisoes: list[float] = []
    # Sufixo máximo monotônico para O(M + N) em vez de O(M * N)
    pontos_ord = sorted(pontos, key=lambda x: (x[0], x[1]))
    if not pontos_ord:
        return grade, [0.0 for _ in grade]
    sufixo_max = [0.0] * len(pontos_ord)
    mx = 0.0
    for idx in range(len(pontos_ord) - 1, -1, -1):
        if pontos_ord[idx][1] > mx:
            mx = pontos_ord[idx][1]
        sufixo_max[idx] = mx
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

    bins_ativos = np.flatnonzero((pos_hist > 0) | (neg_hist > 0))[::-1]
    for b in bins_ativos:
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

    bins_ativos = np.flatnonzero((pos_hist > 0) | (neg_hist > 0))[::-1]
    for b in bins_ativos:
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


class AcumuladorTelemetriaNER:
    """Acumulador streaming vetorizado em RAM constante para avaliação NER completa.

    Calcula em passagem única sobre os documentos:
    - NLL de avaliação (`eval_loss_nll`) e acurácia por token (`token_accuracy`);
    - Matriz de confusão por tipo de entidade (bruta e normalizada por linha);
    - Calibração multiclasse: ECE (`bins_ece=15`), reliability diagram e Brier score;
    - Curvas ROC (macro OvR, macro entidades, micro OvR e por classe) + AUC-ROC + Youden J;
    - Curvas Precision-Recall (macro entidades e por classe) + AUC-PR + melhor limiar F1;
    - Taxa de tokens `[UNK]` / OOV nos subtokens avaliados.
    """

    def __init__(
        self,
        rotulos: list[str],
        n_bins_curva: int = 8192,
        bins_ece: int = BINS_ECE,
        pontos_curva: int = PONTOS_CURVA,
    ) -> None:
        if FORA not in rotulos:
            raise ValueError("A lista de rótulos precisa conter 'O'.")
        self.rotulos = list(rotulos)
        self.n_labels = len(self.rotulos)
        self.n_bins_curva = int(n_bins_curva)
        self.bins_ece = int(bins_ece)
        self.pontos_curva = int(pontos_curva)

        tipos_por_label = [_tipo_do_rotulo(lbl) for lbl in self.rotulos]
        ent_tipos = sorted({t for t in tipos_por_label if t != FORA})
        self.ordem_tipos: list[str] = [FORA] + ent_tipos
        self.tipo_para_idx: dict[str, int] = {t: i for i, t in enumerate(self.ordem_tipos)}
        self.n_types = len(self.ordem_tipos)

        self.label_to_type_idx = np.array(
            [self.tipo_para_idx[t] for t in tipos_por_label], dtype=np.int32
        )
        self.type_agg_matrix = np.zeros((self.n_labels, self.n_types), dtype=np.float64)
        for lbl_idx, t_idx in enumerate(self.label_to_type_idx):
            self.type_agg_matrix[lbl_idx, int(t_idx)] = 1.0

        self.confusion_raw = np.zeros((self.n_types, self.n_types), dtype=np.int64)
        self.pos_hist = np.zeros((self.n_types, self.n_bins_curva), dtype=np.int64)
        self.neg_hist = np.zeros((self.n_types, self.n_bins_curva), dtype=np.int64)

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
        escores_palavra: np.ndarray,
        gold_tag_ids: np.ndarray,
        pred_tag_ids: np.ndarray,
    ) -> None:
        n_pal = int(len(gold_tag_ids))
        if n_pal == 0:
            return
        if escores_palavra.shape != (n_pal, self.n_labels):
            raise ValueError(
                f"Shape incompatível: esperado {(n_pal, self.n_labels)}, recebido {escores_palavra.shape}"
            )

        sub = escores_palavra.astype(np.float64, copy=False)
        mx = np.max(sub, axis=1, keepdims=True)
        shifted = sub - mx
        log_probs = shifted - np.log(np.sum(np.exp(shifted), axis=1, keepdims=True))
        probs = np.exp(log_probs)

        idx_rows = np.arange(n_pal)
        acertos = (pred_tag_ids == gold_tag_ids).astype(np.int64)
        self.total_tokens += n_pal
        self.tokens_corretos += int(acertos.sum())
        self.soma_nll -= float(log_probs[idx_rows, gold_tag_ids].sum())

        p_gold = probs[idx_rows, gold_tag_ids]
        self.soma_brier += float(np.sum(probs * probs) - 2.0 * np.sum(p_gold) + n_pal)

        # ECE multiclasse sobre a probabilidade máxima da softmax por palavra
        conf = probs.max(axis=1)
        faixas = np.clip((conf * self.bins_ece).astype(np.int32), 0, self.bins_ece - 1)
        self.ece_totais += np.bincount(faixas, minlength=self.bins_ece)
        self.ece_soma_conf += np.bincount(faixas, weights=conf, minlength=self.bins_ece)
        self.ece_soma_acc += np.bincount(
            faixas, weights=acertos.astype(np.float64), minlength=self.bins_ece
        )

        # Matriz de confusão por tipo de entidade
        g_type = self.label_to_type_idx[gold_tag_ids]
        p_type = self.label_to_type_idx[pred_tag_ids]
        flat_cm = g_type * self.n_types + p_type
        self.confusion_raw += np.bincount(
            flat_cm, minlength=self.n_types * self.n_types
        ).reshape(self.n_types, self.n_types)

        # Histogramas logit por tipo para ROC-AUC e PR-AUC sem armazenar matrizes globais
        type_probs = np.clip(probs @ self.type_agg_matrix, 1e-7, 1.0 - 1e-7)
        logits_t = np.clip(np.log(type_probs / (1.0 - type_probs)), -_LOGIT_MAX, _LOGIT_MAX)
        bins_t = np.rint(
            (logits_t + _LOGIT_MAX) / (2.0 * _LOGIT_MAX) * (self.n_bins_curva - 1)
        ).astype(np.int32)

        for t_idx in range(self.n_types):
            pos_mask = g_type == t_idx
            col_bins = bins_t[:, t_idx]
            if np.any(pos_mask):
                self.pos_hist[t_idx] += np.bincount(
                    col_bins[pos_mask], minlength=self.n_bins_curva
                )
            if np.any(~pos_mask):
                self.neg_hist[t_idx] += np.bincount(
                    col_bins[~pos_mask], minlength=self.n_bins_curva
                )

    def finalizar(self) -> dict[str, Any]:
        if self.total_tokens <= 0:
            raise ValueError("AcumuladorTelemetriaNER sem tokens avaliados.")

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
                avg_conf = None
                avg_acc = None
                gap = None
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

        por_classe_roc: dict[str, dict[str, Any]] = {}
        por_classe_pr: dict[str, dict[str, Any]] = {}
        rocs_validos: list[float] = []
        rocs_ent_validos: list[float] = []
        prs_validos: list[float] = []
        curvas_roc_all: list[list[float]] = []
        curvas_roc_ent: list[list[float]] = []
        curvas_pr_ent: list[list[float]] = []

        for t_idx, tipo in enumerate(self.ordem_tipos):
            roc_info = _roc_de_histogramas(
                self.pos_hist[t_idx],
                self.neg_hist[t_idx],
                n_bins=self.n_bins_curva,
                pontos_curva=self.pontos_curva,
            )
            por_classe_roc[tipo] = roc_info
            if roc_info["roc_auc"] is not None:
                rocs_validos.append(float(roc_info["roc_auc"]))
                curvas_roc_all.append(roc_info["tpr"])
                if tipo != FORA:
                    rocs_ent_validos.append(float(roc_info["roc_auc"]))
                    curvas_roc_ent.append(roc_info["tpr"])

            if tipo != FORA:
                pr_info = _pr_de_histogramas(
                    self.pos_hist[t_idx],
                    self.neg_hist[t_idx],
                    n_bins=self.n_bins_curva,
                    pontos_curva=self.pontos_curva,
                )
                por_classe_pr[tipo] = pr_info
                if pr_info["pr_auc"] is not None:
                    prs_validos.append(float(pr_info["pr_auc"]))
                    curvas_pr_ent.append(pr_info["precision"])

        grade = [round(i / (self.pontos_curva - 1), 6) for i in range(self.pontos_curva)]

        roc_micro_all = _roc_de_histogramas(
            self.pos_hist.sum(axis=0),
            self.neg_hist.sum(axis=0),
            n_bins=self.n_bins_curva,
            pontos_curva=self.pontos_curva,
        )
        if self.n_types > 1:
            roc_micro_ent = _roc_de_histogramas(
                self.pos_hist[1:].sum(axis=0),
                self.neg_hist[1:].sum(axis=0),
                n_bins=self.n_bins_curva,
                pontos_curva=self.pontos_curva,
            )
        else:
            roc_micro_ent = {"roc_auc": None, "fpr": [], "tpr": []}

        cm_raw_list = self.confusion_raw.tolist()
        cm_norm: list[list[float]] = []
        for row in cm_raw_list:
            tot = sum(row)
            if tot == 0:
                cm_norm.append([0.0 for _ in row])
            else:
                cm_norm.append([round(val / tot, 6) for val in row])

        oov_rate = (
            float(self.subtokens_unk / self.subtokens_totais)
            if self.subtokens_totais > 0
            else 0.0
        )

        return {
            "total_tokens_avaliados": int(self.total_tokens),
            "oov_unk_token_rate": round(oov_rate, 6),
            "subtokens_totais": int(self.subtokens_totais),
            "subtokens_unk": int(self.subtokens_unk),
            "calibration_and_ranking": {
                "eval_loss_nll": round(float(eval_loss_nll), 6),
                "token_accuracy": round(float(token_accuracy), 6),
                "roc_auc_macro_ovr": (
                    round(sum(rocs_validos) / len(rocs_validos), 6) if rocs_validos else None
                ),
                "roc_auc_macro_entidades": (
                    round(sum(rocs_ent_validos) / len(rocs_ent_validos), 6)
                    if rocs_ent_validos
                    else None
                ),
                "roc_auc_micro_ovr": roc_micro_all["roc_auc"],
                "roc_auc_micro_entidades": roc_micro_ent["roc_auc"],
                "pr_auc_macro": (
                    round(sum(prs_validos) / len(prs_validos), 6) if prs_validos else None
                ),
                "expected_calibration_error_ece": round(float(ece_val), 6),
                "brier_score": round(float(brier_score), 6),
            },
            "reliability_diagram": reliability,
            "confusion_matrix": {
                "labels": list(self.ordem_tipos),
                "raw_counts": cm_raw_list,
                "normalized_by_true_row": cm_norm,
            },
            "curve_coordinates_downsampled": {
                "interpolation_points": self.pontos_curva,
                "roc_curve_macro": {
                    "fpr": grade if curvas_roc_all else [],
                    "tpr": _media_curvas(curvas_roc_all),
                },
                "roc_curve_macro_entidades": {
                    "fpr": grade if curvas_roc_ent else [],
                    "tpr": _media_curvas(curvas_roc_ent),
                },
                "roc_curve_micro": {
                    "fpr": roc_micro_all["fpr"],
                    "tpr": roc_micro_all["tpr"],
                },
                "roc_curve_micro_entidades": {
                    "fpr": roc_micro_ent["fpr"],
                    "tpr": roc_micro_ent["tpr"],
                },
                "pr_curve_macro": {
                    "recall": grade if curvas_pr_ent else [],
                    "precision": _media_curvas(curvas_pr_ent),
                },
                "por_classe_roc": por_classe_roc,
                "por_classe_pr": por_classe_pr,
            },
        }


# ---------------------------------------------------------------------------
# Helpers portáteis de ambiente, hardware e modelo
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
            ["git", "-C", str(alvo), "rev-parse", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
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
    """Coleta retrato completo do host (CPU, RAM, GPU, frameworks e commit opcional)."""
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
    cuda_ver = "ausente"
    cudnn_ver = "ausente"
    try:
        import torch

        cuda_ver = str(torch.version.cuda or "ausente")
        cudnn_v = torch.backends.cudnn.version()
        cudnn_ver = "ausente" if cudnn_v is None else str(cudnn_v)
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
        "cpu": {
            "model": cpu_modelo,
            "physical_cores": cpu_fisicos,
            "logical_threads": cpu_logicos,
        },
        "ram": {
            "total_gb": _ler_ram_gb(),
        },
        "gpu": gpu_info,
    }


def ler_vram_mb() -> dict[str, float]:
    """Lê alocação e pico atual de VRAM CUDA em MiB."""
    try:
        import torch
    except ImportError:
        return {
            "allocated_mb": 0.0,
            "reserved_mb": 0.0,
            "peak_allocated_mb": 0.0,
            "peak_reserved_mb": 0.0,
        }
    if not torch.cuda.is_available():
        return {
            "allocated_mb": 0.0,
            "reserved_mb": 0.0,
            "peak_allocated_mb": 0.0,
            "peak_reserved_mb": 0.0,
        }
    mb = 1024.0 ** 2
    return {
        "allocated_mb": round(float(torch.cuda.memory_allocated()) / mb, 2),
        "reserved_mb": round(float(torch.cuda.memory_reserved()) / mb, 2),
        "peak_allocated_mb": round(float(torch.cuda.max_memory_allocated()) / mb, 2),
        "peak_reserved_mb": round(float(torch.cuda.max_memory_reserved()) / mb, 2),
    }


def contar_parametros(model: Any) -> dict[str, Any]:
    """Conta parâmetros totais, treináveis e congelados do modelo."""
    total = 0
    treinaveis = 0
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
    """Soma em MiB os arquivos salvos em `pasta` (ex.: melhor_checkpoint)."""
    if not pasta.exists():
        return 0.0
    total_bytes = sum(p.stat().st_size for p in pasta.rglob("*") if p.is_file())
    return round(float(total_bytes) / (1024.0 ** 2), 2)


def resumir_latencias_ms(tempos_ms: list[float]) -> dict[str, float]:
    """Retorna quantis p50/p95/p99 e média de uma lista de latências em ms."""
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

