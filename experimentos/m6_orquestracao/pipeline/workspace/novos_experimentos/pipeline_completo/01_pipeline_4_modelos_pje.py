#!/usr/bin/env python3
"""Pipeline completo de 4 modelos (NER -> Segmentacao -> Classificacao -> Resumo) para o Neuron.

Fluxo por documento (objeto transiente em memoria, empilhando resposta linha a linha):
  1. Seleciona 1 peca por processo CNJ-20 distinto ate `--n-processos` (padrao 150.000) em
     `dados_experimentos/textos_limpos_total/` e persiste em `selecao_processos.jsonl`.
  2. Extrai e normaliza `tipo_pje` via `normalizar_tipo_legivel` a partir do nome do arquivo.
  3. Executa **NER** (`ner_stjiris`, BIOES + Viterbi) sobre o documento completo e guarda no
     objeto transiente.
  4. Executa **Segmentacao** (`seg_stjiris`, 3 estados + Viterbi Monotonico) e recorta `corpo`.
  5. Executa **Classificacao** (`stjiris_tapt`, 60 classes, Head+Tail 50%/50% em 512 tokens)
     sobre `corpo` aplicando threshold (`--limiar-confianca`, `--margem-empate`) -> `NAO_CLASSIFICADO`.
  6. Executa **Resumo S5-nano** (`--backend-resumo openai` ou `ollama`) sobre `corpo` + `tipo_pje`.
  7. Empilha o resultado completo em `<saida-dir>/resposta.jsonl` com retomada automatica por `id`.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import socket
import sys
import threading
import time
import unicodedata
import urllib.error
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

REPO_PADRAO = Path(os.environ.get("TCC_REPO") or Path(__file__).resolve().parents[2])


def _hosts():
    import sys

    raiz = str(REPO_PADRAO / "scripts_experimentos")
    if raiz not in sys.path:
        sys.path.insert(0, raiz)
    from _comum.hosts import acervo, deposito_workspace, raiz_deposito

    return acervo, deposito_workspace, raiz_deposito

PROIBIDOS = ("dados_experimentos", "/datasets", "/volume/sdb2")
RX_DIGITOS = re.compile(r"\d+")
RX_TOKEN_NER = re.compile(r"\w+|[^\w\s]", re.UNICODE)
RX_TIPO_PARENS = re.compile(r"_\(([^()]+)\)(?:\.[^.]+)?$", re.IGNORECASE)
RX_TIPO_FALLBACK = re.compile(r"_-_\d{4}-\d{2}-\d{2}_[0-9:.]+_-_(.+)\.txt$", re.IGNORECASE)
RX_THINK = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)

SYSTEM_PROMPT_RESUMO = (
    "Você é um assistente jurídico especializado em resumir peças processuais "
    "do PJe em um único parágrafo conciso, objetivo e fiel ao texto, sem markdown."
)

MAPA_TIPOS_LEGIVEIS = {
    "_sentenca": "Sentença",
    "sentenca": "Sentença",
    "_sentencatipoa": "Sentença tipo A",
    "sentencatipoa": "Sentença tipo A",
    "_sentencatipob": "Sentença tipo B",
    "sentencatipob": "Sentença tipo B",
    "_sentencatipoc": "Sentença tipo C",
    "sentencatipoc": "Sentença tipo C",
    "_sentencatipoe": "Sentença tipo E",
    "sentencatipoe": "Sentença tipo E",
    "_sentencatipom": "Sentença tipo M",
    "sentencatipom": "Sentença tipo M",
    "_sentencaextintiva": "Sentença Extintiva",
    "sentencaextintiva": "Sentença Extintiva",
    "_decisao": "Decisão",
    "decisao": "Decisão",
    "_decisaomonocraticaterminativacomresolucaodemerito": "Decisão Monocrática Terminativa Com Resolução de Mérito",
    "_decisaoextintivaemrecursoinominado": "Decisão Extintiva em Recurso Inominado",
    "_despacho": "Despacho",
    "despacho": "Despacho",
    "_despachodeinspecao": "Despacho de Inspeção",
    "_despachodeprevencao": "Despacho de Prevenção",
    "_acordao": "Acórdão",
    "acordao": "Acórdão",
    "_atoordinatorio": "Ato Ordinatório",
    "atoordinatorio": "Ato Ordinatório",
    "_certidao": "Certidão",
    "certidao": "Certidão",
    "_certidaotransitoemjulgado": "Certidão de Trânsito em Julgado",
    "_certidaodetransitoemjulgado": "Certidão de Trânsito em Julgado",
    "_certidaodeintimacao": "Certidão de Intimação",
    "_certidaodecorreicao": "Certidão de Correição",
    "_certidaodemovimentacaoprocessualsobrestamento": "Certidão de Movimentação Processual - Sobrestamento",
    "_termodeaudiencia": "Termo de Audiência",
    "_intimacaodepauta": "Intimação de Pauta",
    "_admissibilidadedopedidodeuniformizacao": "Admissibilidade do Pedido de Uniformização",
}


# ---------------------------------------------------------------------------
# Seguranca, utilitarios, CNJ-20 e normalizacao de tipo
# ---------------------------------------------------------------------------

def em_demiurgo() -> bool:
    host = socket.gethostname().split(".")[0].lower()
    if host.startswith("demiurgo"):
        return True
    try:
        return socket.gethostbyname(socket.gethostname()) == "192.168.15.27"
    except OSError:
        return False


def recusar_destino_proibido(caminho: Path) -> None:
    texto = str(Path(caminho).resolve())
    for proibido in PROIBIDOS:
        if proibido in texto:
            raise SystemExit(
                f"Destino proibido ({caminho}). Grave em $TCC_DEPOSITO/<fase>/<experimento> ou /tmp."
            )


def gravar_json_atomico(caminho: Path, payload: Any) -> None:
    caminho = Path(caminho)
    caminho.parent.mkdir(parents=True, exist_ok=True)
    tmp = caminho.with_name(f".{caminho.name}.{os.getpid()}.tmp")
    try:
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, caminho)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


def remover_acentos(texto: str) -> str:
    nfkd = unicodedata.normalize("NFKD", texto)
    return "".join(ch for ch in nfkd if not unicodedata.combining(ch))


def extrair_cnj20(nome_arquivo: str) -> str | None:
    digitos = "".join(RX_DIGITOS.findall(nome_arquivo))
    if len(digitos) >= 20:
        return digitos[:20]
    return None


def normalizar_tipo_legivel(tipo_documento: str | None, nome_arquivo: str | None = None) -> str:
    """Converte slug interno ou trecho entre parenteses em rotulo legivel (ex.: `Sentença tipo A`)."""
    raw = (tipo_documento or "").strip()
    if not raw and nome_arquivo:
        m_par = RX_TIPO_PARENS.search(nome_arquivo)
        if m_par and m_par.group(1).strip():
            raw = m_par.group(1).strip()
        else:
            m_fb = RX_TIPO_FALLBACK.search(nome_arquivo)
            if m_fb and m_fb.group(1).strip():
                raw = re.sub(r"_\([^()]+\)$", "", m_fb.group(1)).strip()

    chave = re.sub(r"[^a-z0-9_]", "", remover_acentos(raw.lower()))
    if chave in MAPA_TIPOS_LEGIVEIS:
        return MAPA_TIPOS_LEGIVEIS[chave]
    chave_sem_und = chave.lstrip("_")
    if chave_sem_und in MAPA_TIPOS_LEGIVEIS:
        return MAPA_TIPOS_LEGIVEIS[chave_sem_und]
    chave_compacta = chave.replace("_", "")
    if chave_compacta in MAPA_TIPOS_LEGIVEIS:
        return MAPA_TIPOS_LEGIVEIS[chave_compacta]
    if "_" + chave_compacta in MAPA_TIPOS_LEGIVEIS:
        return MAPA_TIPOS_LEGIVEIS["_" + chave_compacta]

    if nome_arquivo:
        m = RX_TIPO_PARENS.search(nome_arquivo)
        if m:
            candidato = m.group(1).replace("_", " ").strip()
            candidato_comp = re.sub(r"[^a-z0-9]", "", remover_acentos(candidato.lower()))
            if candidato_comp in MAPA_TIPOS_LEGIVEIS:
                return MAPA_TIPOS_LEGIVEIS[candidato_comp]
            if "_" + candidato_comp in MAPA_TIPOS_LEGIVEIS:
                return MAPA_TIPOS_LEGIVEIS["_" + candidato_comp]
            if candidato:
                return candidato

    if raw and not raw.startswith("_") and (" " in raw or any(ord(c) > 127 for c in raw)):
        return raw.replace("_", " ").strip()

    limpo = raw.lstrip("_").replace("_", " ").strip()
    if not limpo:
        return "Documento Judicial"
    return limpo[:1].upper() + limpo[1:]


@dataclass
class DocumentoTransiente:
    """Objeto transiente em memoria carregado durante o processamento de uma unica peca."""

    doc_id: str
    cnj20: str
    arquivo: str
    caminho: str
    tipo_pje: str
    texto_completo: str
    ner: dict[str, Any] = field(default_factory=dict)
    segmentacao: dict[str, Any] = field(default_factory=dict)
    corpo: str = ""
    classificacao: dict[str, Any] = field(default_factory=dict)
    resumo: str = ""
    latencias_ms: dict[str, float] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Selecao deterministica (1 peca por CNJ-20) e retomada
# ---------------------------------------------------------------------------

def selecionar_processos_cnj20(
    textos_dir: Path,
    selecao_jsonl: Path,
    n_processos: int,
    min_bytes: int,
    seed: int,
    limite_varredura: int = 0,
    refazer: bool = False,
) -> list[dict[str, str]]:
    """Seleciona 1 peca aleatoria por CNJ-20 distinto e persiste em JSONL."""
    if selecao_jsonl.is_file() and not refazer:
        itens: list[dict[str, str]] = []
        with selecao_jsonl.open("r", encoding="utf-8") as fh:
            for linha in fh:
                linha = linha.strip()
                if linha:
                    itens.append(json.loads(linha))
        if itens:
            return itens

    if not textos_dir.is_dir():
        raise FileNotFoundError(f"Diretorio de textos nao encontrado: {textos_dir}")

    rng = random.Random(seed)
    cont_cnj: dict[str, int] = {}
    escolhido_cnj: dict[str, dict[str, str]] = {}
    n_varridos = 0
    n_sem_cnj = 0
    n_pequenos = 0

    with os.scandir(textos_dir) as it:
        for entry in it:
            if not entry.name.endswith(".txt"):
                continue
            if limite_varredura > 0 and n_varridos >= limite_varredura:
                break
            n_varridos += 1
            try:
                if not entry.is_file():
                    continue
                sz = int(entry.stat().st_size)
            except OSError:
                continue
            if sz < min_bytes:
                n_pequenos += 1
                continue

            cnj20 = extrair_cnj20(entry.name)
            if cnj20 is None:
                n_sem_cnj += 1
                continue

            c = cont_cnj.get(cnj20, 0) + 1
            cont_cnj[cnj20] = c
            if c == 1 or rng.randrange(c) == 0:
                escolhido_cnj[cnj20] = {
                    "id": entry.name[:-4],
                    "cnj20": cnj20,
                    "arquivo": entry.name,
                    "caminho": entry.path,
                    "tipo_pje": normalizar_tipo_legivel(None, nome_arquivo=entry.name),
                }

    cnjs = sorted(escolhido_cnj.keys())
    if n_processos > 0 and len(cnjs) > n_processos:
        cnjs = sorted(rng.sample(cnjs, n_processos))

    selecionados = [escolhido_cnj[c] for c in cnjs]
    selecao_jsonl.parent.mkdir(parents=True, exist_ok=True)
    tmp = selecao_jsonl.with_name(f".{selecao_jsonl.name}.{os.getpid()}.tmp")
    try:
        with tmp.open("w", encoding="utf-8") as fh:
            for item in selecionados:
                fh.write(json.dumps(item, ensure_ascii=False) + "\n")
        os.replace(tmp, selecao_jsonl)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise

    meta = {
        "criado_em_utc": datetime.now(timezone.utc).isoformat(),
        "textos_dir": str(textos_dir),
        "arquivos_varridos": n_varridos,
        "descartados_min_bytes": n_pequenos,
        "descartados_sem_cnj20": n_sem_cnj,
        "cnj20_distintos_encontrados": len(cont_cnj),
        "processos_selecionados": len(selecionados),
        "seed": seed,
    }
    gravar_json_atomico(selecao_jsonl.with_suffix(".meta.json"), meta)
    return selecionados


def carregar_ids_concluidos(resposta_jsonl: Path) -> set[str]:
    """Lê IDs já persistidos em `resposta.jsonl` para retomada segura."""
    concluidos: set[str] = set()
    if not resposta_jsonl.is_file():
        return concluidos
    with resposta_jsonl.open("r", encoding="utf-8", errors="replace") as fh:
        for linha in fh:
            linha = linha.strip()
            if not linha:
                continue
            try:
                reg = json.loads(linha)
                if "id" in reg:
                    concluidos.add(str(reg["id"]))
            except json.JSONDecodeError:
                # Ignora eventual ultima linha truncada por queda de energia/processo
                continue
    return concluidos


# ---------------------------------------------------------------------------
# Algoritmos puros (NumPy/stdlib) de NER, Segmentacao e Classificacao
# ---------------------------------------------------------------------------

def pretokenizar_ner_com_offsets(texto: str) -> tuple[list[str], list[tuple[int, int]]]:
    tokens: list[str] = []
    offsets: list[tuple[int, int]] = []
    for m in RX_TOKEN_NER.finditer(texto or ""):
        tokens.append(m.group(0))
        offsets.append((m.start(), m.end()))
    return tokens, offsets


class ViterbiBIOES:
    """Decodificador Viterbi que garante transicoes 100% validas no esquema BIOES."""

    NEG_INF = -1e9

    def __init__(self, rotulos: list[str]) -> None:
        self.rotulos = list(rotulos)
        self.n_labels = len(rotulos)
        parsed: list[tuple[str, str]] = []
        for lbl in rotulos:
            if lbl == "O":
                parsed.append(("O", ""))
            else:
                p, t = lbl.split("-", 1)
                parsed.append((p, t))

        trans = np.full((self.n_labels, self.n_labels), self.NEG_INF, dtype=np.float64)
        start_scores = np.full(self.n_labels, self.NEG_INF, dtype=np.float64)
        end_scores = np.full(self.n_labels, self.NEG_INF, dtype=np.float64)

        for i, (pi, ti) in enumerate(parsed):
            if pi in ("O", "B", "S"):
                start_scores[i] = 0.0
            if pi in ("O", "E", "S"):
                end_scores[i] = 0.0
            for j, (pj, tj) in enumerate(parsed):
                valido = False
                if pi in ("O", "E", "S"):
                    valido = pj in ("O", "B", "S")
                elif pi in ("B", "I"):
                    valido = (pj in ("I", "E")) and (ti == tj)
                if valido:
                    trans[i, j] = 0.0

        self.trans = trans
        self.start_scores = start_scores
        self.end_scores = end_scores

    def decodificar_indices(self, emissao: np.ndarray) -> list[int]:
        t_len, c_len = emissao.shape
        if t_len == 0:
            return []
        if c_len != self.n_labels:
            raise ValueError(f"Esperado {self.n_labels} classes, recebido {c_len}")

        dp = np.empty((t_len, c_len), dtype=np.float64)
        back = np.zeros((t_len, c_len), dtype=np.int32)
        dp[0] = self.start_scores + emissao[0]
        for t in range(1, t_len):
            scores = dp[t - 1][:, None] + self.trans
            best_prev = np.argmax(scores, axis=0)
            back[t] = best_prev
            dp[t] = scores[best_prev, np.arange(c_len)] + emissao[t]

        cur = int(np.argmax(dp[t_len - 1] + self.end_scores))
        caminho = [0] * t_len
        caminho[t_len - 1] = cur
        for t in range(t_len - 1, 0, -1):
            cur = int(back[t, cur])
            caminho[t - 1] = cur
        return caminho


def reconciliar_janelas_ner(
    janelas_logits: list[tuple[np.ndarray, np.ndarray]],
    n_palavras: int,
    n_labels: int,
) -> np.ndarray:
    if n_palavras <= 0:
        return np.zeros((0, n_labels), dtype=np.float64)

    soma_scores = np.zeros((n_palavras, n_labels), dtype=np.float64)
    soma_pesos = np.zeros((n_palavras, 1), dtype=np.float64)
    n_janelas = len(janelas_logits)

    for j_idx, (word_ids, logits) in enumerate(janelas_logits):
        pos_validas = np.flatnonzero(word_ids >= 0)
        if pos_validas.size == 0:
            continue
        sub_logits = logits[pos_validas].astype(np.float64)
        mx = np.max(sub_logits, axis=1, keepdims=True)
        log_probs = sub_logits - mx - np.log(np.sum(np.exp(sub_logits - mx), axis=1, keepdims=True))

        n_pos = len(pos_validas)
        ranks = np.arange(n_pos, dtype=np.float64)
        dist_esq = np.full(n_pos, float(n_pos), dtype=np.float64) if j_idx == 0 else (ranks + 1.0)
        dist_dir = np.full(n_pos, float(n_pos), dtype=np.float64) if j_idx == n_janelas - 1 else (n_pos - ranks)
        pesos = np.minimum(dist_esq, dist_dir)[:, None]

        w_ids = word_ids[pos_validas]
        np.add.at(soma_scores, w_ids, log_probs * pesos)
        np.add.at(soma_pesos, w_ids, pesos)

    cobertos = soma_pesos[:, 0] > 0
    saida = np.zeros((n_palavras, n_labels), dtype=np.float64)
    if np.any(cobertos):
        saida[cobertos] = soma_scores[cobertos] / soma_pesos[cobertos]
    if not np.all(cobertos):
        saida[~cobertos, 0] = 0.0
        saida[~cobertos, 1:] = -10.0
    return saida


def extrair_spans_bioes(tags: list[str]) -> list[tuple[str, int, int]]:
    def _q(tag: str) -> tuple[str, str]:
        if tag == "O":
            return "O", ""
        return tag.split("-", 1)  # type: ignore[return-value]

    prev_tag, prev_tipo, inicio = "O", "", 0
    saida: list[tuple[str, int, int]] = []
    for indice, tag in enumerate(tags + ["O"]):
        prefixo, tipo = _q(tag)
        fecha = (
            prev_tag in {"E", "S"}
            or (prev_tag in {"B", "I"} and prefixo in {"B", "S", "O"})
            or (prev_tag not in {"O", "."} and prev_tipo != tipo)
        )
        if fecha:
            saida.append((prev_tipo, inicio, indice - 1))
        abre = (
            prefixo in {"B", "S"}
            or (prev_tag in {"E", "S", "O"} and prefixo in {"E", "I"})
            or (prefixo not in {"O", "."} and prev_tipo != tipo)
        )
        if abre:
            inicio = indice
        prev_tag, prev_tipo = prefixo, tipo
    return saida


def viterbi_monotonico_3estados(log_probs: np.ndarray) -> tuple[np.ndarray, int, int]:
    """Resolve particao otima monotonica CABECALHO(0) -> CORPO(1) -> ASSINATURA(2)."""
    arr = np.asarray(log_probs, dtype=np.float64)
    t_len, n_cls = arr.shape
    if n_cls != 3:
        raise ValueError(f"Esperado 3 estados, recebido {n_cls}")
    if t_len == 0:
        return np.zeros((0,), dtype=np.int16), 0, 0
    if t_len == 1:
        est = int(np.argmax(arr[0]))
        return np.array([est], dtype=np.int16), (0 if est >= 1 else 1), (0 if est >= 2 else 1)

    neg_inf = -1e12
    dp = np.full((t_len, 3), neg_inf, dtype=np.float64)
    back = np.zeros((t_len, 3), dtype=np.int8)
    dp[0, 0] = arr[0, 0]
    dp[0, 1] = arr[0, 1]

    for t in range(1, t_len):
        e0, e1, e2 = arr[t, 0], arr[t, 1], arr[t, 2]
        dp[t, 0] = dp[t - 1, 0] + e0
        back[t, 0] = 0

        if dp[t - 1, 0] > dp[t - 1, 1]:
            dp[t, 1] = dp[t - 1, 0] + e1
            back[t, 1] = 0
        else:
            dp[t, 1] = dp[t - 1, 1] + e1
            back[t, 1] = 1

        if dp[t - 1, 1] > dp[t - 1, 2]:
            dp[t, 2] = dp[t - 1, 1] + e2
            back[t, 2] = 1
        else:
            dp[t, 2] = dp[t - 1, 2] + e2
            back[t, 2] = 2

    cur = int(np.argmax(dp[t_len - 1]))
    estados = np.empty(t_len, dtype=np.int16)
    estados[t_len - 1] = cur
    for t in range(t_len - 1, 0, -1):
        cur = int(back[t, cur])
        estados[t - 1] = cur

    b1 = int(np.searchsorted(estados, 1, side="left"))
    b2 = int(np.searchsorted(estados, 2, side="left"))
    return estados, b1, b2


def reconciliar_janelas_segmentacao(
    janelas_doc: list[dict[str, Any]],
    tamanho_chars: int,
) -> dict[str, Any]:
    n_janelas = len(janelas_doc)
    soma_scores: dict[tuple[int, int], np.ndarray] = {}
    soma_pesos: dict[tuple[int, int], float] = {}

    for j_idx, jan in enumerate(janelas_doc):
        logits = np.asarray(jan["logits"], dtype=np.float64)
        cs = np.asarray(jan["char_starts"], dtype=np.int32)
        ce = np.asarray(jan["char_ends"], dtype=np.int32)
        pos_validas = np.flatnonzero(cs >= 0)
        if pos_validas.size == 0:
            continue

        sub = logits[pos_validas]
        mx = np.max(sub, axis=1, keepdims=True)
        log_probs = sub - mx - np.log(np.sum(np.exp(sub - mx), axis=1, keepdims=True))

        n_pos = len(pos_validas)
        ranks = np.arange(n_pos, dtype=np.float64)
        dist_esq = np.full(n_pos, float(n_pos), dtype=np.float64) if j_idx == 0 else (ranks + 1.0)
        dist_dir = np.full(n_pos, float(n_pos), dtype=np.float64) if j_idx == n_janelas - 1 else (n_pos - ranks)
        pesos = np.maximum(1.0, np.minimum(dist_esq, dist_dir))

        for k, pos_tok in enumerate(pos_validas):
            chave = (int(cs[pos_tok]), int(ce[pos_tok]))
            w = float(pesos[k])
            if chave not in soma_scores:
                soma_scores[chave] = log_probs[k] * w
                soma_pesos[chave] = w
            else:
                soma_scores[chave] += log_probs[k] * w
                soma_pesos[chave] += w

    chaves_ord = sorted(soma_scores.keys(), key=lambda par: (par[0], par[1]))
    t_doc = len(chaves_ord)
    if t_doc == 0:
        return {"fronteira_corpo_char": 0, "fronteira_assinatura_char": tamanho_chars}

    scores = np.vstack([soma_scores[ch] / soma_pesos[ch] for ch in chaves_ord])
    mx = np.max(scores, axis=1, keepdims=True)
    log_probs_doc = scores - mx - np.log(np.sum(np.exp(scores - mx), axis=1, keepdims=True))
    _, b1_tok, b2_tok = viterbi_monotonico_3estados(log_probs_doc)

    f_corpo = int(chaves_ord[b1_tok][0]) if b1_tok < t_doc else int(tamanho_chars)
    f_ass = int(chaves_ord[b2_tok][0]) if b2_tok < t_doc else int(tamanho_chars)
    f_corpo = max(0, min(f_corpo, tamanho_chars))
    f_ass = max(f_corpo, min(f_ass, tamanho_chars))
    return {"fronteira_corpo_char": f_corpo, "fronteira_assinatura_char": f_ass}


def aplicar_threshold_classificacao(
    top_lista: list[dict[str, Any]],
    limiar_conf: float,
    margem_empate: float,
) -> dict[str, Any]:
    """Aplica classificacao seletiva com limiar minimo e deteccao de empate Top-1 vs Top-2."""
    if not top_lista:
        return {
            "classe_final": "NAO_CLASSIFICADO",
            "classe_topo": "",
            "confianca_topo": 0.0,
            "margem_top1_top2": 0.0,
            "rejeitado": True,
            "motivo_rejeicao": "texto_vazio",
            "top_k": [],
        }

    p1 = float(top_lista[0]["probabilidade"])
    p2 = float(top_lista[1]["probabilidade"]) if len(top_lista) > 1 else 0.0
    margem = round(p1 - p2, 6)
    topo = str(top_lista[0]["classe"])

    if p1 < limiar_conf:
        return {
            "classe_final": "NAO_CLASSIFICADO",
            "classe_topo": topo,
            "confianca_topo": p1,
            "margem_top1_top2": margem,
            "rejeitado": True,
            "motivo_rejeicao": f"baixa_confianca (p1={p1:.4f} < {limiar_conf:.2f})",
            "top_k": top_lista,
        }
    if margem < margem_empate:
        return {
            "classe_final": "NAO_CLASSIFICADO",
            "classe_topo": topo,
            "confianca_topo": p1,
            "margem_top1_top2": margem,
            "rejeitado": True,
            "motivo_rejeicao": f"empate_margem_estreita (dif={margem:.4f} < {margem_empate:.2f})",
            "top_k": top_lista,
        }
    return {
        "classe_final": topo,
        "classe_topo": topo,
        "confianca_topo": p1,
        "margem_top1_top2": margem,
        "rejeitado": False,
        "motivo_rejeicao": None,
        "top_k": top_lista,
    }


def truncar_head_tail_texto(texto: str, max_chars: int = 12000, proporcao_head: float = 0.35) -> str:
    t = (texto or "").strip()
    if max_chars <= 0 or len(t) <= max_chars:
        return t
    sep = "\n[...]\n"
    orc = max(0, max_chars - len(sep))
    n_h = int(orc * proporcao_head)
    n_t = orc - n_h
    return t[:n_h].rstrip() + sep + t[-n_t:].lstrip()


def preparar_cabeca_cauda_cls_ids(
    texto: str,
    tokenizer: Any,
    max_length: int = 512,
    proporcao_cabeca: float = 0.5,
) -> tuple[list[int], int, bool]:
    enc = tokenizer(
        texto or "",
        add_special_tokens=False,
        truncation=False,
        padding=False,
        return_attention_mask=False,
        return_token_type_ids=False,
    )
    ids = list(enc["input_ids"])
    n_orig = len(ids)
    util = max(2, int(max_length) - 2)
    truncado = n_orig > util
    if truncado:
        prop = min(max(float(proporcao_cabeca), 0.1), 0.9)
        n_head = int(util * prop)
        n_tail = util - n_head
        selecionados = ids[:n_head] + (ids[-n_tail:] if n_tail > 0 else [])
    else:
        selecionados = ids

    cls_id = int(getattr(tokenizer, "cls_token_id", None) or getattr(tokenizer, "bos_token_id", None) or 101)
    sep_id = int(getattr(tokenizer, "sep_token_id", None) or getattr(tokenizer, "eos_token_id", None) or 102)
    return [cls_id] + selecionados + [sep_id], n_orig, truncado


# ---------------------------------------------------------------------------
# Carregadores HuggingFace (importados sob demanda) e Motores Neuron
# ---------------------------------------------------------------------------

def _desativar_torchvision_se_quebrado() -> None:
    """Impede `transformers.image_utils` de importar `torchvision` se o pacote estiver quebrado no venv."""
    try:
        import torchvision  # noqa: F401
        return
    except (RuntimeError, OSError, ImportError):
        pass

    for mod_nome in [k for k in list(sys.modules) if k == "torchvision" or k.startswith("torchvision.")]:
        sys.modules.pop(mod_nome, None)

    try:
        import transformers.utils as tu
        import transformers.utils.import_utils as iu

        for mod_alvo in (iu, tu):
            if hasattr(mod_alvo, "_torchvision_available"):
                mod_alvo._torchvision_available = False
            mod_alvo.is_torchvision_available = lambda: False
            if hasattr(mod_alvo, "is_torchvision_v2_available"):
                mod_alvo.is_torchvision_v2_available = lambda: False
    except Exception:
        pass


def _carregar_tokenizer_fast(pasta_modelo: Path) -> Any:
    _desativar_torchvision_se_quebrado()
    from transformers import AutoTokenizer, PreTrainedTokenizerFast

    tok_json = pasta_modelo / "tokenizer.json"
    if not tok_json.is_file():
        raise FileNotFoundError(f"tokenizer.json ausente em {pasta_modelo}")
    try:
        return AutoTokenizer.from_pretrained(str(pasta_modelo), use_fast=True)
    except Exception:
        cfg_path = pasta_modelo / "tokenizer_config.json"
        cfg_tok = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.is_file() else {}
        return PreTrainedTokenizerFast(
            tokenizer_file=str(tok_json),
            cls_token=cfg_tok.get("cls_token", "[CLS]"),
            sep_token=cfg_tok.get("sep_token", "[SEP]"),
            pad_token=cfg_tok.get("pad_token", "[PAD]"),
            unk_token=cfg_tok.get("unk_token", "[UNK]"),
            mask_token=cfg_tok.get("mask_token", "[MASK]"),
        )


def _resolver_dtype_device():
    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        bf16_ok = bool(getattr(torch.cuda, "is_bf16_supported", lambda: False)())
        dtype = torch.bfloat16 if bf16_ok else torch.float16
    else:
        dtype = torch.float32
    return device, dtype


def _carregar_modelo_bert_auto(cls_auto: Any, pasta_modelo: Path, device: str, dtype: Any) -> Any:
    _desativar_torchvision_se_quebrado()
    for kwargs in (
        {"attn_implementation": "sdpa", "dtype": dtype},
        {"dtype": dtype},
        {"torch_dtype": dtype},
    ):
        try:
            modelo = cls_auto.from_pretrained(str(pasta_modelo), **kwargs)
            return modelo.to(device).eval()
        except TypeError:
            continue
    return cls_auto.from_pretrained(str(pasta_modelo)).to(device=device, dtype=dtype).eval()


def _carregar_bert_token_cls(pasta_modelo: Path, device: str, dtype: Any) -> Any:
    _desativar_torchvision_se_quebrado()
    from transformers import AutoModelForTokenClassification

    return _carregar_modelo_bert_auto(AutoModelForTokenClassification, pasta_modelo, device, dtype)


class MotorNER:
    def __init__(self, pasta_modelo: Path, batch_janelas: int = 32) -> None:
        self.device, self.dtype = _resolver_dtype_device()
        self.batch_janelas = int(batch_janelas)
        self.tokenizer = _carregar_tokenizer_fast(pasta_modelo)
        self.modelo = _carregar_bert_token_cls(pasta_modelo, self.device, self.dtype)

        lm_path = pasta_modelo / "label_map.json"
        if lm_path.is_file():
            self.rotulos = list(json.loads(lm_path.read_text(encoding="utf-8"))["labels"])
        else:
            raw = self.modelo.config.id2label
            self.rotulos = [str(raw.get(i, raw.get(str(i)))) for i in range(len(raw))]
        self.viterbi = ViterbiBIOES(self.rotulos)

    def inferir(self, texto: str, conf_min: float = 0.0, incluir_entidades: bool = True) -> dict[str, Any]:
        import torch

        t0 = time.perf_counter()
        tokens, offsets = pretokenizar_ner_com_offsets(texto)
        if not tokens:
            return {"por_tipo": {}, "entidades": [], "n_entidades": 0, "n_tokens": 0, "n_janelas": 0}

        usable = 510
        step = usable - 64
        enc_words = self.tokenizer(
            [tokens],
            is_split_into_words=True,
            add_special_tokens=False,
            truncation=False,
            padding=False,
        )
        full_ids = enc_words["input_ids"][0]
        full_wids = enc_words.word_ids(batch_index=0)
        cls_id = int(getattr(self.tokenizer, "cls_token_id", 101) or 101)
        sep_id = int(getattr(self.tokenizer, "sep_token_id", 102) or 102)
        pad_id = int(getattr(self.tokenizer, "pad_token_id", 0) or 0)

        janelas_ids: list[list[int]] = []
        janelas_wids: list[np.ndarray] = []
        n_sub = len(full_ids)
        if n_sub == 0:
            janelas_ids.append([cls_id, sep_id])
            janelas_wids.append(np.array([-1, -1], dtype=np.int32))
        else:
            ini = 0
            while True:
                fim = min(ini + usable, n_sub)
                seg_ids = full_ids[ini:fim]
                seg_w = full_wids[ini:fim]
                ids_win = [cls_id] + list(seg_ids) + [sep_id]
                wids_arr = np.full(len(ids_win), -1, dtype=np.int32)
                prev = None
                for k, wid in enumerate(seg_w):
                    if wid is not None and wid != prev:
                        wids_arr[k + 1] = int(wid)
                    prev = wid
                janelas_ids.append(ids_win)
                janelas_wids.append(wids_arr)
                if fim >= n_sub:
                    break
                ini += step

        n_jan = len(janelas_ids)
        pares_logits: list[tuple[np.ndarray, np.ndarray]] = []
        with torch.inference_mode():
            for i in range(0, n_jan, self.batch_janelas):
                lote_ids = janelas_ids[i : i + self.batch_janelas]
                max_l = max(len(x) for x in lote_ids)
                pad_l = min(512, ((max_l + 7) // 8) * 8)
                b_ids = torch.full((len(lote_ids), pad_l), pad_id, dtype=torch.long)
                b_msk = torch.zeros((len(lote_ids), pad_l), dtype=torch.long)
                for r, seq in enumerate(lote_ids):
                    b_ids[r, : len(seq)] = torch.tensor(seq, dtype=torch.long)
                    b_msk[r, : len(seq)] = 1
                out = self.modelo(input_ids=b_ids.to(self.device), attention_mask=b_msk.to(self.device))
                lg = out.logits.float().cpu().numpy()
                for r, seq in enumerate(lote_ids):
                    pares_logits.append((janelas_wids[i + r], lg[r, : len(seq)]))

        log_probs = reconciliar_janelas_ner(pares_logits, n_palavras=len(tokens), n_labels=len(self.rotulos))
        pred_ids = self.viterbi.decodificar_indices(log_probs)
        spans = extrair_spans_bioes([self.rotulos[idx] for idx in pred_ids])

        entidades: list[dict[str, Any]] = []
        por_tipo: dict[str, list[str]] = defaultdict(list)
        vistos: dict[str, set[str]] = defaultdict(set)
        n_ents = 0
        for tipo, i0, i1 in spans:
            c0, c1 = offsets[i0][0], offsets[i1][1]
            conf = round(float(np.mean([math.exp(log_probs[k, pred_ids[k]]) for k in range(i0, i1 + 1)])), 4)
            if conf < conf_min:
                continue
            n_ents += 1
            trecho = texto[c0:c1]
            if trecho not in vistos[tipo]:
                vistos[tipo].add(trecho)
                por_tipo[tipo].append(trecho)
            if incluir_entidades:
                entidades.append({"tipo": tipo, "texto": trecho, "start": c0, "end": c1, "confianca": conf})

        ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "por_tipo": dict(por_tipo),
            "entidades": entidades if incluir_entidades else [],
            "n_entidades": n_ents,
            "n_tokens": len(tokens),
            "n_janelas": n_jan,
            "latencia_ms": ms,
        }


class MotorSegmentacao:
    def __init__(self, pasta_modelo: Path, batch_janelas: int = 32) -> None:
        self.device, self.dtype = _resolver_dtype_device()
        self.batch_janelas = int(batch_janelas)
        self.tokenizer = _carregar_tokenizer_fast(pasta_modelo)
        self.modelo = _carregar_bert_token_cls(pasta_modelo, self.device, self.dtype)

    def inferir(self, texto: str) -> dict[str, Any]:
        import torch

        t0 = time.perf_counter()
        tam = len(texto)
        if not texto.strip():
            return {"fronteiras_char": {"corpo": 0, "assinatura": tam}, "corpo": "", "n_janelas": 0, "latencia_ms": 0.0}

        enc = self.tokenizer(
            texto,
            add_special_tokens=False,
            truncation=False,
            padding=False,
            return_offsets_mapping=True,
            return_attention_mask=False,
            return_token_type_ids=False,
        )
        full_ids = enc["input_ids"]
        full_offs = enc["offset_mapping"]
        usable, step = 510, 510 - 64
        cls_id = int(getattr(self.tokenizer, "cls_token_id", 101) or 101)
        sep_id = int(getattr(self.tokenizer, "sep_token_id", 102) or 102)
        pad_id = int(getattr(self.tokenizer, "pad_token_id", 0) or 0)

        janelas: list[dict[str, Any]] = []
        n_sub = len(full_ids)
        if n_sub == 0:
            janelas.append({
                "ids": [cls_id, sep_id],
                "cs": np.array([-1, -1], dtype=np.int32),
                "ce": np.array([-1, -1], dtype=np.int32),
            })
        else:
            ini = 0
            while True:
                fim = min(ini + usable, n_sub)
                seg_ids = full_ids[ini:fim]
                seg_offs = full_offs[ini:fim]
                n_tok = len(seg_ids)
                cs = np.full(n_tok + 2, -1, dtype=np.int32)
                ce = np.full(n_tok + 2, -1, dtype=np.int32)
                if n_tok > 0:
                    offs_arr = np.asarray(seg_offs, dtype=np.int32)
                    val = (offs_arr[:, 0] != 0) | (offs_arr[:, 1] != 0)
                    cs[1 : 1 + n_tok] = np.where(val, offs_arr[:, 0], np.int32(-1))
                    ce[1 : 1 + n_tok] = np.where(val, offs_arr[:, 1], np.int32(-1))
                janelas.append({"ids": [cls_id] + list(seg_ids) + [sep_id], "cs": cs, "ce": ce})
                if fim >= n_sub:
                    break
                ini += step

        janelas_doc: list[dict[str, Any]] = []
        with torch.inference_mode():
            for i in range(0, len(janelas), self.batch_janelas):
                lote = janelas[i : i + self.batch_janelas]
                max_l = max(len(x["ids"]) for x in lote)
                pad_l = min(512, ((max_l + 7) // 8) * 8)
                b_ids = torch.full((len(lote), pad_l), pad_id, dtype=torch.long)
                b_msk = torch.zeros((len(lote), pad_l), dtype=torch.long)
                for r, j in enumerate(lote):
                    L = len(j["ids"])
                    b_ids[r, :L] = torch.tensor(j["ids"], dtype=torch.long)
                    b_msk[r, :L] = 1
                out = self.modelo(input_ids=b_ids.to(self.device), attention_mask=b_msk.to(self.device))
                lg = out.logits.float().cpu().numpy()
                for r, j in enumerate(lote):
                    L = len(j["ids"])
                    janelas_doc.append({"logits": lg[r, :L], "char_starts": j["cs"], "char_ends": j["ce"]})

        rec = reconciliar_janelas_segmentacao(janelas_doc, tamanho_chars=tam)
        fc = int(rec["fronteira_corpo_char"])
        fa = int(rec["fronteira_assinatura_char"])
        corpo = texto[fc:fa].strip()
        usou_fallback = False
        if not corpo:
            corpo = texto.strip()
            usou_fallback = True
        ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "fronteiras_char": {"corpo": fc, "assinatura": fa},
            "tamanhos_char": {"cabecalho": fc, "corpo": fa - fc, "assinatura": tam - fa, "total": tam},
            "usou_fallback_texto_completo": usou_fallback,
            "corpo": corpo,
            "n_janelas": len(janelas),
            "latencia_ms": ms,
        }


class MotorClassificacao:
    def __init__(self, pasta_modelo: Path) -> None:
        _desativar_torchvision_se_quebrado()
        from transformers import AutoModelForSequenceClassification

        self.device, self.dtype = _resolver_dtype_device()
        self.tokenizer = _carregar_tokenizer_fast(pasta_modelo)
        self.modelo = _carregar_modelo_bert_auto(
            AutoModelForSequenceClassification, pasta_modelo, self.device, self.dtype
        )

        raw = getattr(self.modelo.config, "id2label", {}) or {}
        n = len(raw) if raw else int(getattr(self.modelo.config, "num_labels", 60))
        self.id2label = [str(raw.get(i, raw.get(str(i), f"CLASSE_{i}"))) for i in range(n)]

    def inferir(
        self,
        corpo: str,
        top_k: int = 5,
        limiar_conf: float = 0.25,
        margem_empate: float = 0.05,
    ) -> dict[str, Any]:
        import torch

        t0 = time.perf_counter()
        if not (corpo or "").strip():
            res = aplicar_threshold_classificacao([], limiar_conf, margem_empate)
            res["latencia_ms"] = 0.0
            return res

        ids, n_orig, truncado = preparar_cabeca_cauda_cls_ids(corpo, self.tokenizer, max_length=512, proporcao_cabeca=0.5)
        t_ids = torch.tensor([ids], dtype=torch.long, device=self.device)
        t_msk = torch.ones_like(t_ids, dtype=torch.long, device=self.device)
        with torch.inference_mode():
            lg = self.modelo(input_ids=t_ids, attention_mask=t_msk).logits[0].float().cpu().numpy().astype(np.float64)

        mx = float(np.max(lg))
        exp_v = np.exp(lg - mx)
        probs = exp_v / float(np.sum(exp_v))
        k = max(2, min(int(top_k), len(probs)))
        ordem = np.argsort(-probs)[:k]
        top_lista = [
            {
                "rank": idx_r + 1,
                "classe": self.id2label[int(c)] if int(c) < len(self.id2label) else f"CLASSE_{int(c)}",
                "probabilidade": round(float(probs[int(c)]), 6),
                "logit": round(float(lg[int(c)]), 4),
            }
            for idx_r, c in enumerate(ordem)
        ]

        res = aplicar_threshold_classificacao(top_lista, limiar_conf=limiar_conf, margem_empate=margem_empate)
        res["top_k"] = res["top_k"][: max(1, int(top_k))]
        res["n_subtokens_originais"] = int(n_orig)
        res["truncado_cabeca_cauda"] = bool(truncado)
        res["latencia_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
        return res


# ---------------------------------------------------------------------------
# Cliente HTTP Resumo S5-nano (OpenAI/vLLM/llama-server ou Ollama)
# ---------------------------------------------------------------------------

class ClienteResumoS5:
    def __init__(
        self,
        backend: str,
        base_url: str,
        modelo: str,
        api_key: str = "EMPTY",
        max_chars: int = 12000,
        max_new_tokens: int = 280,
        incluir_tipo: bool = True,
        timeout_s: int = 180,
        tentativas: int = 3,
    ) -> None:
        self.backend = backend
        self.base_url = base_url.rstrip("/")
        self.modelo = modelo
        self.api_key = api_key
        self.max_chars = int(max_chars)
        self.max_new_tokens = int(max_new_tokens)
        self.incluir_tipo = bool(incluir_tipo)
        self.timeout_s = int(timeout_s)
        self.tentativas = max(1, int(tentativas))

    def _montar_user_content(self, corpo: str, tipo_pje: str) -> str:
        recorte = truncar_head_tail_texto(corpo, max_chars=self.max_chars, proporcao_head=0.35)
        cab = f"[TIPO: {tipo_pje}]\n\n" if (self.incluir_tipo and tipo_pje) else ""
        return (
            "Resuma a peça processual abaixo em um único parágrafo conciso e objetivo "
            "(em torno de 40 a 80 palavras), destacando o pedido ou assunto, dados objetivos "
            "relevantes quando presentes (datas, benefícios, períodos, valores) e a decisão "
            "ou determinação judicial. Use apenas fatos presentes no texto, sem markdown.\n\n"
            f"{cab}{recorte}"
        )

    def resumir(self, corpo: str, tipo_pje: str) -> dict[str, Any]:
        t0 = time.perf_counter()
        user_msg = self._montar_user_content(corpo, tipo_pje)
        ultimo_erro: Exception | None = None

        for tent in range(self.tentativas):
            try:
                if self.backend == "ollama":
                    texto = self._chamar_ollama_raw(user_msg)
                else:
                    texto = self._chamar_openai_chat(user_msg)
                texto = RX_THINK.sub(" ", texto)
                texto = re.sub(r"\s+", " ", texto).strip()
                return {"resumo": texto, "latencia_ms": round((time.perf_counter() - t0) * 1000.0, 2)}
            except Exception as exc:
                ultimo_erro = exc
                if tent + 1 < self.tentativas:
                    time.sleep(min(8.0, 1.5 * (2**tent)))
        raise RuntimeError(f"Falha no backend `{self.backend}` apos {self.tentativas} tentativas: {ultimo_erro}")

    def _chamar_ollama_raw(self, user_msg: str) -> str:
        url = self.base_url if self.base_url.endswith("/api/generate") else f"{self.base_url}/api/generate"
        prompt = (
            f"<|im_start|>system\n{SYSTEM_PROMPT_RESUMO}<|im_end|>\n"
            f"<|im_start|>user\n{user_msg}<|im_end|>\n"
            "<|im_start|>assistant\n<think>\n\n</think>\n\n"
        )
        payload = {
            "model": self.modelo,
            "prompt": prompt,
            "raw": True,
            "stream": False,
            "options": {
                "temperature": 0.0,
                "num_ctx": 6144,
                "num_predict": self.max_new_tokens,
                "stop": ["<|im_end|>", "<|endoftext|>"],
            },
        }
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
            bruto = json.loads(resp.read().decode("utf-8"))
        return str(bruto.get("response") or "")

    def _chamar_openai_chat(self, user_msg: str) -> str:
        url = self.base_url if self.base_url.endswith("/chat/completions") else f"{self.base_url}/v1/chat/completions"
        if self.base_url.endswith("/v1"):
            url = f"{self.base_url}/chat/completions"
        payload: dict[str, Any] = {
            "model": self.modelo,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT_RESUMO},
                {"role": "user", "content": user_msg},
            ],
            "temperature": 0.0,
            "max_tokens": self.max_new_tokens,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {self.api_key}"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                bruto = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            if exc.code in (400, 422) and "chat_template_kwargs" in payload:
                payload.pop("chat_template_kwargs", None)
                req2 = urllib.request.Request(
                    url,
                    data=json.dumps(payload).encode("utf-8"),
                    headers={"Content-Type": "application/json", "Authorization": f"Bearer {self.api_key}"},
                    method="POST",
                )
                with urllib.request.urlopen(req2, timeout=self.timeout_s) as resp2:
                    bruto = json.loads(resp2.read().decode("utf-8"))
            else:
                raise
        escolha = (bruto.get("choices") or [{}])[0]
        return str((escolha.get("message") or {}).get("content") or "")


# ---------------------------------------------------------------------------
# Modos de execucao: --conferir e pipeline completo
# ---------------------------------------------------------------------------

def conferir_ambiente(args: argparse.Namespace) -> None:
    recusar_destino_proibido(args.saida_dir)
    checks: dict[str, Any] = {
        "host": socket.gethostname(),
        "em_demiurgo": em_demiurgo(),
        "textos_dir": str(args.textos_dir),
        "textos_dir_existe": args.textos_dir.is_dir(),
        "saida_dir": str(args.saida_dir),
        "modelos": {},
    }
    ok = checks["textos_dir_existe"]
    for nome, pasta in (("ner", args.modelo_ner), ("segmentacao", args.modelo_seg), ("classificacao", args.modelo_cls)):
        tem_cfg = (pasta / "config.json").is_file()
        tem_tok = (pasta / "tokenizer.json").is_file()
        tem_peso = (pasta / "model.safetensors").is_file() or (pasta / "pytorch_model.bin").is_file()
        checks["modelos"][nome] = {
            "caminho": str(pasta),
            "config_json": tem_cfg,
            "tokenizer_json": tem_tok,
            "pesos": tem_peso,
            "ok": bool(tem_cfg and tem_tok and tem_peso),
        }
        ok = ok and checks["modelos"][nome]["ok"]

    print(json.dumps(checks, ensure_ascii=False, indent=2))
    if not ok:
        raise SystemExit("Conferencia falhou: verifique os caminhos acima.")


def _montar_registro_saida(doc: DocumentoTransiente, incluir_texto_secoes: bool) -> dict[str, Any]:
    reg: dict[str, Any] = {
        "id": doc.doc_id,
        "cnj20": doc.cnj20,
        "arquivo": doc.arquivo,
        "tipo_pje": doc.tipo_pje,
        "ner": {
            "por_tipo": doc.ner.get("por_tipo", {}),
            "n_entidades": doc.ner.get("n_entidades", 0),
            "entidades": doc.ner.get("entidades", []),
        },
        "segmentacao": {
            "fronteiras_char": doc.segmentacao.get("fronteiras_char", {}),
            "tamanhos_char": doc.segmentacao.get("tamanhos_char", {}),
            "usou_fallback_texto_completo": bool(doc.segmentacao.get("usou_fallback_texto_completo", False)),
        },
        "classificacao": doc.classificacao,
        "resumo": doc.resumo,
        "latencias_ms": doc.latencias_ms,
    }
    if incluir_texto_secoes:
        fc = doc.segmentacao.get("fronteiras_char", {}).get("corpo", 0)
        fa = doc.segmentacao.get("fronteiras_char", {}).get("assinatura", len(doc.texto_completo))
        reg["secoes"] = {
            "cabecalho": doc.texto_completo[:fc],
            "corpo": doc.corpo,
            "assinatura": doc.texto_completo[fa:],
        }
    return reg


def executar_pipeline(args: argparse.Namespace) -> None:
    recusar_destino_proibido(args.saida_dir)

    if not args.apenas_selecao and em_demiurgo() and not args.permitir_demiurgo:
        raise SystemExit(
            "Pipeline simultaneo de 4 modelos configurado para o Neuron (16 GB VRAM). "
            "No Demiurgo-dev use --conferir, --apenas-selecao (com --limite-varredura) ou passe --permitir-demiurgo."
        )

    args.saida_dir.mkdir(parents=True, exist_ok=True)
    selecao_path = args.saida_dir / "selecao_processos.jsonl"
    resposta_path = args.saida_dir / "resposta.jsonl"
    erros_path = args.saida_dir / "erros.jsonl"

    t0_sel = time.perf_counter()
    selecionados = selecionar_processos_cnj20(
        textos_dir=args.textos_dir,
        selecao_jsonl=selecao_path,
        n_processos=args.n_processos,
        min_bytes=args.min_bytes,
        seed=args.seed,
        limite_varredura=args.limite_varredura,
        refazer=args.refazer_selecao,
    )
    print(f"Selecao CNJ-20 pronta: {len(selecionados)} processos em {time.perf_counter() - t0_sel:.2f}s -> {selecao_path}")

    if args.apenas_selecao:
        return

    concluidos = carregar_ids_concluidos(resposta_path)
    pendentes = [item for item in selecionados if item["id"] not in concluidos]
    if args.limite_docs > 0:
        pendentes = pendentes[: args.limite_docs]

    print(f"Concluidos: {len(concluidos)} | Pendentes nesta execucao: {len(pendentes)}")
    if not pendentes:
        return

    print("Carregando os 3 modelos BERT simultaneamente na GPU...")
    motor_ner = MotorNER(args.modelo_ner, batch_janelas=args.batch_janelas)
    motor_seg = MotorSegmentacao(args.modelo_seg, batch_janelas=args.batch_janelas)
    motor_cls = MotorClassificacao(args.modelo_cls)
    cliente_res = (
        None
        if args.pular_resumo
        else ClienteResumoS5(
            backend=args.backend_resumo,
            base_url=args.base_url_resumo,
            modelo=args.modelo_resumo,
            api_key=args.api_key_resumo,
            max_chars=args.max_chars_resumo,
            max_new_tokens=args.max_new_tokens_resumo,
            incluir_tipo=not args.sem_tipo_cabecalho,
            timeout_s=args.timeout_resumo,
            tentativas=args.tentativas_resumo,
        )
    )

    lock_io = threading.Lock()
    stats = {"processados": 0, "rejeitados_cls": 0, "erros": 0}
    t_exec = time.perf_counter()

    f_resp = resposta_path.open("a", encoding="utf-8")
    f_err = erros_path.open("a", encoding="utf-8")

    def _gravar_resp(doc: DocumentoTransiente) -> None:
        reg = _montar_registro_saida(doc, incluir_texto_secoes=args.incluir_texto_secoes)
        with lock_io:
            f_resp.write(json.dumps(reg, ensure_ascii=False) + "\n")
            f_resp.flush()
            stats["processados"] += 1
            if doc.classificacao.get("rejeitado"):
                stats["rejeitados_cls"] += 1

    def _gravar_erro(item: dict[str, Any], etapa: str, exc: Exception) -> None:
        err = {"id": item["id"], "cnj20": item["cnj20"], "etapa": etapa, "erro": str(exc)}
        with lock_io:
            f_err.write(json.dumps(err, ensure_ascii=False) + "\n")
            f_err.flush()
            stats["erros"] += 1

    def _preparar_transiente(item: dict[str, str]) -> DocumentoTransiente:
        texto = Path(item["caminho"]).read_text(encoding="utf-8", errors="replace").strip()
        tipo_pje = item.get("tipo_pje") or normalizar_tipo_legivel(None, nome_arquivo=item["arquivo"])
        doc = DocumentoTransiente(
            doc_id=item["id"],
            cnj20=item["cnj20"],
            arquivo=item["arquivo"],
            caminho=item["caminho"],
            tipo_pje=tipo_pje,
            texto_completo=texto,
        )
        res_ner = motor_ner.inferir(
            texto, conf_min=args.conf_min_ner, incluir_entidades=not args.apenas_ner_por_tipo
        )
        doc.ner = res_ner
        doc.latencias_ms["ner"] = float(res_ner.get("latencia_ms", 0.0))

        res_seg = motor_seg.inferir(texto)
        doc.segmentacao = res_seg
        doc.corpo = str(res_seg.get("corpo") or "")
        doc.latencias_ms["segmentacao"] = float(res_seg.get("latencia_ms", 0.0))

        res_cls = motor_cls.inferir(
            doc.corpo,
            top_k=args.top_k_cls,
            limiar_conf=args.limiar_confianca,
            margem_empate=args.margem_empate,
        )
        doc.classificacao = res_cls
        doc.latencias_ms["classificacao"] = float(res_cls.get("latencia_ms", 0.0))
        return doc

    def _finalizar_resumo(doc: DocumentoTransiente) -> None:
        if cliente_res is None:
            doc.resumo = ""
            doc.latencias_ms["resumo"] = 0.0
        else:
            out_r = cliente_res.resumir(doc.corpo, doc.tipo_pje)
            doc.resumo = out_r["resumo"]
            doc.latencias_ms["resumo"] = float(out_r["latencia_ms"])
        _gravar_resp(doc)

    try:
        workers_res = max(1, int(args.workers_resumo))
        if workers_res == 1:
            for idx, item in enumerate(pendentes, 1):
                try:
                    doc = _preparar_transiente(item)
                    _finalizar_resumo(doc)
                    del doc
                except Exception as exc:
                    _gravar_erro(item, "pipeline", exc)
                if args.log_cada > 0 and idx % args.log_cada == 0:
                    dt = time.perf_counter() - t_exec
                    print(
                        f"[{idx}/{len(pendentes)}] ok={stats['processados']} "
                        f"rejeitados_cls={stats['rejeitados_cls']} erros={stats['erros']} "
                        f"({stats['processados'] / max(dt, 1e-6):.2f} docs/s)"
                    )
        else:
            max_em_voo = workers_res * 4
            em_voo: list[tuple[dict[str, str], Any]] = []
            with ThreadPoolExecutor(max_workers=workers_res) as pool:
                for idx, item in enumerate(pendentes, 1):
                    try:
                        doc = _preparar_transiente(item)
                        fut = pool.submit(_finalizar_resumo, doc)
                        em_voo.append((item, fut))
                    except Exception as exc:
                        _gravar_erro(item, "bert_gpu", exc)

                    while len(em_voo) >= max_em_voo:
                        it_ant, fut_ant = em_voo.pop(0)
                        try:
                            fut_ant.result()
                        except Exception as exc:
                            _gravar_erro(it_ant, "resumo_http", exc)

                    if args.log_cada > 0 and idx % args.log_cada == 0:
                        dt = time.perf_counter() - t_exec
                        print(
                            f"[{idx}/{len(pendentes)}] ok={stats['processados']} "
                            f"rejeitados_cls={stats['rejeitados_cls']} erros={stats['erros']} "
                            f"({stats['processados'] / max(dt, 1e-6):.2f} docs/s)"
                        )
                for it_ant, fut_ant in em_voo:
                    try:
                        fut_ant.result()
                    except Exception as exc:
                        _gravar_erro(it_ant, "resumo_http", exc)
    finally:
        f_resp.close()
        f_err.close()

    dur = time.perf_counter() - t_exec
    resumo_exec = {
        "finalizado_em_utc": datetime.now(timezone.utc).isoformat(),
        "host": socket.gethostname(),
        "processados_nesta_execucao": stats["processados"],
        "rejeitados_classificacao": stats["rejeitados_cls"],
        "erros": stats["erros"],
        "total_acumulado_resposta": len(concluidos) + stats["processados"],
        "duracao_s": round(dur, 2),
        "docs_por_s": round(stats["processados"] / max(dur, 1e-6), 3),
        "limiar_confianca": args.limiar_confianca,
        "margem_empate": args.margem_empate,
        "backend_resumo": "desativado" if args.pular_resumo else args.backend_resumo,
    }
    gravar_json_atomico(args.saida_dir / "resumo_execucao.json", resumo_exec)
    print(json.dumps(resumo_exec, ensure_ascii=False, indent=2))


def construir_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Pipeline completo 4 modelos PJe (NER -> Segmentacao -> Classificacao -> Resumo)"
    )
    p.add_argument("--conferir", action="store_true", help="Confere diretorios e checkpoints sem GPU")
    p.add_argument("--apenas-selecao", action="store_true", help="Executa apenas a selecao dos processos CNJ-20")
    p.add_argument("--permitir-demiurgo", action="store_true", help="Permite executar GPU no Demiurgo-dev")

    p.add_argument("--origem", type=Path, default=None, help="Padrão: $TCC_ACERVO/textos_limpos_total")
    p.add_argument("--textos-dir", type=Path, default=None, help="Sobrepõe --origem.")
    p.add_argument(
        "--deposito",
        type=Path,
        default=None,
        help="Raiz TCC_DEPOSITO. Os checkpoints padrão ficam em <fase>/<experimento>/.",
    )
    p.add_argument("--saida", type=Path, default=None, help="Padrão: $TCC_DEPOSITO/m6_orquestracao/pipeline/run_150k")
    p.add_argument("--saida-dir", type=Path, default=None, help="Sobrepõe --saida.")
    p.add_argument("--n-processos", type=int, default=150000)
    p.add_argument("--min-bytes", type=int, default=200)
    p.add_argument("--limite-varredura", type=int, default=0, help="0 = varre toda a pasta")
    p.add_argument("--limite-docs", type=int, default=0, help="Limita quantos pendentes processar nesta rodada")
    p.add_argument("--refazer-selecao", action="store_true")
    p.add_argument("--seed", type=int, default=42)

    p.add_argument("--modelo-ner", type=Path, default=None)
    p.add_argument("--modelo-seg", type=Path, default=None)
    p.add_argument("--modelo-cls", type=Path, default=None)
    p.add_argument("--batch-janelas", type=int, default=32)

    p.add_argument("--conf-min-ner", type=float, default=0.0)
    p.add_argument("--apenas-ner-por-tipo", action="store_true", help="Omite lista detalhada de spans/offsets do NER")
    p.add_argument("--top-k-cls", type=int, default=5)
    p.add_argument("--limiar-confianca", type=float, default=0.25)
    p.add_argument("--margem-empate", type=float, default=0.05)

    p.add_argument("--backend-resumo", choices=("openai", "ollama"), default="openai")
    p.add_argument("--base-url-resumo", type=str, default="http://127.0.0.1:8000")
    p.add_argument("--modelo-resumo", type=str, default="s5-nano-pje")
    p.add_argument("--api-key-resumo", type=str, default="EMPTY")
    p.add_argument("--max-chars-resumo", type=int, default=12000)
    p.add_argument("--max-new-tokens-resumo", type=int, default=280)
    p.add_argument("--sem-tipo-cabecalho", action="store_true")
    p.add_argument("--timeout-resumo", type=int, default=180)
    p.add_argument("--tentativas-resumo", type=int, default=3)
    p.add_argument("--workers-resumo", type=int, default=1, help="1 = sequencial; >1 = concorrencia no resumo HTTP")
    p.add_argument("--pular-resumo", action="store_true")

    p.add_argument("--incluir-texto-secoes", action="store_true")
    p.add_argument("--log-cada", type=int, default=50)
    return p


def main() -> None:
    args = construir_parser().parse_args()
    acervo, deposito_workspace, raiz_deposito = _hosts()
    if args.origem is None:
        args.origem = acervo("textos_limpos_total")
    if args.textos_dir is None:
        args.textos_dir = args.origem
    if args.deposito is None:
        args.deposito = raiz_deposito()
    if args.modelo_ner is None:
        args.modelo_ner = (
            args.deposito / "m5_ner" / "finetune" / "modelos_treinados" / "ner_stjiris" / "melhor_checkpoint"
        )
    if args.modelo_seg is None:
        args.modelo_seg = (
            args.deposito
            / "m5_segmentacao"
            / "finetune"
            / "modelos_treinados"
            / "seg_stjiris"
            / "melhor_checkpoint"
        )
    if args.modelo_cls is None:
        args.modelo_cls = (
            args.deposito
            / "m5_classificacao"
            / "tipo_fino"
            / "treino_completo_5060"
            / "stjiris_tapt"
            / "melhor_checkpoint"
        )
    if args.saida is None and args.saida_dir is None:
        args.saida = deposito_workspace(Path(__file__), "run_150k")
    if args.saida_dir is None:
        args.saida_dir = args.saida
    if args.saida is None:
        args.saida = args.saida_dir
    if args.conferir:
        conferir_ambiente(args)
        return
    executar_pipeline(args)


if __name__ == "__main__":
    main()
