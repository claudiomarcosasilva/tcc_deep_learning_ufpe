"""Telemetria, prompts, truncamento Head+Tail e metricas juridicas de sumarizacao.

Modulo 100% autocontido e portavel (depende apenas de stdlib + NumPy; bibliotecas
de ML como torch, sentence_transformers e bert_score sao importadas sob demanda).
Pode ser copiado para `/workspace/destilacao/` em qualquer servidor GPU alugado.
"""

from __future__ import annotations

import importlib
import math
import os
import platform
import re
import socket
import subprocess
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

import numpy as np


SYSTEM_PROMPT_RESUMO = (
    "Você é um assistente jurídico especializado em resumir peças processuais "
    "do PJe em um único parágrafo conciso, objetivo e fiel ao texto, sem markdown."
)

RX_DIGITOS = re.compile(r"\d+")
RX_PALAVRAS_ROUGE = re.compile(r"[a-z0-9]+", re.UNICODE)
RX_THINK = re.compile(r"<\s*/?\s*think\s*>", re.IGNORECASE)
RX_MARKDOWN = re.compile(r"(^#{1,6}\s|\*\*|__|```|^[-*]\s)", re.MULTILINE)

MESES_PT = {
    "janeiro": "01",
    "fevereiro": "02",
    "marco": "03",
    "abril": "04",
    "maio": "05",
    "junho": "06",
    "julho": "07",
    "agosto": "08",
    "setembro": "09",
    "outubro": "10",
    "novembro": "11",
    "dezembro": "12",
}

MAPA_TIPOS_LEGIVEIS = {
    "_sentenca": "Sentença",
    "sentenca": "Sentença",
    "_sentencatipoa": "Sentença tipo A",
    "sentencatipoa": "Sentença tipo A",
    "_sentencatipob": "Sentença tipo B",
    "sentencatipob": "Sentença tipo B",
    "_sentencatipoc": "Sentença tipo C",
    "sentencatipoc": "Sentença tipo C",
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
    "_certidaodeintimacao": "Certidão de Intimação",
    "_certidaodecorreicao": "Certidão de Correição",
    "_certidaodemovimentacaoprocessualsobrestamento": "Certidão de Movimentação Processual - Sobrestamento",
    "_termodeaudiencia": "Termo de Audiência",
    "_intimacaodepauta": "Intimação de Pauta",
    "_admissibilidadedopedidodeuniformizacao": "Admissibilidade do Pedido de Uniformização",
}


# ---------------------------------------------------------------------------
# Utilidades de I/O, CNJ e ambiente
# ---------------------------------------------------------------------------

def gravar_json_atomico(caminho: Path, payload: Any) -> None:
    caminho = Path(caminho)
    caminho.parent.mkdir(parents=True, exist_ok=True)
    tmp = caminho.with_name(f".{caminho.name}.{os.getpid()}.tmp")
    try:
        with tmp.open("w", encoding="utf-8") as fh:
            import json

            json.dump(payload, fh, ensure_ascii=False, indent=2)
            fh.write("\n")
        os.replace(tmp, caminho)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


def ler_jsonl(caminho: Path, limite: int = 0) -> list[dict[str, Any]]:
    import json

    itens: list[dict[str, Any]] = []
    with Path(caminho).open("r", encoding="utf-8") as fh:
        for linha in fh:
            linha = linha.strip()
            if not linha:
                continue
            itens.append(json.loads(linha))
            if limite > 0 and len(itens) >= limite:
                break
    return itens


def escrever_jsonl(caminho: Path, registros: Iterable[dict[str, Any]]) -> int:
    import json

    caminho = Path(caminho)
    caminho.parent.mkdir(parents=True, exist_ok=True)
    tmp = caminho.with_name(f".{caminho.name}.{os.getpid()}.tmp")
    n = 0
    try:
        with tmp.open("w", encoding="utf-8") as fh:
            for reg in registros:
                fh.write(json.dumps(reg, ensure_ascii=False) + "\n")
                n += 1
        os.replace(tmp, caminho)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise
    return n


def extrair_cnj20(ident: str, processo: str | None = None) -> str:
    for cand in (processo or "", ident):
        digitos = "".join(RX_DIGITOS.findall(cand))
        if len(digitos) >= 20:
            return digitos[:20]
    raise ValueError(f"Nao foi possivel extrair CNJ-20 de ident={ident!r}, processo={processo!r}")


def faixa_comprimento_chars(n_chars: int) -> str:
    if n_chars <= 1500:
        return "curto"
    if n_chars <= 6000:
        return "medio"
    if n_chars <= 20000:
        return "longo"
    return "muito_longo"


def normalizar_tipo_legivel(tipo_documento: str | None, nome_arquivo: str | None = None) -> str:
    """Converte slug interno (ex.: `_sentencatipoa`) em rotulo legivel (`Sentença tipo A`)."""
    raw = (tipo_documento or "").strip()
    chave = re.sub(r"[^a-z0-9_]", "", remover_acentos(raw.lower()))
    if chave in MAPA_TIPOS_LEGIVEIS:
        return MAPA_TIPOS_LEGIVEIS[chave]
    chave_sem_und = chave.lstrip("_")
    if chave_sem_und in MAPA_TIPOS_LEGIVEIS:
        return MAPA_TIPOS_LEGIVEIS[chave_sem_und]

    if nome_arquivo:
        m = re.search(r"_\(([^()]+)\)(?:\.[^.]+)?$", nome_arquivo)
        if m:
            candidato = m.group(1).replace("_", " ").strip()
            if candidato:
                return candidato

    if raw and not raw.startswith("_") and (" " in raw or any(ord(c) > 127 for c in raw)):
        return raw.replace("_", " ").strip()

    limpo = raw.lstrip("_").replace("_", " ").strip()
    if not limpo:
        return "Documento Judicial"
    return limpo[:1].upper() + limpo[1:]


def remover_acentos(texto: str) -> str:
    nfkd = unicodedata.normalize("NFKD", texto)
    return "".join(ch for ch in nfkd if not unicodedata.combining(ch))


def amostra_estratificada(
    registros: list[dict[str, Any]],
    limite: int,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Seleciona `limite` registros preservando proporcao de tipo e faixa de tamanho."""
    if limite <= 0 or limite >= len(registros):
        return list(registros)

    import random

    rng = random.Random(seed)
    grupos: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for reg in registros:
        tipo = str(reg.get("tipo_legivel") or reg.get("tipo_documento") or "UNK")
        faixa = str(reg.get("faixa_comprimento") or faixa_comprimento_chars(len(str(reg.get("corpo") or ""))))
        grupos[(tipo, faixa)].append(reg)

    total = len(registros)
    alocacoes: dict[tuple[str, str], int] = {}
    restos: list[tuple[float, tuple[str, str]]] = []
    soma = 0
    for k, lista in grupos.items():
        rng.shuffle(lista)
        ideal = (len(lista) / total) * limite
        n_k = min(len(lista), int(ideal))
        alocacoes[k] = n_k
        soma += n_k
        restos.append((ideal - n_k, k))

    restos.sort(key=lambda x: x[0], reverse=True)
    idx = 0
    while soma < limite and restos:
        _, k = restos[idx % len(restos)]
        if alocacoes[k] < len(grupos[k]):
            alocacoes[k] += 1
            soma += 1
        idx += 1
        if idx > len(restos) * 3 and soma < limite:
            break

    selecionados: list[dict[str, Any]] = []
    for k in sorted(grupos.keys()):
        selecionados.extend(grupos[k][: alocacoes[k]])
    rng.shuffle(selecionados)
    return selecionados[:limite]


def ler_vram_mb() -> dict[str, float]:
    try:
        import torch

        if not torch.cuda.is_available():
            return {"disponivel": 0.0, "alocada_mb": 0.0, "pico_mb": 0.0, "reservada_mb": 0.0}
        return {
            "disponivel": 1.0,
            "alocada_mb": round(torch.cuda.memory_allocated() / (1024 * 1024), 2),
            "pico_mb": round(torch.cuda.max_memory_allocated() / (1024 * 1024), 2),
            "reservada_mb": round(torch.cuda.memory_reserved() / (1024 * 1024), 2),
        }
    except Exception:
        return {"disponivel": 0.0, "alocada_mb": 0.0, "pico_mb": 0.0, "reservada_mb": 0.0}


def coletar_perfil_ambiente() -> dict[str, Any]:
    versoes: dict[str, str] = {}
    for mod in ("torch", "transformers", "peft", "accelerate", "numpy", "safetensors"):
        try:
            m = importlib.import_module(mod)
            versoes[mod] = str(getattr(m, "__version__", "instalado"))
        except Exception:
            versoes[mod] = "ausente"
    gpu_info = {"cuda": False, "nome": "cpu", "vram_total_mb": 0.0}
    try:
        import torch

        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            gpu_info = {
                "cuda": True,
                "nome": str(props.name),
                "vram_total_mb": round(props.total_memory / (1024 * 1024), 1),
                "n_gpus": int(torch.cuda.device_count()),
            }
    except Exception:
        pass
    git_hash = ""
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(Path(__file__).resolve().parent),
            stderr=subprocess.DEVNULL,
            timeout=2,
        )
        git_hash = out.decode().strip()
    except Exception:
        pass
    return {
        "host": socket.gethostname(),
        "plataforma": platform.platform(),
        "python": platform.python_version(),
        "gpu": gpu_info,
        "pacotes": versoes,
        "git_head": git_hash,
    }


def resumir_latencias_ms(latencias: list[float]) -> dict[str, float]:
    if not latencias:
        return {"n": 0, "media_ms": 0.0, "p50_ms": 0.0, "p90_ms": 0.0, "p99_ms": 0.0}
    arr = np.asarray(latencias, dtype=np.float64)
    return {
        "n": int(arr.size),
        "media_ms": round(float(np.mean(arr)), 2),
        "p50_ms": round(float(np.percentile(arr, 50)), 2),
        "p90_ms": round(float(np.percentile(arr, 90)), 2),
        "p99_ms": round(float(np.percentile(arr, 99)), 2),
    }


# ---------------------------------------------------------------------------
# Prompts unificados e Truncamento Head + Tail
# ---------------------------------------------------------------------------

def montar_entrada_texto(
    corpo: str,
    tipo_legivel: str | None = None,
    incluir_tipo: bool = True,
) -> str:
    corpo_limpo = (corpo or "").strip()
    if incluir_tipo and tipo_legivel:
        return f"[TIPO: {tipo_legivel}]\n\n{corpo_limpo}"
    return corpo_limpo


def montar_mensagens_s5(
    corpo: str,
    tipo_legivel: str | None = None,
    incluir_tipo: bool = True,
) -> list[dict[str, str]]:
    entrada = montar_entrada_texto(corpo, tipo_legivel=tipo_legivel, incluir_tipo=incluir_tipo)
    instrucao = (
        "Resuma a peça processual abaixo em um único parágrafo conciso e objetivo "
        "(em torno de 40 a 80 palavras), destacando o pedido ou assunto, dados objetivos "
        "relevantes quando presentes (datas, benefícios, períodos, valores) e a decisão "
        "ou determinação judicial. Use apenas fatos presentes no texto, sem markdown.\n\n"
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT_RESUMO},
        {"role": "user", "content": instrucao + entrada},
    ]


def truncar_head_tail_texto(
    texto: str,
    max_chars: int,
    proporcao_head: float = 0.35,
    separador: str = "\n[...]\n",
) -> str:
    t = (texto or "").strip()
    if max_chars <= 0 or len(t) <= max_chars:
        return t
    prop = min(max(float(proporcao_head), 0.05), 0.95)
    orcamento = max(0, max_chars - len(separador))
    n_head = int(orcamento * prop)
    n_tail = orcamento - n_head
    if n_head <= 0:
        return t[-max_chars:]
    if n_tail <= 0:
        return t[:max_chars]
    return t[:n_head].rstrip() + separador + t[-n_tail:].lstrip()


def truncar_head_tail_tokens(
    token_ids: list[int],
    max_tokens: int,
    proporcao_head: float = 0.35,
    sep_ids: list[int] | None = None,
) -> tuple[list[int], bool]:
    """Preserva inicio + final de `token_ids` dentro de `max_tokens`. Retorna (ids, truncado)."""
    if max_tokens <= 0 or len(token_ids) <= max_tokens:
        return list(token_ids), False
    sep = list(sep_ids) if sep_ids else []
    if len(sep) >= max_tokens:
        sep = []
    orcamento = max_tokens - len(sep)
    prop = min(max(float(proporcao_head), 0.05), 0.95)
    n_head = int(orcamento * prop)
    n_tail = orcamento - n_head
    if n_head <= 0:
        return list(token_ids[-max_tokens:]), True
    if n_tail <= 0:
        return list(token_ids[:max_tokens]), True
    return list(token_ids[:n_head]) + sep + list(token_ids[-n_tail:]), True


# ---------------------------------------------------------------------------
# Divisao de sentencas juridicas (extrativo / BERTSumExt)
# ---------------------------------------------------------------------------

_ABREV_RX = re.compile(
    r"\b(?:art|arts|inc|par|fl|fls|n|no|nº|dr|dra|sr|sra|min|des|rel|proc|ref|"
    r"exmo|exma|ilmo|ilma|obs|p\.ex|v\.g|etc|av|r|vol|pag|pags|id|nb|cpf|cnpj|"
    r"rg|oab|cid|der|dib|rmi|rma|aps|inss|trf|stj|stf|tnu)\.$",
    re.IGNORECASE,
)


def dividir_frases_pt(texto: str) -> list[str]:
    """Segmenta texto juridico em frases respeitando abreviacoes e decimais."""
    t = re.sub(r"\r\n?", "\n", (texto or "").strip())
    if not t:
        return []
    frases: list[str] = []
    for bloco in re.split(r"\n+", t):
        bloco = re.sub(r"\s+", " ", bloco).strip()
        if not bloco:
            continue
        inicio = 0
        i = 0
        n = len(bloco)
        while i < n:
            ch = bloco[i]
            if ch in ".!?":
                # Ignora pontuacao seguida de digito/letra sem espaco (ex.: 195.292, art.5)
                if i + 1 < n and not bloco[i + 1].isspace() and bloco[i + 1] not in '")]}':
                    i += 1
                    continue
                trecho = bloco[inicio : i + 1].strip()
                # Nao quebra em abreviacoes juridicas ou iniciais unicas ("J. F.")
                ultima_palavra = trecho.split()[-1] if trecho.split() else ""
                if _ABREV_RX.search(ultima_palavra) or (
                    len(ultima_palavra) == 2 and ultima_palavra[0].isalpha() and ultima_palavra[1] == "."
                ):
                    i += 1
                    continue
                if len(trecho) >= 8:
                    frases.append(trecho)
                    inicio = i + 1
            i += 1
        resto = bloco[inicio:].strip()
        if len(resto) >= 8:
            frases.append(resto)
    return frases


# ---------------------------------------------------------------------------
# Metricas: ROUGE, Cosseno, Ancoragem Numerica, Dispositivo, Formato
# ---------------------------------------------------------------------------

def _tokens_rouge(texto: str) -> list[str]:
    return RX_PALAVRAS_ROUGE.findall(remover_acentos((texto or "").lower()))


def _f1_contagem(pred_cnt: Counter, ref_cnt: Counter) -> tuple[float, float, float]:
    if not pred_cnt or not ref_cnt:
        return 0.0, 0.0, 0.0
    inter = sum((pred_cnt & ref_cnt).values())
    if inter == 0:
        return 0.0, 0.0, 0.0
    prec = inter / sum(pred_cnt.values())
    rec = inter / sum(ref_cnt.values())
    f1 = (2.0 * prec * rec) / (prec + rec)
    return prec, rec, f1


def _lcs_len(a: list[str], b: list[str]) -> int:
    if not a or not b:
        return 0
    if len(a) < len(b):
        a, b = b, a
    prev = [0] * (len(b) + 1)
    for tok_a in a:
        curr = [0] * (len(b) + 1)
        for j, tok_b in enumerate(b, start=1):
            if tok_a == tok_b:
                curr[j] = prev[j - 1] + 1
            else:
                curr[j] = curr[j - 1] if curr[j - 1] > prev[j] else prev[j]
        prev = curr
    return prev[-1]


def calcular_rouge_par(pred: str, ref: str) -> dict[str, float]:
    tp = _tokens_rouge(pred)
    tr = _tokens_rouge(ref)
    if not tp or not tr:
        return {"rouge1": 0.0, "rouge2": 0.0, "rougeL": 0.0}

    _, _, r1 = _f1_contagem(Counter(tp), Counter(tr))

    bp = Counter(zip(tp, tp[1:]))
    br = Counter(zip(tr, tr[1:]))
    _, _, r2 = _f1_contagem(bp, br)

    lcs = _lcs_len(tp, tr)
    if lcs == 0:
        rl = 0.0
    else:
        prec = lcs / len(tp)
        rec = lcs / len(tr)
        rl = (2.0 * prec * rec) / (prec + rec)
    return {"rouge1": r1, "rouge2": r2, "rougeL": rl}


def _cosseno_tfidf_lote(preds: list[str], refs: list[str]) -> list[float]:
    if not preds:
        return []
    docs_tokens: list[list[str]] = []
    df: Counter = Counter()
    for p, r in zip(preds, refs):
        for txt in (p, r):
            toks = _tokens_rouge(txt)
            bigs = [f"{a}_{b}" for a, b in zip(toks, toks[1:])]
            comb = toks + bigs
            docs_tokens.append(comb)
            df.update(set(comb))
    n_docs = len(docs_tokens)
    scores: list[float] = []
    for idx in range(0, n_docs, 2):
        cp = Counter(docs_tokens[idx])
        cr = Counter(docs_tokens[idx + 1])
        if not cp or not cr:
            scores.append(0.0)
            continue
        inter = set(cp.keys()) & set(cr.keys())
        if not inter:
            scores.append(0.0)
            continue
        num = 0.0
        for tok in inter:
            idf = math.log((1.0 + n_docs) / (1.0 + df[tok])) + 1.0
            num += (cp[tok] * idf) * (cr[tok] * idf)
        np_sq = sum((v * (math.log((1.0 + n_docs) / (1.0 + df[k])) + 1.0)) ** 2 for k, v in cp.items())
        nr_sq = sum((v * (math.log((1.0 + n_docs) / (1.0 + df[k])) + 1.0)) ** 2 for k, v in cr.items())
        denom = math.sqrt(np_sq) * math.sqrt(nr_sq)
        scores.append(float(num / denom) if denom > 0 else 0.0)
    return scores


_RX_DATA_NUM = re.compile(r"\b(\d{1,2})[/.\-](\d{1,2})[/.\-](\d{2,4})\b")
_RX_DATA_EXT = re.compile(
    r"\b(\d{1,2})\s+de\s+(janeiro|fevereiro|marco|abril|maio|junho|julho|agosto|setembro|outubro|novembro|dezembro)\s+de\s+(\d{4})\b",
    re.IGNORECASE,
)
_RX_MOEDA = re.compile(r"R\$\s*(\d{1,3}(?:\.\d{3})*(?:,\d{1,2})?|\d+(?:,\d{1,2})?)")
_RX_ID_NUM = re.compile(r"\b\d[\d.\-/]{4,}\d\b|\b\d{5,}\b")


def extrair_fatos_numericos(texto: str) -> dict[str, set[str]]:
    """Extrai datas normalizadas (incluindo dd/mm/aa <-> dd/mm/aaaa) e numeros relevantes."""
    t_norm = remover_acentos(texto or "").lower()
    datas_full: set[str] = set()
    datas_curtas: set[str] = set()
    numeros: set[str] = set()

    for d, m, y in _RX_DATA_NUM.findall(t_norm):
        dd, mm = d.zfill(2), m.zfill(2)
        if not (1 <= int(dd) <= 31 and 1 <= int(mm) <= 12):
            continue
        if len(y) == 2:
            yi = int(y)
            yyyy = f"19{y}" if yi >= 30 else f"20{y}"
            datas_full.add(f"{dd}/{mm}/{yyyy}")
            datas_curtas.add(f"{dd}/{mm}/{y}")
        elif len(y) == 4:
            datas_full.add(f"{dd}/{mm}/{y}")
            datas_curtas.add(f"{dd}/{mm}/{y[2:]}")

    for d, mes, y in _RX_DATA_EXT.findall(t_norm):
        mm = MESES_PT.get(mes.lower())
        if mm:
            dd = d.zfill(2)
            datas_full.add(f"{dd}/{mm}/{y}")
            datas_curtas.add(f"{dd}/{mm}/{y[2:]}")

    for val in _RX_MOEDA.findall(t_norm):
        digits = re.sub(r"[^\d,]", "", val).replace(",", ".")
        if digits:
            numeros.add(f"R${digits}")

    for tok in _RX_ID_NUM.findall(t_norm):
        # Ignora se ja for data
        if _RX_DATA_NUM.fullmatch(tok):
            continue
        puro = re.sub(r"\D", "", tok)
        if len(puro) >= 5:
            numeros.add(puro)

    return {
        "datas_full": datas_full,
        "datas_curtas": datas_curtas,
        "numeros": numeros,
    }


def _match_data(d_full: str, fonte: dict[str, set[str]]) -> bool:
    if d_full in fonte["datas_full"]:
        return True
    # d_full tem formato dd/mm/yyyy -> checa dd/mm/yy
    curta = d_full[:6] + d_full[8:]
    if curta in fonte["datas_curtas"]:
        return True
    # Tambem verifica se os digitos ddmmyyyy existem em algum numero colado
    return d_full.replace("/", "") in fonte["numeros"]


def calcular_ancoragem_numerica(pred: str, ref: str, corpo: str) -> dict[str, Any]:
    fp = extrair_fatos_numericos(pred)
    fr = extrair_fatos_numericos(ref)
    fc = extrair_fatos_numericos(corpo)
    corpo_digitos = re.sub(r"\D", "", corpo or "")

    total_pred = len(fp["datas_full"]) + len(fp["numeros"])
    ancorados = 0
    for d in fp["datas_full"]:
        if _match_data(d, fc):
            ancorados += 1
    for num in fp["numeros"]:
        puro = num.replace("R$", "").replace(".", "")
        if num in fc["numeros"] or (len(puro) >= 5 and puro in corpo_digitos):
            ancorados += 1

    precisao = (ancorados / total_pred) if total_pred > 0 else 1.0
    alucinacao = (1.0 - precisao) if total_pred > 0 else 0.0

    total_ref = len(fr["datas_full"]) + len(fr["numeros"])
    cobertos_ref = 0
    for d in fr["datas_full"]:
        if _match_data(d, fp):
            cobertos_ref += 1
    for num in fr["numeros"]:
        puro = num.replace("R$", "").replace(".", "")
        if num in fp["numeros"] or any(puro in n for n in fp["numeros"]):
            cobertos_ref += 1
    recall_ref = (cobertos_ref / total_ref) if total_ref > 0 else 1.0

    return {
        "total_pred_nums": total_pred,
        "ancorados": ancorados,
        "total_ref_nums": total_ref,
        "cobertos_ref": cobertos_ref,
        "ancoragem_precisao": precisao,
        "taxa_alucinacao_numerica": alucinacao,
        "ancoragem_recall_ref": recall_ref,
    }


_REGRAS_DISPOSITIVO: list[tuple[str, re.Pattern[str]]] = [
    ("parcialmente_procedente", re.compile(r"\b(?:parcialmente\s+procedent|procedencia\s+parcial|parcial\s+procedencia)\b")),
    ("improcedente", re.compile(r"\b(?:improcedent|improcedencia)\b")),
    ("procedente", re.compile(r"\b(?:procedent|procedencia)\b")),
    ("parcialmente_provido", re.compile(r"\b(?:parcialmente\s+provid|parcial\s+provimento|deu\s+parcial\s+provimento)\b")),
    ("desprovido", re.compile(r"\b(?:desprovid|improvid|negou\s+provimento|nega\s+provimento|negar\s+provimento|negando\s+provimento)\b")),
    ("provido", re.compile(r"\b(?:provid|deu\s+provimento|da\s+provimento|dar\s+provimento|dando\s+provimento)\b")),
    ("indeferido", re.compile(r"\b(?:indeferid|indeferiu|indefere|indeferimento|nao\s+admitid)\b")),
    ("deferido", re.compile(r"\b(?:deferid|deferiu|defere|deferimento|concedid|concedeu)\b")),
    ("extinto", re.compile(r"\b(?:extint|extincao\s+(?:do|sem)\s+resolucao|homologou\s+a?\s*desistencia)\b")),
]


def extrair_dispositivo(texto: str) -> str | None:
    t = remover_acentos((texto or "").lower())
    for rotulo, rx in _REGRAS_DISPOSITIVO:
        if rx.search(t):
            return rotulo
    return None


def verificar_formato_qualidade(pred: str) -> dict[str, float]:
    txt = (pred or "").strip()
    vazou_think = 1.0 if RX_THINK.search(txt) else 0.0
    sem_think = RX_THINK.sub("", txt).strip()
    paragrafo_unico = 1.0 if ("\n" not in sem_think and len(sem_think) > 0) else 0.0
    tem_markdown = 1.0 if RX_MARKDOWN.search(sem_think) else 0.0

    toks = _tokens_rouge(sem_think)
    repeticao = 0.0
    if len(toks) >= 6:
        trigs = list(zip(toks, toks[1:], toks[2:]))
        if trigs:
            unicos = len(set(trigs))
            repeticao = 1.0 if (1.0 - unicos / len(trigs)) > 0.25 else 0.0

    corte_abrupto = 1.0 if (not sem_think or sem_think[-1] not in ".!?\"')") else 0.0
    return {
        "paragrafo_unico": paragrafo_unico,
        "vazamento_think": vazou_think,
        "markdown": tem_markdown,
        "repeticao_trigram": repeticao,
        "corte_abrupto": corte_abrupto,
        "len_chars": float(len(sem_think)),
        "n_palavras": float(len(sem_think.split())),
    }


def avaliar_por_documento(registros: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Calcula metricas por documento (para agregacao e bootstrap pareado)."""
    preds = [str(r.get("predicao") or "") for r in registros]
    refs = [str(r.get("resumo") or r.get("referencia") or "") for r in registros]
    tfidf_cos = _cosseno_tfidf_lote(preds, refs)

    por_doc: list[dict[str, Any]] = []
    for idx, reg in enumerate(registros):
        pred = preds[idx]
        ref = refs[idx]
        corpo = str(reg.get("corpo") or "")
        rg = calcular_rouge_par(pred, ref)
        anc = calcular_ancoragem_numerica(pred, ref, corpo)
        fmt = verificar_formato_qualidade(pred)
        disp_ref = extrair_dispositivo(ref)
        disp_pred = extrair_dispositivo(pred)
        disp_match = None
        if disp_ref is not None:
            disp_match = 1.0 if disp_pred == disp_ref else 0.0

        len_corpo = max(len(corpo), 1)
        item = {
            "id": reg.get("id", str(idx)),
            "tipo_documento": reg.get("tipo_documento", ""),
            "tipo_legivel": reg.get("tipo_legivel", ""),
            "rouge1": rg["rouge1"],
            "rouge2": rg["rouge2"],
            "rougeL": rg["rougeL"],
            "cosseno_tfidf": tfidf_cos[idx] if idx < len(tfidf_cos) else 0.0,
            "ancoragem_precisao": anc["ancoragem_precisao"],
            "taxa_alucinacao_numerica": anc["taxa_alucinacao_numerica"],
            "ancoragem_recall_ref": anc["ancoragem_recall_ref"],
            "total_pred_nums": anc["total_pred_nums"],
            "total_ref_nums": anc["total_ref_nums"],
            "dispositivo_ref": disp_ref,
            "dispositivo_pred": disp_pred,
            "dispositivo_acerto": disp_match,
            "compressao": len(pred.strip()) / len_corpo,
            "len_ref_chars": len(ref.strip()),
            "n_palavras_ref": len(ref.strip().split()),
            **fmt,
        }
        por_doc.append(item)
    return por_doc


def _calcular_f1_macro_dispositivo(pares: list[tuple[str, str | None]]) -> float:
    if not pares:
        return 0.0
    classes = sorted({ref for ref, _ in pares})
    f1s: list[float] = []
    for cls in classes:
        tp = sum(1 for r, p in pares if r == cls and p == cls)
        fp = sum(1 for r, p in pares if r != cls and p == cls)
        fn = sum(1 for r, p in pares if r == cls and p != cls)
        denom = 2 * tp + fp + fn
        f1s.append((2.0 * tp / denom) if denom > 0 else 0.0)
    return float(sum(f1s) / len(f1s)) if f1s else 0.0


def avaliar_predicoes(
    registros: list[dict[str, Any]],
    calcular_bertscore: bool = False,
    modelo_cosseno: str | None = None,
) -> dict[str, Any]:
    """Agrega todas as metricas padronizadas sobre uma lista de {corpo, resumo, predicao}."""
    if not registros:
        return {"n_docs": 0}

    por_doc = avaliar_por_documento(registros)
    n = len(por_doc)

    # Dispositivo
    pares_disp = [
        (d["dispositivo_ref"], d["dispositivo_pred"])
        for d in por_doc
        if d["dispositivo_ref"] is not None
    ]
    disp_acc = (
        sum(1 for r, p in pares_disp if r == p) / len(pares_disp)
        if pares_disp
        else 0.0
    )
    disp_f1 = _calcular_f1_macro_dispositivo(pares_disp)

    # Ancoragem somente em casos que realmente possuem numeros na predicao / ref
    com_pred_num = [d for d in por_doc if d["total_pred_nums"] > 0]
    com_ref_num = [d for d in por_doc if d["total_ref_nums"] > 0]

    resumo: dict[str, Any] = {
        "n_docs": n,
        "rouge1": round(float(np.mean([d["rouge1"] for d in por_doc])), 4),
        "rouge2": round(float(np.mean([d["rouge2"] for d in por_doc])), 4),
        "rougeL": round(float(np.mean([d["rougeL"] for d in por_doc])), 4),
        "cosseno_tfidf": round(float(np.mean([d["cosseno_tfidf"] for d in por_doc])), 4),
        "ancoragem_precisao_global": round(float(np.mean([d["ancoragem_precisao"] for d in por_doc])), 4),
        "ancoragem_precisao_com_nums": round(
            float(np.mean([d["ancoragem_precisao"] for d in com_pred_num])) if com_pred_num else 1.0, 4
        ),
        "taxa_alucinacao_numerica": round(
            float(np.mean([d["taxa_alucinacao_numerica"] for d in com_pred_num])) if com_pred_num else 0.0, 4
        ),
        "ancoragem_recall_ref": round(
            float(np.mean([d["ancoragem_recall_ref"] for d in com_ref_num])) if com_ref_num else 1.0, 4
        ),
        "n_docs_com_nums_pred": len(com_pred_num),
        "n_docs_com_nums_ref": len(com_ref_num),
        "dispositivo_acuracia": round(float(disp_acc), 4),
        "dispositivo_f1_macro": round(float(disp_f1), 4),
        "dispositivo_suporte": len(pares_disp),
        "compressao_media": round(float(np.mean([d["compressao"] for d in por_doc])), 4),
        "len_chars_pred_media": round(float(np.mean([d["len_chars"] for d in por_doc])), 1),
        "len_chars_ref_media": round(float(np.mean([d["len_ref_chars"] for d in por_doc])), 1),
        "palavras_pred_media": round(float(np.mean([d["n_palavras"] for d in por_doc])), 1),
        "palavras_ref_media": round(float(np.mean([d["n_palavras_ref"] for d in por_doc])), 1),
        "taxa_paragrafo_unico": round(float(np.mean([d["paragrafo_unico"] for d in por_doc])), 4),
        "taxa_vazamento_think": round(float(np.mean([d["vazamento_think"] for d in por_doc])), 4),
        "taxa_markdown": round(float(np.mean([d["markdown"] for d in por_doc])), 4),
        "taxa_repeticao_trigram": round(float(np.mean([d["repeticao_trigram"] for d in por_doc])), 4),
        "taxa_corte_abrupto": round(float(np.mean([d["corte_abrupto"] for d in por_doc])), 4),
    }

    preds = [str(r.get("predicao") or "").strip() or "." for r in registros]
    refs = [str(r.get("resumo") or r.get("referencia") or "").strip() or "." for r in registros]

    if calcular_bertscore:
        try:
            from bert_score import score as bs_score

            _, _, f1 = bs_score(preds, refs, lang="pt", rescale_with_baseline=False, verbose=False)
            resumo["bertscore_f1"] = round(float(f1.mean().item()), 4)
        except Exception as exc:
            resumo["bertscore_erro"] = f"{type(exc).__name__}: {exc}"

    if modelo_cosseno:
        try:
            from sentence_transformers import SentenceTransformer

            st = SentenceTransformer(modelo_cosseno)
            emb_p = st.encode(preds, normalize_embeddings=True, show_progress_bar=False)
            emb_r = st.encode(refs, normalize_embeddings=True, show_progress_bar=False)
            cos = np.sum(emb_p * emb_r, axis=1)
            resumo["cosseno_embedding"] = round(float(np.mean(cos)), 4)
            resumo["modelo_cosseno"] = modelo_cosseno
        except Exception as exc:
            resumo["cosseno_embedding_erro"] = f"{type(exc).__name__}: {exc}"

    return resumo


# ---------------------------------------------------------------------------
# Helpers compartilhados do S5-nano (Qwen3.5-4B hibrido Attention + DeltaNet)
# ---------------------------------------------------------------------------

PARTES_VISAO_S5 = ("visual", "vision_tower", "vision_model", "merger", "multi_modal_projector")


def eh_visao_s5(nome_modulo: str) -> bool:
    partes = set(nome_modulo.split("."))
    return any(p in partes for p in PARTES_VISAO_S5)


def aplicar_chat_template_s5(tokenizer: Any, mensagens: list[dict[str, str]]) -> str:
    if hasattr(tokenizer, "apply_chat_template"):
        try:
            return str(
                tokenizer.apply_chat_template(
                    mensagens,
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
            )
        except TypeError:
            try:
                return str(
                    tokenizer.apply_chat_template(
                        mensagens,
                        tokenize=False,
                        add_generation_prompt=True,
                    )
                )
            except Exception:
                pass
    sys_txt = mensagens[0]["content"]
    usr_txt = mensagens[1]["content"]
    return (
        f"<|im_start|>system\n{sys_txt}<|im_end|>\n"
        f"<|im_start|>user\n{usr_txt}<|im_end|>\n"
        f"<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )


def preparar_prompt_ids_s5(
    tokenizer: Any,
    corpo: str,
    tipo_legivel: str | None,
    incluir_tipo: bool,
    max_input_tokens: int,
    proporcao_head: float = 0.35,
) -> tuple[list[int], bool]:
    """Tokeniza prompt S5 preservando 100% do template e truncando `corpo` em Head+Tail."""
    marcador = "<<<SLOT_CORPO_RESUMO_PJE>>>"
    msgs = montar_mensagens_s5(marcador, tipo_legivel=tipo_legivel, incluir_tipo=incluir_tipo)
    rendered = aplicar_chat_template_s5(tokenizer, msgs)
    if marcador not in rendered:
        # Fallback caso template nao preserve marcador literal
        pre_str = rendered
        post_str = ""
    else:
        pre_str, post_str = rendered.split(marcador, 1)

    pre_ids = tokenizer(pre_str, add_special_tokens=False)["input_ids"]
    post_ids = tokenizer(post_str, add_special_tokens=False)["input_ids"] if post_str else []
    corpo_ids = tokenizer((corpo or "").strip(), add_special_tokens=False)["input_ids"]
    sep_ids = tokenizer("\n[...]\n", add_special_tokens=False)["input_ids"]

    orcamento = max(64, int(max_input_tokens) - len(pre_ids) - len(post_ids))
    corpo_trunc, foi_truncado = truncar_head_tail_tokens(
        corpo_ids,
        orcamento,
        proporcao_head=proporcao_head,
        sep_ids=sep_ids,
    )
    return pre_ids + corpo_trunc + post_ids, foi_truncado


def limpar_saida_s5(texto: str) -> str:
    limpo = re.sub(r"<think>.*?</think>", " ", texto or "", flags=re.DOTALL | re.IGNORECASE)
    limpo = RX_THINK.sub(" ", limpo)
    limpo = re.sub(r"\s+", " ", limpo).strip()
    return limpo


def carregar_tokenizer_s5(modelo_nome: str) -> Any:
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(modelo_nome, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok


def carregar_modelo_s5_bf16(
    modelo_nome: str,
    flash: bool = True,
    use_kernels: bool = False,
) -> tuple[Any, str]:
    import torch
    from transformers import AutoModelForCausalLM

    classes: list[tuple[str, Any]] = [("causal", AutoModelForCausalLM)]
    try:
        from transformers import AutoModelForImageTextToText

        classes.append(("vlm", AutoModelForImageTextToText))
    except ImportError:
        pass

    atencoes = ["flash_attention_2", "sdpa"] if flash else ["sdpa"]
    erros: list[str] = []
    for rotulo, classe in classes:
        for attn in atencoes:
            kwargs: dict[str, Any] = {
                "trust_remote_code": True,
                "low_cpu_mem_usage": True,
                "attn_implementation": attn,
                "dtype": torch.bfloat16,
                "use_kernels": bool(use_kernels),
            }
            while True:
                try:
                    modelo = classe.from_pretrained(modelo_nome, **kwargs)
                    if not use_kernels:
                        if hasattr(modelo, "set_use_kernels"):
                            try:
                                modelo.set_use_kernels(False)
                            except Exception:
                                pass
                        if hasattr(modelo, "_use_kernels"):
                            modelo._use_kernels = False
                    return modelo, rotulo
                except TypeError as exc:
                    msg = str(exc)
                    if "use_kernels" in msg and "use_kernels" in kwargs:
                        kwargs.pop("use_kernels")
                        continue
                    if "dtype" in msg and "dtype" in kwargs:
                        kwargs["torch_dtype"] = kwargs.pop("dtype")
                        continue
                    erros.append(f"{rotulo}/{attn}: {type(exc).__name__}: {exc}")
                    break
                except Exception as exc:
                    erros.append(f"{rotulo}/{attn}: {type(exc).__name__}: {exc}")
                    break
    raise SystemExit("Nao foi possivel carregar o S5-nano.\n" + "\n".join(erros[-6:]))


def mover_linguagem_s5(modelo: Any, device: Any) -> int:
    """Mantem torre de visao congelada na CPU e move apenas a parte textual para a GPU."""
    visao_params = 0
    for nome, param in modelo.named_parameters():
        if eh_visao_s5(nome):
            param.requires_grad = False
            if param.device.type != "cpu":
                param.data = param.data.to("cpu")
            visao_params += int(param.numel())
        elif param.device != device:
            param.data = param.data.to(device)
    for nome, buf in modelo.named_buffers():
        destino = "cpu" if eh_visao_s5(nome) else device
        if str(buf.device) != str(destino):
            buf.data = buf.data.to(destino)
    return visao_params

