#!/usr/bin/env python3
"""Profiling canônico do corpus para receitas de DAPT, TAPT e Curriculum Learning.

Gera o par de artefatos de cache consumidos pelos experimentos de receitas e treino:
  - `profiling_corpus.jsonl` (métricas por documento + sinais de curriculum, packing e zero-leakage)
  - `perfil_classes.json`    (métricas inter-classe por documento e por tokens: natural, XLM, XLM-R,
                              UniMax com teto N<=4 épocas e heurística Guiraud/Heaps)

Suporta dois modos de operação:
  1. Pós-deduplicação (recomendado): passa `--lista-unicos .../arquivos_unicos_permutados.txt`.
     Abre cada JSON diretamente pelo nome (sem listar pastas de 1M arquivos), recalibra todas
     as distribuições sobre o corpus deduplicado e grava por padrão em
     `resumo_experimentos/base_comum/dataset_creator/corpus_dapt/`.
  2. Varredura direta (modo legado BC-16): sem `--lista-unicos`, preserva compatibilidade
     total com `resumo_distribuicao.json` e `05_montar_dataset.py`.

Referências teóricas:
  - Lample & Conneau (NeurIPS 2019 — XLM, alpha=0.5) e Conneau et al. (ACL 2020 — XLM-R, alpha=0.3)
  - Chung et al. (2023 — UniMax) e Muennighoff et al. (NeurIPS 2023 — teto de 4 épocas)
  - Guiraud (1954 — Root TTR) e Heaps (1978 — crescimento sublinear do vocabulário)
  - Bengio et al. (ICML 2009 — Curriculum Learning)
  - Liu et al. (2019 — RoBERTa) e Krell et al. (2021 — Sequence Packing)

Exemplos:
  # Sonda rápida no Demiurgo-dev (<= 20.000 arquivos)
  python3 novos_experimentos/base_comum/dataset_creator/03_profiling_corpus.py \
      --origem $TCC_REPO/dados_experimentos_mini/segmentados/json \
      --limite 20000

  # Passe integral pós-deduplicação no Neuron (192.168.15.15)
  python3 novos_experimentos/base_comum/dataset_creator/03_profiling_corpus.py \
      --origem $TCC_ACERVO/segmentados/json \
      --lista-unicos $TCC_DEPOSITO/m2_dataset/dataset_creator/deduplicacao/interpolacao/arquivos_unicos_permutados.txt \
      --saida $TCC_DEPOSITO/m2_dataset/dataset_creator/corpus_dapt \
      --confirmar
"""

from __future__ import annotations


def _ligar_tcc():
    import sys
    from pathlib import Path as _Path
    for pai in _Path(__file__).resolve().parents:
        host = pai / "scripts_experimentos" / "_comum" / "hosts.py"
        if host.is_file():
            raiz = str(pai / "scripts_experimentos")
            if raiz not in sys.path:
                sys.path.insert(0, raiz)
            from _comum.hosts import acervo as _acervo, adiado as _adiado, deposito as _deposito
            return _acervo, _deposito, _adiado
    raise SystemExit("Defina a variável TCC_ACERVO.")


def acervo(*partes):
    return _ligar_tcc()[0](*partes)


def deposito(*partes):
    return _ligar_tcc()[1](*partes)


def adiado(fabrica):
    return _ligar_tcc()[2](fabrica)


import hashlib
import json
import math
import os
import re
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

sys.path.insert(1, str(Path(__file__).resolve().parents[1]))
sys.path.insert(1, str(Path(__file__).resolve().parents[3] / "scripts_experimentos"))

from _comum.tipo_documento import tipo_canonico  # noqa: E402
from protocolo import REPO, em_demiurgo, gravar  # noqa: E402

DEPOSITO = adiado(lambda: deposito('m3_dapt', 'adaptacao', 'corpus_dapt'))
DEPOSITO_DATASET_CREATOR = (
    adiado(lambda: deposito('m2_dataset', 'dataset_creator', 'corpus_dapt'))
)
ORIGEM_ACERVO = adiado(lambda: acervo('segmentados', 'json'))
FREQUENCIA = DEPOSITO / "resumo_distribuicao.json"
SONDA = 20_000

ALFA = 0.6
BETA = 0.8
GAMA = 0.4
EPS = 1e-6
PESO_CORPO = 1.0
PESO_BORDA = 0.5
FATOR_MLM = 1.0
FATOR_CAUSAL = 1.2
EXPOENTE_HEAPS = 0.52  # Crescimento sublinear empírico do vocabulário jurídico
CORPO_MINIMO_TAPT = 30

# Fertilidade calibrada por arquitetura (baseada nas medições de base_comum/tokenizer):
# - WordPiece estendido (vocab_stjiris 67.212 / WordPiece PJe): ~1.35–1.40 tokens/palavra
# - Qwen2.5 BPE original (1.024.000 docs): 2.3937 tokens/palavra
FATOR_FERTILIDADE = 1.35
FATOR_FERTILIDADE_MLM = 1.35
FATOR_FERTILIDADE_CLM = 2.3937

TAM_JAN_BERT = 512
TAM_STRIDE_MLM = 64
TAM_J_CONTEXTO1 = 8192
TAM_STRIDE_CLM1 = 0  # 0 = blocos contíguos (packing); >0 = sliding window
TAM_J_CONTEXTO2 = 16384
TAM_STRIDE_CLM2 = 0

MIN_SPILLOVER_RATIO = 0.03
MIN_SPILLOVER_TOKENS = 16
UNIMAX_MAX_EPOCAS_PADRAO = 4.0  # Teto teórico de Muennighoff et al. (NeurIPS 2023)

FATORES_MARGEM = {
    "20000_80000": 2.5,
    "120000_200000": 1.0,
    "200000_300000": None,
}
PALAVRA = re.compile(r"[^\W\d_]{4,}", re.UNICODE)
RE_CNJ_PREFIXO = re.compile(r"^(\d{20})")
RE_CNJ_FORMATADO = re.compile(r"\b(\d{7}-\d{2}\.\d{4}\.\d\.\d{2}\.\d{4})\b")
ALVOS_AMOSTRA = (20_000, 80_000, 120_000, 200_000, 300_000, 1_052_000)


# ---------------------------------------------------------------------------
# Utilitários de escrita atômica, hash, processo_id e bucketing
# ---------------------------------------------------------------------------

def gravar_json_atomico(caminho: Path, payload: Any, indent: int | None = 2) -> None:
    caminho.parent.mkdir(parents=True, exist_ok=True)
    tmp = caminho.with_name(f".{caminho.name}.{os.getpid()}.tmp")
    try:
        with tmp.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=indent, ensure_ascii=False)
            handle.write("\n")
        os.replace(tmp, caminho)
    except Exception:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
        raise


def gravar_jsonl_atomico(caminho: Path, linhas: Iterable[dict[str, Any]]) -> int:
    caminho.parent.mkdir(parents=True, exist_ok=True)
    tmp = caminho.with_name(f".{caminho.name}.{os.getpid()}.tmp")
    total = 0
    try:
        with tmp.open("w", encoding="utf-8") as handle:
            for item in linhas:
                handle.write(json.dumps(item, ensure_ascii=False) + "\n")
                total += 1
        os.replace(tmp, caminho)
        return total
    except Exception:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
        raise


def sha256_arquivo(caminho: Path, chunk_bytes: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with caminho.open("rb") as handle:
        while bloco := handle.read(chunk_bytes):
            h.update(bloco)
    return h.hexdigest()


def extrair_processo_id(nome_arquivo: str) -> str:
    """Extrai o identificador de processo (CNJ 20 dígitos) para split zero-leakage."""
    m_pref = RE_CNJ_PREFIXO.match(nome_arquivo)
    if m_pref:
        return m_pref.group(1)
    m_fmt = RE_CNJ_FORMATADO.search(nome_arquivo)
    if m_fmt:
        return re.sub(r"\D", "", m_fmt.group(1))
    return Path(nome_arquivo).stem


def cauda_ruidosa(tipo: str, n_medido: int, min_docs_cauda: int = 5) -> bool:
    """Identifica classes ruidosas/unitárias que devem ir para `_outros_cauda_longa`."""
    slug = tipo.lstrip("_")
    eh_numerico_ou_id = (
        slug.isdigit()
        or (slug.startswith("id") and slug[2:].isdigit())
        or sum(c.isdigit() for c in slug) >= 6
    )
    if n_medido == 1 and eh_numerico_ou_id:
        return True
    if n_medido < min_docs_cauda and (slug.isdigit() or (slug.startswith("id") and slug[2:].isdigit())):
        return True
    return False


def bucket_comprimento(tokens: float, passo: int) -> str:
    if tokens <= 0:
        return f"{0:05d}_{passo:05d}"
    idx = int(math.floor(tokens / passo))
    return f"{idx * passo:05d}_{(idx + 1) * passo:05d}"


def calcular_janelas(
    tokens_estimados: float,
    tam_janela: int,
    tam_stride: int = 0,
) -> tuple[int, float, int]:
    """Assinatura retrocompatível: retorna (numero_janelas, preenchimento, tier_fator)."""
    det = calcular_janelas_detalhado(tokens_estimados, tam_janela, tam_stride)
    return det["num_janelas"], det["preenchimento"], det["tier"]


def calcular_janelas_detalhado(
    tokens_estimados: float,
    tam_janela: int,
    tam_stride: int = 0,
    min_spillover_ratio: float = MIN_SPILLOVER_RATIO,
    min_spillover_tokens: int = MIN_SPILLOVER_TOKENS,
) -> dict[str, Any]:
    """Calcula janelas, preenchimento real da última janela, spillover e tier (1..4)."""
    if tokens_estimados <= 0:
        return {
            "num_janelas": 1,
            "preenchimento": 0.0,
            "preenchimento_ultima_janela": 0.0,
            "tokens_novos_ultima_janela": 0.0,
            "spillover_ratio": 0.0,
            "spillover_menor_limiar": False,
            "tier": 1,
        }

    if tokens_estimados <= tam_janela:
        preenchimento = round(tokens_estimados / tam_janela, 4)
        tier = 1 if preenchimento < 0.5 else 2
        return {
            "num_janelas": 1,
            "preenchimento": preenchimento,
            "preenchimento_ultima_janela": preenchimento,
            "tokens_novos_ultima_janela": round(tokens_estimados, 1),
            "spillover_ratio": 0.0,
            "spillover_menor_limiar": False,
            "tier": tier,
        }

    passo = max(1, tam_janela - tam_stride)
    num_janelas = 1 + math.ceil((tokens_estimados - tam_janela) / passo)
    cobertos_antes = tam_janela + max(0, num_janelas - 2) * passo
    tokens_novos_ultima = max(0.0, tokens_estimados - cobertos_antes)
    spillover_ratio = round(tokens_novos_ultima / tam_janela, 4)
    tokens_ocupados_ultima = min(float(tam_janela), tokens_novos_ultima + tam_stride)
    preench_ultima = round(tokens_ocupados_ultima / tam_janela, 4)
    # Preenchimento médio útil das janelas (mantendo <= 1.0)
    preench_medio = round(min(1.0, tokens_estimados / (num_janelas * tam_janela)), 4)
    spillover_menor = (spillover_ratio < min_spillover_ratio) or (
        tokens_novos_ultima < min_spillover_tokens
    )
    tier = 3 if num_janelas <= 5 else 4
    return {
        "num_janelas": num_janelas,
        "preenchimento": preench_medio,
        "preenchimento_ultima_janela": preench_ultima,
        "tokens_novos_ultima_janela": round(tokens_novos_ultima, 1),
        "spillover_ratio": spillover_ratio,
        "spillover_menor_limiar": spillover_menor,
        "tier": tier,
    }


def palavras_gt3(texto: str) -> list[str]:
    if not texto:
        return []
    return PALAVRA.findall(texto.lower())


def percentil(ordenados: list[float], fracao: float) -> float:
    if not ordenados:
        return 0.0
    if len(ordenados) == 1:
        return float(ordenados[0])
    posicao = (len(ordenados) - 1) * fracao
    baixo = int(posicao)
    alto = min(baixo + 1, len(ordenados) - 1)
    peso = posicao - baixo
    return ordenados[baixo] * (1.0 - peso) + ordenados[alto] * peso


def ler_frequencia(caminho: Path | None) -> dict[str, int]:
    if caminho is None or not caminho.is_file():
        return {}
    bruto = json.loads(caminho.read_text(encoding="utf-8"))
    if not isinstance(bruto, dict):
        raise SystemExit("resumo_distribuicao.json é um mapa tipo_documento → contagem.")
    frequencia = {}
    for tipo, valor in bruto.items():
        if isinstance(valor, bool) or not isinstance(valor, (int, float)):
            raise SystemExit(f"A frequência de {tipo} não é numérica.")
        frequencia[str(tipo)] = int(valor)
    return frequencia


def carregar_lista_unicos(caminho: Path) -> list[str]:
    if not caminho.is_file():
        raise FileNotFoundError(f"Lista de arquivos únicos não encontrada: {caminho}")
    vistos: set[str] = set()
    nomes: list[str] = []
    with caminho.open("r", encoding="utf-8") as handle:
        for linha in handle:
            nome = linha.strip()
            if nome and nome not in vistos:
                vistos.add(nome)
                nomes.append(nome)
    nomes.sort()
    return nomes


# ---------------------------------------------------------------------------
# Balanceamento Inter-classe (Guiraud/Heaps, XLM/XLM-R por temperatura e UniMax)
# ---------------------------------------------------------------------------

def probabilidades_temperatura_tokens(
    tokens_por_classe: dict[str, float],
    alpha: float,
) -> dict[str, float]:
    """Amostragem por temperatura XLM/XLM-R: q_i = p_i^alpha / sum_j(p_j^alpha)."""
    positivas = {k: max(0.0, float(v)) for k, v in tokens_por_classe.items()}
    soma_tokens = sum(positivas.values())
    if soma_tokens <= 0:
        n = len(positivas)
        return {k: (1.0 / n if n else 0.0) for k in positivas}
    pesos = {k: ((v / soma_tokens) ** alpha if v > 0 else 0.0) for k, v in positivas.items()}
    soma_q = sum(pesos.values())
    if soma_q <= 0:
        n = len(positivas)
        return {k: (1.0 / n if n else 0.0) for k in positivas}
    return {k: w / soma_q for k, w in pesos.items()}


def alocar_unimax(
    tokens_por_classe: dict[str, float],
    orcamento_tokens: float,
    max_epocas: float = UNIMAX_MAX_EPOCAS_PADRAO,
) -> dict[str, dict[str, float]]:
    """Algoritmo UniMax (Chung et al., 2023) com teto rígido de épocas N por classe.

    Garante que nenhuma classe ultrapasse `max_epocas` passagens sobre seus tokens únicos,
    redistribuindo o orçamento restante uniformemente para as classes maiores.
    """
    eligiveis = [(k, float(v)) for k, v in tokens_por_classe.items() if v > 0]
    eligiveis.sort(key=lambda item: (item[1], item[0]))
    alocacao: dict[str, float] = {k: 0.0 for k in tokens_por_classe}
    restante = max(0.0, float(orcamento_tokens))
    n_rest = len(eligiveis)

    for idx, (classe, tok) in enumerate(eligiveis):
        if restante <= 0 or n_rest <= 0:
            break
        cota_uniforme = restante / n_rest
        teto_classe = tok * max_epocas
        alocado = min(cota_uniforme, teto_classe)
        alocacao[classe] = alocado
        restante -= alocado
        n_rest -= 1

    # Se ainda sobrou orçamento após varredura (todas saturaram o teto), mantém no teto N.
    total_alocado = sum(alocacao.values())
    resultado: dict[str, dict[str, float]] = {}
    for classe, tok in tokens_por_classe.items():
        aloc = alocacao[classe]
        epocas = (aloc / tok) if tok > 0 else 0.0
        peso = (aloc / total_alocado) if total_alocado > 0 else 0.0
        resultado[classe] = {
            "tokens_alocados": round(aloc, 1),
            "peso_unimax": round(peso, 8),
            "epocas_efetivas": round(epocas, 4),
        }
    return resultado


def probabilidades_de_classe(
    classes: list[dict[str, Any]],
    alfa: float = ALFA,
    beta: float = BETA,
    gama: float = GAMA,
    expoente_heaps: float = EXPOENTE_HEAPS,
) -> dict[str, float]:
    """P_i autoral a partir de n^alfa, riqueza de Guiraud (Heaps) e ln(1 + mediana)."""
    scores: dict[str, float] = {}
    for classe in classes:
        tipo = classe["tipo"]
        total_medido = classe["total_palavras_gt3"]
        n_medido = classe["n_medido"]
        n_usado = classe["n_usado"]

        if n_usado <= 0 or n_medido <= 0 or total_medido <= 0 or classe["unicas_gt3"] <= 0:
            classe["riqueza"] = 0.0
            classe["substancia"] = math.log1p(classe["mediana_palavras_gt3"])
            classe["score"] = 0.0
            scores[tipo] = 0.0
            continue

        fator_escala = max(1.0, n_usado / n_medido)
        total_projetado = total_medido * fator_escala
        unicas_projetadas = classe["unicas_gt3"] * (fator_escala ** expoente_heaps)

        riqueza = unicas_projetadas / math.sqrt(total_projetado)
        substancia = math.log1p(classe["mediana_palavras_gt3"])
        score = (n_usado ** alfa) * (riqueza ** beta) * (substancia ** gama)

        classe["riqueza"] = riqueza
        classe["substancia"] = substancia
        classe["score"] = score
        scores[tipo] = score

    total_score = sum(scores.values())
    if total_score == 0:
        uniforme = 1.0 / len(classes) if classes else 0.0
        for classe in classes:
            classe["temperatura"] = uniforme
        return {classe["tipo"]: uniforme for classe in classes}

    probabilidade = {tipo: score / total_score for tipo, score in scores.items()}
    for classe in classes:
        classe["temperatura"] = probabilidade[classe["tipo"]]
    return probabilidade


def anexar_pesos_interclasse_tokens(classes: list[dict[str, Any]]) -> None:
    """Anexa distribuições p_natural, XLM (0.5), XLM-R (0.3), alpha=0.7 e teto UniMax sobre tokens."""
    tok_mlm = {c["tipo"]: float(c["total_tokens_mlm"]) for c in classes}
    tok_clm = {c["tipo"]: float(c["total_tokens_clm"]) for c in classes}

    p_nat_mlm = probabilidades_temperatura_tokens(tok_mlm, alpha=1.0)
    q_03_mlm = probabilidades_temperatura_tokens(tok_mlm, alpha=0.3)
    q_05_mlm = probabilidades_temperatura_tokens(tok_mlm, alpha=0.5)
    q_07_mlm = probabilidades_temperatura_tokens(tok_mlm, alpha=0.7)

    p_nat_clm = probabilidades_temperatura_tokens(tok_clm, alpha=1.0)
    q_03_clm = probabilidades_temperatura_tokens(tok_clm, alpha=0.3)
    q_05_clm = probabilidades_temperatura_tokens(tok_clm, alpha=0.5)
    q_07_clm = probabilidades_temperatura_tokens(tok_clm, alpha=0.7)

    for c in classes:
        t = c["tipo"]
        c["p_natural_tokens_mlm"] = round(p_nat_mlm[t], 8)
        c["q_xlmr_03_tokens_mlm"] = round(q_03_mlm[t], 8)
        c["q_xlm_05_tokens_mlm"] = round(q_05_mlm[t], 8)
        c["q_xlm_07_tokens_mlm"] = round(q_07_mlm[t], 8)
        c["teto_tokens_unimax_4ep_mlm"] = round(c["total_tokens_mlm"] * UNIMAX_MAX_EPOCAS_PADRAO, 1)

        c["p_natural_tokens_clm"] = round(p_nat_clm[t], 8)
        c["q_xlmr_03_tokens_clm"] = round(q_03_clm[t], 8)
        c["q_xlm_05_tokens_clm"] = round(q_05_clm[t], 8)
        c["q_xlm_07_tokens_clm"] = round(q_07_clm[t], 8)
        c["teto_tokens_unimax_4ep_clm"] = round(c["total_tokens_clm"] * UNIMAX_MAX_EPOCAS_PADRAO, 1)


# ---------------------------------------------------------------------------
# Balanceamento Intra-classe e Curriculum Learning
# ---------------------------------------------------------------------------

def pesos_intra_classe(
    contagens: list[float],
    unicas: list[float],
    mediana: float,
    eps: float = EPS,
) -> tuple[list[float], list[float]]:
    """Devolve temperatura I_d (compatibilidade) e peso_intra que soma 1 dentro da classe."""
    temperaturas = []
    piso = max(mediana, 1.0)
    for contagem, unica in zip(contagens, unicas):
        densidade = unica / (contagem + eps)
        razao = contagem / piso
        if razao < 0.1:
            razao = 0.1
        elif razao > 1.5:
            razao = 1.5
        temperaturas.append(densidade * razao)
    soma = sum(temperaturas)
    if soma == 0:
        uniforme = 1.0 / len(temperaturas) if temperaturas else 0.0
        return temperaturas, [uniforme for _ in temperaturas]
    return temperaturas, [valor / soma for valor in temperaturas]


def pesos_intra_guiraud(
    contagens: list[float],
    unicas: list[float],
    eps: float = EPS,
) -> tuple[list[float], list[float]]:
    """Peso intra-classe sem viés de comprimento curto e sem platô 1.5 (Guiraud 1954 + log-len)."""
    guirauds = [u / math.sqrt(c + eps) if c > 0 else 0.0 for c, u in zip(contagens, unicas)]
    scores = [g * math.log1p(max(0.0, c)) for g, c in zip(guirauds, contagens)]
    soma = sum(scores)
    if soma <= 0:
        uniforme = 1.0 / len(scores) if scores else 0.0
        return guirauds, [uniforme for _ in scores]
    return guirauds, [s / soma for s in scores]


def _ranks_normalizados(valores: list[float]) -> list[float]:
    """Converte uma lista numérica em percentis [0.0, 1.0] estáveis a empates."""
    n = len(valores)
    if n <= 1:
        return [0.5 for _ in valores]
    ordem = sorted(range(n), key=lambda i: valores[i])
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        v = valores[ordem[i]]
        while j + 1 < n and valores[ordem[j + 1]] == v:
            j += 1
        posto_medio = 0.5 * (i + j) / (n - 1)
        for k in range(i, j + 1):
            ranks[ordem[k]] = posto_medio
        i = j + 1
    return ranks


def anexar_curriculum_global(linhas: list[dict[str, Any]]) -> None:
    """Anexa score_dificuldade e percentil_dificuldade_global (Bengio et al., 2009)."""
    if not linhas:
        return
    r_len = _ranks_normalizados([float(x["tokens_estimados_mlm"]) for x in linhas])
    r_gui = _ranks_normalizados([float(x["guiraud_doc"]) for x in linhas])
    r_cnt = _ranks_normalizados([float(x["razao_conteudo_gt3"]) for x in linhas])

    scores = [
        0.45 * rl + 0.40 * rg + 0.15 * rc
        for rl, rg, rc in zip(r_len, r_gui, r_cnt)
    ]
    percentis = _ranks_normalizados(scores)
    for linha, sc, pct in zip(linhas, scores, percentis):
        linha["score_dificuldade"] = round(sc, 6)
        linha["percentil_dificuldade_global"] = round(pct, 6)
        if pct < (1.0 / 3.0):
            linha["faixa_curriculum"] = "facil"
        elif pct < (2.0 / 3.0):
            linha["faixa_curriculum"] = "intermediario"
        else:
            linha["faixa_curriculum"] = "dificil"


def fator_margem_de(n_itens: int) -> float | None:
    if n_itens == 1_052_000:
        return 1.0
    if 20_000 <= n_itens <= 80_000:
        return FATORES_MARGEM["20000_80000"]
    if 120_000 <= n_itens <= 200_000:
        return FATORES_MARGEM["120000_200000"]
    if 200_000 < n_itens <= 300_000:
        return FATORES_MARGEM["200000_300000"]
    return None


def distribuir(pesos: dict[str, float], total: int, tetos: dict[str, int]) -> dict[str, int]:
    """Reparte `total` na proporção dos pesos, sem passar do que a classe tem."""
    if not pesos:
        return {}
    if total <= 0:
        return {tipo: 0 for tipo in pesos}
    soma = sum(pesos.values())
    if soma <= 0:
        bruto = {tipo: total / len(pesos) for tipo in pesos}
    else:
        bruto = {tipo: total * pesos[tipo] / soma for tipo in pesos}
    base = {tipo: min(tetos[tipo], int(bruto[tipo])) for tipo in pesos}
    falta = total - sum(base.values())
    ordem = sorted(pesos, key=lambda tipo: (bruto[tipo] - int(bruto[tipo]), pesos[tipo]), reverse=True)
    while falta > 0:
        andou = False
        for tipo in ordem:
            if base[tipo] >= tetos[tipo]:
                continue
            base[tipo] += 1
            falta -= 1
            andou = True
            if falta == 0:
                break
        if not andou:
            break
    return base


def anexar_planos(resumo: dict[str, Any]) -> None:
    """Anexa planos por documento (compatibilidade) e planos UniMax sobre tokens."""
    tipos = resumo["tipos"]
    pesos = {tipo: float(dados["temperatura"]) for tipo, dados in tipos.items()}
    tetos = {tipo: int(dados["n_medido"]) for tipo, dados in tipos.items()}
    planos = {}
    for alvo in ALVOS_AMOSTRA:
        margem = fator_margem_de(alvo)
        cota_mlm = distribuir(pesos, alvo, tetos)
        cota_causal = distribuir(pesos, int(round(alvo * FATOR_CAUSAL)), tetos)
        janela = None
        if margem is not None:
            janela = {
                tipo: min(tetos[tipo], math.ceil(cota_mlm[tipo] * margem))
                for tipo in pesos
            }
        planos[str(alvo)] = {
            "margem": margem,
            "cota_mlm": cota_mlm,
            "cota_causal": cota_causal,
            "janela": janela,
            "soma_mlm": sum(cota_mlm.values()),
            "soma_causal": sum(cota_causal.values()),
        }
    resumo["planos"] = planos

    # Planos UniMax de referência sobre tokens (sobre tipos agrupados, mitigando cauda ruidosa)
    tipos_agrup = resumo.get("tipos_agrupados") or tipos
    tok_mlm_agrup = {t: float(d["total_tokens_mlm"]) for t, d in tipos_agrup.items()}
    total_tok_mlm = sum(tok_mlm_agrup.values())
    resumo["planos_unimax_tokens_mlm"] = {
        "max_epocas": UNIMAX_MAX_EPOCAS_PADRAO,
        "orcamento_1x_corpus": alocar_unimax(tok_mlm_agrup, total_tok_mlm, UNIMAX_MAX_EPOCAS_PADRAO),
        "orcamento_2x_corpus": alocar_unimax(tok_mlm_agrup, total_tok_mlm * 2.0, UNIMAX_MAX_EPOCAS_PADRAO),
    }

    resumo["ordem_jsonl"] = "tipo_documento, temperatura_documento decrescente"
    resumo["planos_uso"] = "varredura_completa" if resumo.get("completo") else "sonda"


def faixa_de_densidade(posicao: int, total: int) -> str:
    if total <= 1:
        return "altissimo"
    fracao = posicao / total
    if fracao < 0.25:
        return "altissimo"
    if fracao < 0.5:
        return "alto"
    if fracao < 0.75:
        return "medio"
    return "baixo"


# ---------------------------------------------------------------------------
# Segurança de ambiente e varredura
# ---------------------------------------------------------------------------

def recusar_destino(saida: Path) -> None:
    texto = str(saida.resolve())
    if "dados_experimentos" in texto or texto.startswith("/datasets") or "/volume/sdb2" in texto:
        raise SystemExit(
            f"Destino proibido ({saida}). Grave em {DEPOSITO_DATASET_CREATOR} ou pasta temporária."
        )


def recusar_origem(origem: Path, limite: int, confirmar: bool, tem_lista_unicos: bool) -> None:
    texto = str(origem)
    mini = "dados_experimentos_mini" in texto or texto.startswith("/tmp")
    acervo = (not mini) and ("dados_experimentos" in texto or texto.startswith("/datasets"))
    if em_demiurgo() and acervo and (limite == 0 or limite > SONDA):
        raise SystemExit(
            "No Demiurgo use dados_experimentos_mini ou --limite até 20000. "
            "O passe integral sobre segmentados/json fica no servidor 192.168.15.15."
        )
    if limite < 0:
        raise SystemExit("--limite não pode ser negativo.")
    if limite == 0 and (acervo or tem_lista_unicos) and not mini and not confirmar:
        raise SystemExit("Passe --confirmar para perfilar o acervo/lista completa sem --limite.")
    if limite > SONDA and (em_demiurgo() or not confirmar):
        raise SystemExit("Acima de 20000 arquivos o passe pede --confirmar e o servidor de treino.")


def _varrer(origem: Path, limite: int, lista_unicos: list[str] | None = None):
    if not origem.is_dir():
        raise SystemExit(f"A origem é a pasta de JSON segmentado: {origem}")
    if lista_unicos is not None:
        alvos = lista_unicos[:limite] if limite else lista_unicos
        for nome in alvos:
            yield origem / nome
        return

    caminhos = [entrada for entrada in origem.iterdir() if entrada.is_file() and entrada.suffix == ".json"]
    if not caminhos:
        for filho in origem.iterdir():
            if filho.is_dir():
                caminhos.extend(
                    entrada for entrada in filho.iterdir() if entrada.is_file() and entrada.suffix == ".json"
                )
    caminhos.sort(key=lambda caminho: caminho.name)
    if limite:
        caminhos = caminhos[:limite]
    yield from caminhos


def medir_arquivo(
    caminho: Path,
    fertilidade_mlm: float = FATOR_FERTILIDADE_MLM,
    fertilidade_clm: float = FATOR_FERTILIDADE_CLM,
) -> tuple[dict[str, Any] | None, str]:
    try:
        registro = json.loads(caminho.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None, "ilegivel"
    if not isinstance(registro, dict):
        return None, "ilegivel"
    secoes = registro.get("secoes") or registro.get("textos") or {}
    if not isinstance(secoes, dict):
        secoes = {}
    txt_corpo = secoes.get("corpo") if isinstance(secoes.get("corpo"), str) else ""
    txt_cab = secoes.get("cabecalho") if isinstance(secoes.get("cabecalho"), str) else ""
    txt_ass = secoes.get("assinatura_rodape") if isinstance(secoes.get("assinatura_rodape"), str) else ""

    corpo = palavras_gt3(txt_corpo)
    cabecalho = palavras_gt3(txt_cab)
    assinatura = palavras_gt3(txt_ass)
    conjunto_corpo = set(corpo)
    borda = (set(cabecalho) | set(assinatura)) - conjunto_corpo

    contagem = PESO_CORPO * len(corpo) + PESO_BORDA * len(cabecalho) + PESO_BORDA * len(assinatura)
    unicas = PESO_CORPO * len(conjunto_corpo) + PESO_BORDA * len(borda)

    palavras_corpo = len(txt_corpo.split())
    palavras_cab = len(txt_cab.split())
    palavras_ass = len(txt_ass.split())
    palavras_totais = palavras_corpo + palavras_cab + palavras_ass

    tokens_mlm = round(palavras_totais * fertilidade_mlm, 1)
    tokens_clm = round(palavras_totais * fertilidade_clm, 1)

    bruto = registro.get("tipo_documento")
    if isinstance(bruto, str) and bruto.strip():
        tipo = bruto.strip()
    else:
        tipo = tipo_canonico(caminho.stem)

    return {
        "nome_do_arquivo": caminho.name,
        "processo_id": extrair_processo_id(caminho.name),
        "tipo_documento": tipo,
        "palavras_gt3": contagem,
        "unicas_gt3": unicas,
        "conjunto_corpo": conjunto_corpo,
        "borda": borda,
        "tokens_estimados": tokens_mlm,
        "tokens_estimados_mlm": tokens_mlm,
        "tokens_estimados_clm": tokens_clm,
        "palavras_totais": palavras_totais,
        "palavras_corpo": palavras_corpo,
        "palavras_cabecalho": palavras_cab,
        "palavras_assinatura": palavras_ass,
        "elegivel_so_corpo": palavras_corpo >= CORPO_MINIMO_TAPT,
    }, "ok"


def _agregar_tipos_agrupados(classes: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Consolida classes de cauda ruidosa em `_outros_cauda_longa` para receitas inter-classe."""
    buckets: dict[str, dict[str, Any]] = {}
    for c in classes:
        destino = "_outros_cauda_longa" if c["eh_cauda_ruidosa"] else c["tipo"]
        if destino not in buckets:
            buckets[destino] = {
                "tipo": destino,
                "n_medido": 0,
                "n_usado": 0,
                "n_processos_unicos": 0,
                "total_palavras_gt3": 0.0,
                "unicas_gt3": 0.0,
                "total_tokens_mlm": 0.0,
                "total_tokens_clm": 0.0,
                "total_janelas_mlm": 0,
                "total_janelas_clm1": 0,
                "total_janelas_clm2": 0,
                "n_elegiveis_so_corpo": 0,
                "n_spillover_mlm_menor_3pct": 0,
                "mediana_palavras_gt3": c["mediana_palavras_gt3"],
                "classes_originais_agrupadas": 0,
            }
        b = buckets[destino]
        b["n_medido"] += c["n_medido"]
        b["n_usado"] += c["n_usado"]
        b["n_processos_unicos"] += c["n_processos_unicos"]
        b["total_palavras_gt3"] += c["total_palavras_gt3"]
        b["unicas_gt3"] += c["unicas_gt3"]
        b["total_tokens_mlm"] += c["total_tokens_mlm"]
        b["total_tokens_clm"] += c["total_tokens_clm"]
        b["total_janelas_mlm"] += c["total_janelas_mlm"]
        b["total_janelas_clm1"] += c["total_janelas_clm1"]
        b["total_janelas_clm2"] += c["total_janelas_clm2"]
        b["n_elegiveis_so_corpo"] += c["n_elegiveis_so_corpo"]
        b["n_spillover_mlm_menor_3pct"] += c["n_spillover_mlm_menor_3pct"]
        b["classes_originais_agrupadas"] += 1

    lista = [buckets[k] for k in sorted(buckets)]
    probabilidades_de_classe(lista)
    anexar_pesos_interclasse_tokens(lista)
    return {c["tipo"]: {k: v for k, v in c.items() if k != "tipo"} for c in lista}


def montar(
    origem: Path,
    frequencia: dict[str, int],
    limite: int,
    alfa: float,
    beta: float,
    gama: float,
    lista_unicos: list[str] | None = None,
    fertilidade_mlm: float = FATOR_FERTILIDADE_MLM,
    fertilidade_clm: float = FATOR_FERTILIDADE_CLM,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    t0 = time.time()
    grupos: dict[str, dict[str, Any]] = defaultdict(
        lambda: {
            "docs": [],
            "conjunto_corpo": set(),
            "borda": set(),
            "processos": set(),
            "soma_palavras": 0.0,
            "soma_unicas": 0.0,
        }
    )
    ilegiveis = 0
    for caminho in _varrer(origem, limite, lista_unicos=lista_unicos):
        medido, _estado = medir_arquivo(
            caminho,
            fertilidade_mlm=fertilidade_mlm,
            fertilidade_clm=fertilidade_clm,
        )
        if medido is None:
            ilegiveis += 1
            continue
        grupo = grupos[medido["tipo_documento"]]
        grupo["docs"].append(medido)
        grupo["conjunto_corpo"].update(medido["conjunto_corpo"])
        grupo["borda"].update(medido["borda"])
        grupo["processos"].add(medido["processo_id"])
        grupo["soma_palavras"] += medido["palavras_gt3"]
        grupo["soma_unicas"] += medido["unicas_gt3"]
        medido.pop("conjunto_corpo")
        medido.pop("borda")

    classes: list[dict[str, Any]] = []
    for tipo in sorted(grupos):
        grupo = grupos[tipo]
        docs = grupo["docs"]
        n_medido = len(docs)
        comprimentos = sorted(doc["palavras_gt3"] for doc in docs)
        toks_mlm = sorted(doc["tokens_estimados_mlm"] for doc in docs)
        unicas_classe = len(grupo["conjunto_corpo"]) + PESO_BORDA * len(
            grupo["borda"] - grupo["conjunto_corpo"]
        )
        n_usado = frequencia[tipo] if tipo in frequencia else n_medido
        eh_cauda = cauda_ruidosa(tipo, n_medido)

        classes.append(
            {
                "tipo": tipo,
                "eh_cauda_ruidosa": eh_cauda,
                "tipo_documento_agrupado": "_outros_cauda_longa" if eh_cauda else tipo,
                "n_frequencia": frequencia.get(tipo),
                "n_medido": n_medido,
                "n_usado": n_usado,
                "n_processos_unicos": len(grupo["processos"]),
                "total_palavras_gt3": round(grupo["soma_palavras"], 2),
                "unicas_gt3": round(unicas_classe, 2),
                "media_palavras_gt3": round(grupo["soma_palavras"] / n_medido, 4),
                "media_unicas_gt3": round(grupo["soma_unicas"] / n_medido, 4),
                "mediana_palavras_gt3": round(percentil(comprimentos, 0.5), 4),
                "total_tokens_mlm": round(sum(toks_mlm), 1),
                "total_tokens_clm": round(sum(doc["tokens_estimados_clm"] for doc in docs), 1),
                "mediana_tokens_mlm": round(percentil(toks_mlm, 0.5), 1),
                "p90_tokens_mlm": round(percentil(toks_mlm, 0.9), 1),
                "total_janelas_mlm": 0,
                "total_janelas_clm1": 0,
                "total_janelas_clm2": 0,
                "n_elegiveis_so_corpo": sum(1 for d in docs if d["elegivel_so_corpo"]),
                "n_spillover_mlm_menor_3pct": 0,
                "docs": docs,
            }
        )

    probabilidades_de_classe(classes, alfa, beta, gama)
    anexar_pesos_interclasse_tokens(classes)

    linhas: list[dict[str, Any]] = []
    for classe in classes:
        docs = classe.pop("docs")
        contagens = [doc["palavras_gt3"] for doc in docs]
        unicas_lista = [doc["unicas_gt3"] for doc in docs]

        temperaturas, pesos = pesos_intra_classe(
            contagens, unicas_lista, classe["mediana_palavras_gt3"]
        )
        guirauds, pesos_g = pesos_intra_guiraud(contagens, unicas_lista)

        ordem = sorted(
            range(len(docs)),
            key=lambda indice: (-temperaturas[indice], docs[indice]["nome_do_arquivo"]),
        )

        jan_mlm_total = 0
        jan_c1_total = 0
        jan_c2_total = 0
        spill_mlm_count = 0

        for posto, indice in enumerate(ordem):
            doc = docs[indice]
            det_bert = calcular_janelas_detalhado(
                doc["tokens_estimados_mlm"], TAM_JAN_BERT, TAM_STRIDE_MLM
            )
            det_ctx1 = calcular_janelas_detalhado(
                doc["tokens_estimados_clm"], TAM_J_CONTEXTO1, TAM_STRIDE_CLM1
            )
            det_ctx2 = calcular_janelas_detalhado(
                doc["tokens_estimados_clm"], TAM_J_CONTEXTO2, TAM_STRIDE_CLM2
            )

            jan_mlm_total += det_bert["num_janelas"]
            jan_c1_total += det_ctx1["num_janelas"]
            jan_c2_total += det_ctx2["num_janelas"]
            if det_bert["spillover_menor_limiar"]:
                spill_mlm_count += 1

            ttr_local = doc["unicas_gt3"] / (doc["palavras_gt3"] + EPS)
            razao_conteudo = doc["palavras_gt3"] / max(1.0, float(doc["palavras_totais"]))

            linhas.append(
                {
                    # Campos originais preservados integralmente (retrocompatibilidade)
                    "nome_do_arquivo": doc["nome_do_arquivo"],
                    "tipo_documento": doc["tipo_documento"],
                    "temperatura_classe": classe["temperatura"],
                    "temperatura_documento": temperaturas[indice],
                    "classe_densidade": faixa_de_densidade(posto, len(docs)),
                    "peso_intra": pesos[indice],
                    "palavras_gt3": doc["palavras_gt3"],
                    "unicas_gt3": doc["unicas_gt3"],
                    "tokens_estimados": doc["tokens_estimados"],
                    "numero_janelas_deslizantes": det_bert["num_janelas"],
                    "preenchimento_janela_deslizante": det_bert["preenchimento"],
                    "numero_janelas_contexto1": det_ctx1["num_janelas"],
                    "numero_janelas_contexto2": det_ctx2["num_janelas"],
                    "preenchimento_janelas_contexto1": det_ctx1["preenchimento"],
                    "preenchimento_janelas_contexto2": det_ctx2["preenchimento"],
                    "palavras_totais": doc["palavras_totais"],
                    "fatores": {
                        "mlm": det_bert["tier"],
                        "causal1": det_ctx1["tier"],
                        "causal2": det_ctx2["tier"],
                        "margem": FATORES_MARGEM,
                    },
                    # Campos aditivos para receitas modernas (DAPT/TAPT, XLM-R, UniMax, Curriculum, Packing)
                    "processo_id": doc["processo_id"],
                    "tipo_documento_agrupado": classe["tipo_documento_agrupado"],
                    "palavras_corpo": doc["palavras_corpo"],
                    "palavras_cabecalho": doc["palavras_cabecalho"],
                    "palavras_assinatura": doc["palavras_assinatura"],
                    "elegivel_so_corpo": doc["elegivel_so_corpo"],
                    "ttr_local": round(ttr_local, 6),
                    "guiraud_doc": round(guirauds[indice], 6),
                    "razao_conteudo_gt3": round(razao_conteudo, 6),
                    "peso_intra_guiraud": pesos_g[indice],
                    "tokens_estimados_mlm": doc["tokens_estimados_mlm"],
                    "tokens_estimados_clm": doc["tokens_estimados_clm"],
                    "preenchimento_ultima_janela_mlm": det_bert["preenchimento_ultima_janela"],
                    "spillover_ratio_mlm": det_bert["spillover_ratio"],
                    "spillover_mlm_menor_3pct": det_bert["spillover_menor_limiar"],
                    "preenchimento_ultima_janela_clm1": det_ctx1["preenchimento_ultima_janela"],
                    "spillover_clm1_menor_3pct": det_ctx1["spillover_menor_limiar"],
                    "preenchimento_ultima_janela_clm2": det_ctx2["preenchimento_ultima_janela"],
                    "spillover_clm2_menor_3pct": det_ctx2["spillover_menor_limiar"],
                    "bucket_mlm_64": bucket_comprimento(doc["tokens_estimados_mlm"], 64),
                    "bucket_mlm_128": bucket_comprimento(doc["tokens_estimados_mlm"], 128),
                    "bucket_clm1_512": bucket_comprimento(doc["tokens_estimados_clm"], 512),
                    "bucket_clm2_1024": bucket_comprimento(doc["tokens_estimados_clm"], 1024),
                }
            )

        classe["total_janelas_mlm"] = jan_mlm_total
        classe["total_janelas_clm1"] = jan_c1_total
        classe["total_janelas_clm2"] = jan_c2_total
        classe["n_spillover_mlm_menor_3pct"] = spill_mlm_count

    # Curriculum Learning global (rank-normalizado no corpus inteiro)
    anexar_curriculum_global(linhas)

    tipos_agrupados = _agregar_tipos_agrupados(classes)
    processos_globais = len({linha["processo_id"] for linha in linhas})

    resumo: dict[str, Any] = {
        "criado_em": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "schema_versao": "2.0",
        "pos_deduplicacao": lista_unicos is not None,
        "alfa": alfa,
        "beta": beta,
        "gama": gama,
        "fertilidade_mlm": fertilidade_mlm,
        "fertilidade_clm": fertilidade_clm,
        "min_spillover_ratio": MIN_SPILLOVER_RATIO,
        "min_spillover_tokens": MIN_SPILLOVER_TOKENS,
        "pesos_secao": {"corpo": PESO_CORPO, "cabecalho": PESO_BORDA, "assinatura_rodape": PESO_BORDA},
        "min_letras": 4,
        "frequencia": "",
        "n_lidos": sum(classe["n_medido"] for classe in classes),
        "n_processos_unicos": processos_globais,
        "n_ilegivel": ilegiveis,
        "n_tipos": len(classes),
        "n_tipos_agrupados": len(tipos_agrupados),
        "total_tokens_mlm": round(sum(c["total_tokens_mlm"] for c in classes), 1),
        "total_tokens_clm": round(sum(c["total_tokens_clm"] for c in classes), 1),
        "total_janelas_mlm": sum(c["total_janelas_mlm"] for c in classes),
        "total_janelas_clm1": sum(c["total_janelas_clm1"] for c in classes),
        "total_janelas_clm2": sum(c["total_janelas_clm2"] for c in classes),
        "tempo_execucao_segundos": round(time.time() - t0, 2),
        "ausentes_na_varredura": sorted(set(frequencia) - {classe["tipo"] for classe in classes}),
        "tipos": {
            classe["tipo"]: {chave: valor for chave, valor in classe.items() if chave != "tipo"}
            for classe in classes
        },
        "tipos_agrupados": tipos_agrupados,
    }
    resumo["completo"] = limite == 0
    anexar_planos(resumo)
    return linhas, resumo


def destino_de(saida: Path, limite: int) -> Path:
    if limite:
        return saida / f"sonda_{limite}"
    return saida


def gravar_saida(
    pasta: Path,
    linhas: list[dict[str, Any]],
    resumo: dict[str, Any],
    origem: Path,
    limite: int,
    lista_unicos_path: Path | None = None,
) -> dict[str, Any]:
    pasta.mkdir(parents=True, exist_ok=True)
    arquivo = pasta / "profiling_corpus.jsonl"
    gravar_jsonl_atomico(arquivo, linhas)

    resumo["origem"] = str(origem)
    resumo["arquivo"] = str(arquivo)
    resumo["limite"] = limite
    resumo["completo"] = limite == 0
    resumo["planos_uso"] = "varredura_completa" if limite == 0 else "sonda"
    if lista_unicos_path is not None:
        resumo["lista_unicos"] = str(lista_unicos_path)
        resumo["lista_unicos_sha256"] = sha256_arquivo(lista_unicos_path)

    classes = pasta / "perfil_classes.json"
    gravar_json_atomico(classes, resumo, indent=2)
    return {
        "arquivo": str(arquivo),
        "classes": str(classes),
        "n_lidos": resumo["n_lidos"],
        "n_processos_unicos": resumo["n_processos_unicos"],
        "n_tipos": resumo["n_tipos"],
        "n_tipos_agrupados": resumo["n_tipos_agrupados"],
        "total_tokens_mlm": resumo["total_tokens_mlm"],
        "total_tokens_clm": resumo["total_tokens_clm"],
    }


def registrar(
    pasta: Path,
    resumo: dict[str, Any],
    alfa: float,
    beta: float,
    gama: float,
    pos_deduplicacao: bool,
) -> None:
    if pos_deduplicacao:
        return
    if pasta.resolve() != DEPOSITO.resolve() or not resumo.get("completo"):
        return
    gravar(
        pasta,
        {
            "id": "BC-16",
            "nome": "profiling do corpus antes do DAPT",
            "metricas": {
                "arquivos_perfilados": resumo["n_lidos"],
                "tipos_perfilados": resumo["n_tipos"],
            },
            "alfa": alfa,
            "beta": beta,
            "gama": gama,
        },
    )


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(
        description=(
            "Profiling canônico do corpus (pós-deduplicação ou bruto) para receitas de "
            "DAPT, TAPT, XLM/XLM-R, UniMax, Curriculum Learning e Packing."
        )
    )
    parser.add_argument("--origem", type=Path, default=ORIGEM_ACERVO)
    parser.add_argument(
        "--lista-unicos",
        type=Path,
        default=None,
        help="Lista plana de nomes deduplicados (ex.: arquivos_unicos_permutados.txt).",
    )
    parser.add_argument(
        "--saida",
        type=Path,
        default=None,
        help=(
            "Pasta de saída (padrão: dataset_creator/corpus_dapt com --lista-unicos; "
            "adaptacao/corpus_dapt no modo legado)."
        ),
    )
    parser.add_argument(
        "--frequencia",
        type=Path,
        default=None,
        help="resumo_distribuicao.json (ignorado automaticamente quando --lista-unicos é usado).",
    )
    parser.add_argument("--limite", type=int, default=0)
    parser.add_argument("--confirmar", action="store_true")
    parser.add_argument("--alfa", type=float, default=ALFA)
    parser.add_argument("--beta", type=float, default=BETA)
    parser.add_argument("--gama", type=float, default=GAMA)
    parser.add_argument("--fertilidade-mlm", type=float, default=FATOR_FERTILIDADE_MLM)
    parser.add_argument("--fertilidade-clm", type=float, default=FATOR_FERTILIDADE_CLM)
    args = parser.parse_args()

    pos_dedup = args.lista_unicos is not None
    saida = args.saida if args.saida is not None else (
        DEPOSITO_DATASET_CREATOR if pos_dedup else DEPOSITO
    )
    recusar_destino(saida)
    recusar_origem(args.origem, args.limite, args.confirmar, tem_lista_unicos=pos_dedup)

    lista_unicos = carregar_lista_unicos(args.lista_unicos) if pos_dedup else None

    # No modo pós-deduplicação, NÃO usa resumo_distribuicao.json pré-deduplicado
    freq_path = args.frequencia if args.frequencia is not None else (None if pos_dedup else FREQUENCIA)
    frequencia = ler_frequencia(freq_path)

    linhas, resumo = montar(
        origem=args.origem,
        frequencia=frequencia,
        limite=args.limite,
        alfa=args.alfa,
        beta=args.beta,
        gama=args.gama,
        lista_unicos=lista_unicos,
        fertilidade_mlm=args.fertilidade_mlm,
        fertilidade_clm=args.fertilidade_clm,
    )
    resumo["frequencia"] = str(freq_path) if frequencia and freq_path is not None else ""
    pasta = destino_de(saida, args.limite)
    aviso = gravar_saida(
        pasta=pasta,
        linhas=linhas,
        resumo=resumo,
        origem=args.origem,
        limite=args.limite,
        lista_unicos_path=args.lista_unicos,
    )
    registrar(pasta, resumo, args.alfa, args.beta, args.gama, pos_deduplicacao=pos_dedup)
    print(json.dumps(aviso, ensure_ascii=False))


if __name__ == "__main__":
    main()
