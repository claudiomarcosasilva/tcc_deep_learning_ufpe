#!/usr/bin/env python3
"""Motor compartilhado de receitas, estratificação em buckets e sharding binário/Arrow.

Consome o cache canônico de profiling (`protocolo.json`, `profiling_corpus.jsonl`,
`perfil_classes.json` e `bert_profiling.json` / `qwen_causal1_profiling.json` /
`qwen_causal2_profiling.json`), seleciona e estratifica documentos com garantia de
zero data leakage por `processo_id`, organiza os buckets por receita (Curriculum,
Anti-Curriculum, Stratified Batching, Diversidade Informacional ou Mista Adaptativa),
materializa os textos sob demanda a partir dos JSONs segmentados (DAPT canônico ou
TAPT 70/15/15), empacota janelas respeitando tolerância de sobra e spillover, e grava
buckets numerados em formato binário `np.memmap` (`.bin` + `.len` + `.meta.json`) e/ou
PyArrow IPC (`.arrow`) prontos para o `dataset_loader` posterior.

Base teórica:
  - Gururangan et al. (ACL 2020 — DAPT vs. TAPT)
  - Lample & Conneau (NeurIPS 2019 — XLM) e Conneau et al. (ACL 2020 — XLM-R)
  - Chung et al. (2023 — UniMax) e Muennighoff et al. (NeurIPS 2023 — teto <= 4 épocas)
  - Guiraud (1954 — Root TTR) e Heaps (1978)
  - Bengio et al. (ICML 2009 — Curriculum / Anti-Curriculum Learning)
  - Lan et al. (2019 — ALBERT SOP: ordem canônica no DAPT vs. permutação no TAPT)
  - Liu et al. (2019 — RoBERTa: Dynamic Masking, doc-sentences vs. full-sentences)
  - Krell et al. (2021 — Sequence Packing) e Portes et al. (NeurIPS 2023 — MosaicBERT)
"""

from __future__ import annotations

import argparse
import array
import hashlib
import heapq
import json
import math
import os
import random
import sys
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Iterator, Sequence

import numpy as np

_AQUI = Path(__file__).resolve().parent
_BASE_COMUM = _AQUI.parent
if str(_BASE_COMUM) not in sys.path:
    sys.path.insert(1, str(_BASE_COMUM))

from protocolo import REPO, em_demiurgo  # noqa: E402


def _hosts():
    import sys

    raiz = str(REPO / "scripts_experimentos")
    if raiz not in sys.path:
        sys.path.insert(0, raiz)
    from _comum.hosts import acervo, deposito, deposito_workspace

    return acervo, deposito, deposito_workspace


def profiling_dedup_padrao() -> Path:
    _, deposito, _ = _hosts()
    return deposito("m3_dapt", "adaptacao", "corpus_dapt", "corpus_deduplicado")


ORIGEM_MINI_PADRAO = REPO / "dados_experimentos_mini" / "segmentados" / "json"

LIMITE_SONDA = 20_000
ASSINATURA_CHEIA = 15
PENALIDADE_ASSINATURA = 0.05
CORPO_MINIMO_TAPT = 30
MARCADORES_PROIBIDOS = ("[CABECALHO]", "[CORPO]", "[ASSINATURA_RODAPE]")

ESTRATEGIAS_BALANCEAMENTO = (
    "adaptativa",
    "xlm_temp",
    "unimax_cap",
    "guiraud_perfil",
    "round_robin",
)
MODOS_ORGANIZACAO = (
    "mista_adaptativa",
    "curriculum_easy_to_hard",
    "anti_curriculum_hard_to_easy",
    "stratified_batching",
    "diversidade_informacional",
)
MODOS_AGRUPAMENTO = ("estratificados", "por_classe", "por_dificuldade")
MODOS_PACKING = ("hibrido_equilibrado", "doc_sentences", "full_sentences", "best_fit")
FORMATOS_SAIDA = ("bin", "arrow", "ambos")
DTYPES_BIN = ("auto", "uint16", "int32")
# Bengio et al., 2009: o warmup é ordem interna. Não altera a cota do bucket.
FRACAO_WARMUP_MISTA = 0.15
# Krell et al., 2021: cada janela guarda até este número de blocos sem atenção cruzada.
MAX_SPANS_POR_JANELA = 24


@dataclass(frozen=True)
class ConfigArquitetura:
    """Parâmetros específicos de cada processador (BERT MLM, Qwen CLM, Causal genérico)."""

    nome: str  # bert_mlm | qwen_clm | causal_generico
    titulo: str
    eh_mlm: bool
    max_length_padrao: int
    stride_padrao: int
    tolerancia_sobra_padrao: float
    tolerancia_spillover_padrao: float
    campo_tokens_perfil: str  # tokens_estimados_mlm | tokens_estimados_clm
    adicionar_bos_padrao: bool = False


# ---------------------------------------------------------------------------
# Utilitários atômicos, segurança de ambiente e carregamento do profiling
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


def gravar_jsonl_atomico(caminho: Path, registros: Iterable[dict[str, Any]]) -> int:
    caminho.parent.mkdir(parents=True, exist_ok=True)
    tmp = caminho.with_name(f".{caminho.name}.{os.getpid()}.tmp")
    total = 0
    try:
        with tmp.open("w", encoding="utf-8") as handle:
            for item in registros:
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


def resolver_origem_jsons(origem: Path) -> Path:
    """Usa diretamente a pasta de JSONs informada em `--origem`."""
    if origem.is_dir():
        return origem
    raise FileNotFoundError(f"Diretório de JSONs não encontrado: {origem}")


def selecionar_arquivo_perfil_arquitetura(
    pasta_profiling: Path,
    cfg: ConfigArquitetura,
    max_length: int,
) -> Path | None:
    if cfg.eh_mlm:
        cand = pasta_profiling / "bert_profiling.json"
        return cand if cand.is_file() else None
    # Para Qwen / Causal escolhe causal2 quando max_length > 8192, senão causal1
    preferido = (
        pasta_profiling / "qwen_causal2_profiling.json"
        if max_length > 8192
        else pasta_profiling / "qwen_causal1_profiling.json"
    )
    if preferido.is_file():
        return preferido
    alternativo = pasta_profiling / "qwen_causal1_profiling.json"
    return alternativo if alternativo.is_file() else None


def validar_ambiente_e_destino(
    pasta_profiling: Path,
    origem_jsons: Path,
    saida: Path,
    num_documentos: int,
    usar_mini: bool,
    confirmar: bool,
) -> bool:
    """Impede gravação em caminhos proibidos e protege o Demiurgo contra passes de 1M docs."""
    texto_saida = str(saida.resolve())
    for proibido in ("dados_experimentos", "/datasets", "/volume/sdb2"):
        if proibido in texto_saida:
            raise SystemExit(
                f"Destino proibido ({saida}). Grave em $TCC_DEPOSITO/<fase>/<experimento> ou pasta de cache permitida."
            )

    eh_mini_origem = "dados_experimentos_mini" in str(origem_jsons) or str(origem_jsons).startswith("/tmp")
    eh_sonda = usar_mini or eh_mini_origem or (0 < num_documentos <= LIMITE_SONDA)

    if em_demiurgo():
        if not eh_mini_origem and (num_documentos == 0 or num_documentos > LIMITE_SONDA):
            if "dados_experimentos" in str(origem_jsons) or str(origem_jsons).startswith("/datasets"):
                raise SystemExit(
                    "No Demiurgo-dev use --usar-mini ou --num-documentos <= 20000. "
                    "O pré-processamento do corpus integral fica no Neuron (192.168.15.15)."
                )

    if not eh_sonda and not confirmar:
        raise SystemExit(
            "Receita acima de 20.000 documentos (ou integral=0) exige --confirmar."
        )
    if not pasta_profiling.is_dir():
        raise FileNotFoundError(f"Pasta de profiling não encontrada: {pasta_profiling}")
    return eh_sonda


def carregar_contexto_profiling(
    pasta_profiling: Path,
    cfg: ConfigArquitetura,
    max_length: int,
    usar_mini: bool = False,
) -> dict[str, Any]:
    """Lê protocolo.json, perfil_classes.json, *_profiling.json e localiza o JSONL."""
    arq_jsonl = (
        pasta_profiling / "profiling_corpus_mini.jsonl"
        if usar_mini
        else pasta_profiling / "profiling_corpus.jsonl"
    )
    if not arq_jsonl.is_file():
        raise FileNotFoundError(f"Profiling JSONL não encontrado: {arq_jsonl}")

    arq_protocolo = pasta_profiling / "protocolo.json"
    protocolo = (
        json.loads(arq_protocolo.read_text(encoding="utf-8"))
        if arq_protocolo.is_file()
        else {}
    )

    arq_classes = pasta_profiling / "perfil_classes.json"
    perfil_classes = (
        json.loads(arq_classes.read_text(encoding="utf-8"))
        if arq_classes.is_file()
        else {}
    )

    arq_arch = selecionar_arquivo_perfil_arquitetura(pasta_profiling, cfg, max_length)
    perfil_arch = (
        json.loads(arq_arch.read_text(encoding="utf-8"))
        if arq_arch is not None and arq_arch.is_file()
        else {}
    )

    return {
        "arquivo_jsonl": arq_jsonl,
        "arquivo_protocolo": arq_protocolo if arq_protocolo.is_file() else None,
        "arquivo_perfil_classes": arq_classes if arq_classes.is_file() else None,
        "arquivo_perfil_arquitetura": arq_arch,
        "protocolo": protocolo,
        "perfil_classes": perfil_classes,
        "perfil_arquitetura": perfil_arch,
    }


def carregar_tokenizador(caminho_ou_id: str, trust_remote_code: bool = False) -> Any:
    try:
        from transformers import AutoTokenizer
    except ImportError as exc:
        raise SystemExit(
            "Pacote `transformers` não instalado neste ambiente Python. "
            "Ative o venv do projeto ou execute no servidor Neuron (192.168.15.15)."
        ) from exc

    tok = AutoTokenizer.from_pretrained(
        caminho_ou_id,
        use_fast=True,
        trust_remote_code=trust_remote_code,
    )
    return tok


# ---------------------------------------------------------------------------
# Estágio 1: Leitura enxuta do profiling e split treino/val zero-leakage
# ---------------------------------------------------------------------------

def _processo_de(reg: dict[str, Any]) -> str:
    pid = reg.get("processo_id")
    if isinstance(pid, str) and pid.strip():
        return pid.strip()
    nome = str(reg.get("nome_do_arquivo", ""))
    digitos = []
    for ch in nome:
        if ch.isdigit():
            digitos.append(ch)
            if len(digitos) == 20:
                return "".join(digitos)
        else:
            break
    return Path(nome).stem


def _chave_classe_de(reg: dict[str, Any], usar_agrupado: bool) -> str:
    if usar_agrupado and reg.get("tipo_documento_agrupado"):
        return str(reg["tipo_documento_agrupado"])
    return str(reg.get("tipo_documento") or "__sem_classe")


def ler_registros_profiling(
    arquivo_jsonl: Path,
    cfg: ConfigArquitetura,
    usar_classe_agrupada: bool = True,
) -> list[dict[str, Any]]:
    """Lê profiling_corpus.jsonl mantendo apenas campos essenciais em memória."""
    registros: list[dict[str, Any]] = []
    campo_tok = cfg.campo_tokens_perfil
    with arquivo_jsonl.open("r", encoding="utf-8") as handle:
        for linha in handle:
            s = linha.strip()
            if not s:
                continue
            reg = json.loads(s)
            nome = reg.get("nome_do_arquivo")
            if not nome:
                continue
            tokens_est = float(reg.get(campo_tok, reg.get("tokens_estimados", 0.0)) or 0.0)
            guiraud = float(reg.get("guiraud_doc", 0.0) or 0.0)
            if guiraud <= 0.0:
                pg3 = float(reg.get("palavras_gt3", 0.0) or 0.0)
                ug3 = float(reg.get("unicas_gt3", 0.0) or 0.0)
                guiraud = ug3 / math.sqrt(pg3 + 1e-6) if pg3 > 0 else 0.0
            score_dif = reg.get("score_dificuldade")
            if score_dif is None:
                score_dif = min(1.0, math.log1p(max(0.0, tokens_est)) / 10.0)

            registros.append(
                {
                    "nome_do_arquivo": str(nome),
                    "processo_id": _processo_de(reg),
                    "tipo_documento": str(reg.get("tipo_documento") or "__sem_classe"),
                    "classe_efetiva": _chave_classe_de(reg, usar_classe_agrupada),
                    "temperatura_classe": float(reg.get("temperatura_classe", 0.0) or 0.0),
                    "temperatura_documento": float(reg.get("temperatura_documento", 0.0) or 0.0),
                    "classe_densidade": str(reg.get("classe_densidade") or "baixo"),
                    "peso_intra": float(reg.get("peso_intra", 1.0) or 0.0),
                    "peso_intra_guiraud": float(
                        reg.get("peso_intra_guiraud", reg.get("peso_intra", 1.0)) or 0.0
                    ),
                    "palavras_gt3": float(reg.get("palavras_gt3", 0.0) or 0.0),
                    "unicas_gt3": float(reg.get("unicas_gt3", 0.0) or 0.0),
                    "palavras_totais": int(reg.get("palavras_totais", 0) or 0),
                    "palavras_corpo": int(reg.get("palavras_corpo", 0) or 0),
                    "elegivel_so_corpo": bool(reg.get("elegivel_so_corpo", True)),
                    "tokens_est": tokens_est,
                    "guiraud_doc": guiraud,
                    "score_dificuldade": float(score_dif),
                    "faixa_curriculum": str(reg.get("faixa_curriculum") or "intermediario"),
                    "tier": int(
                        (reg.get("fatores") or {}).get(
                            "mlm" if cfg.eh_mlm else "causal1", 1
                        )
                    ),
                }
            )
    return registros


def dividir_treino_validacao_por_processo(
    registros: list[dict[str, Any]],
    val_ratio: float,
    seed: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Separa treino e validação por `processo_id`, com uma âncora de treino por classe.

    A âncora é o processo com mais peças da classe. Ela não entra na validação.
    Assim o DAPT vê todo tipo documental, e nenhum processo aparece nos dois lados.
    """
    info = {
        "processos_ancora_treino": 0,
        "classes_com_ancora_no_treino": 0,
    }
    if val_ratio <= 0.0 or len(registros) < 2:
        return list(registros), [], info

    por_processo: dict[str, list[dict[str, Any]]] = defaultdict(list)
    contagem: dict[str, Counter[str]] = defaultdict(Counter)
    for r in registros:
        por_processo[r["processo_id"]].append(r)
        contagem[r["classe_efetiva"]][r["processo_id"]] += 1

    processos = sorted(por_processo.keys())
    if len(processos) < 2:
        return list(registros), [], info

    ancoras: set[str] = set()
    for cont in contagem.values():
        escolhido = sorted(cont.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
        ancoras.add(escolhido)

    elegiveis = [p for p in processos if p not in ancoras]
    rng = random.Random(seed)
    rng.shuffle(elegiveis)
    n_val_proc = int(round(len(processos) * val_ratio)) if elegiveis else 0
    if elegiveis and val_ratio > 0.0:
        n_val_proc = max(1, n_val_proc)
    if n_val_proc >= len(processos):
        n_val_proc = len(processos) - 1
    n_val_proc = min(n_val_proc, len(elegiveis))

    val_set = set(elegiveis[:n_val_proc])
    treino: list[dict[str, Any]] = []
    validacao: list[dict[str, Any]] = []
    for r in registros:
        if r["processo_id"] in val_set:
            validacao.append(r)
        else:
            treino.append(r)
    info = {
        "processos_ancora_treino": len(ancoras),
        "classes_com_ancora_no_treino": len(contagem),
        "processos_elegiveis_validacao": len(elegiveis),
        "processos_validacao": n_val_proc,
    }
    return treino, validacao, info


# ---------------------------------------------------------------------------
# Estágio 2: Balanceamento Inter-classe e Intra-classe (Receita)
# ---------------------------------------------------------------------------

def _distribuir_com_tetos(
    pesos: dict[str, float],
    total: int,
    tetos: dict[str, int],
    garantir_piso_um: bool,
) -> dict[str, int]:
    elegiveis = {c: max(0.0, float(w)) for c, w in pesos.items() if tetos.get(c, 0) > 0}
    if not elegiveis or total <= 0:
        return {}
    piso = 1 if (garantir_piso_um and total >= len(elegiveis)) else 0
    base = {c: min(tetos[c], piso) for c in elegiveis}
    falta = total - sum(base.values())
    if falta <= 0:
        return base

    folga = {c: tetos[c] - base[c] for c in elegiveis}
    soma_pesos = sum(elegiveis[c] for c in elegiveis if folga[c] > 0)
    if soma_pesos <= 0:
        bruto = {c: (falta / max(1, sum(1 for k in elegiveis if folga[k] > 0))) if folga[c] > 0 else 0.0 for c in elegiveis}
    else:
        bruto = {c: (falta * elegiveis[c] / soma_pesos) if folga[c] > 0 else 0.0 for c in elegiveis}

    extra = {c: min(folga[c], int(bruto[c])) for c in elegiveis}
    restante = falta - sum(extra.values())
    ordem = sorted(
        elegiveis.keys(),
        key=lambda c: (bruto[c] - int(bruto[c]), elegiveis[c], c),
        reverse=True,
    )
    while restante > 0:
        avancou = False
        for c in ordem:
            if extra[c] >= folga[c]:
                continue
            extra[c] += 1
            restante -= 1
            avancou = True
            if restante == 0:
                break
        if not avancou:
            break

    return {c: base[c] + extra[c] for c in elegiveis}


def _calcular_pesos_interclasse(
    por_classe: dict[str, list[dict[str, Any]]],
    estrategia: str,
    alpha: float,
    max_epocas: float,
    perfil_classes: dict[str, Any],
    cfg: ConfigArquitetura,
) -> dict[str, float]:
    """Calcula a distribuição alvo entre classes segundo a receita escolhida."""
    tokens_por_classe = {
        c: max(1.0, sum(d["tokens_est"] for d in docs))
        for c, docs in por_classe.items()
    }
    soma_tok = sum(tokens_por_classe.values())

    if estrategia == "round_robin":
        return {c: 1.0 for c in por_classe}

    if estrategia == "guiraud_perfil":
        mapa_perfil = perfil_classes.get("tipos_agrupados") or perfil_classes.get("tipos") or {}
        pesos = {}
        for c, docs in por_classe.items():
            info = mapa_perfil.get(c)
            if info and float(info.get("temperatura", 0.0)) > 0:
                pesos[c] = float(info["temperatura"])
            else:
                pesos[c] = float(len(docs)) ** 0.5
        return pesos

    if estrategia == "xlm_temp":
        return {
            c: (tok / soma_tok) ** alpha
            for c, tok in tokens_por_classe.items()
        }

    if estrategia == "unimax_cap":
        # Aplica alocação UniMax com orçamento 1x corpus e teto `max_epocas`
        elig = sorted(tokens_por_classe.items(), key=lambda x: (x[1], x[0]))
        restante = soma_tok
        n_rest = len(elig)
        aloc: dict[str, float] = {}
        for c, tok in elig:
            if n_rest <= 0:
                aloc[c] = 0.0
                continue
            cota_unif = restante / n_rest
            teto = tok * max_epocas
            valor = min(cota_unif, teto)
            aloc[c] = valor
            restante -= valor
            n_rest -= 1
        return aloc

    # Padrão: `adaptativa` — combina XLM-R por temperatura em tokens + teto UniMax + Guiraud médio
    q_temp = {c: (tok / soma_tok) ** alpha for c, tok in tokens_por_classe.items()}
    soma_q = sum(q_temp.values()) or 1.0
    pesos_adapt: dict[str, float] = {}
    for c, docs in por_classe.items():
        guiraud_medio = sum(d["guiraud_doc"] for d in docs) / max(1, len(docs))
        # Modulação suave por riqueza lexical da classe (evita sobrepeso em classes burocráticas vazias)
        fator_riqueza = math.log1p(max(0.1, guiraud_medio))
        # Converte proporção de tokens para peso em documentos dividido pelo tamanho médio da classe
        # (amortecido em raiz para não explodir classes de 1 linha)
        tok_medio = tokens_por_classe[c] / max(1, len(docs))
        peso_bruto = (q_temp[c] / soma_q) * fator_riqueza / math.sqrt(max(16.0, tok_medio))
        pesos_adapt[c] = peso_bruto
    return pesos_adapt


def _selecionar_intraclasse(
    docs: list[dict[str, Any]],
    cota: int,
    rng: random.Random,
    permitir_reposicao: bool = False,
    max_epocas: float = 4.0,
) -> list[dict[str, Any]]:
    """Sorteia `cota` docs da classe por `peso_intra_guiraud` com penalidade anti-assinatura."""
    if cota <= 0 or not docs:
        return []
    n = len(docs)
    teto_absoluto = int(math.floor(n * max_epocas)) if permitir_reposicao else n
    cota_efetiva = min(cota, max(n, teto_absoluto)) if permitir_reposicao else min(cota, n)

    if cota_efetiva == n and not permitir_reposicao:
        copia = list(docs)
        rng.shuffle(copia)
        return copia

    selecionados: list[dict[str, Any]] = []
    if cota_efetiva > n and permitir_reposicao:
        # Passadas completas (até max_epocas) antes do sorteio parcial restante
        epocas_inteiras = cota_efetiva // n
        for _ in range(epocas_inteiras):
            copia = list(docs)
            rng.shuffle(copia)
            selecionados.extend(copia)
        cota_restante = cota_efetiva - len(selecionados)
        if cota_restante <= 0:
            return selecionados
    else:
        cota_restante = cota_efetiva

    # Sorteio sem reposição ponderado por peso_intra_guiraud + penalidade de assinatura repetida
    # Algoritmo Efraimidis-Spirakis (O(N log N) com heap, muito mais rápido que O(N*K)!)
    assinatura_contagem: Counter[tuple[str, float, float]] = Counter()
    chaves: list[tuple[float, int]] = []
    for idx, d in enumerate(docs):
        assin = (d["tipo_documento"], d["palavras_gt3"], d["unicas_gt3"])
        assinatura_contagem[assin] += 1
        peso = max(1e-9, float(d["peso_intra_guiraud"] or d["peso_intra"] or 1e-6))
        if assinatura_contagem[assin] > ASSINATURA_CHEIA:
            peso *= PENALIDADE_ASSINATURA
        u = max(1e-12, rng.random())
        # Maior chave = maior probabilidade de seleção
        chave_es = math.log(u) / peso
        chaves.append((chave_es, idx))

    escolhidos_idx = [idx for _, idx in heapq.nlargest(cota_restante, chaves)]
    selecionados.extend(docs[i] for i in escolhidos_idx)
    return selecionados


def selecionar_documentos_receita(
    registros_treino: list[dict[str, Any]],
    num_documentos: int,
    estrategia: str,
    alpha: float,
    max_epocas: float,
    garantir_todas_classes: bool,
    perfil_classes: dict[str, Any],
    cfg: ConfigArquitetura,
    seed: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Seleciona o conjunto de treino segundo a receita (0 = todo o corpus de treino)."""
    rng = random.Random(seed)
    por_classe: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in registros_treino:
        por_classe[r["classe_efetiva"]].append(r)

    total_disponivel = len(registros_treino)
    alvo = total_disponivel if num_documentos <= 0 else min(num_documentos, total_disponivel)
    estrategia_efetiva = estrategia
    estrategia_sem_efeito: str | None = None

    if num_documentos <= 0 and estrategia != "unimax_cap":
        # Gururangan et al., 2020: DAPT percorre o domínio cerca de uma época.
        estrategia_efetiva = "corpus_integral_uma_epoca"
        estrategia_sem_efeito = (
            "num_documentos=0 mantém cada documento de treino uma vez. "
            f"A estratégia '{estrategia}' não reamostra esse passe."
        )
        selecionados = list(registros_treino)
        cotas = {c: len(docs) for c, docs in por_classe.items()}
    else:
        pesos = _calcular_pesos_interclasse(
            por_classe=por_classe,
            estrategia=estrategia,
            alpha=alpha,
            max_epocas=max_epocas,
            perfil_classes=perfil_classes,
            cfg=cfg,
        )
        tetos = {c: len(docs) for c, docs in por_classe.items()}
        cotas = _distribuir_com_tetos(
            pesos=pesos,
            total=alvo,
            tetos=tetos,
            garantir_piso_um=garantir_todas_classes,
        )
        selecionados = []
        for classe in sorted(cotas.keys()):
            cota = cotas[classe]
            if cota <= 0:
                continue
            selecionados.extend(
                _selecionar_intraclasse(
                    docs=por_classe[classe],
                    cota=cota,
                    rng=rng,
                    permitir_reposicao=False,
                    max_epocas=max_epocas,
                )
            )

    epocas_por_classe = {
        c: round(cotas.get(c, 0) / max(1, len(docs)), 4)
        for c, docs in por_classe.items()
    }
    stats = {
        "total_disponivel_treino": total_disponivel,
        "total_solicitado": num_documentos,
        "total_selecionado": len(selecionados),
        "classes_disponiveis": len(por_classe),
        "classes_cobertas": sum(1 for v in cotas.values() if v > 0),
        "max_epocas_efetivas": max(epocas_por_classe.values()) if epocas_por_classe else 0.0,
        "estrategia_solicitada": estrategia,
        "estrategia_efetiva": estrategia_efetiva,
        "estrategia_sem_efeito": estrategia_sem_efeito,
        "cotas_por_classe": dict(sorted(cotas.items(), key=lambda x: (-x[1], x[0]))),
    }
    return selecionados, stats


# ---------------------------------------------------------------------------
# Estágio 3: Construção e Ordenação dos Buckets (Estratificação + Curriculum)
# ---------------------------------------------------------------------------

def _intercalar_contraste_informacional(
    docs: list[dict[str, Any]],
    rng: random.Random,
) -> list[dict[str, Any]]:
    """Alterna documentos de alta densidade/complexidade com documentos leves de classes distintas.

    Exemplo: uma petição/acórdão denso seguido de um ato ordinatório/despacho leve,
    reduzindo variância de gradiente e evitando blocos homogêneos desotimizados.
    """
    if len(docs) <= 2:
        return list(docs)

    ordenados = sorted(
        docs,
        key=lambda d: (d["score_dificuldade"], d["guiraud_doc"], d["nome_do_arquivo"]),
    )
    meio = len(ordenados) // 2
    leves = ordenados[:meio]
    densos = list(reversed(ordenados[meio:]))  # mais densos primeiro

    # Pequeno jitter determinístico local dentro de janelas de 8 para evitar correlação rígida
    def _jitter_local(lista: list[dict[str, Any]], janela: int = 8) -> None:
        for i in range(0, len(lista), janela):
            fatia = lista[i : i + janela]
            rng.shuffle(fatia)
            lista[i : i + janela] = fatia

    _jitter_local(leves)
    _jitter_local(densos)

    resultado: list[dict[str, Any]] = []
    i_d = 0
    i_l = 0
    ultimo_tipo = ""
    while i_d < len(densos) or i_l < len(leves):
        if i_d < len(densos):
            # Evita repetir o mesmo tipo documental imediatamente quando possível
            if densos[i_d]["classe_efetiva"] == ultimo_tipo and i_d + 1 < len(densos):
                densos[i_d], densos[i_d + 1] = densos[i_d + 1], densos[i_d]
            resultado.append(densos[i_d])
            ultimo_tipo = densos[i_d]["classe_efetiva"]
            i_d += 1
        if i_l < len(leves):
            if leves[i_l]["classe_efetiva"] == ultimo_tipo and i_l + 1 < len(leves):
                leves[i_l], leves[i_l + 1] = leves[i_l + 1], leves[i_l]
            resultado.append(leves[i_l])
            ultimo_tipo = leves[i_l]["classe_efetiva"]
            i_l += 1
    return resultado


def _ordenar_mista_adaptativa(
    docs: list[dict[str, Any]],
    rng: random.Random,
) -> tuple[list[dict[str, Any]], int]:
    """Prefixo fácil dentro do bucket e contraste no restante.

    A fração fácil não muda quantos documentos cada bucket recebe. Cada arquivo
    começa no estrato simples da própria mistura (Bengio et al., 2009) e segue
    alternando peça densa e peça leve, para não fechar a época num bloco único.
    """
    if len(docs) < 3:
        return _intercalar_contraste_informacional(docs, rng), 0
    ordenados = sorted(
        docs,
        key=lambda d: (d["score_dificuldade"], d["guiraud_doc"], d["nome_do_arquivo"]),
    )
    corte = max(1, int(len(ordenados) * FRACAO_WARMUP_MISTA))
    if corte >= len(ordenados):
        corte = len(ordenados) - 1
    prefixo = ordenados[:corte]
    resto = ordenados[corte:]
    prefixo_ord = (
        _intercalar_estratificado_classes(prefixo, rng) if len(prefixo) > 1 else list(prefixo)
    )
    resto_ord = _intercalar_contraste_informacional(resto, rng) if resto else []
    return prefixo_ord + resto_ord, corte


def _intercalar_estratificado_classes(
    docs: list[dict[str, Any]],
    rng: random.Random,
) -> list[dict[str, Any]]:
    """Escreve intercalando classes proporcionalmente (estilo stratified batching)."""
    por_classe: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for d in docs:
        por_classe[d["classe_efetiva"]].append(d)

    heap: list[tuple[float, float, str]] = []
    ponteiros: dict[str, int] = {}
    passos: dict[str, float] = {}
    for c, lista in por_classe.items():
        rng.shuffle(lista)
        ponteiros[c] = 0
        passo = 1.0 / len(lista)
        passos[c] = passo
        heapq.heappush(heap, (rng.random() * passo, rng.random(), c))

    saida: list[dict[str, Any]] = []
    while heap:
        pos, _desempate, c = heapq.heappop(heap)
        idx = ponteiros[c]
        saida.append(por_classe[c][idx])
        idx += 1
        ponteiros[c] = idx
        if idx < len(por_classe[c]):
            heapq.heappush(heap, (pos + passos[c], rng.random(), c))
    return saida


def construir_buckets(
    docs: list[dict[str, Any]],
    num_buckets: int,
    agrupamento: str,
    organizacao: str,
    seed: int,
    prefixo: str = "bucket",
) -> list[tuple[str, list[dict[str, Any]], dict[str, Any]]]:
    """Particiona os documentos em buckets nomeados e ordena tanto os buckets quanto seu interior."""
    rng = random.Random(seed)
    if not docs:
        return []

    k = max(1, min(num_buckets, len(docs)))

    # Caso 1: Agrupamento por classe (1 bucket por domínio/classe para Data Mixing no DataLoader)
    if agrupamento == "por_classe":
        por_classe: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for d in docs:
            por_classe[d["classe_efetiva"]].append(d)
        buckets_raw: list[tuple[str, list[dict[str, Any]]]] = []
        for idx, (classe, lista) in enumerate(
            sorted(por_classe.items(), key=lambda x: (-len(x[1]), x[0]))
        ):
            slug = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in classe)[:48]
            buckets_raw.append((f"{prefixo}_{idx:03d}_{slug}", lista))

    # Caso 2: Agrupamento por faixa de dificuldade (Curriculum explícito em 3 estágios)
    elif agrupamento == "por_dificuldade":
        ordem_faixas = (
            ("dificil", "intermediario", "facil")
            if organizacao == "anti_curriculum_hard_to_easy"
            else ("facil", "intermediario", "dificil")
        )
        por_faixa: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for d in docs:
            por_faixa[d["faixa_curriculum"]].append(d)
        buckets_raw = []
        for idx, faixa in enumerate(ordem_faixas):
            if por_faixa.get(faixa):
                buckets_raw.append((f"{prefixo}_{idx:03d}_{faixa}", por_faixa[faixa]))

    # Caso 3 (padrão): Buckets numerados estratificados (cada bucket tem a distribuição das classes)
    else:
        listas_buckets: list[list[dict[str, Any]]] = [[] for _ in range(k)]

        if organizacao in ("curriculum_easy_to_hard", "anti_curriculum_hard_to_easy"):
            # Estratificado por classe, mas distribuído em ordem de dificuldade entre os K buckets!
            # Assim CADA bucket mantém representação das classes, mas bucket_000 -> bucket_{K-1}
            # progride do mais simples ao mais complexo (ou inverso no anti-curriculum).
            reverso = organizacao == "anti_curriculum_hard_to_easy"
            por_classe: dict[str, list[dict[str, Any]]] = defaultdict(list)
            for d in docs:
                por_classe[d["classe_efetiva"]].append(d)
            for classe in sorted(por_classe.keys()):
                lista = sorted(
                    por_classe[classe],
                    key=lambda d: (d["score_dificuldade"], d["guiraud_doc"], d["nome_do_arquivo"]),
                    reverse=reverso,
                )
                n_c = len(lista)
                if n_c < k:
                    # Classes com menos documentos que K: posiciona pelo score_dificuldade global
                    # evitando concentrar todas as classes pequenas no bucket_000.
                    for doc in lista:
                        pos_norm = (1.0 - doc["score_dificuldade"]) if reverso else doc["score_dificuldade"]
                        b_idx = min(k - 1, max(0, int(pos_norm * k)))
                        listas_buckets[b_idx].append(doc)
                else:
                    for pos, doc in enumerate(lista):
                        b_idx = min(k - 1, int(pos * k / max(1, n_c)))
                        listas_buckets[b_idx].append(doc)
        else:
            # mista_adaptativa, stratified_batching e diversidade_informacional.
            # Zigue-zague por dificuldade dentro de cada classe: os K buckets ficam
            # com a mesma mistura de tipos e de densidade. O warmup da mista é só
            # a ordem interna de cada arquivo (ver _ordenar_mista_adaptativa).
            por_classe = defaultdict(list)
            for d in docs:
                por_classe[d["classe_efetiva"]].append(d)
            for c_idx, classe in enumerate(sorted(por_classe.keys())):
                lista = sorted(
                    por_classe[classe],
                    key=lambda d: (d["score_dificuldade"], d["guiraud_doc"], d["nome_do_arquivo"]),
                )
                for pos, doc in enumerate(lista):
                    bloco = pos // k
                    resto = pos % k
                    b_idx = (resto + c_idx) % k if (bloco % 2 == 0) else (k - 1 - resto + c_idx) % k
                    listas_buckets[b_idx].append(doc)

        buckets_raw = [
            (f"{prefixo}_{idx:03d}", lista)
            for idx, lista in enumerate(listas_buckets)
            if lista
        ]

    # Ordenação INTERNA de cada bucket conforme o modificador `organizacao`
    buckets_finais: list[tuple[str, list[dict[str, Any]], dict[str, Any]]] = []
    for idx, (nome_bkt, lista) in enumerate(buckets_raw):
        rng_bkt = random.Random(seed + 1009 * (idx + 1))
        n_warmup = 0
        if organizacao == "mista_adaptativa":
            ordenada, n_warmup = _ordenar_mista_adaptativa(lista, rng_bkt)
        elif organizacao == "diversidade_informacional":
            ordenada = _intercalar_contraste_informacional(lista, rng_bkt)
        elif organizacao == "stratified_batching":
            ordenada = _intercalar_estratificado_classes(lista, rng_bkt)
        elif organizacao == "curriculum_easy_to_hard":
            ordenada = sorted(
                lista,
                key=lambda d: (d["score_dificuldade"], d["guiraud_doc"], d["nome_do_arquivo"]),
            )
        elif organizacao == "anti_curriculum_hard_to_easy":
            ordenada = sorted(
                lista,
                key=lambda d: (d["score_dificuldade"], d["guiraud_doc"], d["nome_do_arquivo"]),
                reverse=True,
            )
        else:
            ordenada = list(lista)

        n_b = len(ordenada)
        dif_media = sum(d["score_dificuldade"] for d in ordenada) / max(1, n_b)
        gui_medio = sum(d["guiraud_doc"] for d in ordenada) / max(1, n_b)
        tok_est = sum(d["tokens_est"] for d in ordenada)
        n_classes_b = len({d["classe_efetiva"] for d in ordenada})
        contagem_classes = Counter(d["classe_efetiva"] for d in ordenada)
        resumo_bkt = {
            "nome_bucket": nome_bkt,
            "n_documentos": n_b,
            "n_classes": n_classes_b,
            "tokens_estimados": round(tok_est, 1),
            "score_dificuldade_medio": round(dif_media, 4),
            "guiraud_doc_medio": round(gui_medio, 4),
            "fracao_warmup_interna": FRACAO_WARMUP_MISTA if organizacao == "mista_adaptativa" else 0.0,
            "n_docs_warmup_interno": n_warmup,
            "contagem_classes": dict(sorted(contagem_classes.items(), key=lambda kv: (-kv[1], kv[0]))),
        }
        buckets_finais.append((nome_bkt, ordenada, resumo_bkt))

    return buckets_finais


# ---------------------------------------------------------------------------
# Estágio 4: Materialização de texto (DAPT / TAPT), Tokenização e Packing
# ---------------------------------------------------------------------------

def compor_texto_segmentado(
    dados: dict[str, Any],
    fase: str,
    rng: random.Random,
) -> tuple[str | None, str]:
    """Monta texto canônico (DAPT) ou com dropout/permutação 70/15/15 (TAPT)."""
    secoes = dados.get("secoes") or dados.get("textos") or {}
    if not isinstance(secoes, dict):
        return None, "sem_secoes"

    cab = (secoes.get("cabecalho") or "").strip()
    corpo = (secoes.get("corpo") or "").strip()
    ass = (secoes.get("assinatura_rodape") or "").strip()

    if not corpo:
        return None, "sem_corpo"

    partes_canon = [p for p in (cab, corpo, ass) if p]
    if fase == "dapt":
        texto = "\n\n".join(partes_canon)
        vista = "canonico"
    else:
        sorteio = rng.random()
        if sorteio < 0.70:
            texto = "\n\n".join(partes_canon)
            vista = "canonico"
        elif sorteio < 0.85:
            if len(partes_canon) > 1:
                permutado = list(partes_canon)
                rng.shuffle(permutado)
                texto = "\n\n".join(permutado)
                vista = "permutado"
            else:
                texto = corpo
                vista = "canonico"
        else:
            if len(corpo.split()) >= CORPO_MINIMO_TAPT:
                texto = corpo
                vista = "so_corpo"
            else:
                texto = "\n\n".join(partes_canon)
                vista = "canonico"

    # Remove marcadores internos caso algum parser legado tenha deixado resíduo
    for marcador in MARCADORES_PROIBIDOS:
        if marcador in texto:
            texto = texto.replace(marcador, "").strip()

    return (texto if texto else None), vista


def _extrair_ids_especiais(tokenizer: Any, cfg: ConfigArquitetura, adicionar_bos: bool) -> dict[str, int | None]:
    vocab_size = len(tokenizer)
    pad_id = getattr(tokenizer, "pad_token_id", None)
    cls_id = getattr(tokenizer, "cls_token_id", None)
    sep_id = getattr(tokenizer, "sep_token_id", None)
    eos_id = getattr(tokenizer, "eos_token_id", None)
    bos_id = getattr(tokenizer, "bos_token_id", None)

    if cfg.eh_mlm:
        if cls_id is None or sep_id is None:
            raise SystemExit(
                "O tokenizador informado não possui cls_token_id/sep_token_id necessários para BERT MLM."
            )
        if pad_id is None:
            pad_id = 0
        return {
            "vocab_size": vocab_size,
            "pad_id": int(pad_id),
            "cls_id": int(cls_id),
            "sep_id": int(sep_id),
            "eos_id": None,
            "bos_id": None,
        }

    # Arquiteturas causais (Qwen / S5-nano / SLMs)
    if eos_id is None:
        eos_id = sep_id if sep_id is not None else pad_id
    if eos_id is None:
        raise SystemExit(
            "O tokenizador causal não define eos_token_id (nem fallback sep/pad)."
        )
    if pad_id is None:
        pad_id = eos_id
    usar_bos = int(bos_id) if (adicionar_bos and bos_id is not None and bos_id != eos_id) else None
    return {
        "vocab_size": vocab_size,
        "pad_id": int(pad_id),
        "cls_id": None,
        "sep_id": None,
        "eos_id": int(eos_id),
        "bos_id": usar_bos,
    }


def _fatiar_doc_longo(
    ids_doc: list[int],
    capacidade_miolo: int,
    stride: int,
    tolerancia_spillover: float,
    min_spillover_tokens: int,
) -> tuple[list[list[int]], int]:
    """Fatia um documento maior que a janela aplicando stride e regra de spillover.

    A cauda só é descartada quando os tokens ainda não cobertos pela janela anterior
    ficam abaixo do limiar. A sobreposição não conta como conteúdo novo.
    """
    n = len(ids_doc)
    if n <= capacidade_miolo:
        return [ids_doc], 0

    sobreposicao = max(0, min(stride, capacidade_miolo - 1))
    passo = max(1, capacidade_miolo - sobreposicao)
    fatias: list[list[int]] = []
    caudas_descartadas = 0
    pos = 0
    while pos < n:
        fim = min(pos + capacidade_miolo, n)
        if pos > 0 and fim == n:
            inicio_novo = (pos + sobreposicao) if sobreposicao else pos
            novos = n - inicio_novo
            if (novos / max(1, capacidade_miolo)) < tolerancia_spillover or novos < min_spillover_tokens:
                caudas_descartadas += 1
                break
        fatias.append(ids_doc[pos:fim])
        if fim >= n:
            break
        pos += passo
    return fatias, caudas_descartadas


def iter_janelas_bucket(
    docs_bucket: list[dict[str, Any]],
    origem_jsons: Path,
    tokenizer: Any,
    cfg: ConfigArquitetura,
    especiais: dict[str, int | None],
    fase: str,
    max_length: int,
    stride: int,
    packing: str,
    tolerancia_sobra: float,
    tolerancia_spillover: float,
    min_spillover_tokens: int,
    best_fit_buffer: int,
    seed: int,
    stats_out: dict[str, Any],
) -> Iterator[dict[str, Any]]:
    """Materializa, tokeniza e empacota janelas de um bucket em streaming (baixa RAM)."""
    rng = random.Random(seed)
    eh_mlm = cfg.eh_mlm
    cls_id = especiais["cls_id"]
    sep_id = especiais["sep_id"]
    eos_id = especiais["eos_id"]
    bos_id = especiais["bos_id"]

    # Capacidade útil de conteúdo dentro da janela fixa
    if eh_mlm:
        capacidade_miolo = max_length - 2  # reserva [CLS] e [SEP] final
        sep_entre_docs = sep_id
    else:
        capacidade_miolo = max_length - (1 if bos_id is not None else 0)
        sep_entre_docs = eos_id

    if capacidade_miolo < 8:
        raise SystemExit(f"max_length={max_length} curto demais.")

    min_espaco_novo_doc = max(1, int(math.ceil(tolerancia_sobra * capacidade_miolo)))

    stats_out.update(
        {
            "docs_lidos": 0,
            "docs_faltantes": 0,
            "docs_sem_corpo": 0,
            "vistas": Counter(),
            "janelas_emitidas": 0,
            "tokens_uteis_totais": 0,
            "janelas_fechadas_por_tolerancia_sobra": 0,
            "caudas_descartadas_por_spillover": 0,
            "janelas_multidoc": 0,
        }
    )

    def _montar_janela(
        segmentos: list[tuple[list[int], dict[str, Any]]],
    ) -> dict[str, Any]:
        """Fecha uma janela e registra o intervalo de cada documento no `input_ids`.

        O primeiro span inclui CLS ou BOS. O separador entra no span do documento
        quando ainda cabe, sem apagar token de conteúdo. Krell et al. (2021):
        a máscara de atenção em bloco sai desses intervalos, não do collator padrão.
        """
        ids: list[int] = []
        if eh_mlm:
            ids.append(int(cls_id))
        elif bos_id is not None:
            ids.append(int(bos_id))
        spans: list[list[int]] = []
        usados = segmentos[:MAX_SPANS_POR_JANELA]
        for toks, _reg in usados:
            if len(ids) >= max_length:
                break
            ini = 0 if not spans else len(ids)
            espaco = max_length - len(ids)
            bloco = list(toks)
            if len(bloco) > espaco:
                bloco = bloco[:espaco]
            elif len(bloco) < espaco:
                bloco.append(int(sep_entre_docs))
            ids.extend(bloco)
            spans.append([ini, len(ids)])
        meta0 = usados[0][1]
        stats_out["janelas_emitidas"] += 1
        stats_out["tokens_uteis_totais"] += len(ids)
        if len(spans) > 1:
            stats_out["janelas_multidoc"] += 1
        return {
            "input_ids": ids,
            "length": len(ids),
            "spans": spans,
            "tipo_documento": meta0["classe_efetiva"],
            "dificuldade": float(meta0["score_dificuldade"]),
            "n_documentos_na_janela": len(spans),
        }

    def _iter_docs_tokenizados() -> Iterator[tuple[list[int], dict[str, Any]]]:
        for reg in docs_bucket:
            arq = origem_jsons / reg["nome_do_arquivo"]
            try:
                with arq.open("r", encoding="utf-8") as handle:
                    dados = json.load(handle)
            except Exception:
                stats_out["docs_faltantes"] += 1
                continue

            texto, vista = compor_texto_segmentado(dados, fase=fase, rng=rng)
            if texto is None:
                stats_out["docs_sem_corpo"] += 1
                continue

            stats_out["docs_lidos"] += 1
            stats_out["vistas"][vista] += 1

            enc = tokenizer(texto, add_special_tokens=False, truncation=False)
            ids_doc = list(enc["input_ids"])
            if not ids_doc:
                continue
            yield ids_doc, reg

    # Modo 1: doc_sentences (RoBERTa strict — sem mistura de documentos na mesma janela)
    if packing == "doc_sentences":
        for ids_doc, reg in _iter_docs_tokenizados():
            fatias, desc = _fatiar_doc_longo(
                ids_doc, capacidade_miolo, stride, tolerancia_spillover, min_spillover_tokens
            )
            stats_out["caudas_descartadas_por_spillover"] += desc
            for fatia in fatias:
                yield _montar_janela([(fatia, reg)])
        return

    def _emitir_segmentos(
        segmentos: list[tuple[list[int], dict[str, Any]]],
        por_sobra: bool,
    ) -> dict[str, Any]:
        if por_sobra and segmentos:
            usado = sum(len(toks) + 1 for toks, _ in segmentos)
            if usado < capacidade_miolo:
                stats_out["janelas_fechadas_por_tolerancia_sobra"] += 1
        return _montar_janela(segmentos)

    # Modo 2: full_sentences. A ordem de chegada é a ordem das janelas.
    # Um documento pode continuar na janela seguinte. A sobra abaixo do limiar
    # fecha a janela com padding em vez de começar outro documento.
    if packing == "full_sentences":
        segmentos: list[tuple[list[int], dict[str, Any]]] = []

        def _usado() -> int:
            return sum(len(toks) + 1 for toks, _ in segmentos)

        for ids_doc, reg in _iter_docs_tokenizados():
            if segmentos:
                espaco = capacidade_miolo - _usado()
                if espaco < min_espaco_novo_doc or len(segmentos) >= MAX_SPANS_POR_JANELA:
                    yield _emitir_segmentos(segmentos, por_sobra=True)
                    segmentos = []

            pos = 0
            n = len(ids_doc)
            while pos < n:
                espaco = capacidade_miolo - _usado()
                if espaco <= 0 or len(segmentos) >= MAX_SPANS_POR_JANELA:
                    yield _emitir_segmentos(segmentos, por_sobra=False)
                    segmentos = []
                    continue

                falta = n - pos
                if pos > 0 and not segmentos and (
                    (falta / max(1, capacidade_miolo)) < tolerancia_spillover
                    or falta < min_spillover_tokens
                ):
                    stats_out["caudas_descartadas_por_spillover"] += 1
                    break

                if falta + 1 <= espaco:
                    segmentos.append((ids_doc[pos:], reg))
                    pos = n
                elif falta <= espaco:
                    segmentos.append((ids_doc[pos:], reg))
                    pos = n
                    yield _emitir_segmentos(segmentos, por_sobra=False)
                    segmentos = []
                else:
                    segmentos.append((ids_doc[pos : pos + espaco], reg))
                    pos += espaco
                    yield _emitir_segmentos(segmentos, por_sobra=False)
                    segmentos = []

        if segmentos:
            yield _emitir_segmentos(segmentos, por_sobra=False)
        return

    # Modos 3 e 4: documentos inteiros, na ordem de chegada.
    # O primeiro documento que não cabe fecha a janela (padding). Nenhum documento
    # posterior entra na frente de um anterior. Documento maior que a janela só é
    # fatiado quando chega a vez dele, com stride e spillover.
    # `best_fit_buffer` é o prefetch desse cursor, não um conjunto de bins paralelos.
    fonte = _iter_docs_tokenizados()
    fonte_fim = False
    pendentes: list[tuple[list[int], dict[str, Any]]] = []
    segmentos_h: list[tuple[list[int], dict[str, Any]]] = []
    cap_buffer = max(1, best_fit_buffer)

    def _puxar() -> None:
        nonlocal fonte_fim
        while not fonte_fim and len(pendentes) < cap_buffer:
            try:
                pendentes.append(next(fonte))
            except StopIteration:
                fonte_fim = True

    def _espaco_h() -> int:
        return capacidade_miolo - sum(len(toks) + 1 for toks, _ in segmentos_h)

    while True:
        _puxar()
        if not segmentos_h and not pendentes:
            break
        if not pendentes:
            yield _emitir_segmentos(segmentos_h, por_sobra=False)
            segmentos_h = []
            break

        ids0, reg0 = pendentes[0]
        if len(ids0) + 1 > capacidade_miolo:
            if segmentos_h:
                yield _emitir_segmentos(segmentos_h, por_sobra=True)
                segmentos_h = []
                continue
            pendentes.pop(0)
            fatias, desc = _fatiar_doc_longo(
                ids0, capacidade_miolo, stride, tolerancia_spillover, min_spillover_tokens
            )
            stats_out["caudas_descartadas_por_spillover"] += desc
            for fatia in fatias:
                yield _montar_janela([(fatia, reg0)])
            continue

        if not segmentos_h:
            segmentos_h.append((ids0, reg0))
            pendentes.pop(0)
            continue

        espaco = _espaco_h()
        custo = len(ids0) + 1
        cabe_inteiro = custo <= espaco and len(segmentos_h) < MAX_SPANS_POR_JANELA
        if espaco < min_espaco_novo_doc or not cabe_inteiro:
            yield _emitir_segmentos(segmentos_h, por_sobra=True)
            segmentos_h = []
            continue
        segmentos_h.append((ids0, reg0))
        pendentes.pop(0)


# ---------------------------------------------------------------------------
# Estágio 5: Gravação Binária (np.memmap) e/ou PyArrow IPC (.arrow) atômica
# ---------------------------------------------------------------------------

def resolver_dtype_binario(vocab_size: int, dtype_pref: str = "auto") -> np.dtype:
    if dtype_pref == "uint16":
        if vocab_size > 65535:
            raise SystemExit(
                f"dtype=uint16 incompatível com vocab_size={vocab_size} (> 65535). Use auto ou int32."
            )
        return np.dtype(np.uint16)
    if dtype_pref == "int32":
        return np.dtype(np.int32)
    return np.dtype(np.uint16) if vocab_size <= 65535 else np.dtype(np.int32)


def _grade_spans(spans: list[list[int]] | None, length: int) -> list[list[int]]:
    """Normaliza os intervalos de uma janela para a matriz fixa do arquivo `.spans`."""
    grade = [[-1, -1] for _ in range(MAX_SPANS_POR_JANELA)]
    origem = spans or ([[0, length]] if length > 0 else [])
    for i, par in enumerate(origem[:MAX_SPANS_POR_JANELA]):
        ini = int(par[0])
        fim = int(par[1])
        if 0 <= ini < fim <= length:
            grade[i] = [ini, fim]
    if grade[0][0] < 0 and length > 0:
        grade[0] = [0, length]
    return grade


def gravar_bucket_stream(
    iterador_pacotes: Iterator[dict[str, Any]],
    pasta_buckets: Path,
    nome_bucket: str,
    max_length: int,
    pad_token_id: int,
    vocab_size: int,
    formato: str = "bin",
    dtype_pref: str = "auto",
    arrow_batch_size: int = 1000,
) -> dict[str, Any]:
    """Grava um bucket em streaming (`.bin` + `.len` e/ou `.arrow`) com escrita atômica."""
    pasta_buckets.mkdir(parents=True, exist_ok=True)
    gravar_bin = formato in ("bin", "ambos")
    gravar_arrow = formato in ("arrow", "ambos")

    dtype_np = resolver_dtype_binario(vocab_size, dtype_pref)
    itemsize = int(dtype_np.itemsize)

    bin_final = pasta_buckets / f"{nome_bucket}.bin"
    len_final = pasta_buckets / f"{nome_bucket}.len"
    spans_final = pasta_buckets / f"{nome_bucket}.spans"
    arrow_final = pasta_buckets / f"{nome_bucket}.arrow"

    bin_tmp = pasta_buckets / f".{nome_bucket}.{os.getpid()}.bin.tmp"
    len_tmp = pasta_buckets / f".{nome_bucket}.{os.getpid()}.len.tmp"
    spans_tmp = pasta_buckets / f".{nome_bucket}.{os.getpid()}.spans.tmp"
    arrow_tmp = pasta_buckets / f".{nome_bucket}.{os.getpid()}.arrow.tmp"

    pa = None
    ipc = None
    if gravar_arrow:
        try:
            import pyarrow as pa_mod
            import pyarrow.ipc as ipc_mod

            pa = pa_mod
            ipc = ipc_mod
        except ImportError as exc:
            raise SystemExit(
                "Formato 'arrow' exige o pacote `pyarrow` instalado (ou use --formato bin)."
            ) from exc

    n_janelas = 0
    soma_len = 0

    f_bin = bin_tmp.open("wb") if gravar_bin else None
    f_len = len_tmp.open("wb") if gravar_bin else None
    f_spans = spans_tmp.open("wb") if gravar_bin else None
    arrow_sink = None
    arrow_writer = None
    arrow_schema = None
    buf_ids: list[list[int]] = []
    buf_len: list[int] = []
    buf_bkt: list[str] = []
    buf_tipo: list[str] = []
    buf_dif: list[float] = []
    buf_spans: list[list[list[int]]] = []
    buf_ndocs: list[int] = []

    try:
        if gravar_arrow:
            arrow_schema = pa.schema(
                [
                    ("input_ids", pa.list_(pa.int32())),
                    ("length", pa.int32()),
                    ("bucket", pa.string()),
                    ("tipo_documento", pa.string()),
                    ("dificuldade", pa.float32()),
                    ("spans", pa.list_(pa.list_(pa.int32()))),
                    ("n_documentos_na_janela", pa.int16()),
                ]
            )
            arrow_sink = pa.OSFile(str(arrow_tmp), "wb")
            arrow_writer = ipc.new_file(arrow_sink, arrow_schema)

        for pacote in iterador_pacotes:
            ids: list[int] = pacote["input_ids"]
            comp = len(ids)
            if comp == 0:
                continue
            if comp > max_length:
                ids = ids[:max_length]
                comp = max_length

            if gravar_bin and f_bin is not None and f_len is not None:
                if comp < max_length:
                    ids_padded = ids + [pad_token_id] * (max_length - comp)
                else:
                    ids_padded = ids
                f_bin.write(np.asarray(ids_padded, dtype=dtype_np).tobytes())
                f_len.write(array.array("i", [comp]).tobytes())
                grade = _grade_spans(pacote.get("spans"), comp)
                if f_spans is not None:
                    f_spans.write(np.asarray(grade, dtype=np.int32).tobytes())

            if gravar_arrow and arrow_writer is not None:
                grade_arrow = [
                    par for par in _grade_spans(pacote.get("spans"), comp) if par[0] >= 0
                ]
                buf_ids.append(ids)
                buf_len.append(comp)
                buf_bkt.append(nome_bucket)
                buf_tipo.append(str(pacote.get("tipo_documento", "")))
                buf_dif.append(float(pacote.get("dificuldade", 0.0)))
                buf_spans.append(grade_arrow)
                buf_ndocs.append(int(pacote.get("n_documentos_na_janela", len(grade_arrow))))
                if len(buf_ids) >= arrow_batch_size:
                    batch = pa.RecordBatch.from_arrays(
                        [buf_ids, buf_len, buf_bkt, buf_tipo, buf_dif, buf_spans, buf_ndocs],
                        schema=arrow_schema,
                    )
                    arrow_writer.write_batch(batch)
                    buf_ids.clear()
                    buf_len.clear()
                    buf_bkt.clear()
                    buf_tipo.clear()
                    buf_dif.clear()
                    buf_spans.clear()
                    buf_ndocs.clear()

            n_janelas += 1
            soma_len += comp

        if gravar_arrow and arrow_writer is not None and buf_ids:
            batch = pa.RecordBatch.from_arrays(
                [buf_ids, buf_len, buf_bkt, buf_tipo, buf_dif, buf_spans, buf_ndocs],
                schema=arrow_schema,
            )
            arrow_writer.write_batch(batch)
    except Exception:
        if f_bin:
            f_bin.close()
        if f_len:
            f_len.close()
        if f_spans:
            f_spans.close()
        if arrow_writer:
            arrow_writer.close()
        if arrow_sink:
            arrow_sink.close()
        for tmp in (bin_tmp, len_tmp, spans_tmp, arrow_tmp):
            tmp.unlink(missing_ok=True)
        raise
    finally:
        if f_bin and not f_bin.closed:
            f_bin.close()
        if f_len and not f_len.closed:
            f_len.close()
        if f_spans and not f_spans.closed:
            f_spans.close()
        if arrow_writer:
            arrow_writer.close()
        if arrow_sink:
            arrow_sink.close()

    if n_janelas == 0:
        for tmp in (bin_tmp, len_tmp, spans_tmp, arrow_tmp):
            tmp.unlink(missing_ok=True)
        return {
            "n_janelas": 0,
            "dtype": dtype_np.name,
            "itemsize": itemsize,
            "bytes_bin": 0,
            "bytes_len": 0,
            "bytes_spans": 0,
            "integridade_bytes_ok": True,
            "taxa_preenchimento_media": 0.0,
            "max_spans_por_janela": MAX_SPANS_POR_JANELA,
        }

    if gravar_bin:
        os.replace(bin_tmp, bin_final)
        os.replace(len_tmp, len_final)
        os.replace(spans_tmp, spans_final)
    if gravar_arrow:
        os.replace(arrow_tmp, arrow_final)

    bytes_bin = bin_final.stat().st_size if gravar_bin else 0
    bytes_len = len_final.stat().st_size if gravar_bin else 0
    bytes_spans = spans_final.stat().st_size if gravar_bin else 0
    spans_esperados = n_janelas * MAX_SPANS_POR_JANELA * 2 * 4
    integridade_ok = (
        (
            bytes_bin == n_janelas * max_length * itemsize
            and bytes_len == n_janelas * 4
            and bytes_spans == spans_esperados
        )
        if gravar_bin
        else True
    )
    preenchimento_medio = soma_len / max(1, n_janelas * max_length)

    return {
        "n_janelas": n_janelas,
        "dtype": dtype_np.name,
        "itemsize": itemsize,
        "pad_token_id": pad_token_id,
        "max_length": max_length,
        "arquivo_bin": bin_final.name if gravar_bin else None,
        "arquivo_len": len_final.name if gravar_bin else None,
        "arquivo_spans": spans_final.name if gravar_bin else None,
        "arquivo_arrow": arrow_final.name if gravar_arrow else None,
        "bytes_bin": bytes_bin,
        "bytes_len": bytes_len,
        "bytes_spans": bytes_spans,
        "max_spans_por_janela": MAX_SPANS_POR_JANELA,
        "atencao_em_bloco": True,
        "integridade_bytes_ok": integridade_ok,
        "tokens_uteis_totais": soma_len,
        "taxa_preenchimento_media": round(preenchimento_medio, 4),
    }


def validar_round_trip_memmap(
    pasta_buckets: Path,
    meta_buckets: list[dict[str, Any]],
    tokenizer: Any,
    n_amostras: int = 5,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Reabre os .bin via np.memmap e decodifica janelas aleatórias para auditoria round-trip."""
    rng = random.Random(seed)
    com_bin = [m for m in meta_buckets if m.get("arquivo_bin") and m.get("n_janelas", 0) > 0]
    if not com_bin or not hasattr(tokenizer, "decode"):
        return []

    amostras: list[dict[str, Any]] = []
    for _ in range(min(n_amostras, sum(m["n_janelas"] for m in com_bin))):
        b = rng.choice(com_bin)
        n_jan = int(b["n_janelas"])
        max_len = int(b["max_length"])
        dtype = np.dtype(b["dtype"])
        mm = np.memmap(
            pasta_buckets / b["arquivo_bin"],
            dtype=dtype,
            mode="r",
            shape=(n_jan, max_len),
        )
        lens = np.memmap(
            pasta_buckets / b["arquivo_len"],
            dtype=np.int32,
            mode="r",
            shape=(n_jan,),
        )
        idx = rng.randrange(n_jan)
        comp = int(lens[idx])
        ids_validos = mm[idx, :comp].tolist()
        texto_dec = tokenizer.decode(ids_validos[:64], skip_special_tokens=False)
        spans_ok = None
        n_spans = 0
        arq_spans = b.get("arquivo_spans")
        if arq_spans:
            mm_spans = np.memmap(
                pasta_buckets / arq_spans,
                dtype=np.int32,
                mode="r",
                shape=(n_jan, int(b.get("max_spans_por_janela", MAX_SPANS_POR_JANELA)), 2),
            )
            pares = [
                (int(a), int(c))
                for a, c in mm_spans[idx]
                if int(a) >= 0 and int(c) > int(a)
            ]
            n_spans = len(pares)
            spans_ok = bool(pares) and all(0 <= a < c <= comp for a, c in pares)
            anterior = -1
            for a, _c in pares:
                if a < anterior:
                    spans_ok = False
                anterior = a
            del mm_spans
        amostras.append(
            {
                "bucket": b["nome_bucket"],
                "janela_idx": idx,
                "length": comp,
                "primeiros_ids": ids_validos[:8],
                "ultimo_id": ids_validos[-1] if ids_validos else None,
                "trecho_decodificado": texto_dec[:220],
                "n_spans": n_spans,
                "spans_ok": spans_ok,
            }
        )
        del mm, lens
    return amostras


# ---------------------------------------------------------------------------
# Helpers Zero-Copy para o dataset_loader posterior (PyTorch / HF Trainer)
# ---------------------------------------------------------------------------

class BucketMemmapDataset:
    """Dataset zero-copy sobre um único bucket `.bin` + `.len` via `np.memmap`.

    Compatível com `torch.utils.data.DataLoader` (workers `fork` no Linux).
    `spans` delimita cada documento dentro da janela para a máscara em bloco.
    O collator de linguagem padrão, sem esses intervalos, mistura as peças empacotadas.
    """

    def __init__(self, pasta_bucket: Path, nome_bucket: str) -> None:
        self.pasta_bucket = Path(pasta_bucket)
        self.nome_bucket = nome_bucket
        meta = json.loads(
            (self.pasta_bucket / f"{nome_bucket}.meta.json").read_text(encoding="utf-8")
        )
        self.meta = meta
        self.n_janelas = int(meta["n_janelas"])
        self.max_length = int(meta["max_length"])
        self.dtype = np.dtype(meta["dtype"])
        self.pad_token_id = int(meta["pad_token_id"])
        self._bin_path = str(self.pasta_bucket / meta["arquivo_bin"])
        self._len_path = str(self.pasta_bucket / meta["arquivo_len"])
        self._spans_path = (
            str(self.pasta_bucket / meta["arquivo_spans"]) if meta.get("arquivo_spans") else None
        )
        self.max_spans = int(meta.get("max_spans_por_janela", MAX_SPANS_POR_JANELA))
        self._mm_ids = None
        self._mm_len = None
        self._mm_spans = None

    def _garantir_aberto(self) -> None:
        if self._mm_ids is None:
            self._mm_ids = np.memmap(
                self._bin_path,
                dtype=self.dtype,
                mode="r",
                shape=(self.n_janelas, self.max_length),
            )
            self._mm_len = np.memmap(
                self._len_path,
                dtype=np.int32,
                mode="r",
                shape=(self.n_janelas,),
            )
            if self._spans_path:
                self._mm_spans = np.memmap(
                    self._spans_path,
                    dtype=np.int32,
                    mode="r",
                    shape=(self.n_janelas, self.max_spans, 2),
                )

    def __getstate__(self) -> dict[str, Any]:
        estado = dict(self.__dict__)
        estado["_mm_ids"] = None
        estado["_mm_len"] = None
        estado["_mm_spans"] = None
        return estado

    def __len__(self) -> int:
        return self.n_janelas

    def __getitem__(self, idx: int) -> dict[str, list[int]]:
        self._garantir_aberto()
        comp = int(self._mm_len[idx])
        ids = self._mm_ids[idx, :comp].astype(np.int64).tolist()
        item: dict[str, Any] = {"input_ids": ids, "attention_mask": [1] * comp}
        if self._mm_spans is not None:
            item["spans"] = [
                [int(a), int(b)]
                for a, b in self._mm_spans[idx]
                if int(a) >= 0 and int(b) > int(a)
            ]
        return item


class MultiBucketDataset:
    """Concatena os buckets na ordem do manifesto.

    `pesos_buckets` fica reservado para um sampler do loader. Esta classe não
    reordena: a ordem do arquivo é a ordem do curriculum e do warmup interno.
    """

    def __init__(
        self,
        pasta_cache: Path,
        split: str = "treino",
        pesos_buckets: dict[str, float] | None = None,
    ) -> None:
        self.pasta_cache = Path(pasta_cache)
        manifesto = json.loads((self.pasta_cache / "receita_manifesto.json").read_text(encoding="utf-8"))
        chave = "buckets_treino" if split == "treino" else "buckets_validacao"
        subpasta = self.pasta_cache / chave
        self.datasets: list[BucketMemmapDataset] = [
            BucketMemmapDataset(subpasta, item["nome_bucket"])
            for item in manifesto[chave]
            if int(item.get("n_janelas", 0)) > 0
        ]
        self.pesos_buckets = pesos_buckets
        self._offsets: list[int] = []
        acum = 0
        for ds in self.datasets:
            self._offsets.append(acum)
            acum += len(ds)
        self._total = acum

    def __len__(self) -> int:
        return self._total

    def __getitem__(self, idx: int) -> dict[str, list[int]]:
        # Busca binária do bucket correspondente ao índice global
        lo, hi = 0, len(self._offsets) - 1
        while lo <= hi:
            mid = (lo + hi) // 2
            if self._offsets[mid] <= idx:
                lo = mid + 1
            else:
                hi = mid - 1
        b_idx = max(0, hi)
        return self.datasets[b_idx][idx - self._offsets[b_idx]]


# ---------------------------------------------------------------------------
# Orquestração principal compartilhada pelos 3 executáveis
# ---------------------------------------------------------------------------

def construir_parser_padrao(cfg: ConfigArquitetura) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            f"{cfg.titulo} — Gera buckets pré-processados (binário np.memmap e/ou Arrow) "
            "a partir do cache de profiling deduplicado."
        )
    )
    parser.add_argument(
        "--tokenizador",
        type=str,
        required=True,
        help="Caminho local do tokenizador (ex.: $TCC_DEPOSITO/m2_vocabulario/tokenizer/vocab_stjiris) ou ID HuggingFace.",
    )
    parser.add_argument(
        "--pasta-profiling",
        type=Path,
        default=None,
        help="Produto de m3_dapt/adaptacao. Padrão: $TCC_DEPOSITO/m3_dapt/adaptacao/corpus_dapt/corpus_deduplicado.",
    )
    parser.add_argument(
        "--deposito",
        type=Path,
        default=None,
        help="Pasta do profiling deduplicado. Omissão usa --pasta-profiling ou o depósito de m3_dapt/adaptacao.",
    )
    parser.add_argument(
        "--origem",
        type=Path,
        default=None,
        help="Pasta dos JSONs segmentados. Padrão: $TCC_ACERVO/json_deduplicado.",
    )
    parser.add_argument(
        "--saida",
        type=Path,
        default=None,
        help="Padrão: $TCC_DEPOSITO/<fase>/<experimento>.",
    )
    parser.add_argument(
        "--num-documentos",
        type=int,
        default=0,
        help="Número de documentos para treino (0 = todo o corpus deduplicado disponível).",
    )
    parser.add_argument(
        "--fase",
        choices=("dapt", "tapt"),
        default="dapt",
        help="dapt = ordem canônica das seções; tapt = 70%% canônico, 15%% permutado, 15%% só corpo.",
    )
    parser.add_argument(
        "--estrategia-balanceamento",
        choices=ESTRATEGIAS_BALANCEAMENTO,
        default="adaptativa",
        help="Balanceamento inter-classe/intra-classe da receita.",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=0.5,
        help="Expoente de temperatura XLM/XLM-R (0.3=XLM-R, 0.5=XLM, 0.7=suave).",
    )
    parser.add_argument(
        "--max-epocas",
        type=float,
        default=4.0,
        help="Teto rígido de épocas por classe (UniMax / Muennighoff <= 4.0).",
    )
    parser.add_argument(
        "--sem-garantir-todas-classes",
        action="store_true",
        help="Desativa o piso de pelo menos 1 representante por classe.",
    )
    parser.add_argument(
        "--usar-tipo-bruto",
        action="store_true",
        help="Usa tipo_documento bruto em vez de tipo_documento_agrupado (_outros_cauda_longa).",
    )
    parser.add_argument(
        "--organizacao",
        choices=MODOS_ORGANIZACAO,
        default="mista_adaptativa",
        help=(
            "Modificador de organização: mista_adaptativa (padrão), curriculum_easy_to_hard, "
            "anti_curriculum_hard_to_easy, stratified_batching ou diversidade_informacional."
        ),
    )
    parser.add_argument(
        "--agrupamento-buckets",
        choices=MODOS_AGRUPAMENTO,
        default="estratificados",
        help="estratificados (K buckets numerados balanceados), por_classe ou por_dificuldade.",
    )
    parser.add_argument(
        "--num-buckets",
        type=int,
        default=8,
        help="Quantidade de buckets numerados no modo estratificados (padrão: 8).",
    )
    parser.add_argument(
        "--val-ratio",
        type=float,
        default=0.05,
        help="Proporção de processos reservados para validação (zero-leakage por processo_id).",
    )
    parser.add_argument(
        "--max-length",
        type=int,
        default=cfg.max_length_padrao,
        help=f"Tamanho fixo da janela de tokens (padrão: {cfg.max_length_padrao}).",
    )
    parser.add_argument(
        "--stride",
        type=int,
        default=cfg.stride_padrao,
        help=f"Sobreposição em janelas deslizantes de documentos longos (padrão: {cfg.stride_padrao}).",
    )
    parser.add_argument(
        "--packing",
        choices=MODOS_PACKING,
        default="hibrido_equilibrado",
        help=(
            "hibrido_equilibrado e best_fit empacotam documentos inteiros na ordem de chegada; "
            "full_sentences pode continuar um documento na janela seguinte; "
            "doc_sentences isola um documento por janela."
        ),
    )
    parser.add_argument(
        "--tolerancia-sobra",
        type=float,
        default=cfg.tolerancia_sobra_padrao,
        help=(
            "Fração mínima livre na janela para iniciar outro documento; se sobrar menos que isso, "
            "fecha a janela com padding em vez de fragmentar o próximo documento "
            f"(padrão: {cfg.tolerancia_sobra_padrao})."
        ),
    )
    parser.add_argument(
        "--tolerancia-spillover",
        type=float,
        default=cfg.tolerancia_spillover_padrao,
        help=(
            "Limiar mínimo de fração nova na cauda de um documento longo; abaixo disso descarta a cauda "
            f"(padrão: {cfg.tolerancia_spillover_padrao})."
        ),
    )
    parser.add_argument(
        "--min-spillover-tokens",
        type=int,
        default=16,
        help="Mínimo absoluto de tokens novos na cauda de um documento longo (padrão: 16).",
    )
    parser.add_argument(
        "--best-fit-buffer",
        type=int,
        default=32,
        help="Prefetch do cursor no packing híbrido. Não abre bins paralelos.",
    )
    parser.add_argument(
        "--formato",
        choices=FORMATOS_SAIDA,
        default="bin",
        help="Formato de persistência dos buckets: bin (np.memmap), arrow (PyArrow IPC) ou ambos.",
    )
    parser.add_argument(
        "--dtype",
        choices=DTYPES_BIN,
        default="auto",
        help="Tipo numérico do .bin: auto (uint16 se vocab<=65535 senão int32), uint16 ou int32.",
    )
    parser.add_argument(
        "--salvar-indices-virtuais",
        action="store_true",
        default=True,
        help="Salva também os índices JSONL de cada bucket para auditoria da receita.",
    )
    parser.add_argument(
        "--sem-indices-virtuais",
        action="store_true",
        help="Não salva os JSONLs auxiliares de índice por bucket.",
    )
    parser.add_argument(
        "--usar-mini",
        action="store_true",
        help="Lê profiling_corpus_mini.jsonl da pasta de profiling (para sonda rápida).",
    )
    parser.add_argument(
        "--adicionar-bos",
        action="store_true",
        default=cfg.adicionar_bos_padrao,
        help="Prefixa bos_token_id nas janelas causais quando o tokenizador possuir BOS distinto de EOS.",
    )
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--confirmar", action="store_true")
    return parser


def executar_dataset_creator(
    args: argparse.Namespace,
    cfg: ConfigArquitetura,
    tokenizer_injetado: Any = None,
) -> dict[str, Any]:
    """Executa todo o pipeline de criação de buckets pré-processados + validação."""
    t0 = time.time()
    acervo, _, deposito_workspace = _hosts()
    if args.origem is None:
        args.origem = acervo("json_deduplicado")
    if args.pasta_profiling is None:
        args.pasta_profiling = args.deposito if args.deposito is not None else profiling_dedup_padrao()
    if args.deposito is None:
        args.deposito = args.pasta_profiling
    if args.saida is None:
        args.saida = deposito_workspace(Path(__file__))
    origem_jsons = resolver_origem_jsons(args.origem)
    eh_sonda = validar_ambiente_e_destino(
        pasta_profiling=args.pasta_profiling,
        origem_jsons=origem_jsons,
        saida=args.saida,
        num_documentos=args.num_documentos,
        usar_mini=args.usar_mini,
        confirmar=args.confirmar,
    )

    contexto = carregar_contexto_profiling(
        pasta_profiling=args.pasta_profiling,
        cfg=cfg,
        max_length=args.max_length,
        usar_mini=args.usar_mini,
    )
    tokenizer = (
        tokenizer_injetado
        if tokenizer_injetado is not None
        else carregar_tokenizador(args.tokenizador, trust_remote_code=args.trust_remote_code)
    )
    especiais = _extrair_ids_especiais(tokenizer, cfg, adicionar_bos=args.adicionar_bos)

    usar_agrupado = not args.usar_tipo_bruto
    registros = ler_registros_profiling(
        arquivo_jsonl=contexto["arquivo_jsonl"],
        cfg=cfg,
        usar_classe_agrupada=usar_agrupado,
    )
    if not registros:
        raise SystemExit(f"Nenhum registro válido encontrado em {contexto['arquivo_jsonl']}.")

    # 1. Split Treino / Validação sem data leakage por processo_id
    docs_treino_pool, docs_val, info_split = dividir_treino_validacao_por_processo(
        registros=registros,
        val_ratio=args.val_ratio,
        seed=args.seed,
    )

    # 2. Seleção por receita (inter-classe + intra-classe)
    docs_treino, stats_receita = selecionar_documentos_receita(
        registros_treino=docs_treino_pool,
        num_documentos=args.num_documentos,
        estrategia=args.estrategia_balanceamento,
        alpha=args.alpha,
        max_epocas=args.max_epocas,
        garantir_todas_classes=not args.sem_garantir_todas_classes,
        perfil_classes=contexto["perfil_classes"],
        cfg=cfg,
        seed=args.seed,
    )
    if stats_receita.get("estrategia_sem_efeito"):
        print(f"[{cfg.nome}] {stats_receita['estrategia_sem_efeito']}")

    # Portão Zero Data Leakage
    proc_treino = {d["processo_id"] for d in docs_treino}
    proc_val = {d["processo_id"] for d in docs_val}
    arqs_treino = {d["nome_do_arquivo"] for d in docs_treino}
    arqs_val = {d["nome_do_arquivo"] for d in docs_val}
    vazamento_processos = len(proc_treino & proc_val)
    vazamento_arquivos = len(arqs_treino & arqs_val)
    if vazamento_processos > 0 or vazamento_arquivos > 0:
        raise SystemExit(
            f"FALHA DE DATA LEAKAGE: processos={vazamento_processos}, arquivos={vazamento_arquivos}."
        )

    # 3. Construção dos Buckets (Treino e Validação)
    buckets_treino = construir_buckets(
        docs=docs_treino,
        num_buckets=args.num_buckets,
        agrupamento=args.agrupamento_buckets,
        organizacao=args.organizacao,
        seed=args.seed,
        prefixo="bucket",
    )
    buckets_val = (
        construir_buckets(
            docs=docs_val,
            num_buckets=max(1, min(2, args.num_buckets)),
            agrupamento="estratificados",
            organizacao="stratified_batching",
            seed=args.seed + 7919,
            prefixo="bucket_val",
        )
        if docs_val
        else []
    )

    pasta_saida = args.saida
    pasta_saida.mkdir(parents=True, exist_ok=True)
    salvar_indices = args.salvar_indices_virtuais and not args.sem_indices_virtuais

    def _processar_split(
        lista_buckets: list[tuple[str, list[dict[str, Any]], dict[str, Any]]],
        subpasta_nome: str,
        seed_base: int,
    ) -> list[dict[str, Any]]:
        subpasta = pasta_saida / subpasta_nome
        subpasta.mkdir(parents=True, exist_ok=True)
        pasta_idx = pasta_saida / "indices" / subpasta_nome
        metas: list[dict[str, Any]] = []

        for idx_b, (nome_bkt, docs_bkt, resumo_bkt) in enumerate(lista_buckets):
            if salvar_indices:
                gravar_jsonl_atomico(pasta_idx / f"{nome_bkt}.jsonl", docs_bkt)

            stats_mat: dict[str, Any] = {}
            iterador = iter_janelas_bucket(
                docs_bucket=docs_bkt,
                origem_jsons=origem_jsons,
                tokenizer=tokenizer,
                cfg=cfg,
                especiais=especiais,
                fase=args.fase,
                max_length=args.max_length,
                stride=args.stride,
                packing=args.packing,
                tolerancia_sobra=args.tolerancia_sobra,
                tolerancia_spillover=args.tolerancia_spillover,
                min_spillover_tokens=args.min_spillover_tokens,
                best_fit_buffer=args.best_fit_buffer,
                seed=seed_base + idx_b * 131,
                stats_out=stats_mat,
            )
            info_bin = gravar_bucket_stream(
                iterador_pacotes=iterador,
                pasta_buckets=subpasta,
                nome_bucket=nome_bkt,
                max_length=args.max_length,
                pad_token_id=int(especiais["pad_id"]),
                vocab_size=int(especiais["vocab_size"]),
                formato=args.formato,
                dtype_pref=args.dtype,
            )
            meta_bkt = {
                **resumo_bkt,
                **info_bin,
                "arquitetura": cfg.nome,
                "fase": args.fase,
                "wwm_compativel": cfg.eh_mlm,
                "dynamic_masking_obrigatorio": cfg.eh_mlm,
                "docs_lidos": stats_mat["docs_lidos"],
                "docs_faltantes": stats_mat["docs_faltantes"],
                "docs_sem_corpo": stats_mat["docs_sem_corpo"],
                "vistas": dict(stats_mat["vistas"]),
                "janelas_fechadas_por_tolerancia_sobra": stats_mat["janelas_fechadas_por_tolerancia_sobra"],
                "caudas_descartadas_por_spillover": stats_mat["caudas_descartadas_por_spillover"],
                "janelas_multidoc": stats_mat.get("janelas_multidoc", 0),
            }
            gravar_json_atomico(subpasta / f"{nome_bkt}.meta.json", meta_bkt)
            metas.append(meta_bkt)
            print(
                f"[{cfg.nome}:{subpasta_nome}] {nome_bkt} | docs={meta_bkt['docs_lidos']:,} "
                f"| janelas={meta_bkt['n_janelas']:,} | preench={meta_bkt['taxa_preenchimento_media']:.2%} "
                f"| sobra_pad={meta_bkt['janelas_fechadas_por_tolerancia_sobra']:,} "
                f"| spill_desc={meta_bkt['caudas_descartadas_por_spillover']:,}"
            )
        return metas

    metas_treino = _processar_split(buckets_treino, "buckets_treino", args.seed)
    metas_val = _processar_split(buckets_val, "buckets_validacao", args.seed + 50000)

    # Portões de validação consolidados + round-trip decode
    round_trip = validar_round_trip_memmap(
        pasta_buckets=pasta_saida / "buckets_treino",
        meta_buckets=metas_treino,
        tokenizer=tokenizer,
        n_amostras=5,
        seed=args.seed,
    )
    total_janelas_treino = sum(m["n_janelas"] for m in metas_treino)
    total_janelas_val = sum(m["n_janelas"] for m in metas_val)
    total_docs_lidos = sum(m["docs_lidos"] for m in metas_treino) + sum(m["docs_lidos"] for m in metas_val)
    total_faltantes = sum(m["docs_faltantes"] for m in metas_treino) + sum(m["docs_faltantes"] for m in metas_val)
    total_sem_corpo = sum(m["docs_sem_corpo"] for m in metas_treino) + sum(m["docs_sem_corpo"] for m in metas_val)
    total_tokens_uteis = sum(m.get("tokens_uteis_totais", 0) for m in metas_treino)
    preench_global_treino = (
        total_tokens_uteis / max(1, total_janelas_treino * args.max_length)
        if total_janelas_treino > 0
        else 0.0
    )
    integridade_global = all(m["integridade_bytes_ok"] for m in metas_treino + metas_val)

    manifesto = {
        "criado_em": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "arquitetura": cfg.nome,
        "eh_mlm": cfg.eh_mlm,
        "wwm_compativel": cfg.eh_mlm,
        "dynamic_masking_obrigatorio": cfg.eh_mlm,
        "modo_sonda": eh_sonda,
        "seed": args.seed,
        "tokenizador": {
            "referencia": args.tokenizador,
            "vocab_size": especiais["vocab_size"],
            "pad_token_id": especiais["pad_id"],
            "cls_token_id": especiais["cls_id"],
            "sep_token_id": especiais["sep_id"],
            "eos_token_id": especiais["eos_id"],
            "bos_token_id": especiais["bos_id"],
            "dtype_binario": resolver_dtype_binario(int(especiais["vocab_size"]), args.dtype).name,
        },
        "entradas": {
            "pasta_profiling": str(args.pasta_profiling),
            "arquivo_jsonl": str(contexto["arquivo_jsonl"]),
            "arquivo_jsonl_sha256": sha256_arquivo(contexto["arquivo_jsonl"]),
            "arquivo_perfil_arquitetura": (
                str(contexto["arquivo_perfil_arquitetura"])
                if contexto["arquivo_perfil_arquitetura"]
                else None
            ),
            "protocolo_origem": contexto["protocolo"],
            "origem_jsons": str(origem_jsons),
        },
        "receita": {
            "num_documentos": args.num_documentos,
            "fase": args.fase,
            "estrategia_balanceamento": args.estrategia_balanceamento,
            "alpha": args.alpha,
            "max_epocas": args.max_epocas,
            "garantir_todas_classes": not args.sem_garantir_todas_classes,
            "usar_classe_agrupada": usar_agrupado,
            "organizacao": args.organizacao,
            "agrupamento_buckets": args.agrupamento_buckets,
            "num_buckets": args.num_buckets,
            "val_ratio": args.val_ratio,
            "max_length": args.max_length,
            "stride": args.stride,
            "packing": args.packing,
            "tolerancia_sobra": args.tolerancia_sobra,
            "tolerancia_spillover": args.tolerancia_spillover,
            "min_spillover_tokens": args.min_spillover_tokens,
            "formato": args.formato,
            "dtype": args.dtype,
        },
        "estatisticas_selecao": stats_receita,
        "validacao_portoes": {
            "zero_leakage_processos_ok": vazamento_processos == 0,
            "zero_leakage_arquivos_ok": vazamento_arquivos == 0,
            "split_por_processo": info_split,
            "processos_treino": len(proc_treino),
            "processos_validacao": len(proc_val),
            "epocas_max_respeitado": stats_receita["max_epocas_efetivas"] <= args.max_epocas + 1e-6,
            "integridade_bytes_ok": integridade_global,
            "docs_lidos_total": total_docs_lidos,
            "docs_faltantes_total": total_faltantes,
            "docs_sem_corpo_total": total_sem_corpo,
            "taxa_perda_materializacao_pct": round(
                ((total_faltantes + total_sem_corpo) / max(1, len(docs_treino) + len(docs_val))) * 100.0,
                4,
            ),
            "total_janelas_treino": total_janelas_treino,
            "total_janelas_validacao": total_janelas_val,
            "taxa_preenchimento_media_treino": round(preench_global_treino, 4),
            "razao_tamanho_buckets_treino": (
                round(
                    max(m["n_documentos"] for m in metas_treino)
                    / max(1, min(m["n_documentos"] for m in metas_treino)),
                    4,
                )
                if metas_treino and any(m["n_documentos"] > 0 for m in metas_treino)
                else None
            ),
            "spans_round_trip_ok": all(a.get("spans_ok") is not False for a in round_trip),
            "amostras_round_trip": round_trip,
        },
        "contrato_pretreino": {
            "dapt_uma_epoca": (
                "Com num_documentos=0 cada documento de treino entra uma vez "
                "(Gururangan et al., ACL 2020)."
            ),
            "warmup_mista": {
                "fracao_interna": FRACAO_WARMUP_MISTA if args.organizacao == "mista_adaptativa" else 0.0,
                "altera_contagem_dos_buckets": False,
                "ordem": (
                    "Os 15% mais fáceis de cada bucket abrem o arquivo, intercalados por tipo. "
                    "O restante alterna documento denso e documento leve."
                    if args.organizacao == "mista_adaptativa"
                    else "Esta organização não aplica warmup interno."
                ),
            },
            "ancora_de_classe": (
                "Um processo por classe permanece no treino. A validação é sorteada "
                "só entre os demais processos."
            ),
            "atencao": {
                "arquivo": "<bucket>.spans",
                "layout": (
                    f"[n_janelas, {MAX_SPANS_POR_JANELA}, 2] int32. "
                    "Pares (inicio, fim) exclusivos dentro do input_ids. -1 preenche o resto."
                ),
                "separador_id": especiais["sep_id"] if cfg.eh_mlm else especiais["eos_id"],
                "instrucao": (
                    "Monte a máscara em bloco a partir de spans. Um collator que atende "
                    "a janela inteira mistura documentos empacotados na mesma linha."
                ),
            },
            "packing": {
                "hibrido_equilibrado": (
                    "Documentos inteiros na ordem de chegada. O primeiro que não cabe "
                    "fecha a janela com padding."
                ),
                "best_fit": "Mesma política do híbrido. Não há bins paralelos.",
                "full_sentences": "Pode continuar um documento na janela seguinte.",
                "doc_sentences": "Um documento por janela, com stride nos documentos longos.",
            },
        },
        "buckets_treino": metas_treino,
        "buckets_validacao": metas_val,
        "tempo_total_segundos": round(time.time() - t0, 2),
    }

    caminho_manifesto = pasta_saida / "receita_manifesto.json"
    gravar_json_atomico(caminho_manifesto, manifesto)
    print(
        f"[{cfg.nome}] concluido em {manifesto['tempo_total_segundos']}s | "
        f"janelas_treino={total_janelas_treino:,} | janelas_val={total_janelas_val:,} | "
        f"preenchimento={preench_global_treino:.2%} | manifesto={caminho_manifesto}"
    )
    if not integridade_global:
        raise SystemExit(
            f"Integridade de bytes falhou. O manifesto registra os buckets: {caminho_manifesto}"
        )
    if round_trip and any(a.get("spans_ok") is False for a in round_trip):
        raise SystemExit(
            f"Spans fora do comprimento da janela. Veja amostras_round_trip em {caminho_manifesto}"
        )
    return manifesto
