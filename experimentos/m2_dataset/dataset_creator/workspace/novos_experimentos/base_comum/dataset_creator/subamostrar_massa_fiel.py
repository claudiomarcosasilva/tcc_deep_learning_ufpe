#!/usr/bin/env python3
"""Subamostragem fiel à distribuição + auditoria e comparação de massas do PJe.

Internaliza em um único módulo de `novos_experimentos/base_comum/dataset_creator/`:
- as funções de sumarização, comparação de agregados, Distância de Variação Total
  (TV), índice de riqueza por postos (0,45 * comprimento + 0,40 * Guiraud +
  0,15 * densidade lexical) e projeções entre massas de
  `docs/relatorio_entrega_final/tratamento_dados/scripts/01..04_*.py`;
- a lógica de seleção intra-classe (`peso_intra` / assinatura), composição DAPT/TAPT
  e intercalação estratificada de `05_montar_dataset.py`;
- alocação proporcional exata por maiores restos (Método de Hamilton) +
  estratificação intra-classe por `(faixa_curriculum, classe_densidade, bucket_mlm_64)`,
  permitindo gerar subamostras de qualquer tamanho (ex.: `250000`, `150000`, `100000`)
  preservando ao máximo a distribuição original e gerando todos os JSONs consumidos
  pelo treino e pelo caderno `comparacao_massas_(1).ipynb`.

Subcomandos:
  subamostrar      Cria subamostra fiel (`corpus.jsonl`, `manifesto.json`,
                   `profiling_corpus.jsonl`, `perfil_classes.json`, `bert_profiling.json`,
                   `sumario_jsonl.json`, `comparacao_agregados.json`,
                   `comparacao_agregados_improved.json`).
  comparar         Gera `comparacao_agregados.json` e `comparacao_agregados_improved.json`.
  sumarizar-jsonl  Gera sumário de distribuição de qualquer `profiling_corpus.jsonl`.
  auditar-buckets  Audita `bucket_*.jsonl` contra uma massa de referência.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import socket
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable


_BASE_COMUM = Path(__file__).resolve().parents[1]
if str(_BASE_COMUM) not in sys.path:
    sys.path.insert(1, str(_BASE_COMUM))

try:
    from protocolo import REPO, em_demiurgo, gravar  # noqa: E402
except ImportError:
    REPO = Path(__file__).resolve().parents[3]

    def em_demiurgo() -> bool:
        return "demiurgo" in socket.gethostname().lower()

    def gravar(pasta: Path, registro: dict[str, Any]) -> None:
        destino = Path(pasta) / "protocolo.jsonl"
        destino.parent.mkdir(parents=True, exist_ok=True)
        with destino.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(registro, ensure_ascii=False) + "\n")


SUMARIOS_PADRAO = REPO / "docs" / "relatorio_entrega_final" / "tratamento_dados" / "sumarios"


def _hosts():
    import sys

    raiz = str(REPO / "scripts_experimentos")
    if raiz not in sys.path:
        sys.path.insert(0, raiz)
    from _comum.hosts import acervo, deposito, deposito_workspace

    return acervo, deposito, deposito_workspace


def corpus_dedup_padrao() -> Path:
    _, deposito, _ = _hosts()
    return deposito("m3_dapt", "adaptacao", "corpus_dapt", "corpus_deduplicado")


def corpus_fonte_padrao() -> Path:
    _, deposito, _ = _hosts()
    return deposito("m2_dataset", "dataset_creator", "dapt_mlm_455953", "corpus.jsonl")


def perfil_dir_padrao() -> Path:
    _, deposito, _ = _hosts()
    return deposito("m3_dapt", "adaptacao", "corpus_dapt")


def deposito_dataset() -> Path:
    _, deposito, _ = _hosts()
    return deposito("m2_dataset", "dataset_creator")

PESO_COMPRIMENTO = 0.45
PESO_GUIRAUD = 0.40
PESO_DENSIDADE = 0.15

SONDA_LIMITE = 20_000
ASSINATURA_CHEIA = 15
PENALIDADE_ASSINATURA = 0.05
CORPO_MINIMO_TAPT = 30
TAMANHO_JANELA_MLM = 512

MASSAS_PADRAO = (
    "corpus_1042000",
    "corpus_total",
    "corpus_deduplicado",
    "corpus_150000",
    "corpus_50000",
    "corpus_25000",
)

PARES_AGREGADOS_PADRAO = (
    ("corpus_1042000", "corpus_deduplicado"),
    ("corpus_deduplicado", "corpus_150000"),
    ("corpus_deduplicado", "corpus_50000"),
    ("corpus_deduplicado", "corpus_25000"),
    ("corpus_150000", "corpus_50000"),
    ("corpus_50000", "corpus_25000"),
    ("corpus_1042000", "corpus_total"),
)

PROJECOES_IMPROVED_PADRAO = (
    ("corpus_1042000", "corpus_deduplicado"),
    ("corpus_deduplicado", "corpus_150000"),
    ("corpus_deduplicado", "corpus_50000"),
    ("corpus_deduplicado", "corpus_25000"),
)

CONTINUAS_SUMARIO = (
    "temperatura_documento",
    "score_dificuldade",
    "percentil_dificuldade_global",
    "peso_intra",
)

DISCRETAS_SUMARIO = (
    "tipo_documento",
    "classe_densidade",
    "faixa_curriculum",
    "elegivel_so_corpo",
    "spillover_mlm_menor_3pct",
    "bucket_mlm_64",
)


# ---------------------------------------------------------------------------
# Utilitários atômicos e guardas de segurança
# ---------------------------------------------------------------------------

def gravar_json_atomico(caminho: Path, payload: Any) -> None:
    caminho.parent.mkdir(parents=True, exist_ok=True)
    tmp = caminho.with_name(f".{caminho.name}.{os.getpid()}.tmp")
    try:
        with tmp.open("w", encoding="utf-8") as fh:
            json.dump(payload, fh, ensure_ascii=False, indent=2, allow_nan=False)
            fh.write("\n")
        os.replace(tmp, caminho)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


def carregar_json_opcional(pasta: Path, nome: str) -> dict[str, Any] | None:
    caminho = pasta / nome
    if not caminho.is_file():
        return None
    return json.loads(caminho.read_text(encoding="utf-8"))


def validar_seguranca(
    perfil_path: Path,
    saida_path: Path,
    origem_path: Path | None,
    tamanho: int,
    confirmar: bool,
    apenas_conferir: bool,
    textos_limpos_dir: Path | None = None,
) -> None:
    saida_str = str(saida_path.resolve())
    for proibido in ("/dados_experimentos", "/datasets", "/volume/sdb2"):
        if proibido in saida_str:
            raise SystemExit(
                f"ERRO: saída proibida ({saida_path}). Nunca grave em dados_experimentos/, /datasets ou /volume/sdb2."
            )
    eh_tmp = saida_str.startswith("/tmp") or str(perfil_path.resolve()).startswith("/tmp")
    if em_demiurgo() and not eh_tmp:
        if perfil_path.name == "profiling_corpus.jsonl" and not apenas_conferir:
            raise SystemExit(
                "No Demiurgo a varredura integral de profiling_corpus.jsonl para geração pesada exige Neuron "
                "(ou use --conferir para inspecionar a projeção por perfil_classes.json, ou profiling_corpus_mini.jsonl)."
            )
        for entrada in (origem_path, textos_limpos_dir):
            if entrada is None:
                continue
            orig_str = str(entrada)
            if ("dados_experimentos" in orig_str or orig_str.startswith("/datasets")) and "dados_experimentos_mini" not in orig_str:
                if tamanho > SONDA_LIMITE and not apenas_conferir:
                    raise SystemExit("No Demiurgo não grave acima de 20.000 docs lendo do acervo NFS.")
    if not apenas_conferir and not eh_tmp and tamanho > SONDA_LIMITE and not confirmar:
        raise SystemExit(
            f"Tamanho solicitado ({tamanho}) acima de {SONDA_LIMITE}: confirme explicitamente com --confirmar."
        )


# ---------------------------------------------------------------------------
# Bloco 1: Funções internalizadas de distribuição, riqueza e projeção
# (Equivalentes a docs/relatorio_entrega_final/tratamento_dados/scripts/01..04)
# ---------------------------------------------------------------------------

def fatias_tipo(perfil: dict[str, Any]) -> dict[str, float]:
    tipos = perfil.get("tipos") or {}
    contagem: dict[str, float] = {}
    for nome, dados in tipos.items():
        if not isinstance(dados, dict):
            continue
        n = dados.get("n_medido")
        if n is None:
            n = dados.get("n_usado") or 0
        contagem[nome] = float(n)
    total = sum(contagem.values()) or 1.0
    return {nome: n / total for nome, n in contagem.items()}


def fatias_contador(contagem: dict[str, int | float]) -> dict[str, float]:
    total = float(sum(contagem.values())) or 1.0
    return {str(k): float(v) / total for k, v in contagem.items()}


def distancia_variacao(p: dict[str, float], q: dict[str, float]) -> float:
    chaves = set(p) | set(q)
    return 0.5 * sum(abs(p.get(k, 0.0) - q.get(k, 0.0)) for k in chaves)


def tipos_ausentes(origem: dict[str, float], destino: dict[str, float]) -> list[dict[str, Any]]:
    sumidos = [
        {"tipo": nome, "fatia_na_origem": round(fatia, 6)}
        for nome, fatia in origem.items()
        if nome not in destino
    ]
    sumidos.sort(key=lambda item: item["fatia_na_origem"], reverse=True)
    return sumidos


def topo(fatias: dict[str, float], k: int = 12) -> list[dict[str, Any]]:
    ordem = sorted(fatias.items(), key=lambda item: item[1], reverse=True)[:k]
    return [{"tipo": nome, "fatia": round(fatia, 6)} for nome, fatia in ordem]


def bloco_bert(bert: dict[str, Any] | None) -> dict[str, Any]:
    if not bert:
        return {}
    geral = bert.get("geral") or {}
    volume = geral.get("volume") or {}
    ocupacao = geral.get("metrica_ocupacao_janelas") or {}
    packing = geral.get("metrica_packing_e_spillover") or {}
    densidade = geral.get("metrica_densidade_informacao") or {}
    curriculum = geral.get("metrica_curriculum") or {}
    return {
        "n_classes_detectadas": bert.get("n_classes_detectadas"),
        "tamanho_janela_tokens": bert.get("tamanho_janela_tokens"),
        "n_documentos": volume.get("n_documentos"),
        "total_janelas_geradas": volume.get("total_janelas_geradas"),
        "tokens_estimados_totais": volume.get("tokens_estimados_totais"),
        "ieot": ocupacao.get("ieot_eficiencia_tensorial"),
        "taxa_desperdicio_padding": ocupacao.get("taxa_desperdicio_padding"),
        "tokens_uteis_por_janela": ocupacao.get("tokens_uteis_por_janela"),
        "economia_janelas_packing_pct": packing.get("economia_janelas_packing_pct"),
        "ieot_projetado_com_packing": packing.get("ieot_projetado_com_packing"),
        "proporcao_spillover_menor_3pct": packing.get("proporcao_spillover_menor_3pct"),
        "diuj": densidade.get("diuj_densidade_info_util_por_janela"),
        "temperatura_documento_media": densidade.get("temperatura_documento_media"),
        "guiraud_doc_medio": densidade.get("guiraud_doc_medio"),
        "score_dificuldade_medio": curriculum.get("score_dificuldade_medio"),
        "faixas_curriculum": curriculum.get("distribuicao_faixas") or {},
        "classe_densidade": geral.get("distribuicao_classe_densidade") or {},
        "preenchimento_quartis": geral.get("distribuicao_faixas_preenchimento_quartis") or {},
        "buckets_comprimento": geral.get("distribuicao_buckets_comprimento") or {},
    }


def resumir_agregado(nome: str, pasta: Path) -> dict[str, Any]:
    """Formato idêntico ao de `01_sumarizar_agregados.py`."""
    perfil = carregar_json_opcional(pasta, "perfil_classes.json")
    bert = carregar_json_opcional(pasta, "bert_profiling.json")
    protocolo = carregar_json_opcional(pasta, "protocolo.json")
    if perfil is None and bert is None:
        return {"pasta": nome, "ausente": True}
    fatias = fatias_tipo(perfil or {})
    return {
        "pasta": nome,
        "ausente": False,
        "pos_deduplicacao": None if perfil is None else perfil.get("pos_deduplicacao"),
        "n_lidos": None if perfil is None else perfil.get("n_lidos"),
        "n_tipos_perfil": None if perfil is None else perfil.get("n_tipos"),
        "n_processos_unicos": None if perfil is None else perfil.get("n_processos_unicos"),
        "n_ilegivel": None if perfil is None else perfil.get("n_ilegivel"),
        "protocolo": (protocolo or {}).get("metricas"),
        "soma_n_medido": None
        if not fatias
        else round(
            sum(
                float((perfil.get("tipos") or {}).get(tipo, {}).get("n_medido") or 0)
                for tipo in fatias
            ),
            1,
        ),
        "fatias_tipo": {k: round(v, 8) for k, v in fatias.items()},
        "topo_tipos": topo(fatias),
        "bert": bloco_bert(bert),
    }


def postos(valores: list[float]) -> list[float]:
    n = len(valores)
    if n <= 1:
        return [0.5 for _ in valores]
    ordem = sorted(range(n), key=lambda i: valores[i])
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        valor = valores[ordem[i]]
        while j + 1 < n and valores[ordem[j + 1]] == valor:
            j += 1
        posto = 0.5 * (i + j) / (n - 1)
        for k in range(i, j + 1):
            ranks[ordem[k]] = posto
        i = j + 1
    return ranks


def bloco_tipo(nome: str, perfil: dict[str, Any], bert: dict[str, Any] | None) -> dict[str, Any]:
    bert = bert or {}
    densidade = bert.get("metrica_densidade_informacao") or {}
    ocupacao = bert.get("metrica_ocupacao_janelas") or {}
    curriculum = bert.get("metrica_curriculum") or {}
    palavras = float(perfil.get("media_palavras_gt3") or 0.0)
    unicas = float(perfil.get("media_unicas_gt3") or 0.0)
    lexical = (
        unicas / palavras
        if palavras
        else float(densidade.get("densidade_lexical_gt3_media") or 0.0)
    )
    mediana = perfil.get("mediana_tokens_mlm")
    if mediana is None:
        comprimento = palavras * 1.35
        comprimento_fonte = "media_palavras_gt3 * 1,35"
    else:
        comprimento = float(mediana)
        comprimento_fonte = "mediana_tokens_mlm"
    guiraud = densidade.get("guiraud_doc_medio")
    if guiraud is None:
        guiraud = float(perfil.get("riqueza") or 0.0)
        guiraud_fonte = "riqueza_de_classe"
    else:
        guiraud = float(guiraud)
        guiraud_fonte = "guiraud_doc_medio"
    return {
        "tipo": nome,
        "n": int(perfil.get("n_medido") or 0),
        "riqueza_classe": perfil.get("riqueza"),
        "temperatura_classe": perfil.get("temperatura"),
        "score_cota": perfil.get("score"),
        "comprimento": round(comprimento, 4),
        "comprimento_fonte": comprimento_fonte,
        "guiraud": round(guiraud, 4),
        "guiraud_fonte": guiraud_fonte,
        "densidade_lexical": round(lexical, 6),
        "ieot": ocupacao.get("ieot_eficiencia_tensorial"),
        "diuj": densidade.get("diuj_densidade_info_util_por_janela"),
        "temperatura_documento_media": densidade.get("temperatura_documento_media"),
        "score_dificuldade_medio": curriculum.get("score_dificuldade_medio"),
    }


def aplicar_indice(linhas: list[dict[str, Any]]) -> None:
    if not linhas:
        return
    r_comp = postos([float(item["comprimento"]) for item in linhas])
    r_gui = postos([float(item["guiraud"]) for item in linhas])
    r_den = postos([float(item["densidade_lexical"]) for item in linhas])
    for item, rc, rg, rd in zip(linhas, r_comp, r_gui, r_den):
        indice = PESO_COMPRIMENTO * rc + PESO_GUIRAUD * rg + PESO_DENSIDADE * rd
        item["posto_comprimento"] = round(rc, 6)
        item["posto_guiraud"] = round(rg, 6)
        item["posto_densidade_lexical"] = round(rd, 6)
        item["indice_riqueza"] = round(indice, 6)


def resumir_improved(nome: str, pasta: Path) -> dict[str, Any]:
    """Formato idêntico ao de `04_comparacao_agregados_improved.py`."""
    perfil = carregar_json_opcional(pasta, "perfil_classes.json") or {}
    bert = carregar_json_opcional(pasta, "bert_profiling.json") or {}
    tipos_perfil = perfil.get("tipos") or {}
    classes_bert = bert.get("classes") or {}
    linhas = [
        bloco_tipo(tipo, dados, classes_bert.get(tipo) if isinstance(classes_bert, dict) else None)
        for tipo, dados in tipos_perfil.items()
        if isinstance(dados, dict)
    ]
    aplicar_indice(linhas)
    total = sum(item["n"] for item in linhas) or 1
    for item in linhas:
        item["fatia"] = round(item["n"] / total, 8)
    linhas.sort(key=lambda item: item["n"], reverse=True)
    geral = bert.get("geral") or {}
    ocupacao = geral.get("metrica_ocupacao_janelas") or {}
    return {
        "pasta": nome,
        "n_lidos": perfil.get("n_lidos"),
        "n_tipos": perfil.get("n_tipos"),
        "n_processos_unicos": perfil.get("n_processos_unicos"),
        "pos_deduplicacao": perfil.get("pos_deduplicacao"),
        "ieot": ocupacao.get("ieot_eficiencia_tensorial"),
        "tipos": linhas,
    }


def projetar(origem: dict[str, Any], destino: dict[str, Any]) -> dict[str, Any]:
    """Projeção entre massas no formato consumido pelo `comparacao_massas_(1).ipynb`."""
    n_destino = sum(item["n"] for item in destino["tipos"]) or 1
    mapa_destino = {item["tipo"]: item for item in destino["tipos"]}
    mapa_origem = {item["tipo"]: item for item in origem["tipos"]}
    chaves = set(mapa_origem) | set(mapa_destino)
    linhas = []
    for tipo in chaves:
        base = mapa_origem.get(tipo)
        obs = mapa_destino.get(tipo)
        fatia = 0.0 if base is None else float(base["fatia"])
        projetado = fatia * n_destino
        observado = 0 if obs is None else int(obs["n"])
        linhas.append(
            {
                "tipo": tipo,
                "fatia_origem": round(fatia, 8),
                "projetado": round(projetado, 2),
                "observado": observado,
                "residuo": round(observado - projetado, 2),
                "indice_riqueza_origem": None if base is None else base["indice_riqueza"],
                "indice_riqueza_destino": None if obs is None else obs["indice_riqueza"],
            }
        )
    linhas.sort(key=lambda item: abs(item["residuo"]), reverse=True)
    return {
        "origem": origem["pasta"],
        "destino": destino["pasta"],
        "n_origem": origem.get("n_lidos"),
        "n_destino": destino.get("n_lidos"),
        "tipos": linhas,
    }


def gerar_pacote_comparacao(
    mapa_massas: dict[str, Path],
    pares_agregados: list[tuple[str, str]],
    pares_improved: list[tuple[str, str]],
) -> tuple[dict[str, Any], dict[str, Any]]:
    massas_agr = {nome: resumir_agregado(nome, pasta) for nome, pasta in mapa_massas.items()}
    pares_out = []
    for origem, destino in pares_agregados:
        if origem not in massas_agr or destino not in massas_agr:
            continue
        po = massas_agr[origem].get("fatias_tipo") or {}
        pd = massas_agr[destino].get("fatias_tipo") or {}
        if not po or not pd:
            continue
        ausentes = tipos_ausentes(po, pd)
        pares_out.append(
            {
                "origem": origem,
                "destino": destino,
                "distancia_variacao_total": round(distancia_variacao(po, pd), 6),
                "tipos_na_origem": len(po),
                "tipos_no_destino": len(pd),
                "tipos_que_saem": ausentes[:20],
                "fatia_que_sai": round(sum(item["fatia_na_origem"] for item in ausentes), 6),
            }
        )
    doc_agregados = {"massas": massas_agr, "pares": pares_out}

    massas_imp = {nome: resumir_improved(nome, pasta) for nome, pasta in mapa_massas.items()}
    doc_improved = {
        "metodo": {
            "indice_riqueza": (
                "Dentro de cada massa, posto do tipo entre os tipos. "
                "0,45 * posto(comprimento) + 0,40 * posto(Guiraud) + "
                "0,15 * posto(unicas/palavras). Os pesos são os de "
                "score_dificuldade em 03_profiling_corpus.py."
            ),
            "comprimento": "mediana_tokens_mlm; se ausente, media_palavras_gt3 * 1,35",
            "guiraud": "guiraud_doc_medio do bert_profiling; se ausente, riqueza de classe",
            "projecao": "fatia do tipo na massa maior, multiplicada pelo tamanho da menor",
            "deduplicacao": (
                "06_deduplicacao_tfidf_template.py: Template Masking no estilo "
                "Drain e TF-IDF L2 de n-gramas 2–4 com leader clustering intra-classe"
            ),
        },
        "massas": massas_imp,
        "projecoes": [
            projetar(massas_imp[orig], massas_imp[dest])
            for orig, dest in pares_improved
            if orig in massas_imp
            and dest in massas_imp
            and massas_imp[orig].get("tipos")
            and massas_imp[dest].get("tipos")
        ],
    }
    return doc_agregados, doc_improved


def faixa_decimal(valor: float) -> str:
    if valor < 0:
        return "abaixo_0"
    if valor >= 1:
        return "1_ou_mais"
    inicio = int(valor * 10) / 10
    fim = inicio + 0.1
    return f"{inicio:.1f}_{fim:.1f}"


def faixa_tokens(valor: float) -> str:
    if valor < 0:
        return "invalido"
    degrau = int(valor // 128) * 128
    if degrau >= 2048:
        return "02048_mais"
    return f"{degrau:05d}_{degrau + 128:05d}"


def sumarizar_profiling_registros(
    docs: Iterable[dict[str, Any]],
    arquivo_ref: str,
    limite: int = 0,
    invalidas: int = 0,
) -> dict[str, Any]:
    """Sumariza registros de profiling no formato exato de `02_sumarizar_profiling_jsonl.py`."""
    discretas = {campo: Counter() for campo in DISCRETAS_SUMARIO}
    continuas = {nome: Counter() for nome in CONTINUAS_SUMARIO}
    tokens: Counter[str] = Counter()
    linhas = 0
    for doc in docs:
        if limite and linhas >= limite:
            break
        linhas += 1
        for campo, contador in discretas.items():
            contador[str(doc.get(campo))] += 1
        for campo in CONTINUAS_SUMARIO:
            valor = doc.get(campo)
            if isinstance(valor, (int, float)):
                continuas[campo][faixa_decimal(float(valor))] += 1
            else:
                continuas[campo]["ausente"] += 1
        bruto = doc.get("tokens_estimados")
        if bruto is None:
            bruto = doc.get("tokens_estimados_mlm")
        if isinstance(bruto, (int, float)):
            tokens[faixa_tokens(float(bruto))] += 1
        else:
            tokens["ausente"] += 1
    return {
        "arquivo": arquivo_ref,
        "linhas": linhas,
        "invalidas": invalidas,
        "limite": limite or None,
        "discretas": {k: dict(v) for k, v in discretas.items()},
        "faixas": {k: dict(v) for k, v in continuas.items()},
        "tokens_estimados": dict(tokens),
    }


def sumarizar_profiling_jsonl(caminho: Path, limite: int = 0) -> dict[str, Any]:
    invalidas = 0

    def _iter_docs() -> Iterable[dict[str, Any]]:
        nonlocal invalidas
        with caminho.open(encoding="utf-8") as arquivo:
            for linha in arquivo:
                linha = linha.strip()
                if not linha:
                    continue
                try:
                    yield json.loads(linha)
                except json.JSONDecodeError:
                    invalidas += 1

    return sumarizar_profiling_registros(_iter_docs(), str(caminho), limite=limite, invalidas=invalidas)


def auditar_buckets_dir(
    pasta_buckets: Path,
    referencia_fatias: dict[str, float] | None = None,
    limite: int = 0,
) -> dict[str, Any]:
    """Equivalente internalizado de `03_sumarizar_buckets.py`."""
    resumos = []
    for caminho in sorted(pasta_buckets.glob("bucket_*.jsonl")):
        tipo: Counter[str] = Counter()
        densidade: Counter[str] = Counter()
        curriculum: Counter[str] = Counter()
        score: Counter[str] = Counter()
        linhas = 0
        with caminho.open(encoding="utf-8") as arquivo:
            for linha in arquivo:
                if limite and linhas >= limite:
                    break
                linha = linha.strip()
                if not linha:
                    continue
                doc = json.loads(linha)
                linhas += 1
                tipo[str(doc.get("tipo_documento"))] += 1
                densidade[str(doc.get("classe_densidade"))] += 1
                curriculum[str(doc.get("faixa_curriculum"))] += 1
                valor = doc.get("score_dificuldade")
                if isinstance(valor, (int, float)):
                    score[faixa_decimal(float(valor))] += 1
        fatias_b = fatias_contador(dict(tipo))
        resumos.append(
            {
                "arquivo": caminho.name,
                "linhas": linhas,
                "tipo_documento": dict(tipo),
                "classe_densidade": dict(densidade),
                "faixa_curriculum": dict(curriculum),
                "score_dificuldade": dict(score),
                "distancia_variacao_total_vs_deduplicado": (
                    round(distancia_variacao(fatias_b, referencia_fatias), 6)
                    if referencia_fatias
                    else None
                ),
            }
        )
    return {"buckets": resumos}


# ---------------------------------------------------------------------------
# Bloco 2: Recálculo de `perfil_classes.json` e `bert_profiling.json`
# ---------------------------------------------------------------------------

def _quantil(valores_ord: list[float], q: float) -> float:
    if not valores_ord:
        return 0.0
    if len(valores_ord) == 1:
        return float(valores_ord[0])
    pos = q * (len(valores_ord) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return float(valores_ord[lo])
    frac = pos - lo
    return float(valores_ord[lo] * (1.0 - frac) + valores_ord[hi] * frac)


def _faixa_quartil_preenchimento(val: float) -> str:
    if val < 0.25:
        return "0.00_0.25"
    if val < 0.50:
        return "0.25_0.50"
    if val < 0.75:
        return "0.50_0.75"
    return "0.75_1.00"


def _dist_prop(counter: Counter[str], total: int) -> dict[str, dict[str, Any]]:
    tot = max(total, 1)
    return {
        k: {"contagem": int(v), "proporcao": round(v / tot, 6)}
        for k, v in counter.items()
    }


def _agregar_bloco_bert(
    docs: list[dict[str, Any]],
    total_docs_global: int,
    total_janelas_global: int,
    total_tokens_global: float,
) -> dict[str, Any]:
    n_docs = len(docs)
    tokens_tot = 0.0
    janelas_tot = 0
    palavras_tot = 0
    palavras_gt3_tot = 0.0
    unicas_gt3_tot = 0.0
    elegiveis_so_corpo = 0
    docs_spill_menor_3 = 0
    soma_preench_simples = 0.0
    soma_preench_ultima = 0.0
    soma_temp_doc = 0.0
    soma_guiraud = 0.0
    soma_score_dif = 0.0
    soma_dens_lex = 0.0

    cnt_curriculum: Counter[str] = Counter()
    cnt_fatores: Counter[str] = Counter()
    cnt_quartis: Counter[str] = Counter()
    cnt_densidade: Counter[str] = Counter()
    cnt_buckets: Counter[str] = Counter()

    for d in docs:
        tok = float(d.get("tokens_estimados_mlm") if d.get("tokens_estimados_mlm") is not None else (d.get("tokens_estimados") or 0.0))
        jan = int(d.get("numero_janelas_deslizantes") or max(1, math.ceil(tok / TAMANHO_JANELA_MLM)))
        p_tot = int(d.get("palavras_totais") or 0)
        p_gt3 = float(d.get("palavras_gt3") or 0.0)
        u_gt3 = float(d.get("unicas_gt3") or 0.0)

        tokens_tot += tok
        janelas_tot += jan
        palavras_tot += p_tot
        palavras_gt3_tot += p_gt3
        unicas_gt3_tot += u_gt3

        if d.get("elegivel_so_corpo"):
            elegiveis_so_corpo += 1
        if d.get("spillover_mlm_menor_3pct"):
            docs_spill_menor_3 += 1

        p_win = float(d.get("preenchimento_janela_deslizante") or min(1.0, tok / (max(jan, 1) * TAMANHO_JANELA_MLM)))
        p_ult = float(d.get("preenchimento_ultima_janela_mlm") or p_win)
        soma_preench_simples += p_win
        soma_preench_ultima += p_ult
        soma_temp_doc += float(d.get("temperatura_documento") or 0.0)
        gui = d.get("guiraud_doc")
        if gui is None and p_gt3 > 0:
            gui = u_gt3 / math.sqrt(p_gt3)
        soma_guiraud += float(gui or 0.0)
        soma_score_dif += float(d.get("score_dificuldade") or 0.0)
        dens_lex = d.get("razao_conteudo_gt3")
        if dens_lex is None:
            dens_lex = (u_gt3 / p_gt3) if p_gt3 > 0 else 0.0
        soma_dens_lex += float(dens_lex)

        cnt_curriculum[str(d.get("faixa_curriculum") or "desconhecido")] += 1
        fat = (d.get("fatores") or {}).get("mlm", 1)
        cnt_fatores[str(fat)] += 1
        cnt_quartis[_faixa_quartil_preenchimento(p_win)] += 1
        cnt_densidade[str(d.get("classe_densidade") or "desconhecido")] += 1
        cnt_buckets[str(d.get("bucket_mlm_64") or faixa_tokens(tok))] += 1

    jan_safe = max(janelas_tot, 1)
    doc_safe = max(n_docs, 1)
    ieot = min(1.0, tokens_tot / (jan_safe * TAMANHO_JANELA_MLM))
    janelas_pack = max(1, math.ceil(tokens_tot / TAMANHO_JANELA_MLM))
    econ_pack = max(0.0, (1.0 - (janelas_pack / jan_safe)) * 100.0)

    return {
        "volume": {
            "n_documentos": n_docs,
            "share_documentos_corpus": round(n_docs / max(total_docs_global, 1), 6),
            "total_janelas_geradas": janelas_tot,
            "share_janelas_corpus": round(janelas_tot / max(total_janelas_global, 1), 6),
            "tokens_estimados_totais": round(tokens_tot, 1),
            "share_tokens_corpus": round(tokens_tot / max(total_tokens_global, 1.0), 6),
            "palavras_totais": palavras_tot,
            "palavras_gt3_totais": round(palavras_gt3_tot, 1),
            "n_elegiveis_so_corpo": elegiveis_so_corpo,
        },
        "metrica_ocupacao_janelas": {
            "ieot_eficiencia_tensorial": round(ieot, 4),
            "taxa_desperdicio_padding": round(max(0.0, 1.0 - ieot), 4),
            "preenchimento_medio_simples": round(soma_preench_simples / doc_safe, 4),
            "preenchimento_ultima_janela_medio": round(soma_preench_ultima / doc_safe, 4),
            "fator_multiplicacao_janelas_por_doc": round(janelas_tot / doc_safe, 4),
            "tokens_uteis_por_janela": round(tokens_tot / jan_safe, 2),
        },
        "metrica_packing_e_spillover": {
            "janelas_doc_sentences": janelas_tot,
            "janelas_full_sentences_estimadas": janelas_pack,
            "economia_janelas_packing_pct": round(econ_pack, 2),
            "ieot_projetado_com_packing": 1.0,
            "docs_com_spillover_menor_3pct": docs_spill_menor_3,
            "proporcao_spillover_menor_3pct": round(docs_spill_menor_3 / doc_safe, 6),
        },
        "metrica_densidade_informacao": {
            "diuj_densidade_info_util_por_janela": round(unicas_gt3_tot / jan_safe, 4),
            "densidade_lexical_gt3_media": round(soma_dens_lex / doc_safe, 4),
            "temperatura_documento_media": round(soma_temp_doc / doc_safe, 4),
            "guiraud_doc_medio": round(soma_guiraud / doc_safe, 4),
            "unicas_gt3_por_documento": round(unicas_gt3_tot / doc_safe, 2),
        },
        "metrica_curriculum": {
            "score_dificuldade_medio": round(soma_score_dif / doc_safe, 6),
            "distribuicao_faixas": _dist_prop(cnt_curriculum, n_docs),
        },
        "distribuicao_fatores_janela": _dist_prop(cnt_fatores, n_docs),
        "distribuicao_faixas_preenchimento_quartis": _dist_prop(cnt_quartis, n_docs),
        "distribuicao_classe_densidade": _dist_prop(cnt_densidade, n_docs),
        "distribuicao_buckets_comprimento": _dist_prop(cnt_buckets, n_docs),
    }


def _extrair_processo_chave(doc: dict[str, Any]) -> str:
    pid = doc.get("processo_id")
    if isinstance(pid, str) and pid:
        return pid
    nome = str(doc.get("nome_do_arquivo") or "")
    digs = "".join(c for c in nome[:25] if c.isdigit())
    return digs[:20] if len(digs) >= 20 else nome[:20]


def recalcular_perfis_subamostra(
    docs: list[dict[str, Any]],
    perfil_origem: dict[str, Any] | None,
    bert_origem: dict[str, Any] | None,
    origem_jsonl_ref: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Recalcula `perfil_classes.json` e `bert_profiling.json` exatos sobre os docs da subamostra."""
    por_tipo: dict[str, list[dict[str, Any]]] = defaultdict(list)
    processos_globais: set[str] = set()
    total_tokens = 0.0
    total_janelas = 0

    for d in docs:
        t = str(d.get("tipo_documento") or "__sem_cat")
        por_tipo[t].append(d)
        proc = _extrair_processo_chave(d)
        if proc:
            processos_globais.add(proc)
        tok = float(d.get("tokens_estimados_mlm") if d.get("tokens_estimados_mlm") is not None else (d.get("tokens_estimados") or 0.0))
        jan = int(d.get("numero_janelas_deslizantes") or max(1, math.ceil(tok / TAMANHO_JANELA_MLM)))
        total_tokens += tok
        total_janelas += jan

    tipos_orig_map = (perfil_origem or {}).get("tipos") or {}
    tipos_out: dict[str, Any] = {}
    for tipo in sorted(por_tipo):
        lista = por_tipo[tipo]
        n_t = len(lista)
        procs_t = {_extrair_processo_chave(d) for d in lista if _extrair_processo_chave(d)}
        sum_p = sum(float(d.get("palavras_gt3") or 0.0) for d in lista)
        sum_u = sum(float(d.get("unicas_gt3") or 0.0) for d in lista)
        toks_ord = sorted(
            float(d.get("tokens_estimados_mlm") if d.get("tokens_estimados_mlm") is not None else (d.get("tokens_estimados") or 0.0))
            for d in lista
        )
        pals_ord = sorted(float(d.get("palavras_gt3") or 0.0) for d in lista)
        jans_t = sum(
            int(d.get("numero_janelas_deslizantes") or max(1, math.ceil(toks_ord[idx] / TAMANHO_JANELA_MLM)))
            for idx, d in enumerate(lista)
        )
        orig_t = tipos_orig_map.get(tipo) or {}
        riqueza_val = orig_t.get("riqueza")
        if riqueza_val is None and sum_p > 0:
            riqueza_val = (sum_u / n_t) / math.sqrt(max(sum_p / n_t, 1.0))
        temp_val = orig_t.get("temperatura")
        if temp_val is None:
            temp_val = float(lista[0].get("temperatura_classe") or 0.0)
        tipos_out[tipo] = {
            "eh_cauda_ruidosa": bool(orig_t.get("eh_cauda_ruidosa", False)),
            "tipo_documento_agrupado": str(lista[0].get("tipo_documento_agrupado") or orig_t.get("tipo_documento_agrupado") or tipo),
            "n_medido": n_t,
            "n_usado": n_t,
            "n_processos_unicos": len(procs_t),
            "total_palavras_gt3": round(sum_p, 1),
            "unicas_gt3": round(sum_u, 1),
            "media_palavras_gt3": round(sum_p / n_t, 4),
            "media_unicas_gt3": round(sum_u / n_t, 4),
            "mediana_palavras_gt3": round(_quantil(pals_ord, 0.50), 4),
            "total_tokens_mlm": round(sum(toks_ord), 1),
            "mediana_tokens_mlm": round(_quantil(toks_ord, 0.50), 4),
            "p90_tokens_mlm": round(_quantil(toks_ord, 0.90), 4),
            "total_janelas_mlm": jans_t,
            "n_elegiveis_so_corpo": sum(1 for d in lista if d.get("elegivel_so_corpo")),
            "n_spillover_mlm_menor_3pct": sum(1 for d in lista if d.get("spillover_mlm_menor_3pct")),
            "riqueza": riqueza_val,
            "substancia": orig_t.get("substancia"),
            "score": orig_t.get("score"),
            "temperatura": temp_val,
        }

    perfil_novo = {
        "criado_em": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "schema_versao": "2.0",
        "pos_deduplicacao": bool((perfil_origem or {}).get("pos_deduplicacao", False)),
        "alfa": (perfil_origem or {}).get("alfa"),
        "beta": (perfil_origem or {}).get("beta"),
        "gama": (perfil_origem or {}).get("gama"),
        "fertilidade_mlm": (perfil_origem or {}).get("fertilidade_mlm", 1.35),
        "n_lidos": len(docs),
        "n_processos_unicos": len(processos_globais),
        "n_ilegivel": 0,
        "n_tipos": len(tipos_out),
        "n_tipos_agrupados": len({v["tipo_documento_agrupado"] for v in tipos_out.values()}),
        "total_tokens_mlm": round(total_tokens, 1),
        "total_janelas_mlm": total_janelas,
        "tipos": tipos_out,
    }

    classes_bert = {
        tipo: _agregar_bloco_bert(lista, len(docs), total_janelas, total_tokens)
        for tipo, lista in sorted(por_tipo.items())
    }
    bert_novo = {
        "schema_versao": "2.0",
        "arquitetura": (bert_origem or {}).get("arquitetura", "BERT-Large / Encoder Bidirecional (MLM)"),
        "tamanho_janela_tokens": TAMANHO_JANELA_MLM,
        "passo_bucket_tokens": 128,
        "origem_jsonl": origem_jsonl_ref,
        "linhas_invalidas_ignoradas": 0,
        "n_classes_detectadas": len(por_tipo),
        "geral": _agregar_bloco_bert(docs, len(docs), total_janelas, total_tokens),
        "classes": classes_bert,
    }
    return perfil_novo, bert_novo


# ---------------------------------------------------------------------------
# Bloco 3: Motor de subamostragem fiel à distribuição
# ---------------------------------------------------------------------------

def cauda_ruidosa(tipo: str, n_medido: int) -> bool:
    if n_medido != 1:
        return False
    slug = tipo.lstrip("_")
    if slug.startswith("id") and slug[2:].isdigit():
        return True
    return sum(caractere.isdigit() for caractere in slug) >= 6


def agrupar_temperaturas(
    tipos: dict[str, dict[str, Any]],
) -> tuple[dict[str, float], dict[str, list[str]], dict[str, int]]:
    pesos: dict[str, float] = {}
    membros: dict[str, list[str]] = defaultdict(list)
    for tipo, dados in tipos.items():
        n_medido = int(dados.get("n_medido") or 0)
        grupo = "_outros_cauda_longa" if cauda_ruidosa(tipo, n_medido) else tipo
        pesos[grupo] = pesos.get(grupo, 0.0) + float(dados.get("temperatura") or 0.0)
        membros[grupo].append(tipo)
    tetos = {
        grupo: sum(int(tipos[tipo].get("n_medido") or 0) for tipo in lista)
        for grupo, lista in membros.items()
    }
    return pesos, membros, tetos


def alocar_cotas_hamilton(
    pesos: dict[str, float],
    total: int,
    tetos: dict[str, int],
    piso_minimo: int = 1,
    seed: int = 42,
) -> tuple[dict[str, int], int]:
    """Aloca cotas inteiras fiéis às proporções respeitando `[piso, teto]` por Hamilton.

    Usa projeção exata com limites inferiores/superiores (water-filling) para que o
    `piso_minimo` eleve apenas classes cuja fatia proporcional ficaria abaixo do piso,
    sem distorcer as demais classes; em seguida aplica o Método dos Maiores Restos.
    """
    elegiveis = {k: max(0.0, float(pesos.get(k, 0.0))) for k in pesos if int(tetos.get(k, 0)) > 0}
    if not elegiveis or total <= 0:
        return {}, 0

    cap_total = sum(int(tetos[k]) for k in elegiveis)
    alvo = min(int(total), cap_total)
    piso = int(piso_minimo) if (piso_minimo > 0 and alvo >= len(elegiveis)) else 0
    if piso > 0 and sum(min(int(tetos[k]), piso) for k in elegiveis) > alvo:
        piso = 0

    lowers = {k: min(int(tetos[k]), piso) for k in elegiveis}
    uppers = {k: int(tetos[k]) for k in elegiveis}

    base: dict[str, int] = {}
    ativos = set(elegiveis.keys())
    falta = alvo

    while ativos and falta > 0:
        ativos_peso = [k for k in ativos if elegiveis[k] > 0.0]
        usar = ativos_peso if ativos_peso else sorted(ativos)
        soma_pesos = sum(elegiveis[k] for k in usar) if ativos_peso else float(len(usar))

        # 1. Classes sem peso recebem o piso
        sem_peso = [k for k in ativos if elegiveis[k] <= 0.0] if ativos_peso else []
        if sem_peso:
            for k in sem_peso:
                base[k] = lowers[k]
                falta -= lowers[k]
                ativos.remove(k)
            continue

        travou_baixo = []
        travou_alto = []
        for k in usar:
            exato = falta * (elegiveis[k] / soma_pesos)
            if lowers[k] > 0 and exato <= lowers[k]:
                travou_baixo.append(k)
            elif exato >= uppers[k]:
                travou_alto.append(k)

        if travou_baixo:
            for k in travou_baixo:
                base[k] = lowers[k]
                falta -= lowers[k]
                ativos.remove(k)
            continue

        if travou_alto:
            for k in travou_alto:
                base[k] = uppers[k]
                falta -= uppers[k]
                ativos.remove(k)
            continue

        # Todas as classes ativas estão estritamente dentro de (lower, upper): aplica Hamilton
        rng = random.Random(seed)
        tie_break = {k: rng.random() for k in usar}
        restos: list[tuple[float, float, float, str]] = []
        soma_floor = 0
        for k in usar:
            exato = falta * (elegiveis[k] / soma_pesos)
            inteiro = max(lowers[k], min(uppers[k], int(math.floor(exato))))
            base[k] = inteiro
            soma_floor += inteiro
            if inteiro < uppers[k]:
                restos.append((exato - inteiro, elegiveis[k], tie_break[k], k))

        sobra = falta - soma_floor
        restos.sort(key=lambda item: (-item[0], -item[1], -item[2], item[3]))
        for _, _, _, k in restos:
            if sobra <= 0:
                break
            if base[k] < uppers[k]:
                base[k] += 1
                sobra -= 1
        falta = sobra
        ativos.clear()
        break

    for k in ativos:
        base[k] = lowers[k]

    return base, piso


def _selecionar_por_peso_intra(
    documentos: list[dict[str, Any]], quantidade: int, aleatorio: random.Random
) -> list[dict[str, Any]]:
    por_assinatura: dict[tuple, list[dict[str, Any]]] = defaultdict(list)
    for documento in documentos:
        assinatura = (
            documento.get("tipo_documento"),
            documento.get("palavras_gt3"),
            documento.get("unicas_gt3"),
        )
        por_assinatura[assinatura].append(documento)
    ranqueados = []
    for grupo in por_assinatura.values():
        aleatorio.shuffle(grupo)
        for indice, documento in enumerate(grupo):
            peso = float(documento.get("peso_intra") or 0.0)
            if peso <= 0:
                peso = 1e-12
            if indice >= ASSINATURA_CHEIA:
                peso *= PENALIDADE_ASSINATURA
            u = max(aleatorio.random(), 1e-12)
            chave = u ** (1.0 / peso)
            ranqueados.append((chave, documento))
    ranqueados.sort(key=lambda item: item[0], reverse=True)
    return [documento for _, documento in ranqueados[:quantidade]]


def _selecionar_por_grupo_cnj20(
    documentos: list[dict[str, Any]],
    quantidade: int,
    estrategia: str,
    aleatorio: random.Random,
) -> list[dict[str, Any]]:
    if quantidade <= 0 or not documentos:
        return []
    if quantidade >= len(documentos):
        return list(documentos)
    por_cnj: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for idx, d in enumerate(documentos):
        chave = _extrair_processo_chave(d) or f"_doc_{idx}"
        por_cnj[chave].append(d)

    # Prioriza variedade por estrato mantendo cada CNJ-20 inteiro
    grupos = list(por_cnj.values())
    if estrategia == "estratificada_proporcional":
        estratos_cont = Counter(
            (str(d.get("faixa_curriculum")), str(d.get("classe_densidade")), str(d.get("bucket_mlm_64")))
            for d in documentos
        )
        alvo_est, _ = alocar_cotas_hamilton(
            {repr(k): float(v) for k, v in estratos_cont.items()},
            quantidade,
            {repr(k): v for k, v in estratos_cont.items()},
            piso_minimo=0,
            seed=aleatorio.randint(0, 1_000_000),
        )
        acum_est: Counter[str] = Counter()
        aleatorio.shuffle(grupos)
        grupos.sort(
            key=lambda g: sum(
                alvo_est.get(
                    repr((str(d.get("faixa_curriculum")), str(d.get("classe_densidade")), str(d.get("bucket_mlm_64")))),
                    0,
                )
                for d in g
            )
            / max(len(g), 1),
            reverse=True,
        )
        selecionados: list[dict[str, Any]] = []
        sobras: list[list[dict[str, Any]]] = []
        for g in grupos:
            if len(selecionados) + len(g) <= quantidade:
                est_keys = [
                    repr((str(d.get("faixa_curriculum")), str(d.get("classe_densidade")), str(d.get("bucket_mlm_64"))))
                    for d in g
                ]
                if all(acum_est[ek] < alvo_est.get(ek, 0) for ek in est_keys):
                    selecionados.extend(g)
                    for ek in est_keys:
                        acum_est[ek] += 1
                else:
                    sobras.append(g)
            else:
                sobras.append(g)
        for g in sobras:
            if len(selecionados) >= quantidade:
                break
            if len(selecionados) + len(g) <= quantidade or not selecionados:
                selecionados.extend(g)
        return selecionados

    aleatorio.shuffle(grupos)
    selecionados = []
    for g in grupos:
        if len(selecionados) + len(g) <= quantidade or not selecionados:
            selecionados.extend(g)
        if len(selecionados) >= quantidade:
            break
    return selecionados


def selecionar_intra_classe(
    documentos: list[dict[str, Any]],
    quantidade: int,
    estrategia: str,
    aleatorio: random.Random,
    disjunto_cnj20: bool = False,
) -> list[dict[str, Any]]:
    if quantidade <= 0 or not documentos:
        return []
    if quantidade >= len(documentos):
        return list(documentos)
    if disjunto_cnj20:
        return _selecionar_por_grupo_cnj20(documentos, quantidade, estrategia, aleatorio)
    if estrategia == "uniforme":
        copia = list(documentos)
        aleatorio.shuffle(copia)
        return copia[:quantidade]
    if estrategia == "peso_intra":
        return _selecionar_por_peso_intra(documentos, quantidade, aleatorio)

    # Estratégia padrão: `estratificada_proporcional`
    # Preserva simultaneamente curriculum, classe_densidade e bucket de comprimento.
    estratos: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for d in documentos:
        chave = "|".join(
            (
                str(d.get("faixa_curriculum") or ""),
                str(d.get("classe_densidade") or ""),
                str(d.get("bucket_mlm_64") or ""),
            )
        )
        estratos[chave].append(d)

    if len(estratos) == 1:
        copia = list(documentos)
        aleatorio.shuffle(copia)
        return copia[:quantidade]

    pesos_est = {k: float(len(v)) for k, v in estratos.items()}
    tetos_est = {k: len(v) for k, v in estratos.items()}
    cotas_est, _ = alocar_cotas_hamilton(
        pesos_est,
        quantidade,
        tetos_est,
        piso_minimo=0,
        seed=aleatorio.randint(0, 1_000_000),
    )
    escolhidos: list[dict[str, Any]] = []
    for chave in sorted(estratos):
        pool = list(estratos[chave])
        qtd = cotas_est.get(chave, 0)
        if qtd <= 0:
            continue
        aleatorio.shuffle(pool)
        escolhidos.extend(pool[:qtd])
    return escolhidos


def intercalar_estratificado(
    por_grupo: dict[str, list[dict[str, Any]]],
    cotas: dict[str, int],
    aleatorio: random.Random,
) -> list[dict[str, Any]]:
    blocos: dict[str, list[dict[str, Any]]] = {}
    for grupo, documentos in por_grupo.items():
        copia = list(documentos)
        aleatorio.shuffle(copia)
        blocos[grupo] = copia
    emitidos = {grupo: 0 for grupo in blocos}
    saida: list[dict[str, Any]] = []
    vivos = [g for g, docs in blocos.items() if docs]
    while vivos:
        # Passo O(V) apenas nos grupos vivos
        grupo = min(vivos, key=lambda nome: (emitidos[nome] / max(cotas.get(nome, 1), 1), nome))
        if len(vivos) > 1 and aleatorio.random() < 0.05:
            grupo = aleatorio.choice(vivos)
        saida.append(blocos[grupo].pop())
        emitidos[grupo] += 1
        if not blocos[grupo]:
            vivos.remove(grupo)
    return saida


def compor_texto(
    secoes: dict[str, Any], fase: str, aleatorio: random.Random
) -> tuple[str, str] | tuple[None, str]:
    cabecalho = secoes.get("cabecalho") if isinstance(secoes.get("cabecalho"), str) else ""
    corpo = secoes.get("corpo") if isinstance(secoes.get("corpo"), str) else ""
    assinatura = secoes.get("assinatura_rodape") if isinstance(secoes.get("assinatura_rodape"), str) else ""
    cabecalho, corpo, assinatura = cabecalho.strip(), corpo.strip(), assinatura.strip()
    if not corpo:
        return None, "sem_corpo"
    if fase == "dapt":
        partes = [pedaco for pedaco in (cabecalho, corpo, assinatura) if pedaco]
        return "\n\n".join(partes), "canonico"
    sorteio = aleatorio.random()
    if sorteio < 0.70:
        partes = [cabecalho, corpo, assinatura]
        vista = "canonico"
    elif sorteio < 0.85:
        vista = "permutado"
        if aleatorio.random() < 0.5:
            partes = [corpo, cabecalho, assinatura]
        else:
            partes = [assinatura, corpo, cabecalho]
    elif len(corpo.split()) >= CORPO_MINIMO_TAPT:
        partes = [corpo]
        vista = "so_corpo"
    else:
        partes = [cabecalho, corpo, assinatura]
        vista = "canonico"
    texto = "\n\n".join(pedaco for pedaco in partes if pedaco)
    for marca in ("[CABECALHO]", "[CORPO]", "[ASSINATURA_RODAPE]"):
        if marca in texto:
            raise SystemExit(f"O texto contém a marca proibida {marca}.")
    return texto, vista


def tier_de(documento: dict[str, Any], proposito: str) -> int:
    fatores = documento.get("fatores") or {}
    chave = "mlm" if proposito == "mlm" else "causal1"
    valor = fatores.get(chave, 1)
    try:
        return int(valor)
    except (TypeError, ValueError):
        return 1


def ler_perfil_jsonl(caminho: Path) -> list[dict[str, Any]]:
    documentos: list[dict[str, Any]] = []
    with caminho.open(encoding="utf-8") as handle:
        for linha in handle:
            linha = linha.strip()
            if not linha:
                continue
            documentos.append(json.loads(linha))
    return documentos


def ler_texto_limpo(textos_limpos_dir: Path, nome_do_arquivo: str) -> str | None:
    """Lê diretamente `{stem}.txt` em `textos_limpos_total` sem listar o diretório."""
    stem = Path(nome_do_arquivo).stem
    candidatos = [textos_limpos_dir / f"{stem}.txt"]
    if nome_do_arquivo.endswith(".txt"):
        candidatos.append(textos_limpos_dir / nome_do_arquivo)
    for caminho in candidatos:
        if not caminho.is_file():
            continue
        try:
            texto = caminho.read_text(encoding="utf-8", errors="replace")
        except OSError:
            return None
        if not texto.strip():
            return None
        for marca in ("[CABECALHO]", "[CORPO]", "[ASSINATURA_RODAPE]"):
            if marca in texto:
                raise SystemExit(f"O texto {caminho.name} contém a marca proibida {marca}.")
        return texto
    return None


def ler_posicoes_doc(posicoes_dir: Path, nome_do_arquivo: str) -> dict[str, Any] | None:
    """Lê `{stem}.json` em `segmentados/posicoes` sem listar o diretório."""
    stem = Path(nome_do_arquivo).stem
    candidato = posicoes_dir / f"{stem}.json"
    if not candidato.is_file():
        return None
    try:
        bruto = json.loads(candidato.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    spans_dict = bruto.get("spans")
    if not isinstance(spans_dict, dict):
        return None
    mapa_rotulos = (
        ("cabecalho", "CABECALHO"),
        ("corpo", "CORPO"),
        ("assinatura_rodape", "ASSINATURA"),
    )
    spans_lista: list[dict[str, Any]] = []
    for chave_orig, label in mapa_rotulos:
        bloco = spans_dict.get(chave_orig)
        if isinstance(bloco, dict) and "start" in bloco and "end" in bloco:
            spans_lista.append(
                {
                    "label": label,
                    "start": int(bloco["start"]),
                    "end": int(bloco["end"]),
                }
            )
    fronteiras: dict[str, int] = {}
    if isinstance(spans_dict.get("corpo"), dict) and "start" in spans_dict["corpo"]:
        fronteiras["corpo"] = int(spans_dict["corpo"]["start"])
    if isinstance(spans_dict.get("assinatura_rodape"), dict) and "start" in spans_dict["assinatura_rodape"]:
        fronteiras["assinatura"] = int(spans_dict["assinatura_rodape"]["start"])
    return {
        "tamanho_chars": bruto.get("tamanho_chars"),
        "spans": spans_lista,
        "fronteiras_char": fronteiras,
    }


def _indexar_textos_corpus_fonte(
    corpus_fonte: Path,
    chaves_necessarias: set[str],
) -> dict[str, tuple[str, str, str]]:
    """Lê `corpus.jsonl` mestre em streaming e indexa apenas os docs selecionados."""
    textos: dict[str, tuple[str, str, str]] = {}
    if not chaves_necessarias:
        return textos
    with corpus_fonte.open(encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            d = json.loads(line)
            arq = str(d.get("nome_do_arquivo") or "")
            doc_id = str(d.get("id") or "")
            if arq in chaves_necessarias:
                chave = arq
            elif doc_id in chaves_necessarias:
                chave = doc_id
            else:
                continue
            txt = d.get("text") or d.get("texto") or ""
            if txt:
                textos[chave] = (doc_id or arq, txt, str(d.get("vista") or "canonico"))
            if len(textos) >= len(chaves_necessarias):
                break
    return textos


def auditar_fidelidade_distribuicao(
    sumario_orig: dict[str, Any],
    sumario_sub: dict[str, Any],
    projecao_improved: dict[str, Any],
) -> dict[str, Any]:
    tv_dimensoes: dict[str, float] = {}
    for campo in DISCRETAS_SUMARIO:
        p = fatias_contador(sumario_orig["discretas"].get(campo) or {})
        q = fatias_contador(sumario_sub["discretas"].get(campo) or {})
        tv_dimensoes[campo] = round(distancia_variacao(p, q), 6)
    for campo in CONTINUAS_SUMARIO:
        p = fatias_contador(sumario_orig["faixas"].get(campo) or {})
        q = fatias_contador(sumario_sub["faixas"].get(campo) or {})
        tv_dimensoes[campo] = round(distancia_variacao(p, q), 6)
    p_tok = fatias_contador(sumario_orig.get("tokens_estimados") or {})
    q_tok = fatias_contador(sumario_sub.get("tokens_estimados") or {})
    tv_dimensoes["tokens_estimados"] = round(distancia_variacao(p_tok, q_tok), 6)

    linhas_proj = projecao_improved.get("tipos") or []
    maior_residuo = max((abs(float(x["residuo"])) for x in linhas_proj), default=0.0)
    tipos_orig = sumario_orig["discretas"].get("tipo_documento") or {}
    tipos_sub = sumario_sub["discretas"].get("tipo_documento") or {}
    ausentes = [t for t in tipos_orig if t not in tipos_sub]

    return {
        "n_origem": sumario_orig["linhas"],
        "n_subamostra": sumario_sub["linhas"],
        "tipos_origem": len(tipos_orig),
        "tipos_subamostra": len(tipos_sub),
        "tipos_preservados_pct": round(100.0 * len(tipos_sub) / max(len(tipos_orig), 1), 2),
        "tipos_ausentes_qtd": len(ausentes),
        "tipos_ausentes": sorted(ausentes)[:30],
        "tv_por_dimensao": tv_dimensoes,
        "maior_residuo_abs": round(maior_residuo, 2),
        "residuos_topo": linhas_proj[:15],
    }


def executar_subamostragem(
    perfil_path: Path,
    classes_path: Path | None,
    bert_path: Path | None,
    saida_dir: Path,
    tamanho: int,
    modo_distribuicao: str = "proporcional",
    estrategia_intra: str = "estratificada_proporcional",
    piso_minimo: int = 1,
    disjunto_cnj20: bool = False,
    corpus_fonte: Path | None = None,
    origem_segmentados: Path | None = None,
    textos_limpos_dir: Path | None = None,
    posicoes_dir: Path | None = None,
    fase: str = "dapt",
    proposito: str = "mlm",
    seed: int = 42,
    nome_origem: str = "corpus_deduplicado",
    nome_destino: str | None = None,
    pasta_origem_referencia: Path | None = None,
    apenas_conferir: bool = False,
    sem_corpus: bool = False,
    registrar_protocolo: bool = False,
) -> dict[str, Any]:
    t0 = time.monotonic()
    documentos = ler_perfil_jsonl(perfil_path)
    if not documentos:
        raise SystemExit(f"Nenhum documento encontrado em {perfil_path}")

    perfil_origem = (
        json.loads(classes_path.read_text(encoding="utf-8"))
        if (classes_path is not None and classes_path.is_file())
        else None
    )
    bert_origem = (
        json.loads(bert_path.read_text(encoding="utf-8"))
        if (bert_path is not None and bert_path.is_file())
        else None
    )

    por_tipo: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for d in documentos:
        por_tipo[str(d.get("tipo_documento") or "__sem_cat")].append(d)

    if modo_distribuicao == "temperatura":
        if perfil_origem is None or not isinstance(perfil_origem.get("tipos"), dict):
            raise SystemExit("Modo --modo-distribuicao temperatura exige --classes (perfil_classes.json).")
        tipos_map = perfil_origem["tipos"]
        pesos, membros, _ = agrupar_temperaturas(tipos_map)
        pesos = {g: w for g, w in pesos.items() if any(t in por_tipo for t in membros[g])}
        tetos = {g: sum(len(por_tipo.get(t, [])) for t in membros[g]) for g in pesos}
    else:
        membros = {t: [t] for t in por_tipo}
        pesos = {t: float(len(lista)) for t, lista in por_tipo.items()}
        tetos = {t: len(lista) for t, lista in por_tipo.items()}

    cotas, piso_efetivo = alocar_cotas_hamilton(
        pesos=pesos,
        total=tamanho,
        tetos=tetos,
        piso_minimo=piso_minimo,
        seed=seed,
    )

    aleatorio = random.Random(seed)
    escolhidos_por_grupo: dict[str, list[dict[str, Any]]] = {}
    for grupo in sorted(cotas):
        qtd = cotas[grupo]
        if qtd <= 0:
            continue
        pool: list[dict[str, Any]] = []
        for t in membros[grupo]:
            pool.extend(por_tipo.get(t, []))
        escolhidos_por_grupo[grupo] = selecionar_intra_classe(
            pool,
            qtd,
            estrategia=estrategia_intra,
            aleatorio=aleatorio,
            disjunto_cnj20=disjunto_cnj20,
        )

    ordem = intercalar_estratificado(escolhidos_por_grupo, cotas, random.Random(seed + 1))

    # Recálculo completo de perfis e sumários da subamostra
    perfil_sub, bert_sub = recalcular_perfis_subamostra(
        ordem,
        perfil_origem=perfil_origem,
        bert_origem=bert_origem,
        origem_jsonl_ref=str(saida_dir / "profiling_corpus.jsonl"),
    )
    sumario_orig = sumarizar_profiling_registros(documentos, str(perfil_path))
    sumario_sub = sumarizar_profiling_registros(ordem, str(saida_dir / "profiling_corpus.jsonl"))

    destino_nome = nome_destino or saida_dir.name
    origem_imp = (
        resumir_improved(nome_origem, pasta_origem_referencia)
        if pasta_origem_referencia is not None and pasta_origem_referencia.is_dir()
        else _resumir_improved_de_dicts(nome_origem, perfil_origem or {}, bert_origem or {})
    )
    destino_imp = _resumir_improved_de_dicts(destino_nome, perfil_sub, bert_sub)
    proj_imp = projetar(origem_imp, destino_imp)
    auditoria = auditar_fidelidade_distribuicao(sumario_orig, sumario_sub, proj_imp)

    if apenas_conferir:
        resumo_dry = {
            "modo": "conferir",
            "tamanho_pedido": tamanho,
            "tamanho_alocado": len(ordem),
            "modo_distribuicao": modo_distribuicao,
            "estrategia_intra": estrategia_intra,
            "piso_efetivo": piso_efetivo,
            "disjunto_cnj20": disjunto_cnj20,
            "ieot_origem": origem_imp.get("ieot"),
            "ieot_subamostra": destino_imp.get("ieot"),
            "auditoria_distribuicao": auditoria,
            "duracao_segundos": round(time.monotonic() - t0, 2),
        }
        print(json.dumps(resumo_dry, ensure_ascii=False, indent=2))
        return resumo_dry

    saida_dir.mkdir(parents=True, exist_ok=True)

    # Materializa corpus.jsonl se solicitado
    gravar_corpus = (not sem_corpus) and (
        textos_limpos_dir is not None or corpus_fonte is not None or origem_segmentados is not None
    )
    fonte_texto_efetiva = (
        "textos_limpos_total"
        if textos_limpos_dir is not None
        else ("corpus_fonte" if corpus_fonte is not None else ("segmentados_json" if origem_segmentados is not None else None))
    )
    faltantes = 0
    sem_corpo = 0
    posicoes_alinhadas = 0
    posicoes_divergentes = 0
    vistas: Counter[str] = Counter()
    linhas_corpus_count = 0

    if gravar_corpus:
        mapa_textos: dict[str, tuple[str, str, str]] = {}
        if textos_limpos_dir is None and corpus_fonte is not None and corpus_fonte.is_file():
            chaves = {str(d.get("nome_do_arquivo") or "") for d in ordem}
            chaves.update(Path(str(d.get("nome_do_arquivo") or "")).stem for d in ordem)
            chaves.discard("")
            mapa_textos = _indexar_textos_corpus_fonte(corpus_fonte, chaves)

        corpus_tmp = saida_dir / f".corpus.jsonl.{os.getpid()}.tmp"
        try:
            with corpus_tmp.open("w", encoding="utf-8") as fc:
                for doc in ordem:
                    nome_arq = str(doc.get("nome_do_arquivo") or "")
                    stem = Path(nome_arq).stem
                    doc_id = stem
                    texto: str | None = None
                    vista = "canonico"

                    if textos_limpos_dir is not None:
                        texto = ler_texto_limpo(textos_limpos_dir, nome_arq)
                        if texto is None:
                            faltantes += 1
                            continue
                        vista = "texto_limpo_integral"
                    elif nome_arq in mapa_textos:
                        doc_id, texto, vista = mapa_textos[nome_arq]
                    elif stem in mapa_textos:
                        doc_id, texto, vista = mapa_textos[stem]
                    elif origem_segmentados is not None:
                        arq_seg = origem_segmentados / nome_arq
                        if not arq_seg.is_file():
                            faltantes += 1
                            continue
                        try:
                            reg = json.loads(arq_seg.read_text(encoding="utf-8"))
                        except (OSError, json.JSONDecodeError):
                            faltantes += 1
                            continue
                        secoes = reg.get("secoes") or reg.get("textos") or {}
                        if not isinstance(secoes, dict):
                            sem_corpo += 1
                            continue
                        texto, vista = compor_texto(secoes, fase, aleatorio)
                        if texto is None:
                            sem_corpo += 1
                            continue
                        doc_id = str(reg.get("id") or stem)
                    else:
                        faltantes += 1
                        continue

                    tier = tier_de(doc, proposito)
                    tipo_doc = str(doc.get("tipo_documento") or "__sem_cat")
                    grupo_fam = tipo_doc
                    if modo_distribuicao == "temperatura" and cauda_ruidosa(grupo_fam, len(por_tipo.get(grupo_fam, []))):
                        grupo_fam = "_outros_cauda_longa"

                    vistas[vista] += 1
                    item_corpus: dict[str, Any] = {
                        "id": doc_id,
                        "nome_do_arquivo": nome_arq,
                        "tipo_documento": tipo_doc,
                        "familia_amostra": grupo_fam,
                        "fase": fase,
                        "proposito": proposito,
                        "wwm": proposito == "mlm",
                        "vista": vista,
                        "ordem": linhas_corpus_count,
                        "tier": tier,
                        "empacotavel": tier <= 2,
                        "uso_janela": "empacotar" if tier <= 2 else "cabeca_cauda_miolo",
                        "temperatura_classe": doc.get("temperatura_classe"),
                        "temperatura_documento": doc.get("temperatura_documento"),
                        "classe_densidade": doc.get("classe_densidade"),
                        "text": texto,
                    }
                    if posicoes_dir is not None:
                        pos_info = ler_posicoes_doc(posicoes_dir, nome_arq)
                        if pos_info is not None:
                            tam_pos = pos_info.get("tamanho_chars")
                            if isinstance(tam_pos, int) and tam_pos == len(texto):
                                posicoes_alinhadas += 1
                            else:
                                posicoes_divergentes += 1
                            item_corpus["tamanho_chars"] = tam_pos
                            item_corpus["spans"] = pos_info["spans"]
                            item_corpus["fronteiras_char"] = pos_info["fronteiras_char"]
                    fc.write(json.dumps(item_corpus, ensure_ascii=False) + "\n")
                    linhas_corpus_count += 1
            os.replace(corpus_tmp, saida_dir / "corpus.jsonl")
        except Exception:
            corpus_tmp.unlink(missing_ok=True)
            raise

    # Grava profiling_corpus.jsonl da subamostra atomicamente
    prof_tmp = saida_dir / f".profiling_corpus.jsonl.{os.getpid()}.tmp"
    try:
        with prof_tmp.open("w", encoding="utf-8") as fp:
            for doc in ordem:
                fp.write(json.dumps(doc, ensure_ascii=False) + "\n")
        os.replace(prof_tmp, saida_dir / "profiling_corpus.jsonl")
    except Exception:
        prof_tmp.unlink(missing_ok=True)
        raise

    # Grava perfis, sumários e comparações compatíveis com o caderno
    gravar_json_atomico(saida_dir / "perfil_classes.json", perfil_sub)
    gravar_json_atomico(saida_dir / "bert_profiling.json", bert_sub)
    gravar_json_atomico(saida_dir / "sumario_jsonl.json", sumario_sub)

    mapa_comp: dict[str, Path] = {}
    if pasta_origem_referencia is not None and pasta_origem_referencia.is_dir():
        mapa_comp[nome_origem] = pasta_origem_referencia
    mapa_comp[destino_nome] = saida_dir
    # Precisamos da saída já com perfil_classes.json e bert_profiling.json no disco
    doc_agr, doc_imp = gerar_pacote_comparacao(
        mapa_massas=mapa_comp,
        pares_agregados=[(nome_origem, destino_nome)] if nome_origem in mapa_comp else [],
        pares_improved=[(nome_origem, destino_nome)] if nome_origem in mapa_comp else [],
    )
    if nome_origem not in mapa_comp:
        doc_imp["massas"] = {nome_origem: origem_imp, destino_nome: destino_imp}
        doc_imp["projecoes"] = [proj_imp]
    gravar_json_atomico(saida_dir / "comparacao_agregados.json", doc_agr)
    gravar_json_atomico(saida_dir / "comparacao_agregados_improved.json", doc_imp)

    dur = round(time.monotonic() - t0, 2)
    manifesto = {
        "criado_em_utc": datetime.now(timezone.utc).isoformat(),
        "duracao_segundos": dur,
        "fase": fase,
        "proposito": proposito,
        "modo_distribuicao": modo_distribuicao,
        "estrategia_intra": estrategia_intra,
        "disjunto_cnj20": disjunto_cnj20,
        "tamanho_pedido": tamanho,
        "tamanho_selecionado": len(ordem),
        "tamanho_gravado": linhas_corpus_count if gravar_corpus else len(ordem),
        "piso_efetivo": piso_efetivo,
        "cotas": cotas,
        "vistas": dict(vistas) if gravar_corpus else {},
        "faltantes": faltantes,
        "sem_corpo": sem_corpo,
        "semente": seed,
        "ordem": "intercalada_estratificada",
        "arquivo": str(saida_dir / "corpus.jsonl") if gravar_corpus else None,
        "fonte_texto_efetiva": fonte_texto_efetiva if gravar_corpus else None,
        "corpus_fonte": str(corpus_fonte) if corpus_fonte is not None else None,
        "textos_limpos_dir": str(textos_limpos_dir) if textos_limpos_dir is not None else None,
        "posicoes_dir": str(posicoes_dir) if posicoes_dir is not None else None,
        "posicoes_alinhadas": posicoes_alinhadas if posicoes_dir is not None else None,
        "posicoes_divergentes": posicoes_divergentes if posicoes_dir is not None else None,
        "perfil": str(perfil_path),
        "origem": str(origem_segmentados) if origem_segmentados is not None else None,
        "profiling_subamostra": str(saida_dir / "profiling_corpus.jsonl"),
        "perfil_classes": str(saida_dir / "perfil_classes.json"),
        "bert_profiling": str(saida_dir / "bert_profiling.json"),
        "comparacao_agregados_improved": str(saida_dir / "comparacao_agregados_improved.json"),
        "auditoria_distribuicao": auditoria,
    }
    gravar_json_atomico(saida_dir / "manifesto.json", manifesto)

    if registrar_protocolo and not str(saida_dir).startswith("/tmp"):
        gravar(
            saida_dir,
            {
                "id": f"SUB-{tamanho}",
                "nome": f"Subamostra fiel {modo_distribuicao}/{estrategia_intra} ({len(ordem)} docs)",
                "metricas": {
                    "documentos_dataset": len(ordem),
                    "tipos_no_dataset": len(perfil_sub["tipos"]),
                    "tv_tipo_documento": auditoria["tv_por_dimensao"].get("tipo_documento"),
                    "tv_faixa_curriculum": auditoria["tv_por_dimensao"].get("faixa_curriculum"),
                    "tv_classe_densidade": auditoria["tv_por_dimensao"].get("classe_densidade"),
                    "tv_tokens_estimados": auditoria["tv_por_dimensao"].get("tokens_estimados"),
                    "ieot": (bert_sub["geral"]["metrica_ocupacao_janelas"]["ieot_eficiencia_tensorial"]),
                },
            },
        )

    resumo_out = {
        "saida": str(saida_dir),
        "corpus_gravado": gravar_corpus,
        "tamanho_selecionado": len(ordem),
        "tamanho_gravado": manifesto["tamanho_gravado"],
        "faltantes": faltantes,
        "sem_corpo": sem_corpo,
        "auditoria_distribuicao": auditoria,
        "duracao_segundos": dur,
    }
    print(json.dumps(resumo_out, ensure_ascii=False, indent=2))
    return resumo_out


def _resumir_improved_de_dicts(nome: str, perfil: dict[str, Any], bert: dict[str, Any]) -> dict[str, Any]:
    tipos_perfil = perfil.get("tipos") or {}
    classes_bert = bert.get("classes") or {}
    linhas = [
        bloco_tipo(tipo, dados, classes_bert.get(tipo) if isinstance(classes_bert, dict) else None)
        for tipo, dados in tipos_perfil.items()
        if isinstance(dados, dict)
    ]
    aplicar_indice(linhas)
    total = sum(item["n"] for item in linhas) or 1
    for item in linhas:
        item["fatia"] = round(item["n"] / total, 8)
    linhas.sort(key=lambda item: item["n"], reverse=True)
    geral = bert.get("geral") or {}
    ocupacao = geral.get("metrica_ocupacao_janelas") or {}
    return {
        "pasta": nome,
        "n_lidos": perfil.get("n_lidos"),
        "n_tipos": perfil.get("n_tipos"),
        "n_processos_unicos": perfil.get("n_processos_unicos"),
        "pos_deduplicacao": perfil.get("pos_deduplicacao"),
        "ieot": ocupacao.get("ieot_eficiencia_tensorial"),
        "tipos": linhas,
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _preencher_subamostra(args: argparse.Namespace) -> None:
    acervo, _, deposito_workspace = _hosts()
    origem_explicita = args.origem is not None
    if args.deposito is None:
        args.deposito = corpus_dedup_padrao()
    if args.perfil is None:
        args.perfil = args.deposito / "profiling_corpus.jsonl"
    if args.classes is None:
        args.classes = args.deposito / "perfil_classes.json"
    if args.bert_profiling is None:
        args.bert_profiling = args.deposito / "bert_profiling.json"
    if args.saida is None:
        args.saida = deposito_workspace(Path(__file__))
    if args.textos_limpos is None and not args.sem_corpus_fonte_padrao and args.corpus_fonte is None and not origem_explicita:
        candidato = corpus_fonte_padrao()
        if candidato.is_file():
            args.corpus_fonte = candidato
    if args.origem is None:
        args.origem = acervo("segmentados", "json")


def _cmd_subamostrar(args: argparse.Namespace) -> None:
    if args.tamanho <= 0:
        raise SystemExit("--tamanho deve ser positivo.")
    _preencher_subamostra(args)
    validar_seguranca(
        perfil_path=args.perfil,
        saida_path=args.saida,
        origem_path=args.origem,
        tamanho=args.tamanho,
        confirmar=args.confirmar,
        apenas_conferir=args.conferir,
        textos_limpos_dir=args.textos_limpos,
    )
    corpus_fonte = None
    if args.textos_limpos is None and not args.sem_corpus_fonte_padrao:
        corpus_fonte = args.corpus_fonte
        if corpus_fonte is None and args.corpus_fonte is not None:
            corpus_fonte = args.corpus_fonte

    pasta_ref = args.pasta_origem_referencia
    if pasta_ref is None and args.perfil.parent.is_dir():
        pasta_ref = args.perfil.parent

    executar_subamostragem(
        perfil_path=args.perfil.resolve(),
        classes_path=args.classes.resolve() if args.classes is not None else None,
        bert_path=args.bert_profiling.resolve() if args.bert_profiling is not None else None,
        saida_dir=args.saida.resolve(),
        tamanho=args.tamanho,
        modo_distribuicao=args.modo_distribuicao,
        estrategia_intra=args.estrategia_intra,
        piso_minimo=args.piso_minimo,
        disjunto_cnj20=args.disjunto_cnj20,
        corpus_fonte=corpus_fonte.resolve() if corpus_fonte is not None else None,
        origem_segmentados=args.origem.resolve() if args.origem is not None else None,
        textos_limpos_dir=args.textos_limpos.resolve() if args.textos_limpos is not None else None,
        posicoes_dir=args.posicoes_dir.resolve() if args.posicoes_dir is not None else None,
        fase=args.fase,
        proposito=args.proposito,
        seed=args.seed,
        nome_origem=args.nome_origem,
        nome_destino=args.nome_destino,
        pasta_origem_referencia=pasta_ref.resolve() if pasta_ref is not None else None,
        apenas_conferir=args.conferir,
        sem_corpus=args.sem_corpus,
        registrar_protocolo=args.registrar_protocolo,
    )


def _cmd_comparar(args: argparse.Namespace) -> None:
    if args.raiz is None:
        args.raiz = perfil_dir_padrao()
    raiz = args.raiz.resolve()
    mapa_massas: dict[str, Path] = {nome: raiz / nome for nome in MASSAS_PADRAO}
    for espec in args.massa or []:
        if "=" not in espec:
            raise SystemExit(f"--massa deve seguir formato nome=/caminho (recebido: {espec!r})")
        nome, caminho = espec.split("=", 1)
        mapa_massas[nome.strip()] = Path(caminho.strip()).resolve()

    pares_extra: list[tuple[str, str]] = []
    for par in args.par or []:
        if ":" not in par:
            raise SystemExit(f"--par deve seguir formato origem:destino (recebido: {par!r})")
        orig, dest = par.split(":", 1)
        pares_extra.append((orig.strip(), dest.strip()))

    pares_agr = list(PARES_AGREGADOS_PADRAO) + pares_extra
    pares_imp = list(PROJECOES_IMPROVED_PADRAO) + pares_extra

    doc_agr, doc_imp = gerar_pacote_comparacao(mapa_massas, pares_agr, pares_imp)
    saida_dir = args.saida_dir.resolve()
    gravar_json_atomico(saida_dir / "comparacao_agregados.json", doc_agr)
    gravar_json_atomico(saida_dir / "comparacao_agregados_improved.json", doc_imp)

    resumo = {
        "saida_dir": str(saida_dir),
        "pares": [
            {
                "origem": p["origem"],
                "destino": p["destino"],
                "tv": p["distancia_variacao_total"],
                "tipos": f"{p['tipos_na_origem']}->{p['tipos_no_destino']}",
            }
            for p in doc_agr["pares"]
        ],
    }
    print(json.dumps(resumo, ensure_ascii=False, indent=2))


def _cmd_sumarizar_jsonl(args: argparse.Namespace) -> None:
    if em_demiurgo() and not args.limite and not args.confirmar and not str(args.arquivo).startswith("/tmp"):
        raise SystemExit("No Demiurgo use --limite 20000 ou --confirmar (ou rode no Neuron).")
    res = sumarizar_profiling_jsonl(args.arquivo.resolve(), limite=args.limite)
    gravar_json_atomico(args.saida.resolve(), res)
    print(json.dumps({"arquivo": str(args.saida), "linhas": res["linhas"]}, ensure_ascii=False))


def _cmd_auditar_buckets(args: argparse.Namespace) -> None:
    if args.buckets is None:
        args.buckets = deposito_dataset() / "buckets_stj_mlm_adaptativo" / "indices" / "buckets_treino"
    if args.referencia_perfil is None:
        args.referencia_perfil = corpus_dedup_padrao() / "perfil_classes.json"
    if em_demiurgo() and not args.limite and not args.confirmar and not str(args.buckets).startswith("/tmp"):
        raise SystemExit("No Demiurgo use --limite 5000 ou --confirmar (ou rode no Neuron).")
    ref_fatias = None
    if args.referencia_perfil.is_file():
        ref_fatias = fatias_tipo(json.loads(args.referencia_perfil.read_text(encoding="utf-8")))
    res = auditar_buckets_dir(args.buckets.resolve(), ref_fatias, limite=args.limite)
    gravar_json_atomico(args.saida.resolve(), res)
    print(json.dumps({"arquivo": str(args.saida), "n_buckets": len(res["buckets"])}, ensure_ascii=False))


def construir_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Subamostragem fiel à distribuição + análise/comparação de massas."
    )
    sub = p.add_subparsers(dest="comando", required=True)

    # 1. subamostrar
    s = sub.add_parser("subamostrar", help="Cria subamostra fiel + perfis + comparação de agregados")
    s.add_argument("--tamanho", type=int, required=True, help="Tamanho alvo da subamostra (ex.: 250000)")
    s.add_argument("--saida", type=Path, default=None, help="Padrão: $TCC_DEPOSITO/m2_dataset/dataset_creator")
    s.add_argument(
        "--deposito",
        type=Path,
        default=None,
        help="Profiling de m3_dapt/adaptacao. Padrão: $TCC_DEPOSITO/m3_dapt/adaptacao/corpus_dapt/corpus_deduplicado.",
    )
    s.add_argument(
        "--perfil",
        type=Path,
        default=None,
        help="profiling_corpus.jsonl de origem",
    )
    s.add_argument(
        "--classes",
        type=Path,
        default=None,
        help="perfil_classes.json da massa de origem",
    )
    s.add_argument(
        "--bert-profiling",
        type=Path,
        default=None,
        help="bert_profiling.json da massa de origem",
    )
    s.add_argument(
        "--textos-limpos",
        type=Path,
        default=None,
        help="Pasta com os textos integrais (.txt, ex.: dados_experimentos/textos_limpos_total). Tem prioridade máxima.",
    )
    s.add_argument(
        "--posicoes-dir",
        type=Path,
        default=None,
        help="Opcional: pasta segmentados/posicoes para anexar spans e fronteiras_char alinhados ao texto integral.",
    )
    s.add_argument(
        "--corpus-fonte",
        type=Path,
        default=None,
        help="corpus.jsonl mestre (ex.: dapt_mlm_455953/corpus.jsonl) para extrair textos rapidamente",
    )
    s.add_argument(
        "--origem",
        type=Path,
        default=None,
        help="Pasta de JSONs segmentados. Padrão: $TCC_ACERVO/segmentados/json.",
    )
    s.add_argument("--sem-corpus-fonte-padrao", action="store_true")
    s.add_argument("--sem-corpus", action="store_true", help="Não grava corpus.jsonl (grava só perfis e JSONs)")
    s.add_argument("--conferir", action="store_true", help="Executa seleção + auditoria sem gravar arquivos")
    s.add_argument(
        "--modo-distribuicao",
        choices=("proporcional", "temperatura"),
        default="proporcional",
        help="`proporcional` (Hamilton fiel, menor TV) ou `temperatura` (T achatada de 05_montar_dataset)",
    )
    s.add_argument(
        "--estrategia-intra",
        choices=("estratificada_proporcional", "peso_intra", "uniforme"),
        default="estratificada_proporcional",
        help="Estratégia de escolha dentro de cada classe",
    )
    s.add_argument("--piso-minimo", type=int, default=1, help="Piso mínimo por tipo (1 preserva 100%% dos tipos)")
    s.add_argument("--disjunto-cnj20", action="store_true", help="Agrupa por processo CNJ-20 ao selecionar")
    s.add_argument("--fase", choices=("dapt", "tapt"), default="dapt")
    s.add_argument("--proposito", choices=("mlm", "clm"), default="mlm")
    s.add_argument("--seed", type=int, default=42)
    s.add_argument("--nome-origem", type=str, default="corpus_deduplicado")
    s.add_argument("--nome-destino", type=str, default=None)
    s.add_argument("--pasta-origem-referencia", type=Path, default=None)
    s.add_argument("--confirmar", action="store_true")
    s.add_argument("--registrar-protocolo", action="store_true")
    s.set_defaults(func=_cmd_subamostrar)

    # 2. comparar
    c = sub.add_parser("comparar", help="Gera comparacao_agregados.json e comparacao_agregados_improved.json")
    c.add_argument("--raiz", type=Path, default=None, help="Padrão: $TCC_DEPOSITO/m3_dapt/adaptacao/corpus_dapt")
    c.add_argument("--saida-dir", type=Path, default=SUMARIOS_PADRAO)
    c.add_argument("--massa", action="append", help="Massa extra ou substituta no formato nome=/caminho")
    c.add_argument("--par", action="append", help="Par extra de projeção no formato origem:destino")
    c.set_defaults(func=_cmd_comparar)

    # 3. sumarizar-jsonl
    sj = sub.add_parser("sumarizar-jsonl", help="Conta faixas de qualquer profiling_corpus.jsonl")
    sj.add_argument("--arquivo", type=Path, required=True)
    sj.add_argument("--saida", type=Path, required=True)
    sj.add_argument("--limite", type=int, default=0)
    sj.add_argument("--confirmar", action="store_true")
    sj.set_defaults(func=_cmd_sumarizar_jsonl)

    # 4. auditar-buckets
    ab = sub.add_parser("auditar-buckets", help="Audita distribuição dos bucket_*.jsonl")
    ab.add_argument("--buckets", type=Path, default=None)
    ab.add_argument("--referencia-perfil", type=Path, default=None)
    ab.add_argument("--saida", type=Path, default=SUMARIOS_PADRAO / "buckets_treino.json")
    ab.add_argument("--limite", type=int, default=0)
    ab.add_argument("--confirmar", action="store_true")
    ab.set_defaults(func=_cmd_auditar_buckets)

    return p


def main() -> None:
    parser = construir_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
