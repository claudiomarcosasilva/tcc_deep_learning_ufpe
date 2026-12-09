#!/usr/bin/env python3
"""Gera comparacao_agregados_improved.json.

Não lê profiling_corpus.jsonl. Cruza perfil_classes.json e bert_profiling.json.

O índice de riqueza de cada tipo repete os pesos do score de dificuldade
do documento em 03_profiling_corpus.py:

    0,45 * posto(comprimento) + 0,40 * posto(Guiraud) + 0,15 * posto(densidade lexical)

O posto é calculado dentro da massa, entre os tipos. A projeção de uma
massa maior sobre uma menor é fatia_maior * n_menor, confrontada com a
contagem observada na menor.
"""

from __future__ import annotations

import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
RAIZ_DAPT = REPO / "resumo_experimentos/base_comum/adaptacao/corpus_dapt"
RAIZ_CREATOR = REPO / "resumo_experimentos/base_comum/dataset_creator"
SAIDA = Path(__file__).resolve().parents[1] / "sumarios" / "comparacao_agregados_improved.json"

FONTES_MASSAS: dict[str, tuple[Path, str]] = {
    "corpus_total": (RAIZ_DAPT / "corpus_total", "origem_total"),
    "corpus_1042000": (RAIZ_DAPT / "corpus_1042000", "origem_legado_schema"),
    "corpus_deduplicado": (RAIZ_DAPT / "corpus_deduplicado", "deduplicada"),
    "corpus_250000": (RAIZ_CREATOR / "dapt_mlm_250000", "subamostra_fiel"),
    "corpus_200000": (RAIZ_CREATOR / "dapt_mlm_200000", "subamostra_fiel"),
    "corpus_150000": (RAIZ_CREATOR / "dapt_mlm_150000", "subamostra_fiel"),
    "corpus_50000": (RAIZ_CREATOR / "dapt_mlm_50000", "subamostra_fiel"),
    "corpus_25000": (RAIZ_CREATOR / "dapt_mlm_25000", "subamostra_fiel"),
}

MASSAS = tuple(FONTES_MASSAS.keys())

PROJECOES = (
    ("corpus_total", "corpus_deduplicado"),
    ("corpus_total", "corpus_250000"),
    ("corpus_total", "corpus_200000"),
    ("corpus_total", "corpus_150000"),
    ("corpus_total", "corpus_50000"),
    ("corpus_total", "corpus_25000"),
    ("corpus_deduplicado", "corpus_250000"),
    ("corpus_deduplicado", "corpus_200000"),
    ("corpus_deduplicado", "corpus_150000"),
    ("corpus_deduplicado", "corpus_50000"),
    ("corpus_deduplicado", "corpus_25000"),
    ("corpus_250000", "corpus_200000"),
    ("corpus_250000", "corpus_150000"),
    ("corpus_250000", "corpus_50000"),
    ("corpus_250000", "corpus_25000"),
    ("corpus_200000", "corpus_150000"),
    ("corpus_200000", "corpus_50000"),
    ("corpus_200000", "corpus_25000"),
    ("corpus_150000", "corpus_50000"),
    ("corpus_150000", "corpus_25000"),
    ("corpus_50000", "corpus_25000"),
)

PESO_COMPRIMENTO = 0.45
PESO_GUIRAUD = 0.40
PESO_DENSIDADE = 0.15


def carregar(pasta: Path, nome: str) -> dict:
    caminho = pasta / nome
    if not caminho.is_file():
        return {}
    return json.loads(caminho.read_text(encoding="utf-8"))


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


def bloco_tipo(nome: str, perfil: dict, bert: dict | None) -> dict:
    bert = bert or {}
    densidade = bert.get("metrica_densidade_informacao") or {}
    ocupacao = bert.get("metrica_ocupacao_janelas") or {}
    curriculum = bert.get("metrica_curriculum") or {}
    palavras = float(perfil.get("media_palavras_gt3") or 0.0)
    unicas = float(perfil.get("media_unicas_gt3") or 0.0)
    lexical = unicas / palavras if palavras else float(densidade.get("densidade_lexical_gt3_media") or 0.0)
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


def aplicar_indice(linhas: list[dict]) -> None:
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


def resumir(nome: str) -> dict:
    pasta, geracao = FONTES_MASSAS[nome]
    perfil = carregar(pasta, "perfil_classes.json")
    bert = carregar(pasta, "bert_profiling.json")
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
    geral = (bert.get("geral") or {})
    ocupacao = geral.get("metrica_ocupacao_janelas") or {}
    return {
        "pasta": nome,
        "geracao": geracao,
        "fonte_relativa": str(pasta.relative_to(REPO)),
        "n_lidos": perfil.get("n_lidos"),
        "n_tipos": perfil.get("n_tipos"),
        "n_processos_unicos": perfil.get("n_processos_unicos"),
        "pos_deduplicacao": perfil.get("pos_deduplicacao"),
        "ieot": ocupacao.get("ieot_eficiencia_tensorial"),
        "tipos": linhas,
    }


def projetar(origem: dict, destino: dict) -> dict:
    n_destino = sum(item["n"] for item in destino["tipos"]) or 1
    mapa_destino = {item["tipo"]: item for item in destino["tipos"]}
    mapa_origem = {item["tipo"]: item for item in origem["tipos"]}
    chaves = set(mapa_origem) | set(mapa_destino)
    linhas = []
    for tipo in chaves:
        base = mapa_origem.get(tipo)
        obs = mapa_destino.get(tipo)
        fatia = 0.0 if base is None else base["fatia"]
        projetado = fatia * n_destino
        observado = 0 if obs is None else obs["n"]
        linhas.append({
            "tipo": tipo,
            "fatia_origem": round(fatia, 8),
            "projetado": round(projetado, 2),
            "observado": observado,
            "residuo": round(observado - projetado, 2),
            "indice_riqueza_origem": None if base is None else base["indice_riqueza"],
            "indice_riqueza_destino": None if obs is None else obs["indice_riqueza"],
        })
    linhas.sort(key=lambda item: abs(item["residuo"]), reverse=True)
    return {
        "origem": origem["pasta"],
        "destino": destino["pasta"],
        "n_origem": origem.get("n_lidos"),
        "n_destino": destino.get("n_lidos"),
        "tipos": linhas,
    }


def main() -> None:
    massas = {nome: resumir(nome) for nome in MASSAS}
    documento = {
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
            "subamostragem_fiel": (
                "novos_experimentos/base_comum/dataset_creator/subamostrar_massa_fiel.py: "
                "projeção water-filling com cota mínima 1 + Largest Remainder de Hamilton + "
                "estratificação multidimensional intra-classe (faixa_curriculum, classe_densidade, "
                "bucket_mlm_64) + leitura integral do texto em textos_limpos_total"
            ),
        },
        "massas": massas,
        "projecoes": [
            projetar(massas[origem], massas[destino])
            for origem, destino in PROJECOES
            if massas[origem].get("tipos") and massas[destino].get("tipos")
        ],
    }
    SAIDA.parent.mkdir(parents=True, exist_ok=True)
    SAIDA.write_text(json.dumps(documento, ensure_ascii=False, indent=2), encoding="utf-8")
    print(SAIDA)
    for proj in documento["projecoes"]:
        topo = proj["tipos"][:3]
        print(proj["origem"], "->", proj["destino"], "maior residuo", [(t["tipo"], t["residuo"]) for t in topo])


if __name__ == "__main__":
    main()
