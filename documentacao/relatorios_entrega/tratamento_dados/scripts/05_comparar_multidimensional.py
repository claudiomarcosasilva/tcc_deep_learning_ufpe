#!/usr/bin/env python3
"""Consolida a comparação multidimensional na cadeia oficial:
Original (corpus_total) -> Deduplicada (455.953) -> Subamostras (250k..25k) e subamostras entre si.

Lê apenas os JSONs leves em docs/relatorio_entrega_final/tratamento_dados/sumarios/
e os manifestos das subamostras em dataset_creator/. Não varre JSONL bruto.

Saída: docs/relatorio_entrega_final/tratamento_dados/sumarios/comparacao_multidimensional.json
"""

from __future__ import annotations

import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
TRATAMENTO = Path(__file__).resolve().parents[1]
SUMARIOS = TRATAMENTO / "sumarios"
CREATOR = REPO / "resumo_experimentos/base_comum/dataset_creator"
SAIDA = SUMARIOS / "comparacao_multidimensional.json"

CADEIA_OFICIAL = (
    "corpus_total",
    "corpus_deduplicado",
    "corpus_250000",
    "corpus_200000",
    "corpus_150000",
    "corpus_50000",
    "corpus_25000",
)

MAPA_JSONL = {
    "corpus_total": "jsonl_corpus_total.json",
    "corpus_deduplicado": "jsonl_corpus_deduplicado.json",
    "corpus_250000": "jsonl_corpus_250000.json",
    "corpus_200000": "jsonl_corpus_200000.json",
    "corpus_150000": "jsonl_corpus_150000.json",
    "corpus_50000": "jsonl_corpus_50000.json",
    "corpus_25000": "jsonl_corpus_25000.json",
}

MAPA_MANIFESTOS = {
    "corpus_250000": CREATOR / "dapt_mlm_250000" / "manifesto.json",
    "corpus_200000": CREATOR / "dapt_mlm_200000" / "manifesto.json",
    "corpus_150000": CREATOR / "dapt_mlm_150000" / "manifesto.json",
    "corpus_50000": CREATOR / "dapt_mlm_50000" / "manifesto.json",
    "corpus_25000": CREATOR / "dapt_mlm_25000" / "manifesto.json",
}

PARES_PROGRESSIVOS = (
    ("corpus_total", "corpus_deduplicado"),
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


def carregar(caminho: Path) -> dict | None:
    if not caminho.is_file():
        return None
    return json.loads(caminho.read_text(encoding="utf-8"))


def tv_contagens(c1: dict | None, c2: dict | None) -> float | None:
    if not c1 or not c2:
        return None
    t1 = sum(float(v) for v in c1.values())
    t2 = sum(float(v) for v in c2.values())
    if t1 <= 0 or t2 <= 0:
        return None
    chaves = set(c1) | set(c2)
    return round(0.5 * sum(abs(float(c1.get(k, 0.0)) / t1 - float(c2.get(k, 0.0)) / t2) for k in chaves), 6)


def tv_fatias(p1: dict | None, p2: dict | None) -> float | None:
    if not p1 or not p2:
        return None
    chaves = set(p1) | set(p2)
    return round(0.5 * sum(abs(float(p1.get(k, 0.0)) - float(p2.get(k, 0.0))) for k in chaves), 6)


def maior_residuo_projecao(projecoes: list[dict], origem: str, destino: str) -> tuple[float | None, float | None, str | None, float | None]:
    for proj in projecoes:
        if proj.get("origem") == origem and proj.get("destino") == destino and proj.get("tipos"):
            topo = max(proj["tipos"], key=lambda item: abs(float(item.get("residuo") or 0.0)))
            n_dest = float(proj.get("n_destino") or 1.0)
            res = float(topo["residuo"])
            return round(abs(res), 2), round(100.0 * abs(res) / n_dest, 4), topo.get("tipo"), res
    return None, None, None, None


def main() -> None:
    agregados = carregar(SUMARIOS / "comparacao_agregados.json") or {}
    improved = carregar(SUMARIOS / "comparacao_agregados_improved.json") or {}
    massas_ag = agregados.get("massas") or {}
    projecoes = improved.get("projecoes") or []

    jsonls = {nome: carregar(SUMARIOS / arq) for nome, arq in MAPA_JSONL.items()}
    j_total = jsonls.get("corpus_total") or {}
    j_dedup = jsonls.get("corpus_deduplicado") or {}
    fatias_total = (massas_ag.get("corpus_total") or {}).get("fatias_tipo") or {}
    fatias_dedup = (massas_ag.get("corpus_deduplicado") or {}).get("fatias_tipo") or {}

    n_total = float((massas_ag.get("corpus_total") or {}).get("n_lidos") or 1041566)
    n_dedup = float((massas_ag.get("corpus_deduplicado") or {}).get("n_lidos") or 455953)
    n_tipos_ded = (massas_ag.get("corpus_deduplicado") or {}).get("n_tipos_perfil") or len(fatias_dedup)

    resumo_massas = []
    for nome in CADEIA_OFICIAL:
        m = massas_ag.get(nome)
        if not m or m.get("ausente"):
            continue
        bert = m.get("bert") or {}
        fatias = m.get("fatias_tipo") or {}
        j = jsonls.get(nome) or {}
        disc = j.get("discretas") or {}
        faixas = j.get("faixas") or {}
        manifesto = carregar(MAPA_MANIFESTOS[nome]) if nome in MAPA_MANIFESTOS else None

        n_docs = int(bert.get("n_documentos") or m.get("n_lidos") or 0)
        n_tipos = int(m.get("n_tipos_perfil") or len(fatias))

        max_res_abs, max_res_pp, tipo_max_res, res_sinal = maior_residuo_projecao(projecoes, "corpus_deduplicado", nome)
        max_res_tot, max_res_tot_pp, _, _ = maior_residuo_projecao(projecoes, "corpus_total", nome)

        if manifesto:
            fonte_texto = manifesto.get("fonte_texto_efetiva") or "textos_limpos_total"
            faltantes = manifesto.get("faltantes")
            duracao_s = manifesto.get("duracao_segundos")
            semente = manifesto.get("semente")
        else:
            fonte_texto = "corpus_jsonl"
            faltantes = 0 if nome in ("corpus_total", "corpus_deduplicado") else None
            duracao_s = None
            semente = None

        resumo_massas.append({
            "nome": nome,
            "geracao": m.get("geracao"),
            "fonte_relativa": m.get("fonte_relativa"),
            "n_docs": n_docs,
            "retencao_vs_total_pct": round(100.0 * n_docs / n_total, 2),
            "fator_reducao_vs_total": round(n_total / n_docs, 2) if n_docs else None,
            "retencao_vs_dedup_pct": round(100.0 * n_docs / n_dedup, 2) if nome != "corpus_total" else None,
            "fator_reducao_vs_dedup": round(n_dedup / n_docs, 2) if (n_docs and nome != "corpus_total") else None,
            "n_tipos": n_tipos,
            "pct_tipos_sobre_dedup": round(100.0 * n_tipos / n_tipos_ded, 2) if n_tipos_ded else None,
            "n_processos_unicos": m.get("n_processos_unicos"),
            "total_janelas": bert.get("total_janelas_geradas"),
            "tokens_estimados_totais": bert.get("tokens_estimados_totais"),
            "tokens_uteis_por_janela": bert.get("tokens_uteis_por_janela"),
            "ieot": bert.get("ieot"),
            "ieot_projetado_com_packing": bert.get("ieot_projetado_com_packing"),
            "diuj": bert.get("diuj"),
            "guiraud": bert.get("guiraud_doc_medio"),
            "temperatura_media": bert.get("temperatura_documento_media"),
            "score_dificuldade_medio": bert.get("score_dificuldade_medio"),
            "tv_tipo_vs_total": 0.0 if nome == "corpus_total" else tv_fatias(fatias_total, fatias),
            "tv_tipo_vs_dedup": 0.0 if nome == "corpus_deduplicado" else tv_fatias(fatias_dedup, fatias),
            "tv_curriculum_vs_dedup": tv_contagens((j_dedup.get("discretas") or {}).get("faixa_curriculum"), disc.get("faixa_curriculum")),
            "tv_densidade_vs_dedup": tv_contagens((j_dedup.get("discretas") or {}).get("classe_densidade"), disc.get("classe_densidade")),
            "tv_bucket_mlm_vs_dedup": tv_contagens((j_dedup.get("discretas") or {}).get("bucket_mlm_64"), disc.get("bucket_mlm_64")),
            "tv_tokens_vs_dedup": tv_contagens(j_dedup.get("tokens_estimados"), j.get("tokens_estimados")),
            "tv_temperatura_vs_dedup": tv_contagens((j_dedup.get("faixas") or {}).get("temperatura_documento"), faixas.get("temperatura_documento")),
            "tv_dificuldade_vs_dedup": tv_contagens((j_dedup.get("faixas") or {}).get("score_dificuldade"), faixas.get("score_dificuldade")),
            "tv_curriculum_vs_total": tv_contagens((j_total.get("discretas") or {}).get("faixa_curriculum"), disc.get("faixa_curriculum")),
            "tv_densidade_vs_total": tv_contagens((j_total.get("discretas") or {}).get("classe_densidade"), disc.get("classe_densidade")),
            "tv_tokens_vs_total": tv_contagens(j_total.get("tokens_estimados"), j.get("tokens_estimados")),
            "tv_temperatura_vs_total": tv_contagens((j_total.get("faixas") or {}).get("temperatura_documento"), faixas.get("temperatura_documento")),
            "tv_dificuldade_vs_total": tv_contagens((j_total.get("faixas") or {}).get("score_dificuldade"), faixas.get("score_dificuldade")),
            "max_residuo_abs_vs_dedup": max_res_abs,
            "max_residuo_pp_vs_dedup": max_res_pp,
            "tipo_max_residuo_vs_dedup": tipo_max_res,
            "max_residuo_sinal_vs_dedup": res_sinal,
            "max_residuo_abs_vs_total": max_res_tot,
            "max_residuo_pp_vs_total": max_res_tot_pp,
            "fonte_texto": fonte_texto,
            "faltantes_texto_limpo": faltantes,
            "semente": semente,
            "duracao_segundos": duracao_s,
        })

    matriz_tv: dict[str, dict[str, dict[str, float | None]]] = {
        "tipo_documento": {},
        "tokens_estimados": {},
        "temperatura_documento": {},
        "score_dificuldade": {},
    }
    for m1 in CADEIA_OFICIAL:
        f1 = (massas_ag.get(m1) or {}).get("fatias_tipo") or {}
        j1 = jsonls.get(m1) or {}
        for met in matriz_tv:
            matriz_tv[met][m1] = {}
        for m2 in CADEIA_OFICIAL:
            f2 = (massas_ag.get(m2) or {}).get("fatias_tipo") or {}
            j2 = jsonls.get(m2) or {}
            matriz_tv["tipo_documento"][m1][m2] = 0.0 if m1 == m2 else tv_fatias(f1, f2)
            matriz_tv["tokens_estimados"][m1][m2] = 0.0 if m1 == m2 else tv_contagens(j1.get("tokens_estimados"), j2.get("tokens_estimados"))
            matriz_tv["temperatura_documento"][m1][m2] = 0.0 if m1 == m2 else tv_contagens((j1.get("faixas") or {}).get("temperatura_documento"), (j2.get("faixas") or {}).get("temperatura_documento"))
            matriz_tv["score_dificuldade"][m1][m2] = 0.0 if m1 == m2 else tv_contagens((j1.get("faixas") or {}).get("score_dificuldade"), (j2.get("faixas") or {}).get("score_dificuldade"))

    pares_subamostras = []
    mapa_res = {r["nome"]: r for r in resumo_massas}
    for ori, dest in PARES_PROGRESSIVOS:
        ro, rd = mapa_res[ori], mapa_res[dest]
        max_abs, max_pp, tipo_max, _ = maior_residuo_projecao(projecoes, ori, dest)
        pares_subamostras.append({
            "origem": ori,
            "destino": dest,
            "n_origem": ro["n_docs"],
            "n_destino": rd["n_docs"],
            "fator_reducao": round(ro["n_docs"] / rd["n_docs"], 2),
            "retencao_pct": round(100.0 * rd["n_docs"] / ro["n_docs"], 2),
            "tv_tipo": matriz_tv["tipo_documento"][ori][dest],
            "tv_tokens": matriz_tv["tokens_estimados"][ori][dest],
            "tv_temperatura": matriz_tv["temperatura_documento"][ori][dest],
            "tv_dificuldade": matriz_tv["score_dificuldade"][ori][dest],
            "max_residuo_abs": max_abs,
            "max_residuo_pp": max_pp,
            "tipo_max_residuo": tipo_max,
        })

    documento = {
        "cadeia_oficial": list(CADEIA_OFICIAL),
        "referencias": {
            "total": "corpus_total",
            "deduplicada": "corpus_deduplicado",
            "equivalente_dapt_deduplicado": "dapt_mlm_455953",
        },
        "resumo_massas": resumo_massas,
        "matriz_tv_entre_massas": matriz_tv,
        "pares_subamostras": pares_subamostras,
    }
    SAIDA.parent.mkdir(parents=True, exist_ok=True)
    SAIDA.write_text(json.dumps(documento, ensure_ascii=False, indent=2), encoding="utf-8")
    print(SAIDA)
    for p in pares_subamostras:
        print(
            f"  {p['origem']} -> {p['destino']} ({p['fator_reducao']}x): "
            f"TV_tipo={p['tv_tipo']:.6f} TV_tok={p['tv_tokens']:.6f} "
            f"max_res={p['max_residuo_abs']} ({p['max_residuo_pp']} pp)"
        )


if __name__ == "__main__":
    main()
