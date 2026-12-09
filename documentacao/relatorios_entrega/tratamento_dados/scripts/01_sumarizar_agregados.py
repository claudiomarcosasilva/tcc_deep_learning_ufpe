#!/usr/bin/env python3
"""Compara as massas do M2 a partir de perfil_classes.json e bert_profiling.json.

Não lê profiling_corpus.jsonl. Serve no Demiurgo e no Neuron.

Saída: docs/relatorio_entrega_final/tratamento_dados/sumarios/comparacao_agregados.json
"""

from __future__ import annotations

import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
RAIZ_DAPT = REPO / "resumo_experimentos/base_comum/adaptacao/corpus_dapt"
RAIZ_CREATOR = REPO / "resumo_experimentos/base_comum/dataset_creator"
SAIDA = Path(__file__).resolve().parents[1] / "sumarios" / "comparacao_agregados.json"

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

PARES = (
    ("corpus_total", "corpus_deduplicado"),
    ("corpus_total", "corpus_1042000"),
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


def carregar(pasta: Path, nome: str) -> dict | None:
    caminho = pasta / nome
    if not caminho.is_file():
        return None
    return json.loads(caminho.read_text(encoding="utf-8"))


def fatias_tipo(perfil: dict) -> dict[str, float]:
    tipos = perfil.get("tipos") or {}
    contagem = {}
    for nome, dados in tipos.items():
        if not isinstance(dados, dict):
            continue
        n = dados.get("n_medido")
        if n is None:
            n = dados.get("n_usado") or 0
        contagem[nome] = float(n)
    total = sum(contagem.values()) or 1.0
    return {nome: n / total for nome, n in contagem.items()}


def distancia_variacao(p: dict[str, float], q: dict[str, float]) -> float:
    chaves = set(p) | set(q)
    return 0.5 * sum(abs(p.get(k, 0.0) - q.get(k, 0.0)) for k in chaves)


def tipos_ausentes(origem: dict[str, float], destino: dict[str, float]) -> list[dict]:
    sumidos = []
    for nome, fatia in origem.items():
        if nome not in destino:
            sumidos.append({"tipo": nome, "fatia_na_origem": round(fatia, 6)})
    sumidos.sort(key=lambda item: item["fatia_na_origem"], reverse=True)
    return sumidos


def bloco_bert(bert: dict | None) -> dict:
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


def topo(fatias: dict[str, float], k: int = 12) -> list[dict]:
    ordem = sorted(fatias.items(), key=lambda item: item[1], reverse=True)[:k]
    return [{"tipo": nome, "fatia": round(fatia, 6)} for nome, fatia in ordem]


def resumir(nome: str) -> dict:
    pasta, geracao = FONTES_MASSAS[nome]
    perfil = carregar(pasta, "perfil_classes.json")
    bert = carregar(pasta, "bert_profiling.json")
    protocolo = carregar(pasta, "protocolo.json")
    manifesto = carregar(pasta, "manifesto.json")
    if perfil is None and bert is None:
        return {"pasta": nome, "geracao": geracao, "ausente": True}
    fatias = fatias_tipo(perfil or {})
    manifesto_texto = None
    if manifesto is not None:
        manifesto_texto = {
            "fonte_texto": manifesto.get("fonte_texto_efetiva"),
            "faltantes_texto_limpo": manifesto.get("faltantes"),
            "semente": manifesto.get("semente"),
            "piso_minimo_por_classe": manifesto.get("piso_efetivo"),
            "duracao_segundos": manifesto.get("duracao_segundos"),
        }
    return {
        "pasta": nome,
        "geracao": geracao,
        "fonte_relativa": str(pasta.relative_to(REPO)),
        "ausente": False,
        "pos_deduplicacao": None if perfil is None else perfil.get("pos_deduplicacao"),
        "n_lidos": None if perfil is None else perfil.get("n_lidos"),
        "n_tipos_perfil": None if perfil is None else perfil.get("n_tipos"),
        "n_processos_unicos": None if perfil is None else perfil.get("n_processos_unicos"),
        "n_ilegivel": None if perfil is None else perfil.get("n_ilegivel"),
        "protocolo": (protocolo or {}).get("metricas"),
        "manifesto_texto": manifesto_texto,
        "soma_n_medido": None if not fatias else round(sum(
            float((perfil.get("tipos") or {}).get(tipo, {}).get("n_medido") or 0)
            for tipo in fatias
        ), 1),
        "fatias_tipo": {k: round(v, 8) for k, v in fatias.items()},
        "topo_tipos": topo(fatias),
        "bert": bloco_bert(bert),
    }


def main() -> None:
    massas = {nome: resumir(nome) for nome in MASSAS}
    pares = []
    for origem, destino in PARES:
        po = massas[origem].get("fatias_tipo") or {}
        pd = massas[destino].get("fatias_tipo") or {}
        if not po or not pd:
            continue
        pares.append({
            "origem": origem,
            "destino": destino,
            "distancia_variacao_total": round(distancia_variacao(po, pd), 6),
            "tipos_na_origem": len(po),
            "tipos_no_destino": len(pd),
            "tipos_que_saem": tipos_ausentes(po, pd)[:20],
            "fatia_que_sai": round(sum(item["fatia_na_origem"] for item in tipos_ausentes(po, pd)), 6),
        })
    documento = {"massas": massas, "pares": pares}
    SAIDA.parent.mkdir(parents=True, exist_ok=True)
    SAIDA.write_text(json.dumps(documento, ensure_ascii=False, indent=2), encoding="utf-8")
    print(SAIDA)
    for par in pares:
        print(
            f"{par['origem']} -> {par['destino']}: "
            f"TV={par['distancia_variacao_total']:.4f} "
            f"tipos {par['tipos_na_origem']}->{par['tipos_no_destino']} "
            f"fatia_que_sai={par['fatia_que_sai']:.4f}"
        )


if __name__ == "__main__":
    main()
