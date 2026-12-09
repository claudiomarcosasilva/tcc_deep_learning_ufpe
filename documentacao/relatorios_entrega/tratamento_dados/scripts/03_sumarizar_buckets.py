#!/usr/bin/env python3
"""Conta a distribuição de cada bucket de treino e compara com a deduplicada.

Os oito jsonl ficam em
resumo_experimentos/base_comum/dataset_creator/buckets_stj_mlm_adaptativo/indices/buckets_treino/.

A referência de fatia por tipo é sumarios/comparacao_agregados.json, chave
corpus_deduplicado. Rode o script 01 antes. No Demiurgo a varredura integral
é recusada; --limite 5000 serve de sonda.
"""

from __future__ import annotations

import argparse
import json
import socket
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
BUCKETS = (
    REPO
    / "resumo_experimentos/base_comum/dataset_creator"
    / "buckets_stj_mlm_adaptativo/indices/buckets_treino"
)
SAIDA_DIR = Path(__file__).resolve().parents[1] / "sumarios"
AGREGADOS = SAIDA_DIR / "comparacao_agregados.json"


def em_demiurgo() -> bool:
    return "demiurgo" in socket.gethostname().lower()


def faixa_decimal(valor: float) -> str:
    if valor < 0:
        return "abaixo_0"
    if valor >= 1:
        return "1_ou_mais"
    inicio = int(valor * 10) / 10
    return f"{inicio:.1f}_{inicio + 0.1:.1f}"


def contar_arquivo(caminho: Path, limite: int) -> dict:
    tipo = Counter()
    densidade = Counter()
    curriculum = Counter()
    score = Counter()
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
    return {
        "arquivo": caminho.name,
        "linhas": linhas,
        "tipo_documento": dict(tipo),
        "classe_densidade": dict(densidade),
        "faixa_curriculum": dict(curriculum),
        "score_dificuldade": dict(score),
    }


def fatia(contador: dict[str, int]) -> dict[str, float]:
    total = sum(contador.values()) or 1
    return {chave: valor / total for chave, valor in contador.items()}


def tv(p: dict[str, float], q: dict[str, float]) -> float:
    chaves = set(p) | set(q)
    return 0.5 * sum(abs(p.get(k, 0.0) - q.get(k, 0.0)) for k in chaves)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limite", type=int, default=0)
    parser.add_argument("--confirmar", action="store_true")
    args = parser.parse_args()
    if em_demiurgo() and not args.limite and not args.confirmar:
        raise SystemExit(
            "No Demiurgo a varredura integral dos buckets é recusada. "
            "Rode no Neuron, ou use --limite 5000."
        )
    referencia = {}
    if AGREGADOS.is_file():
        agregados = json.loads(AGREGADOS.read_text(encoding="utf-8"))
        referencia = (
            agregados.get("massas", {})
            .get("corpus_deduplicado", {})
            .get("fatias_tipo")
            or {}
        )
    resumos = []
    for caminho in sorted(BUCKETS.glob("bucket_*.jsonl")):
        bloco = contar_arquivo(caminho, args.limite)
        fatias = fatia(bloco["tipo_documento"])
        bloco["distancia_variacao_total_vs_deduplicado"] = (
            round(tv(fatias, referencia), 6) if referencia else None
        )
        resumos.append(bloco)
        print(caminho.name, "linhas", bloco["linhas"], "TV", bloco["distancia_variacao_total_vs_deduplicado"])
    SAIDA_DIR.mkdir(parents=True, exist_ok=True)
    destino = SAIDA_DIR / "buckets_treino.json"
    destino.write_text(json.dumps({"buckets": resumos}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(destino)


if __name__ == "__main__":
    main()
