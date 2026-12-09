#!/usr/bin/env python3
"""RES-01. Piso extrativo: as três primeiras frases do corpo.

Sem treino. O alvo prata é a ementa ou o “Tópico síntese do julgado”.
Se `rouge_score` estiver instalado, grava ROUGE-1, ROUGE-2 e ROUGE-L.
Sem a biblioteca, grava F1 de unigrama e de bigrama e não chama isso de ROUGE.
O RES-02 tem de superar este piso. Se não superar, abre o BC-07.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(1, str(Path(__file__).resolve().parents[2] / "base_comum"))

from metricas import f1_ngramas, primeiras_frases  # noqa: E402
from protocolo import gravar  # noqa: E402

PONTO = {
    "id": "RES-01",
    "nome": "Piso extrativo",
    "grupo": "resumo",
    "hipotese": "As três primeiras frases do corpo são o piso do resumo prata.",
}


def _rouge(pares: list[tuple[str, str]]) -> dict | None:
    try:
        from rouge_score import rouge_scorer
    except ImportError:
        return None
    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=False)
    acumulado = {"rouge1": 0.0, "rouge2": 0.0, "rougeL": 0.0}
    if not pares:
        return acumulado
    for ouro, predito in pares:
        notas = scorer.score(ouro, predito)
        for nome in acumulado:
            acumulado[nome] += notas[nome].fmeasure
    return {nome: valor / len(pares) for nome, valor in acumulado.items()}


def avaliar(pares: list[tuple[str, str]]) -> dict:
    if not pares:
        return {"documentos": 0}
    unigramas = [f1_ngramas(ouro, predito, 1) for ouro, predito in pares]
    bigramas = [f1_ngramas(ouro, predito, 2) for ouro, predito in pares]
    relatorio = {
        "documentos": len(pares),
        "f1_unigrama": sum(unigramas) / len(unigramas),
        "f1_bigrama": sum(bigramas) / len(bigramas),
    }
    rouge = _rouge(pares)
    if rouge is None:
        relatorio["rouge"] = None
    else:
        relatorio["rouge"] = rouge
    return relatorio


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="RES-01 piso extrativo")
    parser.add_argument("--entrada", type=Path, required=True, help="JSONL com texto e resumo.")
    parser.add_argument("--saida", type=Path, required=True)
    parser.add_argument("--frases", type=int, default=3)
    args = parser.parse_args()
    pares = []
    args.saida.mkdir(parents=True, exist_ok=True)
    destino = args.saida / "predicoes.jsonl"
    with args.entrada.open(encoding="utf-8") as origem, destino.open("w", encoding="utf-8") as saida:
        for linha in origem:
            linha = linha.strip()
            if not linha:
                continue
            registro = json.loads(linha)
            ouro = (registro.get("resumo") or "").strip()
            texto = registro.get("texto") or ""
            if not ouro or not texto:
                continue
            predito = primeiras_frases(texto, args.frases)
            pares.append((ouro, predito))
            saida.write(
                json.dumps({"id": registro.get("id"), "resumo": ouro, "resumo_pred": predito}, ensure_ascii=False) + "\n"
            )
    relatorio = avaliar(pares)
    (args.saida / "metricas.json").write_text(json.dumps(relatorio, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    gravar(args.saida, dict(PONTO, **{chave: relatorio.get(chave) for chave in ("documentos", "f1_unigrama", "rouge")}))
    print(json.dumps(relatorio, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
