#!/usr/bin/env python3
"""SEG-04. F1 de fronteira nas predições do segmentador.

Repete a tolerância de 80 caracteres do SEG-01 e o F1 de span exato.
O JSONL traz `spans` e `spans_pred` com CABECALHO, CORPO e ASSINATURA.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(1, str(Path(__file__).resolve().parents[2] / "base_comum"))

from metricas import f1_spans  # noqa: E402
from protocolo import gravar  # noqa: E402

PONTO = {
    "id": "SEG-04",
    "nome": "F1 de fronteira",
    "grupo": "segmentacao",
    "hipotese": "O SEG-02 supera a taxa de fronteira a 80 caracteres do SEG-01 em CORPO e ASSINATURA.",
}
TOLERANCIA = 80


def _inicio(spans: list[dict], rotulo: str) -> int | None:
    for span in spans:
        if span.get("label") == rotulo:
            return int(span["start"])
    return None


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="SEG-04 fronteira")
    parser.add_argument("--predicoes", type=Path, required=True)
    parser.add_argument("--saida", type=Path, required=True)
    args = parser.parse_args()
    acertos = {"CORPO": 0, "ASSINATURA": 0}
    avaliados = {"CORPO": 0, "ASSINATURA": 0}
    ouro_todos: list[dict] = []
    pred_todos: list[dict] = []
    documentos = 0
    with args.predicoes.open(encoding="utf-8") as handle:
        for linha in handle:
            linha = linha.strip()
            if not linha:
                continue
            registro = json.loads(linha)
            ouro = registro.get("spans") or []
            predito = registro.get("spans_pred") or []
            ouro_todos.extend(ouro)
            pred_todos.extend(predito)
            for rotulo in ("CORPO", "ASSINATURA"):
                ouro_i = _inicio(ouro, rotulo)
                pred_i = _inicio(predito, rotulo)
                if ouro_i is None or pred_i is None:
                    continue
                avaliados[rotulo] += 1
                if abs(ouro_i - pred_i) <= TOLERANCIA:
                    acertos[rotulo] += 1
            documentos += 1
    fronteira = {
        rotulo: {
            "acertos": acertos[rotulo],
            "avaliados": avaliados[rotulo],
            "taxa": (acertos[rotulo] / avaliados[rotulo]) if avaliados[rotulo] else 0.0,
        }
        for rotulo in ("CORPO", "ASSINATURA")
    }
    relatorio = {"documentos": documentos, "fronteira_80_caracteres": fronteira, "f1_span": f1_spans(ouro_todos, pred_todos)}
    args.saida.mkdir(parents=True, exist_ok=True)
    destino = args.saida / "metricas.json"
    destino.write_text(json.dumps(relatorio, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    gravar(
        args.saida,
        dict(
            PONTO,
            documentos=documentos,
            fase="resultado",
            metricas={
                "taxa_fronteira_corpo": fronteira["CORPO"]["taxa"],
                "taxa_fronteira_assinatura": fronteira["ASSINATURA"]["taxa"],
                "documentos": documentos,
            },
        ),
    )
    print(destino)


if __name__ == "__main__":
    main()
