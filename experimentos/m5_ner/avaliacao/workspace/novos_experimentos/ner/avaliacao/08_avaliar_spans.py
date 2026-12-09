#!/usr/bin/env python3
"""NER-08. F1 por rótulo, com micro dos densos e macro dos raros, fatiado por vista.

Lê um JSONL com `spans` (ouro) e `spans_pred`. O número que compara as
corridas é o F1 de POLO_ATIVO, ADVOGADO e MAGISTRADO na vista `cauda`,
não um micro puxado pelo CNJ.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(1, str(Path(__file__).resolve().parents[2] / "base_comum"))

from metricas import ROTULOS_RAROS, agregar_por_rotulo  # noqa: E402
from protocolo import gravar  # noqa: E402

PONTO = {
    "id": "NER-08",
    "nome": "F1 por rótulo e por vista",
    "grupo": "ner",
    "hipotese": "A comparação entre NER-03 e NER-04 usa a cauda e os rótulos de papel, separados dos raros.",
}
FOCO = ("POLO_ATIVO", "ADVOGADO", "MAGISTRADO")


def _fatiar(pares: list[tuple[str, list, list]]) -> dict:
    vistas: dict[str, list] = {}
    for vista, ouro, predito in pares:
        vistas.setdefault(vista, []).append((ouro, predito))
    relatorio = {}
    for vista, grupo in sorted(vistas.items()):
        agregado = agregar_por_rotulo(grupo)
        relatorio[vista] = {
            "documentos": len(grupo),
            "foco": {rotulo: agregado["por_rotulo"].get(rotulo) for rotulo in FOCO},
            "micro_densos": agregado["micro_densos"],
            "micro_raros": agregado["micro_raros"],
            "por_rotulo": agregado["por_rotulo"],
        }
    return relatorio


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="NER-08 avaliação de spans")
    parser.add_argument("--predicoes", type=Path, required=True)
    parser.add_argument("--saida", type=Path, required=True)
    args = parser.parse_args()
    pares = []
    with args.predicoes.open(encoding="utf-8") as handle:
        for linha in handle:
            linha = linha.strip()
            if not linha:
                continue
            registro = json.loads(linha)
            pares.append((str(registro.get("vista") or "sem_vista"), registro.get("spans") or [], registro.get("spans_pred") or []))
    relatorio = {"ponto": PONTO["id"], "raros": list(ROTULOS_RAROS), "vistas": _fatiar(pares)}
    args.saida.mkdir(parents=True, exist_ok=True)
    destino = args.saida / "f1_por_vista.json"
    destino.write_text(json.dumps(relatorio, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    gravar(args.saida, dict(PONTO, predicoes=str(args.predicoes), documentos=len(pares)))
    print(destino)


if __name__ == "__main__":
    main()
