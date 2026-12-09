#!/usr/bin/env python3
"""CLS-01. Piso do classificador: chute da classe majoritária do treino.

A acurácia desse chute esconde o resto porque ato ordinatório é cerca de 26%
do corpus. A métrica do ponto é o F1 macro. Roda sem GPU.
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(1, str(Path(__file__).resolve().parents[2] / "base_comum"))

from metricas import f1_macro_rotulos  # noqa: E402
from protocolo import gravar  # noqa: E402

PONTO = {
    "id": "CLS-01",
    "nome": "Piso da classe majoritária",
    "grupo": "classificacao",
    "hipotese": "O F1 macro da classe majoritária é o piso que o CLS-02 tem de ultrapassar.",
}


def _ler(caminho: Path) -> list[dict]:
    registros = []
    with caminho.open(encoding="utf-8") as handle:
        for linha in handle:
            linha = linha.strip()
            if linha:
                registros.append(json.loads(linha))
    return registros


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="CLS-01 piso majoritário")
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument("--saida", type=Path, required=True)
    args = parser.parse_args()
    treino = _ler(args.train)
    val = _ler(args.validation)
    contagem = Counter(registro["label"] for registro in treino)
    majoritaria = contagem.most_common(1)[0][0]
    pares = [(registro["label"], majoritaria) for registro in val]
    metricas = f1_macro_rotulos(pares)
    metricas["classe_majoritaria"] = majoritaria
    metricas["treino"] = dict(contagem)
    args.saida.mkdir(parents=True, exist_ok=True)
    (args.saida / "metricas.json").write_text(json.dumps(metricas, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    gravar(args.saida, dict(PONTO, f1_macro=metricas["f1_macro"], classe=majoritaria))
    print(json.dumps({"classe": majoritaria, "f1_macro": metricas["f1_macro"], "acuracia": metricas["acuracia"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
