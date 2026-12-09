#!/usr/bin/env python3
"""RES-04. Avaliação do resumo gerado contra o alvo prata.

Mesma conta do RES-01. O JSONL traz `resumo` e `resumo_pred`.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

sys.path.insert(1, str(Path(__file__).resolve().parents[2] / "base_comum"))

from protocolo import gravar  # noqa: E402

PONTO = {
    "id": "RES-04",
    "nome": "ROUGE e F1 do alvo prata",
    "grupo": "resumo",
    "hipotese": "O RES-02 supera o RES-01. Se não superar, o BC-07 fica autorizado.",
}


def _avaliar():
    caminho = Path(__file__).resolve().parent / "01_piso_extrativo.py"
    spec = importlib.util.spec_from_file_location("piso_extrativo", caminho)
    modulo = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(modulo)
    return modulo.avaliar


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="RES-04 avaliação do resumo")
    parser.add_argument("--predicoes", type=Path, required=True)
    parser.add_argument("--saida", type=Path, required=True)
    args = parser.parse_args()
    avaliar = _avaliar()
    pares = []
    with args.predicoes.open(encoding="utf-8") as handle:
        for linha in handle:
            linha = linha.strip()
            if not linha:
                continue
            registro = json.loads(linha)
            ouro = (registro.get("resumo") or "").strip()
            predito = (registro.get("resumo_pred") or "").strip()
            if ouro and predito:
                pares.append((ouro, predito))
    relatorio = avaliar(pares)
    args.saida.mkdir(parents=True, exist_ok=True)
    destino = args.saida / "metricas.json"
    destino.write_text(json.dumps(relatorio, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    chaves = {chave: relatorio[chave] for chave in ("documentos", "f1_unigrama", "f1_bigrama") if chave in relatorio}
    gravar(args.saida, dict(PONTO, documentos=relatorio.get("documentos", 0), fase="resultado", metricas=chaves))
    print(json.dumps(relatorio, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
