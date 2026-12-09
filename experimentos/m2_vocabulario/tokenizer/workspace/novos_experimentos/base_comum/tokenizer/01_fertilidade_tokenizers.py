#!/usr/bin/env python3
"""BC-01. Fertilidade dos tokenizers que entram no ciclo.

Mede tokens por palavra. A extensão de vocabulário só acontece se esta taxa,
no servidor de treino, cair de forma clara em relação ao que o BERTimbau já
faz no texto limpo. O cálculo está em `scripts_experimentos/preparacao_modelo`.
"""

from __future__ import annotations
import os

import sys
from pathlib import Path

sys.path.insert(1, str(Path(__file__).resolve().parents[1]))

from protocolo import LEGADO, gravar, lancar, recusar_treino_no_demiurgo  # noqa: E402

PONTO = {
    "id": "BC-01",
    "nome": "Fertilidade dos tokenizers",
    "grupo": "base_comum",
    "hipotese": (
        "A decisão de estender o vocabulário espera a taxa de tokens por palavra "
        "do BERTimbau e do STJ IRIS no texto limpo do TRF3."
    ),
    "tokenizers": [
        "neuralmind/bert-base-portuguese-cased",
        "stjiris/bert-large-portuguese-cased-legal-mlm",
    ],
    "host": "192.168.15.15",
}


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="BC-01 fertilidade")
    parser.add_argument("--textos", type=Path, required=True)
    parser.add_argument(
        "--saida",
        type=Path,
        required=True,
        help="Depósito $TCC_REPO/resumo_experimentos/base_comum/tokenizer",
    )
    parser.add_argument("--limite", type=int, default=48)
    parser.add_argument("--executar", action="store_true")
    parser.add_argument("--incluir-qwen", action="store_true")
    parser.add_argument("--incluir-roberta", action="store_true")
    args = parser.parse_args()

    tokenizers = list(PONTO["tokenizers"])
    if args.incluir_qwen:
        tokenizers.append("Qwen/Qwen2.5-1.5B-Instruct")
    if args.incluir_roberta:
        tokenizers.append("rdenadai/BR_BERTo")
    registro = dict(PONTO)
    registro.update({"textos": str(args.textos), "limite": args.limite, "tokenizers": tokenizers})
    gravar(args.saida, registro)
    if not args.executar:
        print("Protocolo gravado. Rode com --executar no servidor de treino.")
        return
    recusar_treino_no_demiurgo()
    comando = ["--textos", str(args.textos), "--saida", str(args.saida), "--limite", str(args.limite)]
    for nome in tokenizers:
        comando.extend(["--tokenizer", nome])
    codigo = lancar(LEGADO / "preparacao_modelo" / "02_benchmark_fertilidade.py", comando)
    if codigo != 0:
        raise SystemExit(codigo)


if __name__ == "__main__":
    main()
