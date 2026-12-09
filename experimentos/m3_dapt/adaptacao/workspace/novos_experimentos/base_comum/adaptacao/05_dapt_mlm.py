#!/usr/bin/env python3
"""BC-05. DAPT: uma época de MLM no domínio TRF3, com a amostra do BC-04.

Este é o ganho que o segundo relatório IEEE promete. O controle é o NER-03,
STJ IRIS large sem esta passagem. O NER-04 repete o ajuste fino em cima
do diretório gravado aqui.

MLM completo, bf16, sequência 512, batch 1, acúmulo 16. `--usar-lora` só se
a 5060 Ti estourar a memória; nesse caso o NER-04 compara contra esse
adaptador, e o relatório tem de dizer isso.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(1, str(Path(__file__).resolve().parents[1]))

from mlm import treinar_mlm  # noqa: E402
from protocolo import gravar  # noqa: E402

PONTO = {
    "id": "BC-05",
    "nome": "DAPT no STJ IRIS",
    "grupo": "base_comum",
    "hipotese": (
        "MLM no domínio inteiro, amostrado por temperatura, supera o mesmo "
        "encoder sem adaptação quando os dois recebem o mesmo ajuste fino de NER."
    ),
    "modelo": "stjiris/bert-large-portuguese-cased-legal-mlm",
    "epochs": 1,
    "max_length": 512,
    "batch": 1,
    "accum": 16,
    "lr": 5e-5,
    "campo": "texto",
    "host": "192.168.15.15",
}


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="BC-05 DAPT")
    parser.add_argument("--entrada", type=Path, required=True, help="amostra_estratificada.jsonl do BC-04")
    parser.add_argument("--saida", type=Path, required=True)
    parser.add_argument("--modelo", default=PONTO["modelo"])
    parser.add_argument("--campo", default="texto")
    parser.add_argument("--limite", type=int, default=0)
    parser.add_argument("--epochs", type=float, default=1)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--accum", type=int, default=16)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--usar-lora", action="store_true")
    parser.add_argument("--executar", action="store_true")
    args = parser.parse_args()
    registro = dict(PONTO)
    registro.update({"entrada": str(args.entrada), "saida": str(args.saida), "modelo": args.modelo, "usar_lora": args.usar_lora})
    if not args.executar:
        gravar(args.saida, registro)
        print("Protocolo gravado. O DAPT roda no servidor de treino com --executar.")
        return
    treinar_mlm(registro, args)


if __name__ == "__main__":
    main()
