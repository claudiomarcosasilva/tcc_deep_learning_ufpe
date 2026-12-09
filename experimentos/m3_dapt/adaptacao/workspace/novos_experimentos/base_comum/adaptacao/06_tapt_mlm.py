#!/usr/bin/env python3
"""BC-06. TAPT: a mesma época de MLM, só nas vistas de treino do NER.

É a ablação do artigo da UFPE. No HAREM, o MLM restrito ao conjunto rotulado
ficou atrás do MLM no domínio. Aqui o corpus é o `texto` do train.jsonl de
vistas do NER, não `textos_limpos_total`. Não substitui o BC-05.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(1, str(Path(__file__).resolve().parents[1]))

from mlm import treinar_mlm  # noqa: E402
from protocolo import gravar  # noqa: E402

PONTO = {
    "id": "BC-06",
    "nome": "TAPT nas vistas de NER",
    "grupo": "base_comum",
    "hipotese": (
        "MLM só no subconjunto do NER fica atrás do DAPT do BC-05, "
        "com o mesmo STJ IRIS e o mesmo ajuste fino posterior."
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

    parser = argparse.ArgumentParser(description="BC-06 TAPT")
    parser.add_argument("--entrada", type=Path, required=True, help="train.jsonl de vistas do NER, campo texto")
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
        print("Protocolo gravado. O TAPT roda no servidor de treino com --executar.")
        return
    treinar_mlm(registro, args)


if __name__ == "__main__":
    main()
