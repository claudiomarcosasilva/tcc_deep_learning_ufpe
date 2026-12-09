#!/usr/bin/env python3
"""BC-03. Estende o vocabulário e inicializa cada vetor novo pela média dos subwords.

A fonte é `vocab_extensao` quando o diff a traz. Nesse diff, e também quando
`arquitetura` é `secoes`, `max_novos` gravado no protocolo é o tamanho da
lista. O corte de 4.000 fica só em `candidatos_frequentes` sem essa arquitetura.

Marcas de seção ficam de fora. O legado só as acrescenta com `--marcas-secao`.
Este ponto passa `--sem-marcas`. NER e segmentação leem texto sem essas marcas.

Se a pasta de saída já tem `tokenizer.json` cobrindo os termos, o legado para
e não reescreve os pesos. `from_pretrained` continua em `tokenizer.json`.
`tokens_adicionados.joblib` é a cópia grafia → id.
"""

from __future__ import annotations
import os

import importlib.util
import json
import sys
from pathlib import Path

sys.path.insert(1, str(Path(__file__).resolve().parents[1]))

from protocolo import LEGADO, gravar, lancar, recusar_treino_no_demiurgo  # noqa: E402

PONTO = {
    "id": "BC-03",
    "nome": "Extensão de vocabulário",
    "grupo": "base_comum",
    "hipotese": (
        "Termos jurídicos repetidos, inicializados pela média dos subwords atuais, "
        "assentam numa época curta de MLM. Isso é o retreino de vocabulário forense, "
        "sem BERT do zero."
    ),
    "min_contagem": 20,
    "exige_confirmar": True,
    "marcas_secao": False,
}


def carregar_legado():
    caminho = LEGADO / "preparacao_modelo" / "03_estender_vocabulario.py"
    spec = importlib.util.spec_from_file_location("estender_vocabulario_legado", caminho)
    if spec is None or spec.loader is None:
        raise SystemExit(f"Não abri {caminho}.")
    modulo = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(modulo)
    return modulo


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="BC-03 extensão de vocabulário")
    parser.add_argument("--modelo", required=True, help="Encoder que o BC-01 apontou como backbone.")
    parser.add_argument("--candidatos", type=Path, required=True)
    parser.add_argument(
        "--saida",
        type=Path,
        required=True,
        help=(
            "Subpasta do depósito: "
            "$TCC_REPO/resumo_experimentos/base_comum/tokenizer/vocab_bertimbau"
        ),
    )
    parser.add_argument("--confirmar", action="store_true")
    parser.add_argument("--executar", action="store_true")
    parser.add_argument(
        "--refazer",
        action="store_true",
        help="Pede ao legado para regravar os pesos mesmo com tokenizer.json já cobrindo os termos.",
    )
    args = parser.parse_args()
    if not args.confirmar:
        raise SystemExit("Leia fertilidade.json. Repita com --confirmar só se a taxa justificar a extensão.")
    if not args.candidatos.is_file():
        raise SystemExit(f"Não li os candidatos em {args.candidatos}.")
    legado = carregar_legado()
    bruto = json.loads(args.candidatos.read_text(encoding="utf-8"))
    if not isinstance(bruto, dict):
        raise SystemExit("O arquivo de candidatos precisa ser um objeto JSON.")
    termos, fonte = legado.selecionar_termos(
        bruto,
        min_contagem=int(PONTO["min_contagem"]),
        max_novos=legado.TETO_CAMINHO_ANTIGO,
    )
    registro = dict(PONTO)
    registro.update(
        {
            "modelo": args.modelo,
            "candidatos": str(args.candidatos),
            "saida": str(args.saida),
            "fonte_termos": fonte,
            "max_novos": len(termos),
            "marcas_secao": False,
        }
    )
    gravar(args.saida, registro)
    if not args.executar:
        print("Protocolo gravado. A gravação dos pesos roda no servidor de treino com --executar.")
        return
    recusar_treino_no_demiurgo()
    comando = [
        "--modelo",
        args.modelo,
        "--candidatos",
        str(args.candidatos),
        "--saida",
        str(args.saida),
        "--max-novos",
        str(len(termos)),
        "--min-contagem",
        str(PONTO["min_contagem"]),
        "--sem-marcas",
    ]
    if args.refazer:
        comando.append("--refazer")
    codigo = lancar(LEGADO / "preparacao_modelo" / "03_estender_vocabulario.py", comando)
    if codigo != 0:
        raise SystemExit(codigo)


if __name__ == "__main__":
    main()
