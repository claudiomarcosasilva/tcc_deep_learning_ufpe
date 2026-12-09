#!/usr/bin/env python3
"""Lista termos do PJe que um WordPiece de português geral tende a fatiar.

Não treina tokenizer e não altera pesos. Lê textos (a mini, ou um recorte
com `--limite` no acervo) e grava a frequência de palavras longas, siglas e
uma lista fechada de termos processuais. O passo seguinte, no servidor de
treino, é `02_benchmark_fertilidade.py` com o vocabulário do STJ-IRIS ou do
BERTimbau carregado.

    python scripts_experimentos/preparacao_modelo/01_candidatos_vocabulario.py \\
        --origem dados_experimentos_mini/textos_limpos_total \\
        --saida /srv/refator/trabalho_tcc_deep/resumo_experimentos/base_comum/tokenizer
"""

from __future__ import annotations

import argparse
import json
import re
import unicodedata
from collections import Counter
from pathlib import Path

_PALAVRA = re.compile(r"[A-Za-zÀ-ÿ][A-Za-zÀ-ÿ\-]{3,}")
_SIGLA = re.compile(r"\b[A-Z]{2,8}\b")

TERMOS_ESPERADOS = (
    "EXEQUENTE",
    "EXECUTADO",
    "LITISCONSORTE",
    "IMPETRANTE",
    "IMPETRADO",
    "APELANTE",
    "APELADO",
    "RECORRENTE",
    "RECORRIDO",
    "AGRAVANTE",
    "AGRAVADO",
    "JUIZADO",
    "PREVIDENCIARIA",
    "PREVIDENCIÁRIO",
    "RPV",
    "CEAB",
    "INSS",
    "TRF",
    "JEF",
    "DESPACHO",
    "EMENTA",
    "ACORDAO",
    "ACÓRDÃO",
    "ORDINATORIO",
    "ORDINATÓRIO",
)


def _chave(token: str) -> str:
    base = unicodedata.normalize("NFKD", token).upper()
    return "".join(ch for ch in base if not unicodedata.combining(ch))


def main() -> None:
    parser = argparse.ArgumentParser(description="Conta candidatos a tokens de domínio")
    parser.add_argument("--origem", type=Path, required=True)
    parser.add_argument("--saida", type=Path, required=True)
    parser.add_argument("--limite", type=int, default=0)
    parser.add_argument("--min-contagem", type=int, default=2)
    args = parser.parse_args()

    arquivos = sorted(p for p in args.origem.glob("*.txt") if p.is_file())
    if args.limite:
        arquivos = arquivos[: args.limite]

    frequencia: Counter = Counter()
    siglas: Counter = Counter()
    documentos = 0
    palavras = 0
    caracteres = 0
    for caminho in arquivos:
        texto = caminho.read_text(encoding="utf-8", errors="replace")
        documentos += 1
        caracteres += len(texto)
        tokens = texto.split()
        palavras += len(tokens)
        for achado in _PALAVRA.findall(texto):
            if len(achado) >= 8 or achado.isupper():
                frequencia[_chave(achado)] += 1
        siglas.update(_SIGLA.findall(texto))

    candidatos = [
        {"termo": termo, "contagem": conta}
        for termo, conta in frequencia.most_common(400)
        if conta >= args.min_contagem
    ]
    presentes = {item["termo"] for item in candidatos}
    esperados = [
        {"termo": _chave(termo), "contagem": frequencia[_chave(termo)]}
        for termo in TERMOS_ESPERADOS
    ]
    relatorio = {
        "documentos": documentos,
        "palavras": palavras,
        "caracteres": caracteres,
        "caracteres_por_palavra": round(caracteres / palavras, 3) if palavras else 0,
        "candidatos_frequentes": candidatos[:200],
        "siglas": siglas.most_common(40),
        "termos_de_controle": esperados,
        "termos_de_controle_ausentes_na_amostra": [
            item["termo"] for item in esperados if item["termo"] not in presentes and item["contagem"] == 0
        ],
    }
    args.saida.mkdir(parents=True, exist_ok=True)
    destino = args.saida / "candidatos_vocabulario.json"
    destino.write_text(json.dumps(relatorio, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {
                "documentos": documentos,
                "palavras": palavras,
                "caracteres_por_palavra": relatorio["caracteres_por_palavra"],
                "candidatos": len(candidatos),
                "saida": str(destino),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
