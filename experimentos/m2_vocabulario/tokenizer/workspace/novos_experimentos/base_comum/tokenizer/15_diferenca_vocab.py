#!/usr/bin/env python3
"""Diferença entre o WordPiece do PJe e o vocabulário cased do STJ.

Os dois vocabulários são comparados em minúsculas e sem acento. O que sobra
no vocab.txt do PJe, como palavra inteira, vai para diferenca_vocab.txt e
diferenca_vocab.json. A varredura seguinte não dobra o texto: para cada termo
novo, guarda as grafias que o split() realmente encontrou.

No Demiurgo só roda a diferença. O passe nos 1.024.000 documentos fica no
servidor de treino.
"""

from __future__ import annotations

def _ligar_tcc():
    import sys
    from pathlib import Path as _Path
    for pai in _Path(__file__).resolve().parents:
        host = pai / "scripts_experimentos" / "_comum" / "hosts.py"
        if host.is_file():
            raiz = str(pai / "scripts_experimentos")
            if raiz not in sys.path:
                sys.path.insert(0, raiz)
            from _comum.hosts import adiado as _adiado, deposito as _deposito
            return _deposito, _adiado
    raise SystemExit("Defina a variável TCC_DEPOSITO.")

def deposito(*partes):
    return _ligar_tcc()[0](*partes)

def adiado(fabrica):
    return _ligar_tcc()[1](fabrica)

import os

import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(1, str(Path(__file__).resolve().parents[1]))

from grafia import superficie, trata_palavra  # noqa: E402
from protocolo import recusar_acervo_completo  # noqa: E402

RAIZ = adiado(lambda: deposito('m2_vocabulario', 'tokenizer', 'acervo_1024000'))
VOCAB_NOVO = RAIZ / "wordpiece_pje" / "vocab.txt"
IDS_TREINO = RAIZ / "wordpiece_pje" / "ids_treino.json"
URL_STJ = (
    "https://huggingface.co/stjiris/bert-large-portuguese-cased-legal-mlm/resolve/main/vocab.txt"
)
ESPECIAIS = {"[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"}


def ler_pecas(caminho: Path) -> list[str]:
    return [linha.strip() for linha in caminho.read_text(encoding="utf-8").splitlines() if linha.strip()]


def classe_peca(peca: str) -> str:
    if peca in ESPECIAIS or (peca.startswith("[") and peca.endswith("]")):
        return "especial"
    if peca.startswith("##"):
        return "subpalavra"
    if not trata_palavra(peca[2:] if peca.startswith("##") else peca):
        return "simbolo"
    return "termo"


def chave_peca(peca: str) -> str:
    if peca.startswith("##"):
        return "##" + trata_palavra(peca[2:])
    return trata_palavra(peca)


def baixar_vocab_stj(destino: Path) -> None:
    if destino.is_file() and destino.stat().st_size > 0:
        return
    import urllib.request

    destino.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(URL_STJ, destino)


def indice_tratado(pecas: list[str], classe: str) -> set[str]:
    return {chave_peca(peca) for peca in pecas if classe_peca(peca) == classe and chave_peca(peca)}


def calcular_diferenca(vocab_novo: Path, vocab_stj: Path) -> dict:
    pecas_novo = ler_pecas(vocab_novo)
    pecas_stj = ler_pecas(vocab_stj)
    termos_stj = indice_tratado(pecas_stj, "termo")
    sub_stj = indice_tratado(pecas_stj, "subpalavra")
    termos: list[str] = []
    vistos: set[str] = set()
    subpalavras: list[str] = []
    sub_vistos: set[str] = set()
    simbolos = 0
    for peca in pecas_novo:
        tipo = classe_peca(peca)
        chave = chave_peca(peca)
        if tipo == "termo" and chave and chave not in termos_stj and chave not in vistos:
            vistos.add(chave)
            termos.append(chave)
        elif tipo == "subpalavra" and chave and chave not in sub_stj and chave not in sub_vistos:
            sub_vistos.add(chave)
            subpalavras.append(chave)
        elif tipo == "simbolo":
            simbolos += 1
    termos.sort()
    subpalavras.sort()
    return {
        "tratamento": "minuscula_sem_acento",
        "vocab_novo": str(vocab_novo),
        "vocab_stj": str(vocab_stj),
        "pecas_vocab_novo": len(pecas_novo),
        "pecas_stj": len(pecas_stj),
        "termos_novos": len(termos),
        "subpalavras_novas": len(subpalavras),
        "simbolos_no_vocab_novo": simbolos,
        "termos": termos,
        "subpalavras": subpalavras,
    }


def gravar_diferenca(saida: Path, diferenca: dict) -> None:
    saida.mkdir(parents=True, exist_ok=True)
    (saida / "diferenca_vocab.txt").write_text(
        "\n".join(diferenca["termos"]) + ("\n" if diferenca["termos"] else ""),
        encoding="utf-8",
    )
    (saida / "diferenca_vocab.json").write_text(
        json.dumps(diferenca, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def resolver_textos(origem: Path, ids: list[str]) -> list[Path]:
    diretos = [origem / f"{identificador}.txt" for identificador in ids]
    if diretos and diretos[0].is_file():
        faltando = [caminho for caminho in diretos if not caminho.is_file()]
        if not faltando:
            return diretos
    mapa: dict[str, Path] = {}
    for caminho in origem.glob("*.txt"):
        mapa.setdefault(caminho.stem, caminho)
    if len(mapa) < len(ids):
        for filho in origem.iterdir():
            if not filho.is_dir():
                continue
            for caminho in filho.glob("*.txt"):
                mapa.setdefault(caminho.stem, caminho)
    return [mapa[identificador] for identificador in ids if identificador in mapa]


def varrer(origem: Path, ids_caminho: Path, termos: list[str]) -> dict:
    recusar_acervo_completo(origem)
    alvos = set(termos)
    variantes: dict[str, set[str]] = {termo: set() for termo in termos}
    contagem: Counter = Counter()
    documentos = 0
    with ids_caminho.open(encoding="utf-8") as handle:
        ids = json.load(handle)
    textos = resolver_textos(origem, ids)
    if len(textos) != len(ids):
        raise SystemExit(
            f"Os ids apontam {len(ids)} documentos e a origem resolveu {len(textos)}."
        )
    for caminho in textos:
        texto = caminho.read_text(encoding="utf-8", errors="replace")
        documentos += 1
        for token in texto.split():
            for palavra in superficie(token):
                chave = trata_palavra(palavra)
                if chave not in alvos:
                    continue
                variantes[chave].add(palavra)
                contagem[palavra] += 1
        if documentos % 50000 == 0:
            print(json.dumps({"documentos": documentos}, ensure_ascii=False), flush=True)
    ordenadas = {
        termo: sorted(variantes[termo], key=lambda grafia: (-contagem[grafia], grafia))
        for termo in termos
    }
    grafias = [grafia for termo in termos for grafia in ordenadas[termo]]
    return {
        "tratamento": "minuscula_sem_acento",
        "documentos": documentos,
        "termos": len(termos),
        "termos_com_grafia": sum(1 for termo in termos if ordenadas[termo]),
        "termos_ausentes": sum(1 for termo in termos if not ordenadas[termo]),
        "grafias": len(grafias),
        "variantes": ordenadas,
        "contagens": {grafia: contagem[grafia] for grafia in grafias},
    }


def gravar_variantes(saida: Path, resultado: dict) -> None:
    grafias = [grafia for listas in resultado["variantes"].values() for grafia in listas]
    (saida / "vocab_variantes.txt").write_text(
        "\n".join(grafias) + ("\n" if grafias else ""),
        encoding="utf-8",
    )
    (saida / "variantes_vocab.json").write_text(
        json.dumps(resultado, ensure_ascii=False),
        encoding="utf-8",
    )


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Diferença de vocabulário STJ e WordPiece PJe")
    parser.add_argument("--vocab-novo", type=Path, default=VOCAB_NOVO)
    parser.add_argument("--vocab-stj", type=Path, default=RAIZ / "vocab_stj_iris.txt")
    parser.add_argument("--saida", type=Path, default=RAIZ)
    parser.add_argument("--origem", type=Path, default=None)
    parser.add_argument("--ids", type=Path, default=IDS_TREINO)
    parser.add_argument("--varrer", action="store_true")
    args = parser.parse_args()
    baixar_vocab_stj(args.vocab_stj)
    diferenca = calcular_diferenca(args.vocab_novo, args.vocab_stj)
    gravar_diferenca(args.saida, diferenca)
    resumo = {
        "pecas_vocab_novo": diferenca["pecas_vocab_novo"],
        "pecas_stj": diferenca["pecas_stj"],
        "termos_novos": diferenca["termos_novos"],
        "subpalavras_novas": diferenca["subpalavras_novas"],
        "saida": str(args.saida / "diferenca_vocab.json"),
    }
    if args.varrer:
        if args.origem is None:
            raise SystemExit("A varredura precisa de --origem com os textos do recorte.")
        resultado = varrer(args.origem, args.ids, diferenca["termos"])
        gravar_variantes(args.saida, resultado)
        resumo.update(
            {
                "documentos": resultado["documentos"],
                "grafias": resultado["grafias"],
                "termos_ausentes": resultado["termos_ausentes"],
                "vocab_variantes": str(args.saida / "vocab_variantes.txt"),
            }
        )
    print(json.dumps(resumo, ensure_ascii=False))


if __name__ == "__main__":
    main()
