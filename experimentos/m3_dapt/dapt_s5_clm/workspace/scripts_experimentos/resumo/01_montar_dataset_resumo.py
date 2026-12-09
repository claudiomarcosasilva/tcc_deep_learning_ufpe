#!/usr/bin/env python3
"""Monta pares corpo → resumo prata a partir dos textos delimitados.

Há dois alvos que já estão escritos na própria peça:

- bloco `EMENTA` de acórdão
- bloco `Tópico síntese do julgado` de sentença

O texto de entrada é só o `[CORPO]`, sem cabeçalho e sem carimbo. Documentos
sem um desses blocos ficam de fora. A avaliação contra esse alvo é prata:
mede se o modelo recupera a ementa ou a síntese já redigida no processo.

    python scripts_experimentos/resumo/01_montar_dataset_resumo.py \\
        --origem /datasets/dados_experimentos/segmentados/delimitado \\
        --saida /datasets_experimentos/entrada_ner/datasets_modelos/resumo
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import unicodedata
from collections import Counter
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))

from _comum.splits import split_por_processo  # noqa: E402
from _comum.tipo_documento import familia, tipo_canonico  # noqa: E402

_TITULO = re.compile(r"(?m)^[A-ZÁÉÍÓÚÂÊÔÃÕÇ0-9][A-ZÁÉÍÓÚÂÊÔÃÕÇ0-9 \-]{6,}$")


def _sem_acento(texto: str) -> str:
    base = unicodedata.normalize("NFKD", texto)
    return "".join(ch for ch in base if not unicodedata.combining(ch))


def _bloco(texto: str, nome: str) -> str | None:
    inicio = texto.find(f"[{nome}]")
    fim = texto.find(f"[/{nome}]")
    if inicio < 0 or fim < 0 or fim <= inicio:
        return None
    return texto[inicio + len(nome) + 2 : fim].strip()


def _so_letras(linha: str) -> str:
    return "".join(ch for ch in _sem_acento(linha).upper() if ch.isalpha())


def _extrair_ementa(corpo: str) -> str | None:
    linhas = corpo.splitlines()
    for indice, linha in enumerate(linhas):
        compacto = _so_letras(linha)
        if compacto != "EMENTA":
            continue
        resto = "\n".join(linhas[indice + 1 :])
        corte = _TITULO.search(resto)
        trecho = resto[: corte.start()] if corte else resto
        trecho = trecho.strip()
        if 40 <= len(trecho) <= 2500:
            return trecho
    return None


def _extrair_sintese(corpo: str) -> str | None:
    linhas = corpo.splitlines()
    for indice, linha in enumerate(linhas):
        if "TOPICOSINTESEDOJULGADO" not in _so_letras(linha):
            continue
        trecho = "\n".join(linhas[indice:]).strip()
        if len(trecho) >= 40:
            return trecho[:2500]
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description="Monta dataset de resumo a partir de ementa e síntese")
    parser.add_argument("--origem", type=Path, required=True)
    parser.add_argument("--saida", type=Path, required=True)
    parser.add_argument("--limite", type=int, default=0)
    args = parser.parse_args()

    arquivos = sorted(args.origem.glob("*.txt"))
    if args.limite:
        arquivos = arquivos[: args.limite]

    args.saida.mkdir(parents=True, exist_ok=True)
    handles = {nome: (args.saida / f"{nome}.jsonl").open("w", encoding="utf-8") for nome in ("train", "validation", "test")}
    stats: Counter = Counter()
    try:
        for caminho in arquivos:
            texto = caminho.read_text(encoding="utf-8", errors="replace")
            corpo = _bloco(texto, "CORPO")
            if not corpo:
                stats["sem_marcacao"] += 1
                continue
            if len(corpo) < 200:
                stats["corpo_curto"] += 1
                continue
            resumo = _extrair_ementa(corpo)
            fonte = "ementa"
            if resumo is None:
                resumo = _extrair_sintese(corpo)
                fonte = "topico_sintese"
            if resumo is None:
                stats["sem_alvo"] += 1
                continue
            ident = caminho.stem
            tipo = tipo_canonico(ident)
            split = split_por_processo(ident)
            registro = {
                "id": ident,
                "split": split,
                "tipo_canonico": tipo,
                "familia": familia(tipo),
                "fonte_resumo": fonte,
                "texto": corpo[:12000],
                "resumo": resumo,
            }
            handles[split].write(json.dumps(registro, ensure_ascii=False) + "\n")
            stats[split] += 1
            stats[fonte] += 1
    finally:
        for handle in handles.values():
            handle.close()

    manifesto = {"origem": str(args.origem), "contagens": dict(stats)}
    (args.saida / "manifesto.json").write_text(json.dumps(manifesto, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(manifesto, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
