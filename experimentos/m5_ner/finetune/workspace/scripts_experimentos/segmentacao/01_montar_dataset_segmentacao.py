#!/usr/bin/env python3
"""Monta exemplos de segmentação a partir de `segmentados/json`.

Cada JSON de origem traz `secoes` (cabeçalho, corpo, assinatura) e `spans`
com offsets. O exemplo de treino guarda o texto em que as duas fronteiras
aparecem: cabeçalho completo, início e fim do corpo, assinatura completa.
Os rótulos são spans de seção nesse texto, no mesmo esquema do NER.

Listar `segmentados/json` no acervo completo (1.041.566 arquivos) é trabalho
do servidor de treino. Nesta máquina de preparação, use a mini ou `--limite`.

    python scripts_experimentos/segmentacao/01_montar_dataset_segmentacao.py \\
        --origem "$TCC_ACERVO/segmentados/json" \\
        --saida "$TCC_DEPOSITO/<fase>/<experimento>"
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))

from _comum.hosts import acervo, deposito_workspace  # noqa: E402
from _comum.splits import split_por_processo  # noqa: E402
from _comum.tipo_documento import familia, tipo_canonico  # noqa: E402

HEAD = 1800
TAIL = 1400


def _linha_util(texto: str, ultima: bool) -> str:
    linhas = [linha.strip() for linha in texto.splitlines() if linha.strip()]
    if not linhas:
        return ""
    return linhas[-1] if ultima else linhas[0]


def _reconstruir(secoes: dict, spans_origem: dict) -> str | None:
    cabecalho = secoes.get("cabecalho") or ""
    corpo = secoes.get("corpo") or ""
    assinatura = secoes.get("assinatura_rodape") or ""
    if not cabecalho or not corpo or not assinatura:
        return None
    texto = cabecalho + "\n" + corpo + "\n" + assinatura

    def alinhado(chave: str, secao: str) -> bool:
        bloco = spans_origem.get(chave) or {}
        inicio = bloco.get("start")
        if inicio is None:
            return False
        return texto[int(inicio) : int(inicio) + len(secao)] == secao

    if not (alinhado("cabecalho", cabecalho) and alinhado("corpo", corpo) and alinhado("assinatura_rodape", assinatura)):
        return None
    return texto


def _spans_secao(spans_origem: dict) -> list[dict]:
    mapa = (
        ("cabecalho", "CABECALHO"),
        ("corpo", "CORPO"),
        ("assinatura_rodape", "ASSINATURA"),
    )
    spans = []
    for chave, rotulo in mapa:
        bloco = spans_origem.get(chave) or {}
        if "start" not in bloco or "end" not in bloco:
            return []
        spans.append({"start": int(bloco["start"]), "end": int(bloco["end"]), "label": rotulo, "text": rotulo})
    return spans


def _recortar(texto: str, spans: list[dict], inicio: int, fim: int) -> tuple[str, list[dict]]:
    trecho = texto[inicio:fim]
    dentro = []
    for span in spans:
        a = max(span["start"], inicio)
        b = min(span["end"], fim)
        if b <= a:
            continue
        dentro.append({"start": a - inicio, "end": b - inicio, "label": span["label"], "text": span["label"]})
    return trecho, dentro


def exemplos_de_json(caminho: Path) -> list[dict]:
    objeto = json.loads(caminho.read_text(encoding="utf-8"))
    secoes = objeto.get("secoes") or {}
    texto = _reconstruir(secoes, objeto.get("spans") or {})
    if texto is None:
        return []
    spans = _spans_secao(objeto.get("spans") or {})
    if not spans:
        return []
    ident = objeto.get("id") or caminho.stem
    tipo = tipo_canonico(ident)
    cabecalho = secoes.get("cabecalho") or ""
    corpo = secoes.get("corpo") or ""
    assinatura = secoes.get("assinatura_rodape") or ""
    base = {
        "id": ident,
        "tipo_canonico": tipo,
        "familia": familia(tipo),
        "tipo_no_json": objeto.get("tipo_documento") or "",
        "ancoras": {
            "fim_cabecalho": _linha_util(cabecalho, ultima=True),
            "inicio_corpo": _linha_util(corpo, ultima=False),
            "inicio_assinatura": _linha_util(assinatura, ultima=False),
        },
        "n_chars": len(texto),
    }
    if len(texto) <= HEAD + TAIL:
        recortes = [("integral", 0, len(texto))]
    else:
        recortes = [("cabeca", 0, HEAD), ("cauda", len(texto) - TAIL, len(texto))]
    saidas = []
    for vista, inicio, fim in recortes:
        trecho, spans_vista = _recortar(texto, spans, inicio, fim)
        if len(spans_vista) < 1:
            continue
        item = dict(base)
        item["vista"] = vista
        item["texto"] = trecho
        item["spans"] = spans_vista
        saidas.append(item)
    return saidas


def main() -> None:
    parser = argparse.ArgumentParser(description="Monta dataset de segmentação por fronteiras")
    parser.add_argument("--origem", type=Path, default=None, help="Padrão: $TCC_ACERVO/segmentados/json")
    parser.add_argument("--saida", type=Path, default=None, help="Padrão: $TCC_DEPOSITO/<fase>/<experimento>")
    parser.add_argument("--limite", type=int, default=0)
    args = parser.parse_args()
    if args.origem is None:
        args.origem = acervo("segmentados", "json")
    if args.saida is None:
        args.saida = deposito_workspace(Path(__file__))

    arquivos = sorted(args.origem.glob("*.json"))
    if args.limite:
        arquivos = arquivos[: args.limite]
    handles = {}
    stats: Counter = Counter()
    tipos: Counter = Counter()
    try:
        args.saida.mkdir(parents=True, exist_ok=True)
        for nome in ("train", "validation", "test"):
            handles[nome] = (args.saida / f"{nome}.jsonl").open("w", encoding="utf-8")
        for caminho in arquivos:
            exemplos = exemplos_de_json(caminho)
            if not exemplos:
                stats["sem_tres_secoes"] += 1
                continue
            split = split_por_processo(exemplos[0]["id"])
            for exemplo in exemplos:
                handles[split].write(json.dumps(exemplo, ensure_ascii=False) + "\n")
                stats[split] += 1
                stats[exemplo["vista"]] += 1
            tipos[exemplos[0]["tipo_canonico"]] += 1
    finally:
        for handle in handles.values():
            handle.close()

    manifesto = {"origem": str(args.origem), "contagens": dict(stats), "tipos": dict(tipos)}
    (args.saida / "manifesto.json").write_text(json.dumps(manifesto, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(manifesto, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
