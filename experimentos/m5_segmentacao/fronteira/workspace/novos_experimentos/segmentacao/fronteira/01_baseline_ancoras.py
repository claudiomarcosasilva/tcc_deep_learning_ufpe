#!/usr/bin/env python3
"""SEG-01. Piso sem treino: fronteira por âncora de linha.

Cabeçalho vai até a primeira linha que abre o corpo (Vistos, RELATÓRIO,
Trata-se, Cuida-se). Assinatura começa na última linha que declara assinatura
eletrônica ou o cargo do magistrado. Sem essas âncoras, o ponto marca
`regra=fallback` e não conta o documento como acerto de fronteira.

O Sentence-BERT já separou layout (k-NN 0,8912) e não delimitou a fronteira.
Este piso é a régua do SEG-02, não um zero-shot de encoder.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(1, str(Path(__file__).resolve().parents[2] / "base_comum"))

from metricas import f1_spans  # noqa: E402
from protocolo import gravar  # noqa: E402

PONTO = {
    "id": "SEG-01",
    "nome": "Piso por âncoras",
    "grupo": "segmentacao",
    "hipotese": "A fronteira de linha é o piso. O encoder do SEG-02 tem de superar o F1 de span e o acerto a 80 caracteres.",
}
ABERTURA = ("Vistos", "VISTOS", "RELATÓRIO", "Relatório", "Trata-se", "Cuida-se")
ASSINATURA = (
    "Documento assinado eletronicamente",
    "Assinado eletronicamente",
    "Juiz Federal",
    "Juíza Federal",
    "Desembargador",
    "Desembargadora",
)
TOLERANCIA = 80


def _offsets_de_linhas(texto: str) -> list[tuple[int, str]]:
    cursor = 0
    linhas = []
    for bruta in texto.splitlines(keepends=True):
        linhas.append((cursor, bruta.strip()))
        cursor += len(bruta)
    return linhas


def prever(texto: str) -> tuple[list[dict], str]:
    linhas = _offsets_de_linhas(texto)
    corpo = None
    for inicio, puro in linhas:
        if any(puro.startswith(marca) for marca in ABERTURA):
            corpo = inicio
            break
    assinatura = None
    for inicio, puro in linhas:
        if any(marca in puro for marca in ASSINATURA):
            assinatura = inicio
    if corpo is None or assinatura is None or assinatura <= corpo:
        return [], "fallback"
    spans = [
        {"start": 0, "end": corpo, "label": "CABECALHO"},
        {"start": corpo, "end": assinatura, "label": "CORPO"},
        {"start": assinatura, "end": len(texto), "label": "ASSINATURA"},
    ]
    return spans, "ancora"


def _inicio(spans: list[dict], rotulo: str) -> int | None:
    for span in spans:
        if span["label"] == rotulo:
            return int(span["start"])
    return None


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="SEG-01 piso de âncoras")
    parser.add_argument("--entrada", type=Path, required=True, help="JSONL com texto e spans de seção.")
    parser.add_argument("--saida", type=Path, required=True)
    parser.add_argument("--limite", type=int, default=0)
    args = parser.parse_args()
    acertos = {"CORPO": 0, "ASSINATURA": 0}
    avaliados = {"CORPO": 0, "ASSINATURA": 0}
    regras = {"ancora": 0, "fallback": 0}
    micro_ouro: list[dict] = []
    micro_pred: list[dict] = []
    args.saida.mkdir(parents=True, exist_ok=True)
    destino = args.saida / "predicoes.jsonl"
    documentos = 0
    with args.entrada.open(encoding="utf-8") as origem, destino.open("w", encoding="utf-8") as saida:
        for linha in origem:
            linha = linha.strip()
            if not linha:
                continue
            registro = json.loads(linha)
            texto = registro.get("texto") or ""
            ouro = registro.get("spans") or []
            predito, regra = prever(texto)
            regras[regra] += 1
            if regra == "ancora":
                for rotulo in ("CORPO", "ASSINATURA"):
                    ouro_i = _inicio(ouro, rotulo)
                    pred_i = _inicio(predito, rotulo)
                    if ouro_i is None or pred_i is None:
                        continue
                    avaliados[rotulo] += 1
                    if abs(ouro_i - pred_i) <= TOLERANCIA:
                        acertos[rotulo] += 1
                micro_ouro.extend(ouro)
                micro_pred.extend(predito)
            saida.write(
                json.dumps(
                    {"id": registro.get("id"), "vista": registro.get("vista"), "regra": regra, "spans": ouro, "spans_pred": predito},
                    ensure_ascii=False,
                )
                + "\n"
            )
            documentos += 1
            if args.limite and documentos >= args.limite:
                break
    fronteira = {}
    for rotulo in ("CORPO", "ASSINATURA"):
        base = avaliados[rotulo]
        fronteira[rotulo] = {"acertos": acertos[rotulo], "avaliados": base, "taxa": (acertos[rotulo] / base) if base else 0.0}
    relatorio = {
        "documentos": documentos,
        "regras": regras,
        "fronteira_80_caracteres": fronteira,
        "f1_span_nas_ancoras": f1_spans(micro_ouro, micro_pred),
    }
    (args.saida / "metricas.json").write_text(json.dumps(relatorio, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    gravar(
        args.saida,
        dict(
            PONTO,
            documentos=documentos,
            fase="resultado",
            metricas={
                "taxa_fronteira_corpo": fronteira["CORPO"]["taxa"],
                "taxa_fronteira_assinatura": fronteira["ASSINATURA"]["taxa"],
                "documentos": documentos,
            },
        ),
    )
    print(json.dumps(relatorio, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
