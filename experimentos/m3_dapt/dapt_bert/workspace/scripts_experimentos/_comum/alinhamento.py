"""Converte spans de caractere em rótulos BIO por offset de subword."""

from __future__ import annotations


def rotulos_bio(offsets: list[tuple[int, int]], spans: list[dict], label2id: dict[str, int]) -> list[int]:
    rotulos: list[int] = []
    for inicio, fim in offsets:
        if inicio == fim:
            rotulos.append(-100)
            continue
        escolhido: str | None = "O"
        for span in spans:
            a = int(span["start"])
            b = int(span["end"])
            if fim <= a or inicio >= b:
                continue
            if inicio >= a and fim <= b:
                escolhido = ("B-" if inicio == a else "I-") + span["label"]
            else:
                escolhido = None
            break
        if escolhido is None:
            rotulos.append(-100)
        else:
            rotulos.append(label2id[escolhido])
    return rotulos


def vocabulario_de_spans(registros: list[dict]) -> dict[str, int]:
    rotulos = {"O"}
    for registro in registros:
        for span in registro.get("spans") or []:
            rotulos.add("B-" + span["label"])
            rotulos.add("I-" + span["label"])
    ordenados = ["O"] + sorted(rotulo for rotulo in rotulos if rotulo != "O")
    return {rotulo: indice for indice, rotulo in enumerate(ordenados)}
