#!/usr/bin/env python3
"""Realinhamento da menção no BIOES de teste.

A cabeça zero-shot emite PESSOA, ORGANIZACAO e os outros tipos LeNER. O
teste traz POLO_ATIVO, ADVOGADO e o restante do papel. O nome não entra
nesta conta.

Uma entidade do ouro acerta quando algum span previsto cobre pelo menos
um caractere dela. Uma entidade do ouro erra quando nenhum span previsto
a toca. O que a cabeça marcou fora do ouro fica em `extras` e não vira
acerto.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path


def _modelo_inferencia():
    caminho = Path(__file__).with_name("02_zeroshot_legal_bert.py")
    spec = importlib.util.spec_from_file_location("zeroshot_legal_bert", caminho)
    if spec is None or spec.loader is None:
        raise SystemExit(f"Não carreguei {caminho}.")
    modulo = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(modulo)
    return modulo


def sobrepoe(esquerda: dict, direita: dict) -> bool:
    return int(esquerda["start"]) < int(direita["end"]) and int(direita["start"]) < int(esquerda["end"])


def encaixe(ouro: list[dict], predito: list[dict]) -> dict:
    acerto = [span for span in ouro if any(sobrepoe(span, outro) for outro in predito)]
    erro = [span for span in ouro if not any(sobrepoe(span, outro) for outro in predito)]
    extras = [span for span in predito if not any(sobrepoe(span, outro) for outro in ouro)]
    return {"acerto": acerto, "erro": erro, "extras": extras}


def _prefixo(tag: str) -> str:
    if tag == "O" or "-" not in tag:
        return "O"
    return tag.split("-", 1)[0]


def _grupos(tags: list) -> list[list[int]]:
    grupos: list[list[int]] = []
    atual: list[int] = []
    for indice, tag in enumerate(tags):
        tag = str(tag)
        if tag == "O" or "-" not in tag:
            if atual:
                grupos.append(atual)
                atual = []
            continue
        prefixo = _prefixo(tag)
        if prefixo == "S":
            if atual:
                grupos.append(atual)
            grupos.append([indice])
            atual = []
        elif prefixo == "B":
            if atual:
                grupos.append(atual)
            atual = [indice]
        elif prefixo in {"I", "E"} and atual:
            atual.append(indice)
            if prefixo == "E":
                grupos.append(atual)
                atual = []
        else:
            if atual:
                grupos.append(atual)
            atual = []
    if atual:
        grupos.append(atual)
    return grupos


def tags_mencao(tags: list, pecas: list[tuple[int, int]], predito: list[dict], so_os_que_encaixam: bool) -> list[str]:
    """Troca o nome por MENCAO na entidade inteira quando a previsão toca algum token.

    `so_os_que_encaixam` deixa O na entidade que a previsão não alcançou.
    """

    saida = ["O"] * len(tags)
    for grupo in _grupos(tags):
        caixa = {"start": pecas[grupo[0]][0], "end": pecas[grupo[-1]][1]}
        if so_os_que_encaixam and not any(sobrepoe(caixa, span) for span in predito):
            continue
        for indice in grupo:
            saida[indice] = f"{_prefixo(str(tags[indice]))}-MENCAO"
    return saida


def _ler_jsonl(caminho: Path) -> list[dict]:
    if not caminho.is_file():
        raise SystemExit(f"Não encontrei {caminho}.")
    linhas = []
    with caminho.open(encoding="utf-8") as handle:
        for numero, bruta in enumerate(handle, start=1):
            bruta = bruta.strip()
            if not bruta:
                continue
            try:
                registro = json.loads(bruta)
            except json.JSONDecodeError as erro:
                raise SystemExit(f"{caminho}:{numero}: JSON inválido.") from erro
            if not isinstance(registro, dict):
                raise SystemExit(f"{caminho}:{numero}: a linha não é um objeto.")
            linhas.append(registro)
    return linhas


def realinhar(entrada: Path, predicoes: Path) -> tuple[dict, list[dict]]:
    inferencia = _modelo_inferencia()
    ouro_por_id = {}
    for registro in _ler_jsonl(entrada):
        tokens = registro.get("tokens")
        tags = registro.get("ner_tags")
        if not isinstance(tokens, list) or not isinstance(tags, list) or len(tokens) != len(tags):
            continue
        ident = str(registro.get("id"))
        texto, pecas = inferencia.intervalos(tokens)
        _, spans, _quebras = inferencia.texto_e_spans(tokens, tags)
        ouro_por_id[ident] = {"tokens": tokens, "tags": [str(tag) for tag in tags], "pecas": pecas, "spans": spans, "texto": texto}

    previstos = {}
    for registro in _ler_jsonl(predicoes):
        ident = str(registro.get("id"))
        previstos[ident] = registro.get("spans_pred") or []

    documentos = 0
    acerto = erro = extras = 0
    saidas = []
    for ident, ouro in ouro_por_id.items():
        if ident not in previstos:
            continue
        predito = previstos[ident]
        conta = encaixe(ouro["spans"], predito)
        documentos += 1
        acerto += len(conta["acerto"])
        erro += len(conta["erro"])
        extras += len(conta["extras"])
        saidas.append(
            {
                "id": ident,
                "tokens": ouro["tokens"],
                "ner_tags": ouro["tags"],
                "ner_tags_mencao": tags_mencao(ouro["tags"], ouro["pecas"], predito, False),
                "ner_tags_realinhadas": tags_mencao(ouro["tags"], ouro["pecas"], predito, True),
                "acerto": len(conta["acerto"]),
                "erro": len(conta["erro"]),
                "extras": len(conta["extras"]),
            }
        )
    ouro_total = acerto + erro
    relatorio = {
        "documentos": documentos,
        "ouro": ouro_total,
        "acerto": acerto,
        "erro": erro,
        "extras": extras,
        "recall_encaixe": (acerto / ouro_total) if ouro_total else 0.0,
        "documentos_sem_predicao": len(ouro_por_id) - documentos,
    }
    return relatorio, saidas


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Realinha a menção do zero-shot no BIOES de teste")
    parser.add_argument("--entrada", type=Path, required=True)
    parser.add_argument("--predicoes", type=Path, required=True)
    parser.add_argument("--saida", type=Path, required=True)
    args = parser.parse_args()
    relatorio, linhas = realinhar(args.entrada, args.predicoes)
    try:
        args.saida.mkdir(parents=True, exist_ok=True)
    except OSError as erro:
        raise SystemExit(f"Não criei {args.saida}: {erro}") from erro
    destino_json = args.saida / "realinhamento.json"
    destino_jsonl = args.saida / "realinhado.jsonl"
    destino_json.write_text(json.dumps(relatorio, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with destino_jsonl.open("w", encoding="utf-8") as handle:
        for linha in linhas:
            handle.write(json.dumps(linha, ensure_ascii=False) + "\n")
    print(json.dumps(relatorio, ensure_ascii=False, indent=2))
    print(destino_json)
    print(destino_jsonl)


if __name__ == "__main__":
    main()
