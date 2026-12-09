#!/usr/bin/env python3
"""NER-01. Zero-shot do LeNER-large contra os spans do PJe.

O segundo relatório IEEE já mediu, em outro recorte, recall de menção com
sobreposição 0,8398, recall com tipo 0,7057 e F1 de papel processual igual
a zero. Este ponto repete a conta no JSONL em que o offset bate com o campo
`texto`. A cabeça do LeNER (pessoa, jurisprudência, legislação) não é a dos
papéis do PJe, então o F1 de rótulo deve continuar perto de zero. A menção
sobreposta é o outro número.

Inferência. Não ajusta peso.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(1, str(Path(__file__).resolve().parents[2] / "base_comum"))

from metricas import agregar_por_rotulo, f1_spans, recall_mencao  # noqa: E402
from protocolo import gravar  # noqa: E402

PONTO = {
    "id": "NER-01",
    "nome": "Zero-shot LeNER-large",
    "grupo": "ner",
    "hipotese": (
        "O LeNER-large recupera menção e erra o papel. O fine-tuning troca a cabeça; "
        "este ponto é o controle sem essa troca."
    ),
    "modelo": "pierreguillou/ner-bert-large-cased-pt-lenerbr",
    "max_length": 512,
    "stride": 64,
}


def _texto(registro: dict) -> str:
    valor = registro.get("texto") or registro.get("text") or ""
    return valor if isinstance(valor, str) else ""


def _spans(registro: dict) -> list[dict]:
    bruto = registro.get("spans")
    if bruto is None:
        bruto = registro.get("entidades") or []
    spans = []
    for span in bruto:
        rotulo = span.get("label") or span.get("tipo") or span.get("type")
        if rotulo is None or "start" not in span or "end" not in span:
            continue
        spans.append({"start": int(span["start"]), "end": int(span["end"]), "label": str(rotulo)})
    return spans


def spans_de_bio(offsets, indices, id2label: dict) -> list[dict]:
    spans: list[dict] = []
    atual: dict | None = None
    for (inicio, fim), indice in zip(offsets, indices):
        inicio, fim = int(inicio), int(fim)
        if inicio == fim:
            continue
        nome = str(id2label.get(int(indice), "O"))
        if nome.startswith("B-"):
            if atual:
                spans.append(atual)
            atual = {"start": inicio, "end": fim, "label": nome[2:]}
        elif nome.startswith("I-") and atual and nome[2:] == atual["label"]:
            atual["end"] = fim
        else:
            if atual:
                spans.append(atual)
            atual = None
    if atual:
        spans.append(atual)
    return spans


def prever(modelo, tokenizer, texto: str, max_length: int, stride: int) -> list[dict]:
    import torch

    cod = tokenizer(
        texto,
        return_offsets_mapping=True,
        return_overflowing_tokens=True,
        truncation=True,
        padding="max_length",
        max_length=max_length,
        stride=stride,
        return_tensors="pt",
    )
    offsets = cod.pop("offset_mapping")
    cod.pop("overflow_to_sample_mapping", None)
    cod = {chave: valor.to(modelo.device) for chave, valor in cod.items()}
    with torch.no_grad():
        logits = modelo(**cod).logits
    indices = logits.argmax(dim=-1).cpu()
    id2label = {int(k): v for k, v in modelo.config.id2label.items()}
    vistos = set()
    spans = []
    for janela in range(indices.shape[0]):
        for span in spans_de_bio(offsets[janela].tolist(), indices[janela].tolist(), id2label):
            chave = (span["start"], span["end"], span["label"])
            if chave in vistos:
                continue
            vistos.add(chave)
            spans.append(span)
    return spans


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="NER-01 zero-shot LeNER-large")
    parser.add_argument("--entrada", type=Path, required=True)
    parser.add_argument("--saida", type=Path, required=True)
    parser.add_argument("--limite", type=int, default=32)
    parser.add_argument("--modelo", default=PONTO["modelo"])
    parser.add_argument("--executar", action="store_true")
    args = parser.parse_args()
    registro = dict(PONTO)
    registro.update({"entrada": str(args.entrada), "limite": args.limite, "modelo": args.modelo})
    gravar(args.saida, registro)
    if not args.executar:
        print("Protocolo gravado. A inferência roda com --executar, de preferência na 5060 Ti.")
        return
    try:
        import torch
        from transformers import AutoModelForTokenClassification, AutoTokenizer
    except ImportError:
        raise SystemExit("Precisa de torch e transformers. No Demiurgo o interpretador do sistema não tem essa pilha.")
    if not torch.cuda.is_available() and args.limite == 0:
        raise SystemExit("Sem CUDA, mantenha um --limite. A validação inteira não roda em CPU.")

    tokenizer = AutoTokenizer.from_pretrained(args.modelo, use_fast=True)
    modelo = AutoModelForTokenClassification.from_pretrained(args.modelo)
    modelo.eval()
    if torch.cuda.is_available():
        modelo.to("cuda")

    pares = []
    acerto_ouro = acerto_pred = total_ouro = total_pred = 0
    rotulos_previstos: dict[str, int] = {}
    args.saida.mkdir(parents=True, exist_ok=True)
    destino = args.saida / "predicoes.jsonl"
    with args.entrada.open(encoding="utf-8") as origem, destino.open("w", encoding="utf-8") as saida:
        for linha in origem:
            linha = linha.strip()
            if not linha:
                continue
            registro_in = json.loads(linha)
            texto = _texto(registro_in)
            if not texto:
                continue
            ouro = _spans(registro_in)
            predito = prever(modelo, tokenizer, texto, PONTO["max_length"], PONTO["stride"])
            for span in predito:
                rotulos_previstos[span["label"]] = rotulos_previstos.get(span["label"], 0) + 1
            pares.append((ouro, predito))
            mencao = recall_mencao(ouro, predito)
            acerto_ouro += mencao["acerto_ouro"]
            acerto_pred += mencao["acerto_pred"]
            total_ouro += mencao["ouro"]
            total_pred += mencao["pred"]
            saida.write(
                json.dumps(
                    {"id": registro_in.get("id"), "vista": registro_in.get("vista"), "spans": ouro, "spans_pred": predito},
                    ensure_ascii=False,
                )
                + "\n"
            )
            if args.limite and len(pares) >= args.limite:
                break

    precisao = acerto_pred / total_pred if total_pred else 0.0
    recall = acerto_ouro / total_ouro if total_ouro else 0.0
    f1_men = (2 * precisao * recall / (precisao + recall)) if precisao + recall else 0.0
    relatorio = {
        "documentos": len(pares),
        "mencao": {"precisao": precisao, "recall": recall, "f1": f1_men, "ouro": total_ouro, "pred": total_pred},
        "papel": agregar_por_rotulo(pares),
        "rotulos_previstos": rotulos_previstos,
        "f1_exato_micro": f1_spans(
            [span for ouro, _ in pares for span in ouro],
            [span for _, predito in pares for span in predito],
        ),
    }
    (args.saida / "metricas.json").write_text(json.dumps(relatorio, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    registro["fase"] = "resultado"
    registro["metricas"] = {
        "documentos": len(pares),
        "recall_mencao": recall,
        "f1_papel": relatorio["papel"]["micro_todos"]["f1"],
    }
    gravar(args.saida, registro)
    print(json.dumps({"documentos": len(pares), "recall_mencao": recall, "f1_papel": relatorio["papel"]["micro_todos"]["f1"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
