#!/usr/bin/env python3
"""Monta o dataset de NER a partir dos JSONL de spans.

Entrada esperada (uma linha por documento):
    id, processo, tipo_documento, text, spans[{start,end,label,text,tipo_origem}]

Saída, um JSONL por split, com o texto já na janela cabeça+cauda e os spans
recalculados nesse texto. Spans que caem no miolo omitido ficam em
`spans_fora` para auditoria. O split herdado é mantido. Processos que aparecem
em mais de um split são listados em `vazamentos_processo.json`.

No servidor de treino:
    python scripts_experimentos/ner/01_montar_dataset_ner.py \\
        --train "$TCC_ACERVO/ner/span/base_train.jsonl" \\
        --validation "$TCC_ACERVO/ner/span/base_validation.jsonl" \\
        --test "$TCC_ACERVO/ner/span/base_test.jsonl" \\
        --saida "$TCC_DEPOSITO/<fase>/<experimento>/ner"
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))

from _comum.hosts import deposito_workspace  # noqa: E402
from _comum.janelas import spans_integros, vistas_separadas  # noqa: E402
from _comum.jsonl_io import ler_jsonl  # noqa: E402
from _comum.tipo_documento import familia, tipo_canonico  # noqa: E402


def converter(registro: dict, split: str, head: int, tail: int, stats: Counter) -> list[dict]:
    texto = registro.get("text") or ""
    if len(texto.split()) < 10:
        stats["descartados_curtos"] += 1
        return []
    bons, falhas = spans_integros(texto, registro.get("spans") or [])
    stats["spans_invalidos"] += falhas
    if not bons:
        stats["descartados_sem_span"] += 1
        return []
    ident = registro.get("id") or ""
    tipo = tipo_canonico(ident)
    stats["docs"] += 1
    saidas = []
    for modo, texto_vista, dentro, fora in vistas_separadas(texto, bons, head=head, tail=tail):
        stats[f"vista_{modo}"] += 1
        for span in dentro:
            stats[f"label_{span['label']}"] += 1
        for span in fora:
            if modo == "cabeca":
                stats[f"fora_da_cabeca_{span['label']}"] += 1
        saidas.append(
            {
                "id": ident,
                "processo": registro.get("processo") or "",
                "split": split,
                "tipo_canonico": tipo,
                "familia": familia(tipo),
                "tipo_original": registro.get("tipo_documento") or "",
                "n_chars_original": len(texto),
                "n_palavras": len(texto.split()),
                "vista": modo,
                "texto": texto_vista,
                "spans": dentro,
                "spans_fora": [{"label": span["label"], "text": span["text"]} for span in fora],
            }
        )
    return saidas


def gravar_split(origem: Path, split: str, destino: Path, head: int, tail: int, limite: int, stats: Counter, processos: dict[str, set[str]]) -> None:
    destino.parent.mkdir(parents=True, exist_ok=True)
    escritos = 0
    with destino.open("w", encoding="utf-8") as saida:
        for registro in ler_jsonl(origem):
            if limite and escritos >= limite:
                break
            convertidos = converter(registro, split, head, tail, stats)
            if not convertidos:
                continue
            processo = convertidos[0]["processo"]
            if processo:
                processos.setdefault(processo, set()).add(split)
            for convertido in convertidos:
                saida.write(json.dumps(convertido, ensure_ascii=False) + "\n")
                escritos += 1
    stats[f"linhas_{split}"] = escritos


def main() -> None:
    parser = argparse.ArgumentParser(description="Monta dataset NER em janela cabeça+cauda")
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument("--test", type=Path, required=True)
    parser.add_argument("--saida", type=Path, default=None, help="Padrão: $TCC_DEPOSITO/<fase>/<experimento>/ner")
    parser.add_argument("--head-chars", type=int, default=1800)
    parser.add_argument("--tail-chars", type=int, default=1600)
    parser.add_argument("--limite", type=int, default=0, help="Máximo de documentos por split. 0 lê o arquivo todo.")
    args = parser.parse_args()
    if args.saida is None:
        args.saida = deposito_workspace(Path(__file__), "ner")

    stats: Counter = Counter()
    processos: dict[str, set[str]] = {}
    pares = (
        (args.train, "train"),
        (args.validation, "validation"),
        (args.test, "test"),
    )
    for origem, split in pares:
        gravar_split(
            origem,
            split,
            args.saida / f"{split}.jsonl",
            args.head_chars,
            args.tail_chars,
            args.limite,
            stats,
            processos,
        )

    vazamentos = {processo: sorted(splits) for processo, splits in processos.items() if len(splits) > 1}
    manifesto = {
        "fonte": {split: str(origem) for origem, split in pares},
        "saida": str(args.saida),
        "head_chars": args.head_chars,
        "tail_chars": args.tail_chars,
        "limite": args.limite,
        "contagens": dict(stats),
        "processos_em_mais_de_um_split": len(vazamentos),
    }
    args.saida.mkdir(parents=True, exist_ok=True)
    (args.saida / "manifesto.json").write_text(json.dumps(manifesto, ensure_ascii=False, indent=2), encoding="utf-8")
    (args.saida / "vazamentos_processo.json").write_text(
        json.dumps(vazamentos, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(manifesto, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
