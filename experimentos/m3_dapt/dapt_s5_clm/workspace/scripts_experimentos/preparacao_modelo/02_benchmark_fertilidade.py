#!/usr/bin/env python3
"""Compara fertilidade (tokens por palavra) de tokenizers já baixados.

Roda no servidor de treino, onde `transformers` está instalado. Não baixa
modelo novo se `--local` apontar para um diretório com `tokenizer.json` ou
`vocab.txt`. Sem a biblioteca, encerra com instrução em vez de simular número.

    python scripts_experimentos/preparacao_modelo/02_benchmark_fertilidade.py \\
        --textos /datasets/dados_experimentos_mini/textos_limpos_total \\
        --tokenizer neuralmind/bert-base-portuguese-cased \\
        --tokenizer stjiris/bert-large-portuguese-cased-legal-mlm \\
        --saida /srv/refator/trabalho_tcc_deep/resumo_experimentos/base_comum/tokenizer
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def _carregar(nome: str):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(nome, use_fast=True)


def fertilidade(tokenizer, texto: str) -> tuple[int, int]:
    palavras = [pedaço for pedaço in texto.split() if pedaço]
    if not palavras:
        return 0, 0
    ids = tokenizer(texto, add_special_tokens=False, truncation=False)["input_ids"]
    return len(palavras), len(ids)


def main() -> None:
    parser = argparse.ArgumentParser(description="Mede tokens por palavra em tokenizers existentes")
    parser.add_argument("--textos", type=Path, required=True)
    parser.add_argument("--tokenizer", action="append", required=True)
    parser.add_argument("--saida", type=Path, required=True)
    parser.add_argument("--limite", type=int, default=48)
    args = parser.parse_args()

    try:
        tokenizers = {nome: _carregar(nome) for nome in args.tokenizer}
    except ImportError:
        raise SystemExit(
            "transformers não está instalado neste interpretador. "
            "Rode este benchmark no servidor de treino (192.168.15.15)."
        )

    arquivos = sorted(args.textos.glob("*.txt"))[: args.limite]
    totais = {nome: {"palavras": 0, "tokens": 0, "docs": 0} for nome in tokenizers}
    for caminho in arquivos:
        texto = caminho.read_text(encoding="utf-8", errors="replace")
        for nome, tokenizer in tokenizers.items():
            palavras, tokens = fertilidade(tokenizer, texto)
            totais[nome]["palavras"] += palavras
            totais[nome]["tokens"] += tokens
            totais[nome]["docs"] += 1

    for nome, acumulado in totais.items():
        palavras = acumulado["palavras"]
        acumulado["tokens_por_palavra"] = round(acumulado["tokens"] / palavras, 4) if palavras else None

    args.saida.mkdir(parents=True, exist_ok=True)
    destino = args.saida / "fertilidade.json"
    destino.write_text(json.dumps(totais, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(totais, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
