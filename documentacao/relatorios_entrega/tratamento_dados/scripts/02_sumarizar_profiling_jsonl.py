#!/usr/bin/env python3
"""Conta faixas do profiling_corpus.jsonl de cada massa.

O arquivo grande roda no Neuron. No Demiurgo a varredura integral é recusada.
Sonda: --limite 20000. A saída é um JSON de contagens, não o jsonl.

Variáveis discretas: tipo_documento, classe_densidade, faixa_curriculum,
elegivel_so_corpo, spillover_mlm_menor_3pct, bucket_mlm_64.

Variáveis contínuas, em faixas fixas de 0,1: temperatura_documento,
score_dificuldade, percentil_dificuldade_global, peso_intra.
tokens_estimados entra em degraus de 128 até 2048 e um resto.
"""

from __future__ import annotations

import argparse
import json
import socket
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
RAIZ = REPO / "resumo_experimentos/base_comum/adaptacao/corpus_dapt"
SAIDA_DIR = Path(__file__).resolve().parents[1] / "sumarios"

MASSAS = (
    "corpus_1042000",
    "corpus_total",
    "corpus_deduplicado",
    "corpus_150000",
    "corpus_50000",
    "corpus_25000",
)

CONTINUAS = (
    "temperatura_documento",
    "score_dificuldade",
    "percentil_dificuldade_global",
    "peso_intra",
)


def em_demiurgo() -> bool:
    return "demiurgo" in socket.gethostname().lower()


def faixa_decimal(valor: float) -> str:
    if valor < 0:
        return "abaixo_0"
    if valor >= 1:
        return "1_ou_mais"
    inicio = int(valor * 10) / 10
    fim = inicio + 0.1
    return f"{inicio:.1f}_{fim:.1f}"


def faixa_tokens(valor: float) -> str:
    if valor < 0:
        return "invalido"
    degrau = int(valor // 128) * 128
    if degrau >= 2048:
        return "02048_mais"
    return f"{degrau:05d}_{degrau + 128:05d}"


def contar(caminho: Path, limite: int) -> dict:
    discretas = {
        "tipo_documento": Counter(),
        "classe_densidade": Counter(),
        "faixa_curriculum": Counter(),
        "elegivel_so_corpo": Counter(),
        "spillover_mlm_menor_3pct": Counter(),
        "bucket_mlm_64": Counter(),
    }
    continuas = {nome: Counter() for nome in CONTINUAS}
    tokens = Counter()
    linhas = 0
    invalidas = 0
    with caminho.open(encoding="utf-8") as arquivo:
        for linha in arquivo:
            if limite and linhas >= limite:
                break
            linha = linha.strip()
            if not linha:
                continue
            try:
                doc = json.loads(linha)
            except json.JSONDecodeError:
                invalidas += 1
                continue
            linhas += 1
            for campo, contador in discretas.items():
                contador[str(doc.get(campo))] += 1
            for campo in CONTINUAS:
                valor = doc.get(campo)
                if isinstance(valor, (int, float)):
                    continuas[campo][faixa_decimal(float(valor))] += 1
                else:
                    continuas[campo]["ausente"] += 1
            bruto = doc.get("tokens_estimados")
            if isinstance(bruto, (int, float)):
                tokens[faixa_tokens(float(bruto))] += 1
            else:
                tokens["ausente"] += 1
    return {
        "arquivo": str(caminho),
        "linhas": linhas,
        "invalidas": invalidas,
        "limite": limite or None,
        "discretas": {k: dict(v) for k, v in discretas.items()},
        "faixas": {k: dict(v) for k, v in continuas.items()},
        "tokens_estimados": dict(tokens),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--massa", action="append", choices=MASSAS)
    parser.add_argument("--limite", type=int, default=0)
    parser.add_argument("--confirmar", action="store_true")
    args = parser.parse_args()
    massas = args.massa or list(MASSAS)
    if em_demiurgo() and not args.limite and not args.confirmar:
        raise SystemExit(
            "No Demiurgo a varredura integral é recusada. "
            "Rode no Neuron, ou use --limite 20000."
        )
    SAIDA_DIR.mkdir(parents=True, exist_ok=True)
    for nome in massas:
        caminho = RAIZ / nome / "profiling_corpus.jsonl"
        if not caminho.is_file():
            print("ausente", caminho)
            continue
        resumo = contar(caminho, args.limite)
        destino = SAIDA_DIR / f"jsonl_{nome}.json"
        destino.write_text(json.dumps(resumo, ensure_ascii=False, indent=2), encoding="utf-8")
        print(destino, "linhas", resumo["linhas"])


if __name__ == "__main__":
    main()
