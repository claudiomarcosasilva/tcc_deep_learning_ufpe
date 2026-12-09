#!/usr/bin/env python3
"""BC-02. A extensão não passa por uma segunda contagem.

O 01.6 já escolhe as palavras tratadas e abre `dic_corpus_corpo`,
`dic_corpus_cabecalho` e `dic_corpus_assinatura_rodape`. As grafias dessas
listas que o tokenizer alvo ainda não tem ficam em `vocab_extensao` do
diff. Este ponto não relê o acervo e não regrava `selecao_6000.json`.
"""

from __future__ import annotations
import os

import importlib.util
import json
import sys
from pathlib import Path

sys.path.insert(1, str(Path(__file__).resolve().parents[1]))

from protocolo import gravar  # noqa: E402

PONTO = {
    "id": "BC-02",
    "nome": "Candidatos de vocabulário",
    "grupo": "base_comum",
    "hipotese": (
        "O ganho de vocabulário está nas grafias reais das palavras que o corpo "
        "repete, reunidas por tipo de documento, não num token único por CNJ."
    ),
}
CACHE = Path(
    str(Path(os.environ.get("TCC_REPO") or Path(__file__).resolve().parents[3]) / "resumo_experimentos/base_comum/tokenizer/corpus_secoes")
)


def filtro():
    caminho = Path(__file__).resolve().with_name("01.6_filtrar_corpus.py")
    spec = importlib.util.spec_from_file_location("filtrar_corpus", caminho)
    if spec is None or spec.loader is None:
        raise SystemExit(f"Não abri {caminho}.")
    modulo = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(modulo)
    return modulo


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="BC-02 projeta o diff nos dicionários")
    parser.add_argument("--origem", type=Path, default=None)
    parser.add_argument("--saida", type=Path, default=CACHE)
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--executar", action="store_true")
    args = parser.parse_args()
    registro = dict(PONTO)
    registro.update({"cache": str(args.cache), "fonte": "diff_01_6", "arquitetura": "secoes"})
    gravar(CACHE.parent, registro)
    if not args.executar:
        print("A lista de extensão está no vocab_extensao de cada diff. Passe --executar para reabri-la nos dicionários.")
        return
    destino = args.saida if (args.saida / "bert-base-portuguese-cased_diff.json").is_file() else args.cache
    filtro().completar_diffs(args.cache, destino)
    print(json.dumps({"fonte": "dicionarios", "cache": str(args.cache)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
