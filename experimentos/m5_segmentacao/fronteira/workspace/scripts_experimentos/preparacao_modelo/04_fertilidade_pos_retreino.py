#!/usr/bin/env python3
"""Mede a fertilidade do WordPiece retreinado fora dos documentos de treino.

O cálculo é o de 02_benchmark_fertilidade.py: palavras por texto.split() e
tokens com add_special_tokens=False. O WordPiece entra pelo vocab.txt, com
do_lower_case=True, porque BertWordPieceTokenizer() treinou em minúsculas.
Não abre a pasta do tokenizer: o tokenizer.json de lá só tem as cinco peças
especiais e a taxa sairia falsa.

Não regrava fertilidade.json nem tokenizer.json.

    /srv/virtual_env/tcc/bin/python3 scripts_experimentos/preparacao_modelo/04_fertilidade_pos_retreino.py \\
        --textos /datasets/dados_experimentos/textos_limpos_total \\
        --vocab /srv/refator/trabalho_tcc_deep/resumo_experimentos/base_comum/tokenizer/acervo_1024000/wordpiece_pje/vocab.txt \\
        --ids-treino /srv/refator/trabalho_tcc_deep/resumo_experimentos/base_comum/tokenizer/acervo_1024000/wordpiece_pje/ids_treino.json \\
        --saida /srv/refator/trabalho_tcc_deep/resumo_experimentos/base_comum/tokenizer/acervo_1024000/fertilidade_pos_retreino.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

BERTIMBAU = "neuralmind/bert-base-portuguese-cased"
STJ = "stjiris/bert-large-portuguese-cased-legal-mlm"
WORDPIECE = "wordpiece_pje"
PORTA_QUEDA = 0.10
OBSERVACAO = (
    "O WordPiece PJe foi treinado em minúsculas. "
    "BERTimbau e STJ IRIS distinguem maiúsculas. "
    "A queda relativa mistura o vocabulário novo com o efeito de ignorar a caixa."
)


def listar_txt(origem: Path) -> list[Path]:
    diretos = sorted(caminho for caminho in origem.glob("*.txt") if caminho.is_file())
    if diretos:
        return diretos
    achados: list[Path] = []
    for filho in sorted(origem.iterdir()):
        if filho.is_dir():
            achados.extend(sorted(neto for neto in filho.glob("*.txt") if neto.is_file()))
    return achados


def fora_do_treino(arquivos: list[Path], ids_treino: set[str]) -> list[Path]:
    return [caminho for caminho in arquivos if caminho.stem not in ids_treino]


def fertilidade(tokenizer, texto: str) -> tuple[int, int]:
    palavras = [pedaço for pedaço in texto.split() if pedaço]
    if not palavras:
        return 0, 0
    ids = tokenizer(texto, add_special_tokens=False, truncation=False)["input_ids"]
    return len(palavras), len(ids)


def recusar_saida(saida: Path) -> None:
    nome = saida.name
    if nome == "fertilidade.json":
        raise SystemExit("Esta medida não regrava fertilidade.json. Use fertilidade_pos_retreino.json.")
    if nome == "tokenizer.json":
        raise SystemExit("Esta medida não regrava tokenizer.json.")


def carregar(vocab: Path):
    from transformers import AutoTokenizer, BertTokenizerFast

    return {
        BERTIMBAU: AutoTokenizer.from_pretrained(BERTIMBAU, use_fast=True),
        STJ: AutoTokenizer.from_pretrained(STJ, use_fast=True),
        WORDPIECE: BertTokenizerFast(vocab_file=str(vocab), do_lower_case=True),
    }


def pecas_vocabulario(vocab: Path) -> int:
    return sum(1 for linha in vocab.read_text(encoding="utf-8").splitlines() if linha.strip())


def relatorio(totais: dict, docs: int, excluidos: int, vocab: Path, pecas: int) -> dict:
    for acumulado in totais.values():
        palavras = acumulado["palavras"]
        acumulado["tokens_por_palavra"] = round(acumulado["tokens"] / palavras, 4) if palavras else None
    base = totais[BERTIMBAU]["tokens_por_palavra"]
    novo = totais[WORDPIECE]["tokens_por_palavra"]
    if base and novo is not None:
        queda = round((base - novo) / base, 4)
    else:
        queda = None
    return {
        "docs": docs,
        "excluidos_pelo_treino": excluidos,
        "vocabulario": str(vocab),
        "pecas_vocabulario": pecas,
        "wordpiece_do_lower_case": True,
        "observacao": OBSERVACAO,
        "porta_queda_relativa": PORTA_QUEDA,
        "queda_relativa_contra_bertimbau": queda,
        "tokenizers": totais,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Fertilidade do WordPiece fora do treino")
    parser.add_argument("--textos", type=Path, required=True)
    parser.add_argument("--vocab", type=Path, required=True)
    parser.add_argument("--ids-treino", type=Path, required=True)
    parser.add_argument("--saida", type=Path, required=True)
    args = parser.parse_args()
    recusar_saida(args.saida)
    if not args.textos.is_dir():
        raise SystemExit(f"Pasta de textos inexistente: {args.textos}")
    if not args.vocab.is_file():
        raise SystemExit(f"vocab.txt inexistente: {args.vocab}")
    if not args.ids_treino.is_file():
        raise SystemExit(f"ids_treino.json inexistente: {args.ids_treino}")

    ids = json.loads(args.ids_treino.read_text(encoding="utf-8"))
    if not isinstance(ids, list):
        raise SystemExit("ids_treino.json precisa ser uma lista de nomes de arquivo.")
    ids_treino = {str(item) for item in ids}
    arquivos = listar_txt(args.textos)
    medir = fora_do_treino(arquivos, ids_treino)
    if not medir:
        raise SystemExit(
            "Nenhum documento ficou fora de ids_treino.json. "
            "A medida não usa de novo os arquivos que treinaram o WordPiece."
        )

    try:
        tokenizers = carregar(args.vocab)
    except ImportError:
        raise SystemExit(
            "transformers não está instalado neste interpretador. "
            "Rode este cálculo no servidor de treino (192.168.15.15)."
        )

    totais = {
        nome: {"palavras": 0, "tokens": 0, "docs": 0} for nome in tokenizers
    }
    for caminho in medir:
        texto = caminho.read_text(encoding="utf-8", errors="replace")
        for nome, tokenizer in tokenizers.items():
            palavras, tokens = fertilidade(tokenizer, texto)
            totais[nome]["palavras"] += palavras
            totais[nome]["tokens"] += tokens
            totais[nome]["docs"] += 1

    saida = relatorio(
        totais,
        docs=len(medir),
        excluidos=len(arquivos) - len(medir),
        vocab=args.vocab,
        pecas=pecas_vocabulario(args.vocab),
    )
    args.saida.parent.mkdir(parents=True, exist_ok=True)
    args.saida.write_text(json.dumps(saida, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(saida, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
