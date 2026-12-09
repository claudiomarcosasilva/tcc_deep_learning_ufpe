#!/usr/bin/env python3
"""BC-10. Recicla embeddings para um tokenizer novo.

Estratégia 2: o corpo do STJ IRIS ou do LeNER permanece. A matriz de
embeddings é reescrita na ordem do WordPiece do BC-09. Token que já existia
copia o vetor. Token novo recebe a média dos subwords do tokenizer antigo.
Token que cai no desconhecido recebe a média global.

Não é extensão (BC-03). A ordem inteira do vocabulário muda, então somar
linhas no fim da matriz antiga alinharia o id errado.
"""

from __future__ import annotations
import os

import json
import sys
from pathlib import Path

sys.path.insert(1, str(Path(__file__).resolve().parents[1]))

from protocolo import gravar, recusar_treino_no_demiurgo  # noqa: E402

PONTO = {
    "id": "BC-10",
    "nome": "Transferência de embeddings",
    "grupo": "base_comum",
    "hipotese": (
        "Um WordPiece PJe encaixa nos pesos do STJ IRIS se cada vetor novo "
        "nasce da média dos subwords antigos e uma época piloto assenta a matriz."
    ),
}


def indices_de_token(token: str, tokenizer_antigo, unk_id: int) -> list[int]:
    ids = [int(indice) for indice in tokenizer_antigo.encode(token, add_special_tokens=False)]
    return [indice for indice in ids if indice != unk_id]


def linha_nova(token: str, tokenizer_antigo, unk_id: int, peso, media_global):
    if token in tokenizer_antigo.get_vocab():
        return peso[tokenizer_antigo.convert_tokens_to_ids(token)]
    ids = indices_de_token(token, tokenizer_antigo, unk_id)
    if not ids:
        return media_global
    return peso[ids].float().mean(dim=0)


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="BC-10 transferência de embeddings")
    parser.add_argument("--modelo", required=True, help="STJ IRIS ou LeNER, o dono dos pesos.")
    parser.add_argument(
        "--tokenizer-novo",
        type=Path,
        required=True,
        help=(
            "WordPiece do BC-09: "
            "$TCC_REPO/resumo_experimentos/base_comum/tokenizer/wordpiece_pje"
        ),
    )
    parser.add_argument(
        "--saida",
        type=Path,
        required=True,
        help=(
            "Subpasta do depósito: "
            "$TCC_REPO/resumo_experimentos/base_comum/tokenizer/stj_wordpiece_pje"
        ),
    )
    parser.add_argument("--confirmar", action="store_true")
    parser.add_argument("--executar", action="store_true")
    args = parser.parse_args()
    if not args.confirmar:
        raise SystemExit("Confirme depois do BC-09. Este passo regrava a matriz inteira.")
    registro = dict(PONTO)
    registro.update({"modelo": args.modelo, "tokenizer_novo": str(args.tokenizer_novo)})
    gravar(args.saida, registro)
    if not args.executar:
        print("Protocolo gravado. A transferência roda no servidor de treino com --executar.")
        return
    recusar_treino_no_demiurgo()
    try:
        import torch
        from transformers import AutoModel, AutoTokenizer
    except ImportError:
        raise SystemExit("Rode no servidor de treino, com torch e transformers.")

    antigo = AutoTokenizer.from_pretrained(args.modelo, use_fast=True)
    novo = AutoTokenizer.from_pretrained(args.tokenizer_novo, use_fast=True)
    modelo = AutoModel.from_pretrained(args.modelo)
    peso = modelo.get_input_embeddings().weight.detach().clone()
    media_global = peso.mean(dim=0)
    unk = antigo.unk_token_id
    vocabulario = novo.convert_ids_to_tokens(range(len(novo)))
    modelo.resize_token_embeddings(len(vocabulario))
    destino = modelo.get_input_embeddings().weight
    copiados = novos = 0
    with torch.no_grad():
        for indice, token in enumerate(vocabulario):
            if token in antigo.get_vocab():
                copiados += 1
            else:
                novos += 1
            vetor = linha_nova(token, antigo, unk, peso, media_global)
            destino[indice] = vetor.to(destino.dtype)
        saida_emb = modelo.get_output_embeddings()
        if saida_emb is not None and saida_emb.weight.data_ptr() != destino.data_ptr():
            if saida_emb.weight.shape == destino.shape:
                saida_emb.weight.copy_(destino)
    args.saida.mkdir(parents=True, exist_ok=True)
    modelo.save_pretrained(args.saida)
    novo.save_pretrained(args.saida)
    registro.update({"copiados": copiados, "novos": novos, "vocabulario": len(vocabulario)})
    (args.saida / "transferencia.json").write_text(json.dumps(registro, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    gravar(args.saida, registro)
    print(json.dumps({"copiados": copiados, "novos": novos}, ensure_ascii=False))


if __name__ == "__main__":
    main()
