#!/usr/bin/env python3
"""BC-09. Treina um WordPiece no texto limpo do PJe.

Estratégia 2 da conversa do tokenizer: vocabulário novo, 32.768 tokens.
As marcas de seção ficam de fora. Elas só entram com --marcas-secao, e esse
artefato serve ao MLM de texto já delimitado. NER e segmentação não leem
essas marcas: a fronteira estaria escrita na entrada.

O script grava ids_treino.json. A fertilidade que decide a estratégia mede
documentos fora dessa lista. Treinar e medir no mesmo arquivo infla a queda.

Não lista o acervo completo a partir do Demiurgo. O passe dos 1.042.000,
sem --limite, é do servidor de treino e exige --confirmar.
"""

from __future__ import annotations
import os

import json
import random
import sys
from pathlib import Path

sys.path.insert(1, str(Path(__file__).resolve().parents[1]))

from protocolo import gravar, recusar_acervo_completo, recusar_treino_no_demiurgo  # noqa: E402

PONTO = {
    "id": "BC-09",
    "nome": "WordPiece PJe",
    "grupo": "base_comum",
    "hipotese": (
        "Um WordPiece de 32.768 treinado no texto limpo fragmenta menos "
        "EXEQUENTE e LITISCONSORTE do que o vocabulário da Wikipédia."
    ),
    "vocab_size": 32768,
    "min_frequency": 2,
}
MARCAS = (
    "[CABECALHO]",
    "[/CABECALHO]",
    "[CORPO]",
    "[/CORPO]",
    "[ASSINATURA_RODAPE]",
    "[/ASSINATURA_RODAPE]",
)
ESPECIAIS = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"]


def listar_txt(origem: Path) -> list[Path]:
    diretos = sorted(caminho for caminho in origem.glob("*.txt") if caminho.is_file())
    if diretos:
        return diretos
    achados: list[Path] = []
    for filho in sorted(origem.iterdir()):
        if filho.is_dir():
            achados.extend(sorted(neto for neto in filho.glob("*.txt") if neto.is_file()))
    return achados


def selecionar(arquivos: list[Path], limite: int, seed: int) -> list[Path]:
    if limite <= 0 or limite >= len(arquivos):
        return list(arquivos)
    aleatorio = random.Random(seed)
    return sorted(aleatorio.sample(arquivos, limite))


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="BC-09 WordPiece PJe")
    parser.add_argument("--origem", type=Path, required=True)
    parser.add_argument(
        "--saida",
        type=Path,
        required=True,
        help=(
            "Subpasta do depósito: "
            "$TCC_REPO/resumo_experimentos/base_comum/tokenizer/wordpiece_pje"
        ),
    )
    parser.add_argument("--limite", type=int, default=20000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--vocab-size", type=int, default=32768)
    parser.add_argument("--min-frequency", type=int, default=2)
    parser.add_argument("--corpus-extra", type=Path, default=None, help="Pasta com frases do LeNER-Br, se o dataset estiver no disco.")
    parser.add_argument("--marcas-secao", action="store_true")
    parser.add_argument("--confirmar", action="store_true")
    parser.add_argument("--executar", action="store_true")
    args = parser.parse_args()
    if not args.origem.is_dir():
        raise SystemExit("--origem é uma pasta de textos limpos, sem as marcas de seção.")
    recusar_acervo_completo(args.origem)
    if args.limite <= 0 and not args.confirmar:
        raise SystemExit(
            "Sem --limite o treino lê o acervo. Confirme com --confirmar só no servidor de treino."
        )
    if args.marcas_secao:
        uso = "mlm_delimitado"
    else:
        uso = "ner_segmentacao_classificacao"
    registro = dict(PONTO)
    registro.update(
        {
            "origem": str(args.origem),
            "limite": args.limite,
            "vocab_size": args.vocab_size,
            "uso": uso,
            "marcas_secao": args.marcas_secao,
            "corpus_extra": str(args.corpus_extra) if args.corpus_extra else None,
        }
    )
    gravar(args.saida, registro)
    if not args.executar:
        print("Protocolo gravado. O WordPiece roda no servidor de treino com --executar.")
        return
    recusar_treino_no_demiurgo()
    try:
        from tokenizers import BertWordPieceTokenizer
    except ImportError:
        raise SystemExit("Instale o pacote tokenizers no servidor de treino.")

    arquivos = selecionar(listar_txt(args.origem), args.limite, args.seed)
    if args.corpus_extra:
        arquivos.extend(listar_txt(args.corpus_extra))
    if len(arquivos) < 8:
        raise SystemExit(f"WordPiece precisa de pelo menos 8 textos; a seleção tem {len(arquivos)}.")
    especiais = list(ESPECIAIS)
    if args.marcas_secao:
        especiais.extend(MARCAS)
    tokenizador = BertWordPieceTokenizer()
    tokenizador.train(
        files=[str(caminho) for caminho in arquivos],
        vocab_size=args.vocab_size,
        min_frequency=args.min_frequency,
        special_tokens=especiais,
        limit_alphabet=1000,
        wordpieces_prefix="##",
    )
    args.saida.mkdir(parents=True, exist_ok=True)
    tokenizador.save_model(str(args.saida))
    try:
        from transformers import BertTokenizerFast

        casado = BertTokenizerFast(vocab_file=str(args.saida / "vocab.txt"), do_lower_case=False)
        casado.save_pretrained(args.saida)
    except (ImportError, OSError, ValueError) as exc:
        registro["aviso"] = f"vocab.txt gravado; tokenizer.json não saiu: {exc}"
    ids = [caminho.stem for caminho in arquivos]
    (args.saida / "ids_treino.json").write_text(json.dumps(ids, ensure_ascii=False), encoding="utf-8")
    registro["documentos"] = len(arquivos)
    registro["ids_treino"] = str(args.saida / "ids_treino.json")
    gravar(args.saida, registro)
    print(json.dumps({"documentos": len(arquivos), "uso": uso, "saida": str(args.saida)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
