#!/usr/bin/env python3
"""Acrescenta grafias ao tokenizer e inicializa cada vetor novo pela média.

A fonte é `vocab_extensao` quando o arquivo a traz. Essa lista entra inteira.
`candidatos_frequentes` só é fonte na ausência dela. Com `vocab_extensao`, ou
com `arquitetura: secoes`, o teto é o tamanho da lista. O corte de 4.000 fica
no caminho antigo, `candidatos_frequentes` sem essa arquitetura.

Marcas de seção ficam de fora. Entram só com `--marcas-secao`, para MLM de
texto já delimitado. `--sem-marcas` continua aceito e tem precedência.

Se `--saida` já tem `tokenizer.json` cobrindo os termos, o script para e não
reescreve os pesos. Regravar pede `--refazer`. `BertTokenizerFast.from_pretrained`
lê `tokenizer.json`. `tokens_adicionados.joblib` é o mapa grafia → id, ao lado.

O id da linha nova é o que `add_tokens` atribui. A matriz e o tokenizer podem
ter tamanhos diferentes; o índice não é o tamanho antigo da matriz mais a
posição do termo na lista.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

TOKENS_SECAO = (
    "[CABECALHO]",
    "[/CABECALHO]",
    "[CORPO]",
    "[/CORPO]",
    "[ASSINATURA_RODAPE]",
    "[/ASSINATURA_RODAPE]",
)
TETO_CAMINHO_ANTIGO = 4000
NOME_JOBLIB = "tokens_adicionados.joblib"


def _grafia(item: object) -> str:
    if isinstance(item, dict):
        return str(item.get("termo", ""))
    return str(item)


def _unicos(itens: list[object]) -> list[str]:
    termos: list[str] = []
    vistos: set[str] = set()
    for item in itens:
        grafia = _grafia(item)
        if not grafia or grafia in vistos:
            continue
        vistos.add(grafia)
        termos.append(grafia)
    return termos


def selecionar_termos(bruto: dict, *, min_contagem: int, max_novos: int) -> tuple[list[str], str]:
    """Devolve a lista pedida e o nome da fonte.

    `vocab_extensao` e `arquitetura: secoes` não passam pelo corte de 4.000.
    """

    extensao = bruto.get("vocab_extensao")
    if isinstance(extensao, list) and extensao:
        return _unicos(extensao), "vocab_extensao"

    frequentes = bruto.get("candidatos_frequentes")
    if not isinstance(frequentes, list):
        return [], "candidatos_frequentes"
    sem_teto = bruto.get("arquitetura") == "secoes"
    termos: list[str] = []
    vistos: set[str] = set()
    for item in frequentes:
        if not isinstance(item, dict):
            continue
        if int(item["contagem"]) < min_contagem:
            continue
        grafia = _grafia(item)
        if not grafia or grafia in vistos:
            continue
        if not sem_teto and len(termos) >= max_novos:
            break
        vistos.add(grafia)
        termos.append(grafia)
    return termos, "candidatos_frequentes"


def incluir_marcas(termos: list[str], *, marcas: bool) -> list[str]:
    if not marcas:
        return list(termos)
    saida = list(termos)
    presentes = set(saida)
    for marca in TOKENS_SECAO:
        if marca not in presentes:
            saida.append(marca)
            presentes.add(marca)
    return saida


def mapa_tokenizer_json(caminho: Path) -> dict[str, int]:
    dados = json.loads(caminho.read_text(encoding="utf-8"))
    mapa: dict[str, int] = {}
    vocab = (dados.get("model") or {}).get("vocab") or {}
    if isinstance(vocab, dict):
        for grafia, id_token in vocab.items():
            mapa[str(grafia)] = int(id_token)
    for item in dados.get("added_tokens") or []:
        if isinstance(item, dict) and "content" in item and "id" in item:
            mapa[str(item["content"])] = int(item["id"])
    return mapa


def ja_cobre(pasta: Path, termos: list[str]) -> bool:
    caminho = pasta / "tokenizer.json"
    if not caminho.is_file():
        return False
    mapa = mapa_tokenizer_json(caminho)
    return all(termo in mapa for termo in termos)


def mapa_acrescentados(pasta: Path) -> dict[str, int]:
    """Grafia e id a partir de termos_adicionados.json e tokenizer.json."""

    registro = json.loads((pasta / "termos_adicionados.json").read_text(encoding="utf-8"))
    grafias = _unicos(list(registro.get("novos") or []))
    mapa = mapa_tokenizer_json(pasta / "tokenizer.json")
    faltam = [grafia for grafia in grafias if grafia not in mapa]
    if faltam:
        raise ValueError(f"{len(faltam)} grafias sem id em {pasta / 'tokenizer.json'}.")
    return {grafia: mapa[grafia] for grafia in grafias}


def gravar_mapa(pasta: Path, mapa: dict[str, int]) -> Path:
    if not isinstance(mapa, dict):
        raise TypeError("tokens_adicionados.joblib guarda o mapa grafia → id.")
    import joblib

    destino = pasta / NOME_JOBLIB
    pasta.mkdir(parents=True, exist_ok=True)
    joblib.dump({str(grafia): int(id_token) for grafia, id_token in mapa.items()}, destino)
    return destino


def garantir_joblib(pasta: Path) -> Path | None:
    destino = pasta / NOME_JOBLIB
    if destino.is_file():
        return destino
    if not (pasta / "termos_adicionados.json").is_file() or not (pasta / "tokenizer.json").is_file():
        return None
    return gravar_mapa(pasta, mapa_acrescentados(pasta))


def _ids_atribuidos(tokenizer, termos: list[str]) -> list[int]:
    """Id que `add_tokens` atribui a cada grafia.

    O retorno da biblioteca é a quantidade quando não é a lista de ids.
    O id usado na matriz é o que o tokenizer passa a reportar depois da chamada.
    """

    antes = len(tokenizer)
    retorno = tokenizer.add_tokens(list(termos))
    if isinstance(retorno, (list, tuple)):
        if len(retorno) != len(termos):
            raise SystemExit(
                f"add_tokens devolveu {len(retorno)} ids para {len(termos)} termos. A matriz não foi gravada."
            )
        ids = [int(id_token) for id_token in retorno]
    else:
        if int(retorno) != len(termos):
            raise SystemExit(
                f"add_tokens devolveu {retorno} para {len(termos)} termos. A matriz não foi gravada."
            )
        ids = [int(tokenizer.convert_tokens_to_ids(termo)) for termo in termos]
    unk = tokenizer.unk_token_id
    if len(set(ids)) != len(ids):
        raise SystemExit("add_tokens devolveu ids repetidos. A matriz não foi gravada.")
    for termo, id_token in zip(termos, ids):
        if unk is not None and id_token == int(unk):
            raise SystemExit(f"add_tokens não atribuiu id a {termo!r}. A matriz não foi gravada.")
        if id_token < antes:
            raise SystemExit(
                f"{termo!r} ficou no id {id_token}, anterior a add_tokens. A matriz não foi gravada."
            )
    return ids


def _subtokens(tokenizer, termo: str, unk: int | None, linhas: int) -> list[int]:
    ids: list[int] = []
    for bruto in tokenizer.encode(termo, add_special_tokens=False):
        id_token = int(bruto)
        if unk is not None and id_token == unk:
            continue
        if id_token < 0 or id_token >= linhas:
            continue
        ids.append(id_token)
    return ids


def estender(modelo_nome: str, termos: list[str], saida: Path) -> dict[str, object]:
    try:
        import torch
        from transformers import AutoModel, AutoTokenizer
    except ImportError:
        raise SystemExit("Rode no servidor de treino, com torch e transformers.")

    tokenizer = AutoTokenizer.from_pretrained(modelo_nome)
    modelo = AutoModel.from_pretrained(modelo_nome)
    unk = None if tokenizer.unk_token_id is None else int(tokenizer.unk_token_id)
    peso = modelo.get_input_embeddings().weight.detach().clone()
    media = peso.mean(dim=0)
    vocab = tokenizer.get_vocab()
    pares: list[tuple[str, list[int]]] = []
    for termo in termos:
        if termo in vocab:
            continue
        pares.append((termo, _subtokens(tokenizer, termo, unk, int(peso.shape[0]))))
    if not pares:
        raise SystemExit("Nenhum termo novo em relação a este tokenizer.")

    termos_novos = [termo for termo, _ in pares]
    ids = _ids_atribuidos(tokenizer, termos_novos)
    linhas = max(len(tokenizer), max(ids) + 1)
    modelo.resize_token_embeddings(linhas)
    novo_peso = modelo.get_input_embeddings().weight
    if max(ids) >= int(novo_peso.shape[0]):
        raise SystemExit(
            f"O embedding ficou com {int(novo_peso.shape[0])} linhas e o maior id é {max(ids)}. A matriz não foi gravada."
        )
    with torch.no_grad():
        for (_termo, ids_sub), id_linha in zip(pares, ids):
            if ids_sub:
                vetor = peso[ids_sub].float().mean(dim=0)
            else:
                vetor = media
            novo_peso[id_linha] = vetor.to(dtype=novo_peso.dtype)

    saida.mkdir(parents=True, exist_ok=True)
    tokenizer.save_pretrained(saida)
    modelo.save_pretrained(saida)
    (saida / "termos_adicionados.json").write_text(
        json.dumps(
            {
                "base": modelo_nome,
                "novos": termos_novos,
                "inicializacao": "media_dos_subwords",
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    mapa = {termo: id_token for termo, id_token in zip(termos_novos, ids)}
    destino = gravar_mapa(saida, mapa)
    return {"novos": len(mapa), "saida": str(saida), "joblib": str(destino)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Estende vocabulário com média de subwords")
    parser.add_argument("--modelo", required=True)
    parser.add_argument("--candidatos", type=Path, required=True)
    parser.add_argument("--saida", type=Path, required=True)
    parser.add_argument("--max-novos", type=int, default=TETO_CAMINHO_ANTIGO)
    parser.add_argument("--min-contagem", type=int, default=20)
    parser.add_argument(
        "--marcas-secao",
        action="store_true",
        help="Acrescenta as seis marcas de seção. O padrão é não acrescentar.",
    )
    parser.add_argument(
        "--sem-marcas",
        action="store_true",
        help="Não acrescenta marcas. Tem precedência sobre --marcas-secao.",
    )
    parser.add_argument(
        "--refazer",
        action="store_true",
        help="Regrava tokenizer e pesos a partir de --modelo mesmo se a saída já cobre os termos.",
    )
    args = parser.parse_args()

    bruto = json.loads(args.candidatos.read_text(encoding="utf-8"))
    if not isinstance(bruto, dict):
        raise SystemExit("O arquivo de candidatos precisa ser um objeto JSON.")
    termos, fonte = selecionar_termos(bruto, min_contagem=args.min_contagem, max_novos=args.max_novos)
    termos = incluir_marcas(termos, marcas=args.marcas_secao and not args.sem_marcas)
    if not termos:
        raise SystemExit("Nenhum termo novo em relação a este tokenizer.")

    if (args.saida / "tokenizer.json").is_file() and not args.refazer:
        if ja_cobre(args.saida, termos):
            destino = garantir_joblib(args.saida)
            print(
                json.dumps(
                    {
                        "ja_gravado": True,
                        "fonte": fonte,
                        "novos": len(termos),
                        "saida": str(args.saida),
                        "joblib": None if destino is None else str(destino),
                    },
                    ensure_ascii=False,
                )
            )
            return
        raise SystemExit(
            f"{args.saida / 'tokenizer.json'} não cobre os termos pedidos. "
            "Os pesos não foram regravados. Passe --refazer para reconstruir a partir de --modelo."
        )

    resultado = estender(args.modelo, termos, args.saida)
    resultado["fonte"] = fonte
    print(json.dumps(resultado, ensure_ascii=False))


if __name__ == "__main__":
    main()
