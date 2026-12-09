#!/usr/bin/env python3
"""Filtra o cache de seções pelo que o tokenizer alvo ainda parte.

Não relê o acervo. Abre o profiling e os três dicionários do passo 01.5.
Para cada tokenizer de origem, compara o vocab com o outro e guarda as peças
que só existem num dos dois. As vagas saem do corpus: mais de três letras,
ausentes do vocab do alvo mesmo com outra caixa ou outro acento, com
ocorrência no corpo. Cada tipo que
ainda tem palavra ausente recebe pelo menos 5% das vagas. O restante entra
pelo score.

O JSON tem o formato de `selecao_6000.json` mais a diferença de peças, e
também `candidatos_frequentes` para o passo de extensão. Um arquivo por alvo:

    corpus_secoes/bert-large-portuguese-cased-legal-mlm_diff.json
    corpus_secoes/bert-base-portuguese-cased_diff.json

    python3 novos_experimentos/base_comum/tokenizer/01.6_filtrar_corpus.py \
        --cache $TCC_DEPOSITO/m2_vocabulario/tokenizer/corpus_secoes \
        --novos 6000 --executar
"""

from __future__ import annotations

def _ligar_tcc():
    import sys
    from pathlib import Path as _Path
    for pai in _Path(__file__).resolve().parents:
        host = pai / "scripts_experimentos" / "_comum" / "hosts.py"
        if host.is_file():
            raiz = str(pai / "scripts_experimentos")
            if raiz not in sys.path:
                sys.path.insert(0, raiz)
            from _comum.hosts import adiado as _adiado, deposito as _deposito
            return _deposito, _adiado
    raise SystemExit("Defina a variável TCC_DEPOSITO.")

def deposito(*partes):
    return _ligar_tcc()[0](*partes)

def adiado(fabrica):
    return _ligar_tcc()[1](fabrica)

import os

import importlib.util
import json
import sys
import urllib.request
from pathlib import Path

sys.path.insert(1, str(Path(__file__).resolve().parents[1]))

from grafia import SECOES, trata_palavra  # noqa: E402

CACHE = adiado(lambda: deposito('m2_vocabulario', 'tokenizer', 'corpus_secoes'))
RAIZ = CACHE.parent
ALVOS = (
    "stjiris/bert-large-portuguese-cased-legal-mlm",
    "neuralmind/bert-base-portuguese-cased",
)
NOVOS = 6000
FRACAO = 0.05
MIN_CORPO = 20
MIN_LETRAS = 4
ORDEM_GRAFIA = ("corpo", "cabecalho", "assinatura_rodape")


def preparar():
    caminho = Path(__file__).resolve().with_name("01.5_preparacao_corpus_profiling.py")
    spec = importlib.util.spec_from_file_location("preparacao_corpus_profiling", caminho)
    if spec is None or spec.loader is None:
        raise SystemExit(f"Não abri {caminho}.")
    modulo = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(modulo)
    return modulo


def slug_de(alvo: str) -> str:
    caminho = Path(alvo)
    nome = alvo.rstrip("/").split("/")[-1]
    if nome in {"tokenizer.json", "vocab.txt", "tokenizer_config.json"}:
        return caminho.parent.name or caminho.stem
    if caminho.suffix in {".txt", ".json"}:
        return caminho.stem
    return nome


def eh_caminho(alvo: str) -> bool:
    caminho = Path(alvo)
    return caminho.is_file() or caminho.is_dir()


def pecas_de_texto(caminho: Path) -> list[str]:
    return [linha.strip() for linha in caminho.read_text(encoding="utf-8").splitlines() if linha.strip()]


def pecas_de_json(caminho: Path) -> list[str]:
    bruto = json.loads(caminho.read_text(encoding="utf-8"))
    if not isinstance(bruto, dict):
        raise SystemExit(f"{caminho} não é um tokenizer.json.")
    modelo = bruto.get("model") or {}
    vocab = modelo.get("vocab") or {}
    if not isinstance(vocab, dict):
        vocab = {}
    pares = [(str(token), int(indice)) for token, indice in vocab.items()]
    for item in bruto.get("added_tokens") or []:
        if isinstance(item, dict) and item.get("content") is not None and item.get("id") is not None:
            pares.append((str(item["content"]), int(item["id"])))
    pares.sort(key=lambda item: (item[1], item[0]))
    vistas: set[str] = set()
    pecas: list[str] = []
    for token, _indice in pares:
        if token not in vistas:
            vistas.add(token)
            pecas.append(token)
    if not pecas:
        raise SystemExit(f"Sem vocab em {caminho}.")
    return pecas


def escolher_arquivo(diretorio: Path) -> Path:
    texto = diretorio / "vocab.txt"
    jason = diretorio / "tokenizer.json"
    if texto.is_file() and jason.is_file():
        pecas_texto = pecas_de_texto(texto)
        pecas_json = pecas_de_json(jason)
        if len(pecas_texto) >= len(pecas_json):
            return texto
        return jason
    if texto.is_file():
        return texto
    if jason.is_file():
        return jason
    raise SystemExit(f"Sem vocab.txt nem tokenizer.json em {diretorio}.")


def baixar_vocab(modelo: str, destino: Path) -> None:
    if destino.is_file() and destino.stat().st_size > 0:
        return
    destino.parent.mkdir(parents=True, exist_ok=True)
    url = f"https://huggingface.co/{modelo}/resolve/main/vocab.txt"
    try:
        urllib.request.urlretrieve(url, destino)
    except OSError as erro:
        if destino.is_file():
            destino.unlink()
        raise SystemExit(f"Não baixei o vocab de {modelo}: {erro}") from erro


def resolver_vocab(alvo: str) -> tuple[str, list[str]]:
    if eh_caminho(alvo):
        caminho = Path(alvo)
        arquivo = escolher_arquivo(caminho) if caminho.is_dir() else caminho
        pecas = pecas_de_json(arquivo) if arquivo.suffix == ".json" else pecas_de_texto(arquivo)
        return str(arquivo), pecas
    slug = slug_de(alvo)
    locais = [
        RAIZ / "vocabs_origem" / f"{slug}.txt",
        Path.home() / ".cache" / "huggingface" / "hub" / f"models--{alvo.replace('/', '--')}",
    ]
    if "stjiris" in alvo:
        locais.insert(0, RAIZ / "acervo_1024000" / "vocab_stj_iris.txt")
    if alvo == "neuralmind/bert-base-portuguese-cased":
        locais.insert(0, RAIZ / "vocab_bertimbau")
    for candidato in locais:
        if candidato.is_file():
            return str(candidato), pecas_de_texto(candidato)
        if candidato.is_dir():
            if (candidato / "vocab.txt").is_file() or (candidato / "tokenizer.json").is_file():
                arquivo = escolher_arquivo(candidato)
                pecas = pecas_de_json(arquivo) if arquivo.suffix == ".json" else pecas_de_texto(arquivo)
                return str(arquivo), pecas
            snapshots = candidato / "snapshots"
            achados = sorted(snapshots.glob("*/vocab.txt")) if snapshots.is_dir() else []
            if achados:
                return str(achados[-1]), pecas_de_texto(achados[-1])
    destino = RAIZ / "vocabs_origem" / f"{slug}.txt"
    baixar_vocab(alvo, destino)
    return str(destino), pecas_de_texto(destino)


def partes_wordpiece(vocab: set[str], grafia: str, limite: int = 100) -> list[str] | None:
    if grafia in vocab and not grafia.startswith("##"):
        return [grafia]
    if not grafia or len(grafia) > limite:
        return None
    inicio = 0
    saida: list[str] = []
    while inicio < len(grafia):
        fim = len(grafia)
        achou = None
        while inicio < fim:
            pedaco = grafia[inicio:fim]
            if inicio:
                pedaco = "##" + pedaco
            if pedaco in vocab:
                achou = pedaco
                break
            fim -= 1
        if achou is None:
            return None
        saida.append(achou)
        inicio = fim
    return saida


def ler_profiling(caminho: Path, modulo, min_corpo: int, min_letras: int) -> dict[str, dict]:
    registros: dict[str, dict] = {}
    with caminho.open(encoding="utf-8") as handle:
        for numero, linha in enumerate(handle, start=1):
            if not linha.strip():
                continue
            item = json.loads(linha)
            tratada = str(item["tratada"])
            conta = int(item["ocorrencias"])
            if not modulo.entra_na_selecao(tratada, conta):
                continue
            if sum(caractere.isalpha() for caractere in tratada) < min_letras:
                continue
            por_secao = item.get("por_secao") or {}
            if int(por_secao.get("corpo") or 0) < min_corpo:
                continue
            registros[tratada] = {
                "score": float(item["score"]),
                "ocorrencias": conta,
                "por_secao": {nome: int(por_secao.get(nome) or 0) for nome in SECOES},
                "por_tipo": {
                    str(tipo): float(valor)
                    for tipo, valor in (item.get("por_tipo") or {}).items()
                    if float(valor) > 0
                },
            }
            if numero % 200000 == 0:
                print(json.dumps({"linhas": numero, "elegiveis": len(registros)}, ensure_ascii=False), flush=True)
    return registros


def juntar_grafias(cache: Path, chaves: set[str]) -> dict[str, list[str]]:
    grafias = {chave: [] for chave in chaves}
    vistas = {chave: set() for chave in chaves}
    for nome in ORDEM_GRAFIA:
        bruto = json.loads((cache / f"dic_corpus_{nome}.json").read_text(encoding="utf-8"))
        for chave, lista in bruto.items():
            if chave not in grafias or not isinstance(lista, list):
                continue
            for grafia in lista:
                if grafia in vistas[chave]:
                    continue
                vistas[chave].add(grafia)
                grafias[chave].append(grafia)
        del bruto
    return grafias


def palavras_do_vocab(pecas: list[str]) -> set[str]:
    """Forma tratada de cada peça inteira. Caixa e acento não contam."""

    chaves: set[str] = set()
    for peca in pecas:
        if not peca or peca.startswith("##") or peca.startswith("["):
            continue
        chave = trata_palavra(peca)
        if chave:
            chaves.add(chave)
    return chaves


def ja_no_tokenizer(grafia: str, vocab: set[str], conhecidas: set[str]) -> bool:
    if grafia in vocab or f"##{grafia}" in vocab:
        return True
    chave = trata_palavra(grafia)
    return bool(chave) and chave in conhecidas


def separar_grafias(
    grafias: list[str], vocab: set[str], conhecidas: set[str]
) -> tuple[list[str], list[str], int | None]:
    novas: list[str] = []
    cobertas: list[str] = []
    menor: int | None = None
    for grafia in grafias:
        if ja_no_tokenizer(grafia, vocab, conhecidas):
            cobertas.append(grafia)
            continue
        partes = partes_wordpiece(vocab, grafia)
        novas.append(grafia)
        quantidade = None if partes is None else len(partes)
        if quantidade is not None and (menor is None or quantidade < menor):
            menor = quantidade
    return novas, cobertas, menor


def piso_de(vagas: int, tipos: int, fracao: float) -> tuple[int, int]:
    pedido = max(1, int(vagas * fracao)) if vagas and tipos else 0
    efetivo = pedido
    while efetivo > 0 and efetivo * tipos > vagas:
        efetivo -= 1
    return pedido, efetivo


def escolher(
    registros: dict[str, dict],
    documentos: dict[str, int],
    vagas: int,
    fracao: float,
) -> tuple[list[str], dict[str, int], int, int, int]:
    tipos = sorted({tipo for item in registros.values() for tipo in item["por_tipo"]})
    pedido, efetivo = piso_de(vagas, len(tipos), fracao)
    escolhidas: list[str] = []
    usadas: set[str] = set()
    vagas_tipo: dict[str, int] = {}
    for tipo in sorted(tipos, key=lambda nome: (documentos.get(nome, 0), nome)):
        ranking = sorted(
            (tratada for tratada, item in registros.items() if item["por_tipo"].get(tipo, 0) > 0),
            key=lambda tratada: (-registros[tratada]["por_tipo"][tipo], -registros[tratada]["score"], tratada),
        )
        pegou = 0
        for tratada in ranking:
            if pegou >= efetivo or len(escolhidas) >= vagas:
                break
            if tratada in usadas:
                continue
            usadas.add(tratada)
            escolhidas.append(tratada)
            pegou += 1
        vagas_tipo[tipo] = pegou
    antes = len(escolhidas)
    if len(escolhidas) < vagas:
        for tratada in sorted(registros, key=lambda item: (-registros[item]["score"], item)):
            if tratada in usadas:
                continue
            usadas.add(tratada)
            escolhidas.append(tratada)
            if len(escolhidas) >= vagas:
                break
    return escolhidas, vagas_tipo, pedido, efetivo, len(escolhidas) - antes


def diferenca_pecas(pecas_alvo: list[str], pecas_referencia: list[str]) -> dict:
    conjunto_alvo = set(pecas_alvo)
    conjunto_referencia = set(pecas_referencia)
    so_alvo = sorted(conjunto_alvo - conjunto_referencia)
    so_referencia = sorted(conjunto_referencia - conjunto_alvo)
    return {
        "pecas_alvo": len(pecas_alvo),
        "pecas_referencia": len(pecas_referencia),
        "so_no_alvo": so_alvo,
        "so_na_referencia": so_referencia,
    }


def montar(
    alvo: str,
    referencia: str,
    arquivo_alvo: str,
    arquivo_referencia: str,
    pecas_alvo: list[str],
    pecas_referencia: list[str],
    registros: dict[str, dict],
    grafias: dict[str, list[str]],
    documentos: dict[str, int],
    novos: int,
    fracao: float,
    min_corpo: int,
    min_letras: int,
) -> dict:
    vocab = set(pecas_alvo)
    conhecidas = palavras_do_vocab(pecas_alvo)
    ausentes: dict[str, dict] = {}
    for tratada, item in registros.items():
        novas, cobertas, menor = separar_grafias(grafias.get(tratada) or [], vocab, conhecidas)
        if not novas:
            continue
        copiado = dict(item)
        copiado["grafias"] = novas
        copiado["grafias_no_vocab"] = cobertas
        copiado["min_partes"] = menor
        ausentes[tratada] = copiado
    escolhidas, vagas_tipo, pedido, efetivo, resto = escolher(ausentes, documentos, novos, fracao)
    termos = []
    for tratada in escolhidas:
        item = ausentes[tratada]
        termos.append(
            {
                "tratada": tratada,
                "score": round(item["score"], 3),
                "ocorrencias": item["ocorrencias"],
                "por_secao": item["por_secao"],
                "por_tipo": {tipo: round(valor, 3) for tipo, valor in sorted(item["por_tipo"].items())},
                "grafias": item["grafias"],
                "grafias_no_vocab": item["grafias_no_vocab"],
                "min_partes": item["min_partes"],
            }
        )
    tokens = diferenca_pecas(pecas_alvo, pecas_referencia)
    payload = {
        "alvo": alvo,
        "referencia": referencia,
        "arquivo_alvo": arquivo_alvo,
        "arquivo_referencia": arquivo_referencia,
        "pecas_alvo": tokens["pecas_alvo"],
        "pecas_referencia": tokens["pecas_referencia"],
        "so_no_alvo": tokens["so_no_alvo"],
        "so_na_referencia": tokens["so_na_referencia"],
        "vagas": novos,
        "retificacao": fracao,
        "retificacao_base": "vagas",
        "piso_pedido": pedido,
        "piso_efetivo": efetivo,
        "min_letras": min_letras,
        "min_corpo": min_corpo,
        "pesos": {"corpo": 1.5, "cabecalho": 1.0, "assinatura_rodape": 0.5},
        "ausentes_elegiveis": len(ausentes),
        "vagas_de_tipo": vagas_tipo,
        "resto_por_score": resto,
        "termos": termos,
        "arquitetura": "secoes",
        "termos_tratados": len(termos),
        "candidatos_frequentes": [],
        "vocab_extensao": [],
    }
    return aplicar_vocab_extensao(payload, grafias, pecas_alvo)


def aplicar_vocab_extensao(payload: dict, grafias: dict[str, list[str]], pecas_alvo: list[str]) -> dict:
    """Cada tratada escolhida abre os três dicionários. A extensão é essa lista."""

    vocab = set(pecas_alvo)
    conhecidas = palavras_do_vocab(pecas_alvo)
    linhas = []
    vistas: set[str] = set()
    for item in payload.get("termos") or []:
        novas, cobertas, menor = separar_grafias(grafias.get(item["tratada"]) or [], vocab, conhecidas)
        item["grafias"] = novas
        item["grafias_no_vocab"] = cobertas
        item["min_partes"] = menor
        for grafia in novas:
            if grafia in vistas:
                continue
            vistas.add(grafia)
            linhas.append(
                {"termo": grafia, "contagem": int(item["ocorrencias"]), "tratada": item["tratada"]}
            )
    payload["candidatos_frequentes"] = linhas
    payload["vocab_extensao"] = [linha["termo"] for linha in linhas]
    payload["termos_tratados"] = len(payload.get("termos") or [])
    return payload


def completar_diffs(cache: Path, saida: Path) -> None:
    diffs = sorted(saida.glob("*_diff.json"))
    if not diffs:
        raise SystemExit(f"Nenhum diff em {saida}.")
    payloads: list[tuple[Path, dict]] = []
    chaves: set[str] = set()
    for caminho in diffs:
        payload = json.loads(caminho.read_text(encoding="utf-8"))
        if not isinstance(payload, dict) or not payload.get("termos") or not payload.get("arquivo_alvo"):
            continue
        payloads.append((caminho, payload))
        chaves.update(str(item["tratada"]) for item in payload["termos"])
    if not payloads:
        raise SystemExit(f"Nenhum diff com termos em {saida}.")
    grafias = juntar_grafias(cache, chaves)
    for caminho, payload in payloads:
        arquivo = Path(str(payload["arquivo_alvo"]))
        pecas = pecas_de_json(arquivo) if arquivo.suffix == ".json" else pecas_de_texto(arquivo)
        aplicar_vocab_extensao(payload, grafias, pecas)
        caminho.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        print(
            json.dumps(
                {
                    "diff": str(caminho),
                    "termos": payload["termos_tratados"],
                    "vocab_extensao": len(payload["vocab_extensao"]),
                },
                ensure_ascii=False,
            ),
            flush=True,
        )


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Filtra o corpus pelas peças ausentes do tokenizer alvo")
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--saida", type=Path, default=None)
    parser.add_argument("--alvo", action="append", default=None)
    parser.add_argument("--referencia", default=None)
    parser.add_argument("--novos", type=int, default=NOVOS)
    parser.add_argument("--fracao", type=float, default=FRACAO)
    parser.add_argument("--min-corpo", type=int, default=MIN_CORPO)
    parser.add_argument("--min-letras", type=int, default=MIN_LETRAS)
    parser.add_argument("--completar", action="store_true")
    parser.add_argument("--executar", action="store_true")
    args = parser.parse_args()
    saida = args.saida or args.cache
    if args.completar:
        completar_diffs(args.cache, saida)
        return
    if not args.executar:
        print("Cache não filtrado. Repita com --executar.")
        return
    if args.novos < 1:
        raise SystemExit("--novos precisa ser ao menos 1.")
    cache = args.cache
    profiling = cache / "profiling_palavras.jsonl"
    manifesto_caminho = cache / "manifesto.json"
    if not profiling.is_file() or not manifesto_caminho.is_file():
        raise SystemExit(f"Cache incompleto em {cache}. Rode o 01.5 antes.")
    for nome in SECOES:
        if not (cache / f"dic_corpus_{nome}.json").is_file():
            raise SystemExit(f"Falta dic_corpus_{nome}.json em {cache}.")
    alvos = list(args.alvo or ALVOS)
    modulo = preparar()
    manifesto = json.loads(manifesto_caminho.read_text(encoding="utf-8"))
    documentos = {str(tipo): int(quantidade) for tipo, quantidade in (manifesto.get("documentos_por_tipo") or {}).items()}
    print(json.dumps({"profiling": str(profiling)}, ensure_ascii=False), flush=True)
    registros = ler_profiling(profiling, modulo, args.min_corpo, args.min_letras)
    print(json.dumps({"elegiveis_corpo": len(registros)}, ensure_ascii=False), flush=True)
    grafias = juntar_grafias(cache, set(registros))
    vocabularios = {alvo: resolver_vocab(alvo) for alvo in alvos}
    if args.referencia:
        vocabularios.setdefault(args.referencia, resolver_vocab(args.referencia))
    saida.mkdir(parents=True, exist_ok=True)
    for alvo in alvos:
        referencia = args.referencia or next((outro for outro in alvos if outro != alvo), alvo)
        arquivo_alvo, pecas_alvo = vocabularios[alvo]
        arquivo_referencia, pecas_referencia = vocabularios[referencia]
        payload = montar(
            alvo,
            referencia,
            arquivo_alvo,
            arquivo_referencia,
            pecas_alvo,
            pecas_referencia,
            registros,
            grafias,
            documentos,
            args.novos,
            args.fracao,
            args.min_corpo,
            args.min_letras,
        )
        destino = saida / f"{slug_de(alvo)}_diff.json"
        destino.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        print(
            json.dumps(
                {
                    "diff": str(destino),
                    "pecas_alvo": payload["pecas_alvo"],
                    "pecas_referencia": payload["pecas_referencia"],
                    "so_no_alvo": len(payload["so_no_alvo"]),
                    "so_na_referencia": len(payload["so_na_referencia"]),
                    "ausentes_elegiveis": payload["ausentes_elegiveis"],
                    "termos": payload["termos_tratados"],
                    "grafias": len(payload["candidatos_frequentes"]),
                    "piso_pedido": payload["piso_pedido"],
                    "piso_efetivo": payload["piso_efetivo"],
                    "resto_por_score": payload["resto_por_score"],
                },
                ensure_ascii=False,
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
