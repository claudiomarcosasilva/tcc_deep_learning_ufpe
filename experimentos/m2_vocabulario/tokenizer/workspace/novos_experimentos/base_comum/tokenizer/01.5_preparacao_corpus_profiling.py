#!/usr/bin/env python3
"""Prepara o cache de palavras por seção, com a grafia original.

Lê `segmentados/json`, um documento por arquivo, e separa cabeçalho, corpo
e assinatura. A superfície conserva caixa e acento. A chave tratada só serve
para reunir as grafias. O cache fica no depósito do tokenizer. Sem
`--refazer`, a leitura seguinte reabre esses arquivos.

O peso da palavra tratada é 1,5 no corpo, 1 no cabeçalho e 0,5 na
assinatura. A seleção de 6.000 reparte as vagas pela proporção do último
parêntese do nome do arquivo e garante a cada tipo pelo menos 25% da vaga
média. Número de processo não entra nessa seleção. O passe no acervo
completo fica no servidor de treino.

    python3 novos_experimentos/base_comum/tokenizer/01.5_preparacao_corpus_profiling.py \
        --origem $TCC_ACERVO/segmentados/json \
        --saida $TCC_DEPOSITO/m2_vocabulario/tokenizer/corpus_secoes \
        --limite 20000 --executar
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

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(1, str(Path(__file__).resolve().parents[1]))
sys.path.insert(1, str(Path(__file__).resolve().parents[3] / "scripts_experimentos"))

from _comum.tipo_documento import tipo_canonico  # noqa: E402
from grafia import PESOS, SECOES, parece_numero, superficie, trata_palavra  # noqa: E402
from protocolo import em_demiurgo  # noqa: E402

CACHE = adiado(lambda: deposito('m2_vocabulario', 'tokenizer', 'corpus_secoes'))
VAGAS = 6000
RETIFICACAO = 0.25
MIN_CONTAGEM = 20
MIN_TAMANHO = 4
CONECTIVOS = {
    "para",
    "como",
    "mais",
    "pela",
    "pelo",
    "este",
    "esta",
    "esse",
    "essa",
    "isso",
    "aqui",
    "entre",
    "sobre",
    "quando",
    "onde",
    "tambem",
    "pelo",
    "pela",
    "seus",
    "suas",
    "nao",
    "sao",
    "foi",
    "ser",
    "ter",
    "tem",
    "dos",
    "das",
    "nos",
    "nas",
    "com",
    "que",
    "por",
    "uma",
    "uns",
}


def recusar_acervo(caminho: Path, limite: int) -> None:
    texto = str(caminho)
    if "dados_experimentos_mini" in texto:
        return
    if limite > 0 and limite <= 20000:
        return
    if em_demiurgo() and ("dados_experimentos" in texto or texto.startswith("/datasets")):
        raise SystemExit(
            "No Demiurgo use dados_experimentos_mini ou --limite até 20000. "
            "O acervo segmentado completo fica no servidor de treino."
        )


def listar_json(origem: Path, limite: int) -> list[Path]:
    if not origem.is_dir():
        raise SystemExit(f"A origem não é uma pasta: {origem}")
    arquivos = sorted(caminho for caminho in origem.glob("*.json") if caminho.is_file())
    if not arquivos:
        for filho in sorted(origem.iterdir()):
            if filho.is_dir():
                arquivos.extend(sorted(neto for neto in filho.glob("*.json") if neto.is_file()))
    if limite > 0:
        return arquivos[:limite]
    return arquivos


def secoes_de(registro: dict) -> dict[str, str]:
    bruto = registro.get("textos") or registro.get("secoes") or {}
    if not isinstance(bruto, dict):
        return {nome: "" for nome in SECOES}
    saida = {}
    for nome in SECOES:
        texto = bruto.get(nome) or ""
        saida[nome] = texto if isinstance(texto, str) else ""
    return saida


def tipo_de(registro: dict, caminho: Path) -> tuple[str, bool]:
    """Classe pelo último parêntese do arquivo.

    O JSON às vezes gravou `tipo_documento` com o primeiro parêntese.
    A vaga usa o último, o mesmo critério da amostra de corpos.
    """

    canonico = tipo_canonico(caminho.stem)
    bruto = registro.get("tipo_documento")
    diverge = isinstance(bruto, str) and bool(bruto.strip()) and bruto.strip() != canonico
    return canonico, diverge


def cotas_tipo(documentos: dict[str, int], vagas: int, retificacao: float) -> dict[str, int]:
    tipos = [nome for nome, quantidade in documentos.items() if quantidade > 0]
    if not tipos or vagas <= 0:
        return {}
    total = sum(documentos[nome] for nome in tipos) or 1
    proporcional = {nome: vagas * documentos[nome] / total for nome in tipos}
    base = {nome: int(proporcional[nome]) for nome in tipos}
    resto = vagas - sum(base.values())
    for nome in sorted(tipos, key=lambda item: proporcional[item] - base[item], reverse=True):
        if resto <= 0:
            break
        base[nome] += 1
        resto -= 1
    piso = max(1, int((vagas / len(tipos)) * retificacao))
    while piso > 0 and piso * len(tipos) > vagas:
        piso -= 1
    falta = 0
    for nome in tipos:
        if base[nome] < piso:
            falta += piso - base[nome]
            base[nome] = piso
    doadores = sorted(tipos, key=lambda nome: base[nome], reverse=True)
    cursor = 0
    guardas = 0
    teto = vagas * len(tipos) + 8
    while falta > 0 and doadores and guardas < teto:
        nome = doadores[cursor % len(doadores)]
        if base[nome] > piso:
            base[nome] -= 1
            falta -= 1
        cursor += 1
        guardas += 1
    return base


def entra_na_selecao(tratada: str, conta: int) -> bool:
    return (
        conta >= MIN_CONTAGEM
        and len(tratada) >= MIN_TAMANHO
        and not parece_numero(tratada)
        and tratada not in CONECTIVOS
    )


def selecionar(
    score_tipo: dict[str, Counter],
    score_total: Counter,
    ocorrencias: Counter,
    documentos: dict[str, int],
    vagas: int,
    retificacao: float,
) -> list[str]:
    elegivel = [tratada for tratada, conta in ocorrencias.items() if entra_na_selecao(tratada, conta)]
    por_tipo = {
        tipo: sorted(
            (tratada for tratada in elegivel if score_tipo[tipo][tratada] > 0),
            key=lambda tratada: (-score_tipo[tipo][tratada], tratada),
        )
        for tipo in documentos
    }
    cotas = cotas_tipo(documentos, vagas, retificacao)
    escolhidas: list[str] = []
    usadas: set[str] = set()
    for tipo in sorted(cotas, key=lambda nome: (cotas[nome], documentos[nome])):
        pegou = 0
        for tratada in por_tipo.get(tipo, []):
            if pegou >= cotas[tipo] or len(escolhidas) >= vagas:
                break
            if tratada in usadas:
                continue
            usadas.add(tratada)
            escolhidas.append(tratada)
            pegou += 1
    if len(escolhidas) < vagas:
        for tratada in sorted(elegivel, key=lambda item: (-score_total[item], item)):
            if tratada in usadas:
                continue
            usadas.add(tratada)
            escolhidas.append(tratada)
            if len(escolhidas) >= vagas:
                break
    return escolhidas


def cache_pronto(saida: Path, origem: Path, limite: int) -> bool:
    manifesto = saida / "manifesto.json"
    if not manifesto.is_file():
        return False
    bruto = json.loads(manifesto.read_text(encoding="utf-8"))
    return (
        bruto.get("origem") == str(origem)
        and int(bruto.get("limite") or 0) == limite
        and (saida / "selecao_6000.json").is_file()
        and all((saida / f"dic_corpus_{nome}.json").is_file() for nome in SECOES)
    )


def varrer(origem: Path, limite: int) -> dict:
    arquivos = listar_json(origem, limite)
    if len(arquivos) < 1:
        raise SystemExit(f"Nenhum JSON em {origem}.")
    dicionarios: dict[str, dict[str, set[str]]] = {nome: defaultdict(set) for nome in SECOES}
    contagem_grafia: dict[str, Counter] = {nome: Counter() for nome in SECOES}
    ocorrencias: Counter = Counter()
    score_total: Counter = Counter()
    score_tipo: dict[str, Counter] = defaultdict(Counter)
    documentos_tipo: Counter = Counter()
    documentos = 0
    divergencias = 0
    for caminho in arquivos:
        try:
            registro = json.loads(caminho.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(registro, dict):
            continue
        tipo, diverge = tipo_de(registro, caminho)
        if diverge:
            divergencias += 1
        documentos_tipo[tipo] += 1
        documentos += 1
        for nome in SECOES:
            peso = PESOS[nome]
            for token in secoes_de(registro)[nome].split():
                for palavra in superficie(token):
                    tratada = trata_palavra(palavra)
                    if not tratada:
                        continue
                    dicionarios[nome][tratada].add(palavra)
                    contagem_grafia[nome][palavra] += 1
                    ocorrencias[tratada] += 1
                    score_total[tratada] += peso
                    score_tipo[tipo][tratada] += peso
        if documentos % 20000 == 0:
            print(json.dumps({"documentos": documentos}, ensure_ascii=False), flush=True)
    return {
        "documentos": documentos,
        "arquivos": len(arquivos),
        "dicionarios": dicionarios,
        "contagem_grafia": contagem_grafia,
        "ocorrencias": ocorrencias,
        "score_total": score_total,
        "score_tipo": score_tipo,
        "documentos_tipo": documentos_tipo,
        "divergencias_tipo_documento": divergencias,
    }


def gravar_cache(saida: Path, origem: Path, limite: int, estado: dict, vagas: int) -> dict:
    saida.mkdir(parents=True, exist_ok=True)
    for nome in SECOES:
        dicionario = {
            tratada: sorted(
                estado["dicionarios"][nome][tratada],
                key=lambda grafia: (-estado["contagem_grafia"][nome][grafia], grafia),
            )
            for tratada in estado["dicionarios"][nome]
        }
        (saida / f"dic_corpus_{nome}.json").write_text(
            json.dumps(dicionario, ensure_ascii=False),
            encoding="utf-8",
        )
        superficies = sorted({grafia for grafias in dicionario.values() for grafia in grafias})
        (saida / f"corpus_{nome}.txt").write_text(
            "\n".join(superficies) + ("\n" if superficies else ""),
            encoding="utf-8",
        )
    escolhidas = selecionar(
        estado["score_tipo"],
        estado["score_total"],
        estado["ocorrencias"],
        dict(estado["documentos_tipo"]),
        vagas,
        RETIFICACAO,
    )
    termos = []
    for tratada in escolhidas:
        grafias: list[str] = []
        vistas: set[str] = set()
        por_secao = {}
        for nome in SECOES:
            por_secao[nome] = sum(
                estado["contagem_grafia"][nome][grafia] for grafia in estado["dicionarios"][nome].get(tratada, ())
            )
            for grafia in estado["dicionarios"][nome].get(tratada, ()):
                if grafia not in vistas:
                    vistas.add(grafia)
                    grafias.append(grafia)
        grafias.sort(
            key=lambda grafia: (
                -sum(estado["contagem_grafia"][nome][grafia] for nome in SECOES),
                grafia,
            )
        )
        termos.append(
            {
                "tratada": tratada,
                "score": round(estado["score_total"][tratada], 3),
                "ocorrencias": estado["ocorrencias"][tratada],
                "por_secao": por_secao,
                "grafias": grafias,
            }
        )
    selecao = {
        "vagas": vagas,
        "retificacao": RETIFICACAO,
        "pesos": PESOS,
        "min_contagem": MIN_CONTAGEM,
        "termos": termos,
    }
    (saida / "selecao_6000.json").write_text(
        json.dumps(selecao, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    with (saida / "profiling_palavras.jsonl").open("w", encoding="utf-8") as handle:
        for tratada, conta in estado["ocorrencias"].most_common():
            linha = {
                "tratada": tratada,
                "ocorrencias": conta,
                "score": round(estado["score_total"][tratada], 3),
                "por_secao": {
                    nome: sum(
                        estado["contagem_grafia"][nome][grafia]
                        for grafia in estado["dicionarios"][nome].get(tratada, ())
                    )
                    for nome in SECOES
                },
                "por_tipo": {
                    tipo: round(estado["score_tipo"][tipo][tratada], 3)
                    for tipo in estado["score_tipo"]
                    if estado["score_tipo"][tipo][tratada] > 0
                },
            }
            handle.write(json.dumps(linha, ensure_ascii=False) + "\n")
    manifesto = {
        "origem": str(origem),
        "limite": limite,
        "documentos": estado["documentos"],
        "arquivos_lidos": estado["arquivos"],
        "pesos": PESOS,
        "retificacao": RETIFICACAO,
        "vagas": vagas,
        "min_contagem": MIN_CONTAGEM,
        "documentos_por_tipo": dict(estado["documentos_tipo"]),
        "divergencias_tipo_documento": estado["divergencias_tipo_documento"],
        "tipo": "ultimo_parentese",
        "chaves_por_secao": {nome: len(estado["dicionarios"][nome]) for nome in SECOES},
        "termos_selecionados": len(termos),
        "grafias_selecionadas": sum(len(item["grafias"]) for item in termos),
    }
    (saida / "manifesto.json").write_text(
        json.dumps(manifesto, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return manifesto


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Cache de corpus por seção e profiling")
    parser.add_argument("--origem", type=Path, required=True)
    parser.add_argument("--saida", type=Path, default=CACHE)
    parser.add_argument("--limite", type=int, default=0)
    parser.add_argument("--vagas", type=int, default=VAGAS)
    parser.add_argument("--refazer", action="store_true")
    parser.add_argument("--executar", action="store_true")
    args = parser.parse_args()
    if not args.executar:
        print("Cache não lido. Repita com --executar.")
        return
    recusar_acervo(args.origem, args.limite)
    if not args.refazer and cache_pronto(args.saida, args.origem, args.limite):
        manifesto = json.loads((args.saida / "manifesto.json").read_text(encoding="utf-8"))
        print(json.dumps({"cache": str(args.saida), **manifesto}, ensure_ascii=False))
        return
    estado = varrer(args.origem, args.limite)
    manifesto = gravar_cache(args.saida, args.origem, args.limite, estado, args.vagas)
    print(json.dumps(manifesto, ensure_ascii=False))


if __name__ == "__main__":
    main()
