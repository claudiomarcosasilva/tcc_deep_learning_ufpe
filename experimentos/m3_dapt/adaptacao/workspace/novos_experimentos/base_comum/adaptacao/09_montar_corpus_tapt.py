#!/usr/bin/env python3
"""Monta o corpus de MLM do DAPT a partir do JSON segmentado.

Cada linha traz o campo `text` e sempre inclui o corpo. A vista vem da
receita `extrategia{N}.json`: corpo, cabeçalho+corpo, corpo+assinatura,
integral, ou a borda da estratégia 9. Não grava as marcas
`[CABECALHO]`, `[CORPO]` e `[ASSINATURA_RODAPE]`.

A ordem `intercalada` embaralha dentro do tipo e alterna os tipos.
`bloco_por_proximidade` esgota um tipo antes do próximo, com acórdãos,
sentenças e decisões em blocos vizinhos. As duas ordens são fatores
distintos. O MLM dos seis pares lê um único `corpus.jsonl`; o campo
passa em `--campo text`.

No Demiurgo a sonda fica em 20.000 itens, sobre `dados_experimentos_mini`.
O jsonl de 1.052.000 nasce no servidor de treino com `--confirmar`.

    python3 novos_experimentos/base_comum/adaptacao/09_montar_corpus_tapt.py \
        --origem $TCC_REPO/dados_experimentos_mini/segmentados/json \
        --estrategia 3 --limite 20000

    python3 novos_experimentos/base_comum/adaptacao/09_montar_corpus_tapt.py \
        --origem $TCC_ACERVO/segmentados/json \
        --estrategia 3 --confirmar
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
            from _comum.hosts import acervo as _acervo, adiado as _adiado, deposito as _deposito
            return _acervo, _deposito, _adiado
    raise SystemExit("Defina a variável TCC_ACERVO.")


def acervo(*partes):
    return _ligar_tcc()[0](*partes)


def deposito(*partes):
    return _ligar_tcc()[1](*partes)


def adiado(fabrica):
    return _ligar_tcc()[2](fabrica)


import json
import math
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(1, str(Path(__file__).resolve().parents[1]))
sys.path.insert(1, str(Path(__file__).resolve().parents[3] / "scripts_experimentos"))

from _comum.tipo_documento import familia, tipo_canonico  # noqa: E402
from protocolo import REPO, em_demiurgo  # noqa: E402

DEPOSITO = adiado(lambda: deposito('m3_dapt', 'adaptacao'))
SONDA = 20_000
N_ITENS = 1_052_000
MIN_CHARS = 40
VISTAS = ("corpo", "cabecalho_corpo", "corpo_assinatura", "integral", "borda")
PROPORCOES = ("frequencia", "temperatura_0.5", "uniforme")
ORDENS = ("intercalada", "bloco_por_proximidade")
ORDEM_FAMILIA = (
    "acordao",
    "sentenca",
    "decisao",
    "despacho",
    "ato",
    "certidao",
    "intimacao",
    "audiencia",
    "calculo",
    "outros",
)
MARCAS = ("[CABECALHO]", "[CORPO]", "[ASSINATURA_RODAPE]")


def _base(numero: int, vistas: dict[str, float], proporcao: str, ordem: str) -> dict:
    return {
        "numero": numero,
        "vistas": vistas,
        "proporcao_tipo": proporcao,
        "ordem": ordem,
        "n_itens": N_ITENS,
        "min_chars_corpo": MIN_CHARS,
        "marcas_secao": False,
    }


def receitas_canonicas() -> dict[int, dict]:
    """As nove misturas. A 3 é a que os seis MLM leem primeiro."""

    return {
        1: _base(1, {"corpo": 1.0}, "frequencia", "intercalada"),
        2: _base(2, {"integral": 1.0}, "frequencia", "intercalada"),
        3: _base(3, {"corpo": 0.7, "cabecalho_corpo": 0.3}, "frequencia", "intercalada"),
        4: _base(4, {"corpo": 0.7, "corpo_assinatura": 0.3}, "frequencia", "intercalada"),
        5: _base(
            5,
            {"corpo": 0.7, "cabecalho_corpo": 0.15, "corpo_assinatura": 0.15},
            "frequencia",
            "intercalada",
        ),
        6: _base(6, {"cabecalho_corpo": 0.7, "corpo_assinatura": 0.3}, "frequencia", "intercalada"),
        7: _base(7, {"corpo": 1.0}, "temperatura_0.5", "intercalada"),
        8: {
            "numero": 8,
            "regra": "comprimento",
            "limiar_palavras_corpo": 512,
            "vistas_curta": {"integral": 1.0},
            "vistas_longa": {"corpo": 0.7, "cabecalho_corpo": 0.3},
            "proporcao_tipo": "frequencia",
            "ordem": "intercalada",
            "n_itens": N_ITENS,
            "min_chars_corpo": MIN_CHARS,
            "marcas_secao": False,
        },
        9: {
            **_base(9, {"integral": 0.5, "corpo": 0.25, "borda": 0.25}, "frequencia", "intercalada"),
            "borda_inicio_corpo": 400,
            "borda_fim_corpo": 200,
        },
    }


def repartir(pesos: dict[str, float], total: int) -> dict[str, int]:
    nomes = [nome for nome, peso in pesos.items() if peso > 0]
    if total < 0:
        raise SystemExit("A cota de itens não pode ser negativa.")
    if total == 0 or not nomes:
        return {}
    soma = sum(pesos[nome] for nome in nomes)
    bruto = {nome: total * pesos[nome] / soma for nome in nomes}
    base = {nome: int(bruto[nome]) for nome in nomes}
    falta = total - sum(base.values())
    ordem = sorted(nomes, key=lambda nome: (bruto[nome] - base[nome], nome), reverse=True)
    for indice in range(falta):
        base[ordem[indice % len(ordem)]] += 1
    return base


def validar_receita(receita: dict) -> dict:
    if not isinstance(receita, dict):
        raise SystemExit("A estratégia é um objeto JSON.")
    if receita.get("marcas_secao") is not False:
        raise SystemExit("marcas_secao fica false. O MLM não recebe as marcas de seção.")
    proporcao = receita.get("proporcao_tipo")
    ordem = receita.get("ordem")
    if proporcao not in PROPORCOES:
        raise SystemExit(f"proporcao_tipo é uma de {', '.join(PROPORCOES)}.")
    if ordem not in ORDENS:
        raise SystemExit(f"ordem é uma de {', '.join(ORDENS)}.")
    if int(receita.get("min_chars_corpo") or 0) < 1:
        raise SystemExit("min_chars_corpo tem de ser positivo.")
    if int(receita.get("n_itens") or 0) < 1:
        raise SystemExit("n_itens tem de ser positivo.")
    if receita.get("regra") == "comprimento":
        if int(receita.get("limiar_palavras_corpo") or 0) < 1:
            raise SystemExit("A regra de comprimento pede limiar_palavras_corpo positivo.")
        for chave in ("vistas_curta", "vistas_longa"):
            _fracoes(receita.get(chave), chave)
        return receita
    if receita.get("regra") not in (None, "vistas"):
        raise SystemExit("A regra da estratégia é comprimento ou a tabela de vistas.")
    _fracoes(receita.get("vistas"), "vistas")
    if "borda" in receita.get("vistas", {}):
        if int(receita.get("borda_inicio_corpo") or 0) < 1 or int(receita.get("borda_fim_corpo") or 0) < 1:
            raise SystemExit("A vista borda pede borda_inicio_corpo e borda_fim_corpo positivos.")
    return receita


def _fracoes(bruto: object, nome: str) -> None:
    if not isinstance(bruto, dict) or not bruto:
        raise SystemExit(f"{nome} é um mapa de vistas com frações que somam 1.")
    soma = 0.0
    for vista, fracao in bruto.items():
        if vista not in VISTAS:
            raise SystemExit(f"Vista desconhecida em {nome}: {vista}.")
        if not isinstance(fracao, (int, float)) or fracao < 0:
            raise SystemExit(f"A fração de {vista} não pode ser negativa.")
        soma += float(fracao)
    if abs(soma - 1.0) > 1e-6:
        raise SystemExit(f"As frações de {nome} somam {soma:.6f}. O esperado é 1.")


def carregar_receita(deposito: Path, numero: int) -> tuple[dict, Path]:
    if numero not in receitas_canonicas():
        raise SystemExit("A estratégia é um número de 1 a 9.")
    caminho = deposito / f"extrategia{numero}.json"
    if not caminho.is_file():
        deposito.mkdir(parents=True, exist_ok=True)
        caminho.write_text(
            json.dumps(receitas_canonicas()[numero], ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    receita = json.loads(caminho.read_text(encoding="utf-8"))
    receita["numero"] = numero
    return validar_receita(receita), caminho


def gravar_receitas(deposito: Path) -> list[str]:
    deposito.mkdir(parents=True, exist_ok=True)
    gravadas = []
    for numero, receita in receitas_canonicas().items():
        caminho = deposito / f"extrategia{numero}.json"
        if caminho.exists():
            continue
        caminho.write_text(json.dumps(receita, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        gravadas.append(str(caminho))
    return gravadas


def recusar_passe(origem: Path, n_itens: int, confirmar: bool) -> None:
    texto = str(origem)
    mini = "dados_experimentos_mini" in texto
    acervo = (not mini) and ("dados_experimentos" in texto or texto.startswith("/datasets"))
    if em_demiurgo() and acervo:
        raise SystemExit(
            "No Demiurgo aponte para dados_experimentos_mini. "
            "O jsonl de 1.052.000 nasce no servidor de treino."
        )
    if n_itens <= SONDA:
        return
    if em_demiurgo():
        raise SystemExit(
            "No Demiurgo a sonda fica em --limite até 20000. "
            "O passe de 1.052.000 pede o servidor de treino e --confirmar."
        )
    if not confirmar:
        raise SystemExit("Passe --confirmar para materializar mais de 20000 itens.")


def listar_json(origem: Path) -> list[Path]:
    if not origem.is_dir():
        raise SystemExit(f"A origem é a pasta de JSON segmentado: {origem}")
    arquivos = [caminho for caminho in origem.iterdir() if caminho.is_file() and caminho.suffix == ".json"]
    if not arquivos:
        for filho in origem.iterdir():
            if filho.is_dir():
                arquivos.extend(
                    caminho for caminho in filho.iterdir() if caminho.is_file() and caminho.suffix == ".json"
                )
    return sorted(arquivos, key=lambda caminho: caminho.name)


def _texto_zona(bruto: object) -> str:
    if not isinstance(bruto, str):
        return ""
    return bruto.strip()


def secoes_de(registro: dict) -> tuple[str, str, str]:
    bruto = registro.get("secoes") or registro.get("textos") or {}
    if not isinstance(bruto, dict):
        return "", "", ""
    return (
        _texto_zona(bruto.get("cabecalho")),
        _texto_zona(bruto.get("corpo")),
        _texto_zona(bruto.get("assinatura_rodape")),
    )


def ler_peca(caminho: Path, min_chars: int) -> tuple[dict | None, str]:
    try:
        registro = json.loads(caminho.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None, "ilegivel"
    if not isinstance(registro, dict):
        return None, "ilegivel"
    cabecalho, corpo, assinatura = secoes_de(registro)
    if len(corpo) < min_chars:
        return None, "corpo_curto"
    tipo = tipo_canonico(caminho.stem)
    bruto = registro.get("tipo_documento")
    tipo_documento = bruto.strip() if isinstance(bruto, str) and bruto.strip() else tipo
    return {
        "id": registro.get("id") or caminho.stem,
        "tipo": tipo,
        "tipo_documento": tipo_documento,
        "familia": familia(tipo),
        "cabecalho": cabecalho,
        "corpo": corpo,
        "assinatura": assinatura,
        "palavras": len(corpo.split()),
    }, "ok"


def juntar(*partes: str) -> str:
    return "\n".join(parte for parte in partes if parte)


def texto_da_vista(peca: dict, vista: str, receita: dict) -> str:
    cabecalho = peca["cabecalho"]
    corpo = peca["corpo"]
    assinatura = peca["assinatura"]
    if vista == "corpo":
        texto = corpo
    elif vista == "cabecalho_corpo":
        texto = juntar(cabecalho, corpo)
    elif vista == "corpo_assinatura":
        texto = juntar(corpo, assinatura)
    elif vista == "integral":
        texto = juntar(cabecalho, corpo, assinatura)
    elif vista == "borda":
        inicio = int(receita.get("borda_inicio_corpo") or 400)
        fim = int(receita.get("borda_fim_corpo") or 200)
        if len(corpo) <= inicio + fim:
            miolo = corpo
        else:
            miolo = corpo[:inicio] + "\n" + corpo[-fim:]
        texto = juntar(cabecalho, miolo, assinatura)
    else:
        raise SystemExit(f"Vista desconhecida: {vista}")
    for marca in MARCAS:
        if marca in texto:
            raise SystemExit(f"O texto da vista {vista} contém a marca {marca}.")
    return texto


def pesos_tipo(grupos: dict[str, list[dict]], proporcao: str) -> dict[str, float]:
    if proporcao == "frequencia":
        return {tipo: float(len(pecas)) for tipo, pecas in grupos.items() if pecas}
    if proporcao == "temperatura_0.5":
        return {tipo: math.sqrt(len(pecas)) for tipo, pecas in grupos.items() if pecas}
    if proporcao == "uniforme":
        return {tipo: 1.0 for tipo, pecas in grupos.items() if pecas}
    raise SystemExit(f"proporcao_tipo desconhecida: {proporcao}")


def _amostrar(pecas: list[dict], quantidade: int, aleatorio: random.Random) -> list[dict]:
    if quantidade <= 0:
        return []
    if not pecas:
        raise SystemExit("A cota pediu um tipo sem peças elegíveis.")
    return aleatorio.choices(pecas, k=quantidade)


def _itens_vista(amostra: list[dict], vista: str) -> list[dict]:
    return [{"peca": peca, "vista": vista} for peca in amostra]


def montar_itens(grupos: dict[str, list[dict]], receita: dict, n_itens: int, aleatorio: random.Random) -> list[dict]:
    pesos = pesos_tipo(grupos, receita["proporcao_tipo"])
    por_tipo: dict[str, list[dict]] = defaultdict(list)
    if receita.get("regra") == "comprimento":
        cotas = repartir(pesos, n_itens)
        limiar = int(receita["limiar_palavras_corpo"])
        curtas = []
        longas = []
        for tipo, quantidade in cotas.items():
            for peca in _amostrar(grupos[tipo], quantidade, aleatorio):
                (longas if peca["palavras"] > limiar else curtas).append(peca)
        aleatorio.shuffle(curtas)
        aleatorio.shuffle(longas)
        for grupo, tabela in (
            (curtas, receita["vistas_curta"]),
            (longas, receita["vistas_longa"]),
        ):
            cursor = 0
            fatias = repartir({nome: float(valor) for nome, valor in tabela.items()}, len(grupo))
            for vista, cota in fatias.items():
                for peca in grupo[cursor : cursor + cota]:
                    por_tipo[peca["tipo"]].append({"peca": peca, "vista": vista})
                cursor += cota
        for bloco in por_tipo.values():
            aleatorio.shuffle(bloco)
    else:
        fatias_vista = repartir({vista: float(fracao) for vista, fracao in receita["vistas"].items()}, n_itens)
        for vista, quantidade in fatias_vista.items():
            cotas = repartir(pesos, quantidade)
            for tipo, cota in cotas.items():
                por_tipo[tipo].extend(_itens_vista(_amostrar(grupos[tipo], cota, aleatorio), vista))
        for bloco in por_tipo.values():
            aleatorio.shuffle(bloco)
    return _ordenar(por_tipo, receita["ordem"])


def _ordenar(por_tipo: dict[str, list[dict]], ordem: str) -> list[dict]:
    if ordem == "intercalada":
        nomes = sorted(por_tipo, key=lambda nome: (-len(por_tipo[nome]), nome))
        cursores = {nome: 0 for nome in nomes}
        total = sum(len(bloco) for bloco in por_tipo.values())
        saida: list[dict] = []
        while len(saida) < total:
            for nome in nomes:
                indice = cursores[nome]
                if indice < len(por_tipo[nome]):
                    saida.append(por_tipo[nome][indice])
                    cursores[nome] = indice + 1
        return saida
    if ordem == "bloco_por_proximidade":
        def chave(nome: str) -> tuple[int, str]:
            familia_nome = por_tipo[nome][0]["peca"]["familia"] if por_tipo[nome] else "outros"
            try:
                posicao = ORDEM_FAMILIA.index(familia_nome)
            except ValueError:
                posicao = len(ORDEM_FAMILIA)
            return posicao, nome

        saida = []
        for nome in sorted(por_tipo, key=chave):
            saida.extend(por_tipo[nome])
        return saida
    raise SystemExit(f"ordem desconhecida: {ordem}")


def _percentil(ordenados: list[int], fracao: float) -> float:
    if not ordenados:
        return 0.0
    if len(ordenados) == 1:
        return float(ordenados[0])
    posicao = (len(ordenados) - 1) * fracao
    baixo = int(posicao)
    alto = min(baixo + 1, len(ordenados) - 1)
    peso = posicao - baixo
    return ordenados[baixo] * (1.0 - peso) + ordenados[alto] * peso


def perfil_origem(grupos: dict[str, list[dict]]) -> dict[str, dict[str, float]]:
    perfil = {}
    for tipo, pecas in sorted(grupos.items()):
        corpos = sorted(peca["corpo"].__len__() for peca in pecas)
        cabecalhos = sorted(peca["cabecalho"].__len__() for peca in pecas)
        assinaturas = sorted(peca["assinatura"].__len__() for peca in pecas)
        perfil[tipo] = {
            "n": len(pecas),
            "mediana_corpo": _percentil(corpos, 0.5),
            "mediana_cabecalho": _percentil(cabecalhos, 0.5),
            "mediana_assinatura": _percentil(assinaturas, 0.5),
        }
    return perfil


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Monta corpus.jsonl de DAPT para BERT MLM")
    parser.add_argument("--origem", type=Path, help="Pasta segmentados/json, um JSON por documento.")
    parser.add_argument("--estrategia", type=int, help="Número da extrategia, de 1 a 9.")
    parser.add_argument("--deposito", type=Path, default=DEPOSITO, help="Onde ficam extrategiaN.json e, por omissão, o corpus.")
    parser.add_argument("--saida", type=Path, help="Pasta do corpus. Omissão: deposito/corpus_dapt_N.")
    parser.add_argument("--limite", type=int, default=0, help="Sonda. 0 usa n_itens da receita, com teto de 20000 no Demiurgo.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--confirmar", action="store_true", help="Libera mais de 20000 itens no servidor de treino.")
    parser.add_argument("--gravar-receitas", action="store_true", help="Grava extrategia1.json … extrategia9.json que ainda não existam.")
    parser.add_argument("--so-receitas", action="store_true", help="Grava as receitas e não lê o acervo.")
    args = parser.parse_args()

    if args.gravar_receitas or args.so_receitas:
        gravadas = gravar_receitas(args.deposito)
        print(json.dumps({"receitas_gravadas": gravadas}, ensure_ascii=False, indent=2))
        if args.so_receitas or args.estrategia is None:
            return

    if args.origem is None or args.estrategia is None:
        raise SystemExit("Passe --origem e --estrategia, ou --so-receitas.")
    if args.limite < 0:
        raise SystemExit("--limite não pode ser negativo.")

    receita, caminho_receita = carregar_receita(args.deposito, args.estrategia)
    if args.limite:
        n_itens = args.limite
    elif em_demiurgo():
        n_itens = min(int(receita["n_itens"]), SONDA)
    else:
        n_itens = int(receita["n_itens"])
    recusar_passe(args.origem, n_itens, args.confirmar)

    arquivos = listar_json(args.origem)
    if len(arquivos) < 8:
        raise SystemExit(f"A pasta tem {len(arquivos)} JSON. São necessários pelo menos 8.")

    grupos: dict[str, list[dict]] = defaultdict(list)
    divergencias = 0
    contagem_leitura: Counter[str] = Counter()
    for caminho in arquivos:
        peca, estado = ler_peca(caminho, int(receita["min_chars_corpo"]))
        contagem_leitura[estado] += 1
        if peca is None:
            continue
        if peca["tipo_documento"] != peca["tipo"]:
            divergencias += 1
        grupos[peca["tipo"]].append(peca)
    if sum(len(pecas) for pecas in grupos.values()) < 8:
        raise SystemExit(
            f"Só {contagem_leitura['ok']} corpos passaram de {receita['min_chars_corpo']} caracteres."
        )

    aleatorio = random.Random(args.seed)
    for pecas in grupos.values():
        aleatorio.shuffle(pecas)
    itens = montar_itens(grupos, receita, n_itens, aleatorio)
    if len(itens) != n_itens:
        raise SystemExit(f"A montagem devolveu {len(itens)} itens. O pedido era {n_itens}.")

    saida = args.saida or (args.deposito / f"corpus_dapt_{args.estrategia}")
    saida.mkdir(parents=True, exist_ok=True)
    destino = saida / "corpus.jsonl"
    por_vista: Counter[str] = Counter()
    por_tipo: Counter[str] = Counter()
    por_familia: Counter[str] = Counter()
    chars = 0
    chars_por_vista: Counter[str] = Counter()
    with destino.open("w", encoding="utf-8") as handle:
        for item in itens:
            peca = item["peca"]
            vista = item["vista"]
            texto = texto_da_vista(peca, vista, receita)
            linha = {
                "id": peca["id"],
                "tipo": peca["tipo"],
                "tipo_documento": peca["tipo_documento"],
                "familia": peca["familia"],
                "vista": vista,
                "chars": len(texto),
                "text": texto,
            }
            handle.write(json.dumps(linha, ensure_ascii=False) + "\n")
            por_vista[vista] += 1
            por_tipo[peca["tipo"]] += 1
            por_familia[peca["familia"]] += 1
            chars += len(texto)
            chars_por_vista[vista] += len(texto)

    n_origem = sum(len(pecas) for pecas in grupos.values())
    manifesto = {
        "id": "BC-15",
        "origem": str(args.origem),
        "arquivo": str(destino),
        "receita": str(caminho_receita),
        "extrategia": args.estrategia,
        "n_itens": n_itens,
        "n_origem": n_origem,
        "json_lidos": len(arquivos),
        "corpo_curto": contagem_leitura["corpo_curto"],
        "ilegivel": contagem_leitura["ilegivel"],
        "divergencias_tipo_documento": divergencias,
        "ordem": receita["ordem"],
        "proporcao_tipo": receita["proporcao_tipo"],
        "min_chars_corpo": receita["min_chars_corpo"],
        "marcas_secao": False,
        "seed": args.seed,
        "com_reposicao": any(por_tipo[tipo] > len(pecas) for tipo, pecas in grupos.items()),
        "chars": chars,
        "por_vista": dict(por_vista),
        "chars_por_vista": dict(chars_por_vista),
        "por_tipo": dict(por_tipo),
        "por_familia": dict(por_familia),
        "perfil_origem": perfil_origem(grupos),
    }
    (saida / "manifesto.json").write_text(
        json.dumps(manifesto, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "extrategia": args.estrategia,
                "n_itens": n_itens,
                "n_origem": n_origem,
                "por_vista": dict(por_vista),
                "chars": chars,
                "arquivo": str(destino),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
