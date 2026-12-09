#!/usr/bin/env python3
"""Monta o dataset de CPT a partir do profiling, sem ler o jsonl em ordem.

A cota de cada classe segue a temperatura P_i, com piso 1 quando o
tamanho cabe e teto n_medido. O sorteio dentro da classe usa peso_intra.
A partir da 16ª peça com a mesma assinatura (tipo, palavras_gt3,
unicas_gt3) o peso cai para 5%. A escrita intercala os tipos.

DAPT grava cabeçalho, corpo e assinatura nessa ordem. TAPT sorteia
70% canônico, 15% permutado e 15% só corpo, se o corpo tiver pelo
menos 30 palavras. O corpo não sai.

MLM e CLM recebem o mesmo texto. O que muda é o campo proposito.
FT e RL não nascem aqui: o JSON segmentado não traz rótulo nem par
de preferência.

Não lista segmentados/json. Abre o arquivo pelo nome que está no
perfil. Não grava em dados_experimentos, /datasets nem /volume/sdb2.
No Demiurgo o perfil de 1.041.566 linhas é recusado. A sonda usa
profiling_corpus_mini.jsonl.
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


import importlib.util
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

_AQUI = Path(__file__).resolve().parent
_PACOTE = _AQUI if (_AQUI / "03_profiling_corpus.py").is_file() else _AQUI / "dataset_creator"
sys.path.insert(1, str(_PACOTE.parent))

from protocolo import REPO, em_demiurgo, gravar  # noqa: E402

PERFIL_DIR = adiado(lambda: deposito('m3_dapt', 'adaptacao', 'corpus_dapt'))
DEPOSITO = adiado(lambda: deposito('m2_dataset', 'dataset_creator'))
SONDA = 20_000
ASSINATURA_CHEIA = 15
PENALIDADE = 0.05
CORPO_MINIMO = 30


def _profiling():
    caminho = _PACOTE / "03_profiling_corpus.py"
    spec = importlib.util.spec_from_file_location("profiling_corpus", caminho)
    modulo = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(modulo)
    return modulo


PROFILING = _profiling()


def cauda_ruidosa(tipo: str, n_medido: int) -> bool:
    if n_medido != 1:
        return False
    slug = tipo.lstrip("_")
    if slug.startswith("id") and slug[2:].isdigit():
        return True
    return sum(caractere.isdigit() for caractere in slug) >= 6


def distribuir_com_piso(
    pesos: dict[str, float],
    total: int,
    tetos: dict[str, int],
) -> tuple[dict[str, int], int]:
    elegiveis = {tipo: peso for tipo, peso in pesos.items() if tetos.get(tipo, 0) > 0}
    if not elegiveis or total <= 0:
        return {}, 0
    piso = 1 if total >= len(elegiveis) else 0
    base = {tipo: min(tetos[tipo], piso) for tipo in elegiveis}
    falta = total - sum(base.values())
    folga = {tipo: tetos[tipo] - base[tipo] for tipo in elegiveis}
    if falta > 0:
        extra = PROFILING.distribuir(elegiveis, falta, folga)
        for tipo, quantidade in extra.items():
            base[tipo] += quantidade
    return base, piso


def agrupar_temperaturas(
    tipos: dict[str, dict],
) -> tuple[dict[str, float], dict[str, list[str]], dict[str, int]]:
    pesos: dict[str, float] = {}
    membros: dict[str, list[str]] = defaultdict(list)
    for tipo, dados in tipos.items():
        n_medido = int(dados.get("n_medido") or 0)
        grupo = "_outros_cauda_longa" if cauda_ruidosa(tipo, n_medido) else tipo
        pesos[grupo] = pesos.get(grupo, 0.0) + float(dados.get("temperatura") or 0.0)
        membros[grupo].append(tipo)
    tetos = {
        grupo: sum(int(tipos[tipo].get("n_medido") or 0) for tipo in lista)
        for grupo, lista in membros.items()
    }
    return pesos, membros, tetos


def escolher(documentos: list[dict], quantidade: int, aleatorio: random.Random) -> list[dict]:
    if quantidade <= 0 or not documentos:
        return []
    if quantidade >= len(documentos):
        return list(documentos)
    por_assinatura: dict[tuple, list[dict]] = defaultdict(list)
    for documento in documentos:
        assinatura = (
            documento["tipo_documento"],
            documento.get("palavras_gt3"),
            documento.get("unicas_gt3"),
        )
        por_assinatura[assinatura].append(documento)
    ranqueados = []
    for grupo in por_assinatura.values():
        aleatorio.shuffle(grupo)
        for indice, documento in enumerate(grupo):
            peso = float(documento.get("peso_intra") or 0.0)
            if peso <= 0:
                peso = 1e-12
            if indice >= ASSINATURA_CHEIA:
                peso *= PENALIDADE
            chave = aleatorio.random() ** (1.0 / peso)
            ranqueados.append((chave, documento))
    ranqueados.sort(key=lambda item: item[0], reverse=True)
    return [documento for _, documento in ranqueados[:quantidade]]


def intercalar(por_grupo: dict[str, list[dict]], cotas: dict[str, int], aleatorio: random.Random) -> list[dict]:
    blocos = {}
    for grupo, documentos in por_grupo.items():
        copia = list(documentos)
        aleatorio.shuffle(copia)
        blocos[grupo] = copia
    emitidos = {grupo: 0 for grupo in blocos}
    saida = []
    while any(blocos.values()):
        vivos = [grupo for grupo, documentos in blocos.items() if documentos]
        grupo = min(vivos, key=lambda nome: (emitidos[nome] / max(cotas.get(nome, 1), 1), nome))
        if len(vivos) > 1 and aleatorio.random() < 0.05:
            grupo = aleatorio.choice(vivos)
        saida.append(blocos[grupo].pop())
        emitidos[grupo] += 1
    return saida


def compor(secoes: dict, fase: str, aleatorio: random.Random) -> tuple[str, str] | tuple[None, str]:
    cabecalho = secoes.get("cabecalho") if isinstance(secoes.get("cabecalho"), str) else ""
    corpo = secoes.get("corpo") if isinstance(secoes.get("corpo"), str) else ""
    assinatura = secoes.get("assinatura_rodape") if isinstance(secoes.get("assinatura_rodape"), str) else ""
    cabecalho, corpo, assinatura = cabecalho.strip(), corpo.strip(), assinatura.strip()
    if not corpo:
        return None, "sem_corpo"
    if fase == "dapt":
        partes = [pedaco for pedaco in (cabecalho, corpo, assinatura) if pedaco]
        return "\n\n".join(partes), "canonico"
    sorteio = aleatorio.random()
    if sorteio < 0.70:
        partes = [cabecalho, corpo, assinatura]
        vista = "canonico"
    elif sorteio < 0.85:
        vista = "permutado"
        if aleatorio.random() < 0.5:
            partes = [corpo, cabecalho, assinatura]
        else:
            partes = [assinatura, corpo, cabecalho]
    elif len(corpo.split()) >= CORPO_MINIMO:
        partes = [corpo]
        vista = "so_corpo"
    else:
        partes = [cabecalho, corpo, assinatura]
        vista = "canonico"
    texto = "\n\n".join(pedaco for pedaco in partes if pedaco)
    for marca in ("[CABECALHO]", "[CORPO]", "[ASSINATURA_RODAPE]"):
        if marca in texto:
            raise SystemExit(f"O texto contém a marca {marca}.")
    return texto, vista


def ler_perfil(caminho: Path) -> list[dict]:
    documentos = []
    with caminho.open(encoding="utf-8") as handle:
        for linha in handle:
            linha = linha.strip()
            if not linha:
                continue
            documentos.append(json.loads(linha))
    return documentos


def ler_temperaturas(caminho: Path) -> dict[str, dict]:
    bruto = json.loads(caminho.read_text(encoding="utf-8"))
    tipos = bruto.get("tipos")
    if not isinstance(tipos, dict):
        raise SystemExit("perfil_classes.json não tem o mapa tipos.")
    return tipos


def tier_de(documento: dict, proposito: str) -> int:
    fatores = documento.get("fatores") or {}
    chave = "mlm" if proposito == "mlm" else "causal1"
    valor = fatores.get(chave, 1)
    try:
        return int(valor)
    except (TypeError, ValueError):
        return 1


def recusar(perfil: Path, origem: Path, tamanho: int, confirmar: bool, saida: Path) -> None:
    texto_saida = str(saida)
    if "dados_experimentos" in texto_saida or texto_saida.startswith("/datasets") or "/volume/sdb2" in texto_saida:
        raise SystemExit("O dataset fica em $TCC_DEPOSITO/m2_dataset/dataset_creator.")
    if em_demiurgo() and perfil.name == "profiling_corpus.jsonl":
        raise SystemExit(
            "No Demiurgo use profiling_corpus_mini.jsonl. "
            "O jsonl de 1.041.566 linhas fica no servidor 192.168.15.15."
        )
    texto = str(origem)
    mini = "dados_experimentos_mini" in texto or texto.startswith("/tmp")
    acervo = (not mini) and ("dados_experimentos" in texto or texto.startswith("/datasets"))
    if em_demiurgo() and acervo and tamanho > SONDA:
        raise SystemExit("No Demiurgo o tamanho fica até 20000.")
    if tamanho > SONDA and not confirmar:
        raise SystemExit("Passe --confirmar para um dataset acima de 20000.")


def abrir_segmentado(origem: Path, nome: str) -> dict | None:
    caminho = origem / nome
    if not caminho.is_file():
        return None
    try:
        registro = json.loads(caminho.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return registro if isinstance(registro, dict) else None


def montar(
    documentos: list[dict],
    tipos: dict[str, dict],
    origem: Path,
    fase: str,
    proposito: str,
    tamanho: int,
    semente: int,
) -> tuple[list[dict], dict]:
    pesos, membros, tetos = agrupar_temperaturas(tipos)
    presentes = {documento["tipo_documento"] for documento in documentos}
    pesos = {grupo: peso for grupo, peso in pesos.items() if any(tipo in presentes for tipo in membros[grupo])}
    tetos = {grupo: tetos[grupo] for grupo in pesos}
    cotas, piso = distribuir_com_piso(pesos, tamanho, tetos)
    por_tipo: dict[str, list[dict]] = defaultdict(list)
    for documento in documentos:
        por_tipo[documento["tipo_documento"]].append(documento)
    aleatorio = random.Random(semente)
    escolhidos: dict[str, list[dict]] = {}
    for grupo, quantidade in cotas.items():
        pool = []
        for tipo in membros[grupo]:
            pool.extend(por_tipo.get(tipo, []))
        if not pool or quantidade <= 0:
            continue
        escolhidos[grupo] = escolher(pool, quantidade, aleatorio)
    ordem = intercalar(escolhidos, cotas, random.Random(semente + 1))
    linhas = []
    faltantes = 0
    sem_corpo = 0
    vistas: dict[str, int] = defaultdict(int)
    for documento in ordem:
        registro = abrir_segmentado(origem, documento["nome_do_arquivo"])
        if registro is None:
            faltantes += 1
            continue
        secoes = registro.get("secoes") or registro.get("textos") or {}
        if not isinstance(secoes, dict):
            sem_corpo += 1
            continue
        texto, vista = compor(secoes, fase, aleatorio)
        if texto is None:
            sem_corpo += 1
            continue
        tier = tier_de(documento, proposito)
        grupo = documento["tipo_documento"]
        if cauda_ruidosa(grupo, int((tipos.get(grupo) or {}).get("n_medido") or 0)):
            grupo = "_outros_cauda_longa"
        vistas[vista] += 1
        linhas.append(
            {
                "id": registro.get("id") or Path(documento["nome_do_arquivo"]).stem,
                "nome_do_arquivo": documento["nome_do_arquivo"],
                "tipo_documento": documento["tipo_documento"],
                "familia_amostra": grupo,
                "fase": fase,
                "proposito": proposito,
                "wwm": proposito == "mlm",
                "vista": vista,
                "ordem": len(linhas),
                "tier": tier,
                "empacotavel": tier <= 2,
                "uso_janela": "empacotar" if tier <= 2 else "cabeca_cauda_miolo",
                "temperatura_classe": documento.get("temperatura_classe"),
                "temperatura_documento": documento.get("temperatura_documento"),
                "classe_densidade": documento.get("classe_densidade"),
                "text": texto,
            }
        )
    manifesto = {
        "fase": fase,
        "proposito": proposito,
        "tamanho_pedido": tamanho,
        "tamanho_gravado": len(linhas),
        "piso_efetivo": piso,
        "cotas": cotas,
        "vistas": dict(vistas),
        "faltantes": faltantes,
        "sem_corpo": sem_corpo,
        "semente": semente,
        "ordem": "intercalada_estratificada",
        "curriculo": ["dapt", "tapt"],
        "pos_treino": "ft e rl esperam arquivo de rotulos; este ponto nao os inventa",
    }
    return linhas, manifesto


def destino_de(saida: Path, fase: str, proposito: str, tamanho: int, sonda: bool) -> Path:
    nome = f"{fase}_{proposito}_{tamanho}"
    if sonda:
        nome = f"sonda_{nome}"
    return saida / nome


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Monta dataset de CPT a partir do profiling")
    parser.add_argument("--perfil", type=Path, default=PERFIL_DIR / "profiling_corpus_mini.jsonl")
    parser.add_argument("--classes", type=Path, default=PERFIL_DIR / "perfil_classes.json")
    parser.add_argument("--origem", type=Path, required=True)
    parser.add_argument("--saida", type=Path, default=DEPOSITO)
    parser.add_argument("--fase", choices=("dapt", "tapt", "ft", "rl"), default="dapt")
    parser.add_argument("--proposito", choices=("mlm", "clm"), default="mlm")
    parser.add_argument("--tamanho", type=int, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--confirmar", action="store_true")
    args = parser.parse_args()
    if args.fase in {"ft", "rl"}:
        raise SystemExit(
            "FT e RL precisam de rótulos ou de pares de preferência. "
            "O JSON segmentado não traz NER, classe supervisionada nem resumo alvo. "
            "Este ponto grava o CPT. O pós-treino entra quando esse arquivo existir."
        )
    if args.tamanho <= 0:
        raise SystemExit("--tamanho tem de ser positivo.")
    recusar(args.perfil, args.origem, args.tamanho, args.confirmar, args.saida)
    documentos = ler_perfil(args.perfil)
    tipos = ler_temperaturas(args.classes)
    linhas, manifesto = montar(
        documentos, tipos, args.origem, args.fase, args.proposito, args.tamanho, args.seed
    )
    sonda = args.tamanho <= SONDA or "mini" in args.perfil.name
    pasta = destino_de(args.saida, args.fase, args.proposito, args.tamanho, sonda)
    pasta.mkdir(parents=True, exist_ok=True)
    arquivo = pasta / "corpus.jsonl"
    with arquivo.open("w", encoding="utf-8") as handle:
        for linha in linhas:
            handle.write(json.dumps(linha, ensure_ascii=False) + "\n")
    manifesto["arquivo"] = str(arquivo)
    manifesto["perfil"] = str(args.perfil)
    manifesto["origem"] = str(args.origem)
    (pasta / "manifesto.json").write_text(
        json.dumps(manifesto, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    if args.confirmar and args.tamanho > SONDA and pasta.parent.resolve() == DEPOSITO.resolve() and not sonda:
        gravar(
            DEPOSITO,
            {
                "id": "BC-18",
                "nome": f"dataset {args.fase} {args.proposito}",
                "metricas": {
                    "documentos_dataset": manifesto["tamanho_gravado"],
                    "tipos_no_dataset": len(manifesto["cotas"]),
                },
            },
        )
    print(
        json.dumps(
            {
                "arquivo": str(arquivo),
                "tamanho_gravado": manifesto["tamanho_gravado"],
                "faltantes": manifesto["faltantes"],
                "vistas": manifesto["vistas"],
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
