#!/usr/bin/env python3
"""Amostra só o corpo das peças já segmentadas.

Cabeçalho e assinatura repetem fórmula de juizado. O corpo é onde a decisão
muda de um processo para outro. A cota segue a proporção original de cada
tipo. O tipo é o último parêntese do nome do arquivo, o mesmo rótulo que o
JSON guarda em `tipo_documento` quando o título não tem parêntese no meio.

Tipos raros recebem um piso de documentos. O que esse piso acrescenta sai
dos tipos mais numerosos, então a deformação fica pequena. Corpo com menos
de `--min-chars` caracteres é pulado e a vaga continua no mesmo tipo.

A origem é a pasta `segmentados/json/`, um JSON por documento, com
`textos.corpo`. Não lê o ChatML, que pede para reescrever a peça com marcas.

    python3 novos_experimentos/base_comum/adaptacao/08_amostra_corpos.py \
        --origem /srv/refator/trabalho_tcc_deep/dados_experimentos/segmentados/json \
        --saida /srv/refator/trabalho_tcc_deep/resumo_experimentos/base_comum/adaptacao/corpos_125000 \
        --limite 125000 --minimo 20 --min-chars 200
"""

from __future__ import annotations

import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(1, str(Path(__file__).resolve().parents[1]))
sys.path.insert(1, str(Path(__file__).resolve().parents[3] / "scripts_experimentos"))

from _comum.tipo_documento import familia, tipo_canonico  # noqa: E402
from protocolo import em_demiurgo  # noqa: E402


def _maiores_restos(contagens: dict[str, int], limite: int) -> dict[str, int]:
    total = sum(contagens.values()) or 1
    bruto = {nome: limite * contagens[nome] / total for nome in contagens}
    base = {nome: min(contagens[nome], int(bruto[nome])) for nome in contagens}
    falta = limite - sum(base.values())
    ordem = sorted(contagens, key=lambda nome: bruto[nome] - int(bruto[nome]), reverse=True)
    cursor = 0
    guardas = 0
    teto = limite * max(len(ordem), 1) + 8
    while falta > 0 and ordem and guardas < teto:
        nome = ordem[cursor % len(ordem)]
        if base[nome] < contagens[nome]:
            base[nome] += 1
            falta -= 1
        cursor += 1
        guardas += 1
    return base


def cotas(contagens: dict[str, int], limite: int, minimo: int) -> dict[str, int]:
    """Proporção do acervo, com piso para o tipo que a conta inteira zeraria.

    O piso nunca passa da quantidade que o tipo realmente tem. Se a soma dos
    pisos não cabe no limite, o piso desce até caber. O acréscimo é devolvido
    pelos tipos que ficaram acima do piso, um documento de cada vez.
    """

    presentes = {nome: quantidade for nome, quantidade in contagens.items() if quantidade > 0}
    if not presentes:
        return {}
    if minimo < 0:
        raise SystemExit("O mínimo por tipo não pode ser negativo.")
    limite = min(limite, sum(presentes.values()))
    if limite <= 0:
        raise SystemExit("Passe --limite positivo.")
    base = _maiores_restos(presentes, limite)
    piso = minimo
    while piso > 0 and sum(min(piso, quantidade) for quantidade in presentes.values()) > limite:
        piso -= 1
    falta_pagar = 0
    for nome, quantidade in presentes.items():
        alvo = min(piso, quantidade)
        if base[nome] < alvo:
            falta_pagar += alvo - base[nome]
            base[nome] = alvo
    doadores = sorted(presentes, key=lambda nome: base[nome], reverse=True)
    cursor = 0
    guardas = 0
    teto = limite * max(len(doadores), 1) + 8
    while falta_pagar > 0 and doadores and guardas < teto:
        nome = doadores[cursor % len(doadores)]
        if base[nome] > min(piso, presentes[nome]):
            base[nome] -= 1
            falta_pagar -= 1
        cursor += 1
        guardas += 1
    return base


def corpo_de(registro: dict) -> str:
    secoes = registro.get("textos") or registro.get("secoes") or {}
    if not isinstance(secoes, dict):
        return ""
    texto = secoes.get("corpo") or ""
    if not isinstance(texto, str):
        return ""
    return texto.strip()


def _recusar_acervo(caminho: Path) -> None:
    texto = str(caminho)
    if "dados_experimentos_mini" in texto:
        return
    if em_demiurgo() and ("dados_experimentos" in texto or texto.startswith("/datasets")):
        raise SystemExit(
            "A amostra do acervo completo roda no servidor de treino. "
            "No Demiurgo aponte para dados_experimentos_mini."
        )


def listar_json(origem: Path) -> list[Path]:
    return sorted(caminho for caminho in origem.glob("*.json") if caminho.is_file())


def agrupar(arquivos: list[Path], seed: int) -> tuple[dict[str, list[Path]], dict[str, int]]:
    grupos: dict[str, list[Path]] = {}
    for caminho in arquivos:
        grupos.setdefault(tipo_canonico(caminho.stem), []).append(caminho)
    aleatorio = random.Random(seed)
    for paths in grupos.values():
        aleatorio.shuffle(paths)
    contagens = {nome: len(paths) for nome, paths in grupos.items()}
    return grupos, contagens


def _tipo_json(registro: dict, tipo_nome: str) -> str:
    bruto = registro.get("tipo_documento")
    if isinstance(bruto, str) and bruto.strip():
        return bruto.strip()
    return tipo_nome


def ler_corpo(caminho: Path, min_chars: int) -> dict | None:
    try:
        registro = json.loads(caminho.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(registro, dict):
        return None
    corpo = corpo_de(registro)
    if len(corpo) < min_chars:
        return None
    tipo = tipo_canonico(caminho.stem)
    tipo_documento = _tipo_json(registro, tipo)
    spans = registro.get("spans") if isinstance(registro.get("spans"), dict) else {}
    chars_documento = 0
    if isinstance(spans, dict):
        for secao in spans.values():
            if isinstance(secao, dict) and isinstance(secao.get("chars"), int):
                chars_documento += secao["chars"]
    if isinstance(registro.get("tamanho_chars"), int):
        chars_documento = registro["tamanho_chars"]
    return {
        "id": registro.get("id") or caminho.stem,
        "tipo": tipo,
        "tipo_documento": tipo_documento,
        "familia": familia(tipo),
        "chars_corpo": len(corpo),
        "chars_documento": chars_documento or None,
        "texto": corpo,
    }


def preencher(grupos: dict[str, list[Path]], alvo: dict[str, int], min_chars: int) -> tuple[list[dict], int]:
    saida: list[dict] = []
    divergencias = 0
    for tipo, paths in grupos.items():
        aceitos = 0
        cota = alvo.get(tipo, 0)
        for caminho in paths:
            if aceitos >= cota:
                break
            item = ler_corpo(caminho, min_chars)
            if item is None:
                continue
            if item["tipo_documento"] != item["tipo"]:
                divergencias += 1
            saida.append(item)
            aceitos += 1
    return saida, divergencias


def _percentil(ordenados: list[int], fracao: float) -> float:
    if len(ordenados) == 1:
        return float(ordenados[0])
    posicao = (len(ordenados) - 1) * fracao
    baixo = int(posicao)
    alto = min(baixo + 1, len(ordenados) - 1)
    peso = posicao - baixo
    return ordenados[baixo] * (1.0 - peso) + ordenados[alto] * peso


def resumo_chars(registros: list[dict]) -> dict[str, dict[str, float]]:
    por_tipo: dict[str, list[int]] = defaultdict(list)
    for registro in registros:
        por_tipo[registro["tipo"]].append(int(registro["chars_corpo"]))
    resumo = {}
    for tipo, valores in sorted(por_tipo.items()):
        ordenados = sorted(valores)
        resumo[tipo] = {
            "n": len(ordenados),
            "media": sum(ordenados) / len(ordenados),
            "q1": _percentil(ordenados, 0.25),
            "mediana": _percentil(ordenados, 0.50),
            "q3": _percentil(ordenados, 0.75),
        }
    return resumo


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Amostra proporcional do corpo segmentado, com piso por tipo")
    parser.add_argument("--origem", type=Path, required=True, help="Pasta segmentados/json, um JSON por documento.")
    parser.add_argument("--saida", type=Path, required=True)
    parser.add_argument("--limite", type=int, default=125000)
    parser.add_argument("--minimo", type=int, default=20, help="Piso de documentos por tipo. Não passa da quantidade existente.")
    parser.add_argument("--min-chars", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if not args.origem.is_dir():
        raise SystemExit(f"A origem é a pasta de JSON segmentado: {args.origem}")
    if args.limite <= 0:
        raise SystemExit("Passe --limite positivo.")
    if args.minimo < 0:
        raise SystemExit("O mínimo por tipo não pode ser negativo.")
    if args.min_chars < 1:
        raise SystemExit("--min-chars tem de ser positivo.")
    _recusar_acervo(args.origem)

    arquivos = listar_json(args.origem)
    if len(arquivos) < 8:
        raise SystemExit(f"A pasta tem {len(arquivos)} JSON. São necessários pelo menos 8.")
    grupos, contagens = agrupar(arquivos, args.seed)
    alvo = cotas(contagens, min(args.limite, sum(contagens.values())), args.minimo)
    registros, divergencias = preencher(grupos, alvo, args.min_chars)
    if len(registros) < 8:
        raise SystemExit(f"Só {len(registros)} corpos passaram de {args.min_chars} caracteres.")

    args.saida.mkdir(parents=True, exist_ok=True)
    destino = args.saida / "corpos.jsonl"
    with destino.open("w", encoding="utf-8") as handle:
        for registro in registros:
            handle.write(json.dumps(registro, ensure_ascii=False) + "\n")

    por_tipo = Counter(registro["tipo"] for registro in registros)
    por_familia = Counter(registro["familia"] for registro in registros)
    chars_corpo = sum(registro["chars_corpo"] for registro in registros)
    chars_documento = sum(registro["chars_documento"] or 0 for registro in registros)
    total_origem = sum(contagens.values()) or 1
    total_amostra = len(registros) or 1
    confronto = {}
    for tipo, quantidade in sorted(contagens.items(), key=lambda item: item[1], reverse=True):
        aceitos = por_tipo.get(tipo, 0)
        confronto[tipo] = {
            "origem": quantidade,
            "cota": alvo.get(tipo, 0),
            "aceitos": aceitos,
            "proporcao_origem": quantidade / total_origem,
            "proporcao_amostra": aceitos / total_amostra,
        }
    manifesto = {
        "origem": str(args.origem),
        "arquivo": str(destino),
        "criterio": "proporcional_com_piso",
        "limite": args.limite,
        "minimo": args.minimo,
        "min_chars": args.min_chars,
        "seed": args.seed,
        "json_lidos": len(arquivos),
        "documentos": len(registros),
        "divergencias_tipo_documento": divergencias,
        "chars_corpo": chars_corpo,
        "chars_documento": chars_documento,
        "por_tipo": dict(por_tipo),
        "por_familia": dict(por_familia),
        "confronto": confronto,
        "chars_por_tipo": resumo_chars(registros),
    }
    (args.saida / "manifesto.json").write_text(
        json.dumps(manifesto, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "documentos": len(registros),
                "chars_corpo": chars_corpo,
                "divergencias_tipo_documento": divergencias,
                "por_familia": dict(por_familia),
                "arquivo": str(destino),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
