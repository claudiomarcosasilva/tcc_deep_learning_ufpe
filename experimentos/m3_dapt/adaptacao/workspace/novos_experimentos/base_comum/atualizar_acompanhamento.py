#!/usr/bin/env python3
"""Reescreve metricas.md, resultados.md e o confronto de resumo.md.

Lê `expectativas.md` e os jsonl em `resumo_experimentos/<categoria>/<experimento>/`.
No Demiurgo a pasta é a do repositório. No servidor de execução, se
`/resumo_experimentos` existir, a leitura usa esse caminho.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(1, str(Path(__file__).resolve().parent))

from protocolo import REPO, raiz_retornos  # noqa: E402

DOCS = REPO / "docs" / "experimentos"
CATEGORIAS = ("base_comum", "ner", "segmentacao", "classificacao", "resumo")
INICIO = "<!-- confronto:inicio -->"
FIM = "<!-- confronto:fim -->"


def _celulas(linha: str) -> list[str]:
    return [pedaço.strip() for pedaço in linha.strip().strip("|").split("|")]


def ler_expectativas(caminho: Path) -> list[dict]:
    if not caminho.exists():
        return []
    cabecalho: list[str] | None = None
    linhas = []
    for bruta in caminho.read_text(encoding="utf-8").splitlines():
        if not bruta.startswith("|"):
            cabecalho = None
            continue
        celulas = _celulas(bruta)
        if cabecalho is None:
            cabecalho = celulas
            continue
        if all(set(celula) <= set("-: ") for celula in celulas):
            continue
        if "id_metrica" not in cabecalho:
            continue
        linhas.append(dict(zip(cabecalho, celulas)))
    return linhas


def ler_jsonl(pasta: Path) -> list[dict]:
    if not pasta.is_dir():
        return []
    linhas = []
    for caminho in sorted(pasta.glob("*.jsonl")):
        for bruta in caminho.read_text(encoding="utf-8").splitlines():
            bruta = bruta.strip()
            if bruta:
                linhas.append(json.loads(bruta))
    return linhas


def _ultimo_por_ponto(linhas: list[dict]) -> dict[str, dict]:
    ultimo: dict[str, dict] = {}
    for linha in linhas:
        ponto = str(linha.get("ponto") or "")
        metricas = linha.get("metricas") or {}
        balde = ultimo.setdefault(ponto, {})
        if isinstance(metricas, dict):
            balde.update(metricas)
        balde["_registrado_em"] = linha.get("registrado_em")
    return ultimo


def julgar(regra: str, limiar: str, metrica: str, ultimo: dict[str, dict]) -> tuple[str, str]:
    if regra.startswith("maior_que:"):
        base = regra.split(":", 1)[1]
        referencia = ultimo.get(base, {}).get(metrica)
        candidatos = []
        for ponto, valores in ultimo.items():
            if ponto == base or metrica not in valores:
                continue
            candidatos.append((ponto, valores[metrica]))
        if referencia is None or not candidatos:
            return "pendente", ""
        ponto, valor = max(candidatos, key=lambda item: float(item[1]))
        juizo = "alcançada" if float(valor) > float(referencia) else "frustrada"
        return juizo, f"{valor} ({ponto}) contra {referencia} ({base})"
    valores = [valores.get(metrica) for valores in ultimo.values() if metrica in valores]
    if not valores:
        return "pendente", ""
    valor = valores[-1]
    if regra == "informativa":
        return "registrada", str(valor)
    if regra == "maior_ou_igual":
        juizo = "alcançada" if float(valor) >= float(limiar) else "frustrada"
        return juizo, str(valor)
    if regra == "menor_ou_igual":
        juizo = "alcançada" if float(valor) <= float(limiar) else "frustrada"
        return juizo, str(valor)
    return "pendente", str(valor)


def _bloco(esperado: list[dict], ultimo: dict[str, dict]) -> str:
    if not esperado:
        return "Sem tabela de expectativas.\n"
    linhas = ["| id_metrica | expectativa | retorno | juízo |", "|---|---|---|---|"]
    for item in esperado:
        metrica = item.get("id_metrica", "")
        regra = item.get("operador", "informativa")
        limiar = item.get("limiar", "")
        juizo, retorno = julgar(regra, limiar, metrica, ultimo)
        expectativa = limiar if limiar else regra
        linhas.append(f"| {metrica} | {expectativa} | {retorno or '—'} | {juizo} |")
    return "\n".join(linhas) + "\n"


def atualizar(categoria: str, experimento: str) -> None:
    pasta_doc = DOCS / categoria / experimento
    expectativas = ler_expectativas(pasta_doc / "expectativas.md")
    linhas = ler_jsonl(raiz_retornos() / categoria / experimento)
    ultimo = _ultimo_por_ponto(linhas)
    bloco = _bloco(expectativas, ultimo)
    resumo = pasta_doc / "resumo.md"
    if resumo.exists() and INICIO in resumo.read_text(encoding="utf-8"):
        texto = resumo.read_text(encoding="utf-8")
        antes, resto = texto.split(INICIO, 1)
        _, depois = resto.split(FIM, 1)
        resumo.write_text(f"{antes}{INICIO}\n{bloco}{FIM}{depois}", encoding="utf-8")
    metrica_linhas = [
        "# Métricas",
        "",
        f"Fonte: `$TCC_REPO/resumo_experimentos/{categoria}/{experimento}/*.jsonl`.",
        "No servidor de execução esse caminho é o link para `/resumo_experimentos/"
        f"{categoria}/{experimento}/`.",
        "",
        "| ponto | registrado_em | id_metrica | valor |",
        "|---|---|---|---|",
    ]
    if not linhas:
        metrica_linhas.append("| — | — | — | sem retorno |")
    else:
        for linha in linhas:
            quando = linha.get("registrado_em", "")
            ponto = linha.get("ponto", "")
            metricas = linha.get("metricas") or {}
            if not metricas:
                metrica_linhas.append(f"| {ponto} | {quando} | — | fase {linha.get('fase', '')} |")
            for chave, valor in metricas.items():
                metrica_linhas.append(f"| {ponto} | {quando} | {chave} | {valor} |")
    (pasta_doc / "metricas.md").write_text("\n".join(metrica_linhas) + "\n", encoding="utf-8")
    resultado = ["# Resultados", "", "Cada bloco é uma linha de retorno. O confronto com a expectativa está em `resumo.md`.", ""]
    if not linhas:
        resultado.append("Sem jsonl neste experimento.")
    for indice, linha in enumerate(linhas, 1):
        resultado.append(f"## Retorno {indice}")
        resultado.append("")
        resultado.append("```json")
        resultado.append(json.dumps(linha, ensure_ascii=False, indent=2))
        resultado.append("```")
        resultado.append("")
    (pasta_doc / "resultados.md").write_text("\n".join(resultado), encoding="utf-8")


def main() -> None:
    total = 0
    for categoria in CATEGORIAS:
        base = DOCS / categoria
        if not base.is_dir():
            continue
        for experimento in sorted(caminho.name for caminho in base.iterdir() if caminho.is_dir()):
            if not (base / experimento / "expectativas.md").exists():
                continue
            atualizar(categoria, experimento)
            total += 1
            print(f"{categoria}/{experimento}")
    print(json.dumps({"experimentos": total, "retornos": str(raiz_retornos())}))


if __name__ == "__main__":
    main()
