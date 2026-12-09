#!/usr/bin/env python3
"""BC-04. Amostra estratificada por família, com temperatura.

Ato ordinatório, despacho e certidão são a maioria e são curtos. A cota de
cada família é proporcional a contagem ** (1/T). T=2 achata a distribuição
para o DAPT não passar a época inteira nesses três tipos.

Não lista `dados_experimentos/` a partir do Demiurgo. Na mini, o mesmo
código serve de ensaio.
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

sys.path.insert(1, str(Path(__file__).resolve().parents[1]))
sys.path.insert(1, str(Path(__file__).resolve().parents[3] / "scripts_experimentos"))

from _comum.tipo_documento import familia, tipo_canonico  # noqa: E402
from protocolo import em_demiurgo, gravar  # noqa: E402

PONTO = {
    "id": "BC-04",
    "nome": "Amostra estratificada",
    "grupo": "base_comum",
    "hipotese": (
        "Uma época de MLM no domínio só é comparável se a amostragem não deixar "
        "os atos curtos dominarem os passos."
    ),
    "temperatura": 2.0,
    "limite": 20000,
}


def cotas(contagens: dict[str, int], limite: int, temperatura: float) -> dict[str, int]:
    if temperatura <= 0:
        raise SystemExit("A temperatura tem de ser positiva.")
    pesos = {nome: contagens[nome] ** (1.0 / temperatura) for nome in contagens}
    total = sum(pesos.values()) or 1.0
    bruto = {nome: int(limite * pesos[nome] / total) for nome in pesos}
    falta = limite - sum(bruto.values())
    ordem = sorted(contagens, key=lambda nome: contagens[nome], reverse=True)
    cursor = 0
    guardas = 0
    while falta > 0 and ordem and guardas < limite * max(len(ordem), 1) + 8:
        nome = ordem[cursor % len(ordem)]
        if bruto[nome] < contagens[nome]:
            bruto[nome] += 1
            falta -= 1
        cursor += 1
        guardas += 1
    return {nome: min(valor, contagens[nome]) for nome, valor in bruto.items()}


def _recusar_acervo(caminho: Path) -> None:
    texto = str(caminho)
    if "dados_experimentos_mini" in texto:
        return
    if em_demiurgo() and ("dados_experimentos" in texto or texto.startswith("/datasets")):
        raise SystemExit(
            "A amostra do acervo completo roda no servidor de treino. "
            "No Demiurgo aponte para dados_experimentos_mini."
        )


def _txts(origem: Path) -> list[Path]:
    diretos = sorted(caminho for caminho in origem.glob("*.txt") if caminho.is_file())
    if diretos:
        return diretos
    achados: list[Path] = []
    for filho in sorted(origem.iterdir()):
        if filho.is_dir():
            achados.extend(sorted(neto for neto in filho.glob("*.txt") if neto.is_file()))
    return achados


def _familia_de_nome(nome: str) -> str:
    return familia(tipo_canonico(nome))


def _de_diretorio(origem: Path, limite: int, temperatura: float, seed: int) -> list[dict]:
    grupos: dict[str, list[Path]] = {}
    for caminho in _txts(origem):
        grupos.setdefault(_familia_de_nome(caminho.stem), []).append(caminho)
    contagens = {nome: len(paths) for nome, paths in grupos.items()}
    alvo = cotas(contagens, min(limite, sum(contagens.values()) or limite), temperatura)
    aleatorio = random.Random(seed)
    registros = []
    for nome, paths in grupos.items():
        aleatorio.shuffle(paths)
        for caminho in paths[: alvo.get(nome, 0)]:
            registros.append(
                {
                    "id": caminho.stem,
                    "familia": nome,
                    "texto": caminho.read_text(encoding="utf-8", errors="replace"),
                }
            )
    return registros


def _de_jsonl(origem: Path, limite: int, temperatura: float, seed: int, campo: str) -> list[dict]:
    contagens: dict[str, int] = {}
    with origem.open(encoding="utf-8") as handle:
        for linha in handle:
            linha = linha.strip()
            if not linha:
                continue
            registro = json.loads(linha)
            nome = str(registro.get("familia") or _familia_de_nome(str(registro.get("id", ""))))
            contagens[nome] = contagens.get(nome, 0) + 1
    alvo = cotas(contagens, min(limite, sum(contagens.values()) or limite), temperatura)
    vistos = {nome: 0 for nome in contagens}
    escolhidos: dict[str, list[dict]] = {nome: [] for nome in contagens}
    aleatorio = random.Random(seed)
    with origem.open(encoding="utf-8") as handle:
        for linha in handle:
            linha = linha.strip()
            if not linha:
                continue
            registro = json.loads(linha)
            nome = str(registro.get("familia") or _familia_de_nome(str(registro.get("id", ""))))
            texto = registro.get(campo) or ""
            if not isinstance(texto, str) or not texto.strip():
                continue
            vistos[nome] += 1
            item = {"id": registro.get("id"), "familia": nome, "texto": texto}
            balde = escolhidos[nome]
            cota = alvo.get(nome, 0)
            if len(balde) < cota:
                balde.append(item)
            else:
                # Reservatório: cada texto da família tem a mesma chance.
                sorteio = aleatorio.randrange(vistos[nome])
                if sorteio < cota:
                    balde[sorteio] = item
    registros = [item for balde in escolhidos.values() for item in balde]
    aleatorio.shuffle(registros)
    return registros


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="BC-04 amostra estratificada")
    parser.add_argument("--origem", type=Path, required=True)
    parser.add_argument("--saida", type=Path, required=True)
    parser.add_argument("--limite", type=int, default=20000)
    parser.add_argument("--temperatura", type=float, default=2.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--campo", default="texto")
    args = parser.parse_args()
    _recusar_acervo(args.origem)
    if args.limite <= 0:
        raise SystemExit("Passe --limite com a cota de documentos. O protocolo usa 20000.")
    if args.origem.is_dir():
        registros = _de_diretorio(args.origem, args.limite, args.temperatura, args.seed)
    else:
        registros = _de_jsonl(args.origem, args.limite, args.temperatura, args.seed, args.campo)
    args.saida.mkdir(parents=True, exist_ok=True)
    destino = args.saida / "amostra_estratificada.jsonl"
    with destino.open("w", encoding="utf-8") as handle:
        for registro in registros:
            handle.write(json.dumps(registro, ensure_ascii=False) + "\n")
    from collections import Counter

    contagem = Counter(registro["familia"] for registro in registros)
    registro = dict(PONTO)
    registro.update(
        {
            "origem": str(args.origem),
            "temperatura": args.temperatura,
            "limite": args.limite,
            "seed": args.seed,
            "documentos": len(registros),
            "por_familia": dict(contagem),
            "arquivo": str(destino),
        }
    )
    gravar(args.saida, registro)
    print(json.dumps({"documentos": len(registros), "por_familia": dict(contagem)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
