#!/usr/bin/env python3
"""Perfil do acervo segmentado, antes de qualquer receita de DAPT.

Uma linha por arquivo em perfil_arquivos.jsonl. O agregado por
tipo_documento fica em perfil_tipos.json. Palavra é lower().split().
Corpo pesa 1. Cabeçalho e assinatura_rodape pesam 0,5. O ganho do tipo
é a média das palavras únicas ponderadas dividida pela média das
palavras ponderadas.

Não grava em dados_experimentos/, /datasets nem /volume/sdb2.
No Demiurgo a origem é a mini e --limite fica até 20000. O passe sem
limite no acervo pede o servidor de treino e --confirmar.

    python3 novos_experimentos/base_comum/adaptacao/10_perfil_corpus.py \
        --origem $TCC_REPO/dados_experimentos_mini/segmentados/json \
        --limite 20000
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
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(1, str(Path(__file__).resolve().parents[1]))
sys.path.insert(1, str(Path(__file__).resolve().parents[3] / "scripts_experimentos"))

from _comum.tipo_documento import tipo_canonico  # noqa: E402
from protocolo import REPO, em_demiurgo  # noqa: E402

DEPOSITO = adiado(lambda: deposito('m3_dapt', 'adaptacao', 'perfil_corpus'))
SONDA = 20_000
PESO_CORPO = 1.0
PESO_CABECALHO = 0.5
PESO_RODAPE = 0.5
MIN_CORPO = 40


def palavras(texto: str) -> list[str]:
    if not texto:
        return []
    return texto.lower().split()


def percentil(ordenados: list[int], fracao: float) -> float:
    if not ordenados:
        return 0.0
    if len(ordenados) == 1:
        return float(ordenados[0])
    posicao = (len(ordenados) - 1) * fracao
    baixo = int(posicao)
    alto = min(baixo + 1, len(ordenados) - 1)
    peso = posicao - baixo
    return ordenados[baixo] * (1.0 - peso) + ordenados[alto] * peso


def recusar_destino(saida: Path) -> None:
    texto = str(saida)
    if "dados_experimentos" in texto or texto.startswith("/datasets") or "/volume/sdb2" in texto:
        raise SystemExit(
            "O perfil vai para $TCC_DEPOSITO/m3_dapt/adaptacao/perfil_corpus "
            "ou para a pasta de --saida fora do acervo."
        )


def recusar_origem(origem: Path, limite: int, confirmar: bool) -> None:
    texto = str(origem)
    mini = "dados_experimentos_mini" in texto
    acervo = (not mini) and ("dados_experimentos" in texto or texto.startswith("/datasets"))
    if em_demiurgo() and acervo:
        raise SystemExit(
            "No Demiurgo aponte para dados_experimentos_mini. "
            "O perfil do acervo nasce no servidor de treino."
        )
    if limite < 0:
        raise SystemExit("--limite não pode ser negativo.")
    if limite == 0:
        if em_demiurgo():
            raise SystemExit("No Demiurgo passe --limite até 20000.")
        if not confirmar:
            raise SystemExit("Passe --confirmar para perfilar o acervo sem --limite.")
        return
    if limite > SONDA and em_demiurgo():
        raise SystemExit("No Demiurgo --limite fica até 20000.")
    if limite > SONDA and not confirmar:
        raise SystemExit("Passe --confirmar para um perfil acima de 20000 arquivos.")


def ler_registro(caminho: Path) -> tuple[dict | None, str]:
    try:
        registro = json.loads(caminho.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None, "ilegivel"
    if not isinstance(registro, dict):
        return None, "ilegivel"
    secoes = registro.get("secoes") or registro.get("textos") or {}
    if not isinstance(secoes, dict):
        secoes = {}
    cabecalho = secoes.get("cabecalho") if isinstance(secoes.get("cabecalho"), str) else ""
    corpo = secoes.get("corpo") if isinstance(secoes.get("corpo"), str) else ""
    assinatura = secoes.get("assinatura_rodape") if isinstance(secoes.get("assinatura_rodape"), str) else ""
    tokens_cabecalho = palavras(cabecalho)
    tokens_corpo = palavras(corpo)
    tokens_assinatura = palavras(assinatura)
    no_corpo = set(tokens_corpo)
    so_borda = (set(tokens_cabecalho) | set(tokens_assinatura)) - no_corpo
    unicas_ponderadas = float(len(no_corpo)) + PESO_CABECALHO * float(len(so_borda))
    bruto = registro.get("tipo_documento")
    if isinstance(bruto, str) and bruto.strip():
        tipo = bruto.strip()
    else:
        tipo = tipo_canonico(caminho.stem)
    return {
        "id": registro.get("id") or caminho.stem,
        "tipo_documento": tipo,
        "palavras_cabecalho": len(tokens_cabecalho),
        "palavras_corpo": len(tokens_corpo),
        "palavras_assinatura": len(tokens_assinatura),
        "palavras_unidas": len(tokens_cabecalho) + len(tokens_corpo) + len(tokens_assinatura),
        "palavras_ponderadas": (
            PESO_CORPO * len(tokens_corpo)
            + PESO_CABECALHO * len(tokens_cabecalho)
            + PESO_RODAPE * len(tokens_assinatura)
        ),
        "unicas": len(no_corpo | so_borda),
        "unicas_ponderadas": unicas_ponderadas,
        "corpo_chars": len(corpo.strip()),
        "corpo_curto": len(corpo.strip()) < MIN_CORPO,
    }, "ok"


def _arquivos(origem: Path):
    if not origem.is_dir():
        raise SystemExit(f"A origem é a pasta de JSON segmentado: {origem}")
    arquivos = [caminho for caminho in origem.iterdir() if caminho.is_file() and caminho.suffix == ".json"]
    if not arquivos:
        for filho in origem.iterdir():
            if filho.is_dir():
                arquivos.extend(
                    caminho for caminho in filho.iterdir() if caminho.is_file() and caminho.suffix == ".json"
                )
    arquivos.sort(key=lambda caminho: caminho.name)
    yield from arquivos


def perfilar(origem: Path, saida: Path, limite: int) -> dict:
    saida.mkdir(parents=True, exist_ok=True)
    destino = saida / "perfil_arquivos.jsonl"
    contagens: dict[str, list[int]] = defaultdict(list)
    soma_ponderadas: dict[str, float] = defaultdict(float)
    soma_unicas: dict[str, float] = defaultdict(float)
    lidos = 0
    ilegiveis = 0
    with destino.open("w", encoding="utf-8") as handle:
        for caminho in _arquivos(origem):
            if limite and lidos >= limite:
                break
            linha, estado = ler_registro(caminho)
            if linha is None:
                ilegiveis += 1
                continue
            handle.write(json.dumps(linha, ensure_ascii=False) + "\n")
            tipo = linha["tipo_documento"]
            contagens[tipo].append(linha["palavras_unidas"])
            soma_ponderadas[tipo] += linha["palavras_ponderadas"]
            soma_unicas[tipo] += linha["unicas_ponderadas"]
            lidos += 1
    tipos = {}
    for tipo in sorted(contagens):
        n = len(contagens[tipo])
        unidas = sorted(contagens[tipo])
        media_ponderadas = soma_ponderadas[tipo] / n
        media_unicas = soma_unicas[tipo] / n
        ganho = media_unicas / media_ponderadas if media_ponderadas else 0.0
        tipos[tipo] = {
            "n": n,
            "mediana_palavras_unidas": percentil(unidas, 0.5),
            "media_palavras_ponderadas": media_ponderadas,
            "media_unicas_ponderadas": media_unicas,
            "ganho_informacao": ganho,
        }
    agregado = {
        "origem": str(origem),
        "arquivo": str(destino),
        "pesos": {"corpo": PESO_CORPO, "cabecalho": PESO_CABECALHO, "assinatura_rodape": PESO_RODAPE},
        "min_chars_corpo_marca": MIN_CORPO,
        "limite": limite,
        "n_lidos": lidos,
        "n_ilegivel": ilegiveis,
        "n_tipos": len(tipos),
        "tipos": tipos,
    }
    (saida / "perfil_tipos.json").write_text(
        json.dumps(agregado, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return {
        "n_lidos": lidos,
        "n_ilegivel": ilegiveis,
        "n_tipos": len(tipos),
        "arquivo": str(destino),
        "agregado": str(saida / "perfil_tipos.json"),
    }


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Perfil de palavras por tipo_documento, antes do corpus DAPT")
    parser.add_argument("--origem", type=Path, required=True)
    parser.add_argument("--saida", type=Path, default=DEPOSITO)
    parser.add_argument("--limite", type=int, default=0)
    parser.add_argument("--confirmar", action="store_true")
    args = parser.parse_args()
    recusar_destino(args.saida)
    recusar_origem(args.origem, args.limite, args.confirmar)
    print(json.dumps(perfilar(args.origem, args.saida, args.limite), ensure_ascii=False))


if __name__ == "__main__":
    main()
