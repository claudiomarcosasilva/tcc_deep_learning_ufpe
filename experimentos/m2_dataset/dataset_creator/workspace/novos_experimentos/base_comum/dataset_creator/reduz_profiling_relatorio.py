#!/usr/bin/env python3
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

#!/usr/bin/env python3
import argparse
import json
import math
import os
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict


def calcular_bucket_tokens(tokens: float, tamanho_faixa: int = 128) -> tuple[int, int]:
    """Calcula a faixa discreta (bucket) de tokens para agrupamento."""
    if tokens is None or tokens < 0:
        return (0, tamanho_faixa)
    idx = int(math.floor(tokens / tamanho_faixa))
    return (idx * tamanho_faixa, (idx + 1) * tamanho_faixa)


def gerar_resumo_profiling(
    caminho_profiling_deduplicado: Path,
    caminho_saida_resumo: Path,
    tamanho_faixa_tokens: int = 128,
    ordenar_por_volume: bool = True,
) -> Dict[str, Any]:
    """
    Agrupa o profiling deduplicado por (tipo_documento, fatores.mlm, classe_densidade, faixa_tokens)
    e gera um JSON estruturado com os intervalos reais de tokens, contagem e lista de arquivos.
    """
    t0 = time.time()
    caminho_profiling_deduplicado = Path(caminho_profiling_deduplicado)
    caminho_saida_resumo = Path(caminho_saida_resumo)
    caminho_saida_resumo.parent.mkdir(parents=True, exist_ok=True)

    print("=" * 80)
    print("[*] AGRUPAMENTO E RESUMO DO PROFILING DEDUPLICADO")
    print(f"[*] Entrada: {caminho_profiling_deduplicado}")
    print(f"[*] Granularidade da faixa de tokens: {tamanho_faixa_tokens} tokens")
    print("=" * 80)

    # Estrutura acumuladora: chave_tupla -> dados do grupo
    acumulador = defaultdict(
        lambda: {
            "tokens_lista": [],
            "arquivos": [],
        }
    )

    total_registros = 0

    with open(caminho_profiling_deduplicado, "r", encoding="utf-8") as f:
        for linha in f:
            linha_str = linha.strip()
            if not linha_str:
                continue

            total_registros += 1
            reg = json.loads(linha_str)

            nome_arquivo = reg.get("nome_do_arquivo")
            if not nome_arquivo:
                continue

            tipo_doc = reg.get("tipo_documento", "__sem_classe")
            classe_densidade = reg.get("classe_densidade", "__sem_densidade")

            fatores = reg.get("fatores") or {}
            fator_mlm = fatores.get("mlm", 1)

            tokens = float(reg.get("tokens_estimados", 0.0))
            faixa_bucket = calcular_bucket_tokens(tokens, tamanho_faixa=tamanho_faixa_tokens)

            chave_grupo = (tipo_doc, fator_mlm, classe_densidade, faixa_bucket)

            acumulador[chave_grupo]["tokens_lista"].append(tokens)
            acumulador[chave_grupo]["arquivos"].append(nome_arquivo)

    # Converte os grupos acumulados para o formato final solicitado
    itens_ordenados = list(acumulador.items())
    if ordenar_por_volume:
        itens_ordenados.sort(key=lambda item: len(item[1]["arquivos"]), reverse=True)
    else:
        itens_ordenados.sort(key=lambda item: (str(item[0][0]), item[0][1], str(item[0][2]), item[0][3]))

    resumo_grupos: Dict[str, Any] = {}

    for idx, ((tipo_doc, fator_mlm, classe_densidade, faixa_bucket), dados) in enumerate(
        itens_ordenados, start=1
    ):
        tokens_vals = dados["tokens_lista"]
        arquivos_grupo = dados["arquivos"]

        # Intervalo [min, max] real de tokens dentro deste grupo
        min_tok = round(min(tokens_vals), 1)
        max_tok = round(max(tokens_vals), 1)

        # Converte para int se não houver casas decimais relevantes (ex: 205.0 -> 205)
        min_fmt = int(min_tok) if min_tok.is_integer() else min_tok
        max_fmt = int(max_tok) if max_tok.is_integer() else max_tok

        chave_saida = f"grupo_{idx:05d}"
        resumo_grupos[chave_saida] = {
            "tipo_documento": tipo_doc,
            "tokens_estimados": [min_fmt, max_fmt],
            "faixa_bucket_referencia": list(faixa_bucket),
            "fatores.mlm": fator_mlm,
            "classe_densidade": classe_densidade,
            "numero_itens": len(arquivos_grupo),
            "arquivos": arquivos_grupo,
        }

    with open(caminho_saida_resumo, "w", encoding="utf-8") as f_out:
        json.dump(resumo_grupos, f_out, indent=2, ensure_ascii=False)

    tempo_total = time.time() - t0
    print(f"[✓] Processados {total_registros:,} registros em {tempo_total:.2f}s.")
    print(f"[✓] Total de grupos formados: {len(resumo_grupos):,}")
    print(f"[✓] Resumo salvo em: {caminho_saida_resumo}")
    print("=" * 80)

    return resumo_grupos


def _raiz_workspace() -> Path:
    env = os.environ.get("TCC_REPO", "").strip()
    if env:
        return Path(env)
    return Path(__file__).resolve().parents[3]


def _construir_parser() -> argparse.ArgumentParser:
    raiz = _raiz_workspace()
    base = adiado(lambda: deposito('m2_dataset', 'dataset_creator'))
    p = argparse.ArgumentParser(
        description="Agrupa profiling deduplicado por tipo, fator MLM, densidade e faixa de tokens."
    )
    p.add_argument(
        "--entrada",
        type=Path,
        default=base / "profiling_corpus_deduplicado.jsonl",
        help="Caminho do profiling_corpus_deduplicado.jsonl.",
    )
    p.add_argument(
        "--saida",
        type=Path,
        default=base / "resumo_agrupado_profiling.json",
        help="Caminho do resumo_agrupado_profiling.json de saída.",
    )
    p.add_argument(
        "--tamanho-faixa",
        type=int,
        default=128,
        help="Largura do bucket de tokens (padrão: 128).",
    )
    p.add_argument(
        "--ordenar-por-chave",
        action="store_true",
        help="Ordena por (tipo, fator, densidade, faixa) em vez de volume.",
    )
    return p


if __name__ == "__main__":
    args = _construir_parser().parse_args()
    gerar_resumo_profiling(
        caminho_profiling_deduplicado=args.entrada,
        caminho_saida_resumo=args.saida,
        tamanho_faixa_tokens=args.tamanho_faixa,
        ordenar_por_volume=not args.ordenar_por_chave,
    )
