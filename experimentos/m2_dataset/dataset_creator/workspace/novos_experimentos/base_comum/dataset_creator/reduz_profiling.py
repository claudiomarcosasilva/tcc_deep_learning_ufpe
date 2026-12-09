#!/usr/bin/env python3
import argparse
import json
import os
import time
from pathlib import Path
from typing import Set


def carregar_nomes_unicos(caminho_lista_txt: Path) -> Set[str]:
    """Lê o arquivo .txt com os nomes dos documentos únicos e retorna um set O(1)."""
    nomes_unicos = set()
    with open(caminho_lista_txt, "r", encoding="utf-8") as f:
        for linha in f:
            nome = linha.strip()
            if nome:
                nomes_unicos.add(nome)
    return nomes_unicos


def filtrar_profiling_por_unicos(
    caminho_profiling_entrada: Path,
    caminho_lista_unicos: Path,
    caminho_profiling_saida: Path,
) -> dict:
    """
    Filtra o arquivo profiling_corpus.jsonl mantendo exclusivamente as linhas
    cujo 'nome_do_arquivo' consta na lista de arquivos deduplicados.
    """
    t0 = time.time()
    caminho_profiling_entrada = Path(caminho_profiling_entrada)
    caminho_lista_unicos = Path(caminho_lista_unicos)
    caminho_profiling_saida = Path(caminho_profiling_saida)
    caminho_profiling_saida.parent.mkdir(parents=True, exist_ok=True)

    print("=" * 80)
    print("[*] FILTRAGEM DE PROFILING POR LISTA DEDUPLICADA")
    print(f"[*] Profiling original: {caminho_profiling_entrada}")
    print(f"[*] Lista de únicos:    {caminho_lista_unicos}")
    print("=" * 80)

    # 1. Carrega a lista de arquivos aprovados em uma tabela hash (set)
    nomes_aprovados = carregar_nomes_unicos(caminho_lista_unicos)
    print(f"[✓] {len(nomes_aprovados):,} nomes de arquivos únicos carregados na memória.")

    # 2. Varre o JSONL em streaming e escreve apenas os registros aprovados
    total_lidos = 0
    total_mantidos = 0
    nomes_encontrados = set()

    with (
        open(caminho_profiling_entrada, "r", encoding="utf-8") as f_in,
        open(caminho_profiling_saida, "w", encoding="utf-8") as f_out,
    ):
        for linha in f_in:
            linha_str = linha.strip()
            if not linha_str:
                continue

            total_lidos += 1
            registro = json.loads(linha_str)
            nome_arq = registro.get("nome_do_arquivo")

            if nome_arq in nomes_aprovados:
                # Preserva a linha exatamente como no JSONL original (minificada)
                f_out.write(linha_str + "\n")
                total_mantidos += 1
                nomes_encontrados.add(nome_arq)

    nao_encontrados = len(nomes_aprovados) - len(nomes_encontrados)
    taxa_retencao = (total_mantidos / max(1, total_lidos)) * 100
    tempo_total = time.time() - t0

    print("\n" + "=" * 80)
    print(f"[✓] FILTRAGEM CONCLUÍDA EM {tempo_total:.2f}s!")
    print(f"[*] Registros lidos no profiling original: {total_lidos:,}")
    print(f"[*] Registros mantidos (deduplicados):     {total_mantidos:,} ({taxa_retencao:.2f}%)")
    if nao_encontrados > 0:
        print(f"[!] Aviso: {nao_encontrados:,} nomes da lista não constavam no profiling.")
    print(f"[*] Novo profiling salvo em: {caminho_profiling_saida}")
    print("=" * 80)

    return {
        "total_lidos": total_lidos,
        "total_mantidos": total_mantidos,
        "nao_encontrados": nao_encontrados,
        "tempo_segundos": round(tempo_total, 2),
    }


def _raiz_workspace() -> Path:
    env = os.environ.get("TCC_REPO", "").strip()
    if env:
        return Path(env)
    return Path(__file__).resolve().parents[3]


def _deposito(*partes: str) -> Path:
    import sys

    for pai in Path(__file__).resolve().parents:
        host = pai / "scripts_experimentos" / "_comum" / "hosts.py"
        if host.is_file():
            raiz = str(pai / "scripts_experimentos")
            if raiz not in sys.path:
                sys.path.insert(0, raiz)
            from _comum.hosts import deposito

            return deposito(*partes)
    raise SystemExit("Defina a variável TCC_DEPOSITO.")


def _construir_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Filtra profiling_corpus.jsonl mantendo apenas documentos presentes em lista de únicos."
    )
    p.add_argument(
        "--entrada",
        type=Path,
        default=None,
        help="Caminho do profiling_corpus.jsonl de origem. Padrão: $TCC_DEPOSITO/m3_dapt/adaptacao/corpus_dapt/profiling_corpus.jsonl",
    )
    p.add_argument(
        "--lista-unicos",
        type=Path,
        default=None,
        help="Arquivo texto (.txt) com nomes de arquivos únicos (1 por linha). Padrão: $TCC_DEPOSITO/m2_dataset/dataset_creator/arquivos_unicos_permutados.txt",
    )
    p.add_argument(
        "--saida",
        type=Path,
        default=None,
        help="Arquivo JSONL de saída filtrado. Padrão: $TCC_DEPOSITO/m2_dataset/dataset_creator/profiling_corpus_deduplicado.jsonl",
    )
    return p


if __name__ == "__main__":
    args = _construir_parser().parse_args()
    filtrar_profiling_por_unicos(
        caminho_profiling_entrada=args.entrada or _deposito("m3_dapt", "adaptacao", "corpus_dapt", "profiling_corpus.jsonl"),
        caminho_lista_unicos=args.lista_unicos or _deposito("m2_dataset", "dataset_creator", "arquivos_unicos_permutados.txt"),
        caminho_profiling_saida=args.saida or _deposito("m2_dataset", "dataset_creator", "profiling_corpus_deduplicado.jsonl"),
    )
