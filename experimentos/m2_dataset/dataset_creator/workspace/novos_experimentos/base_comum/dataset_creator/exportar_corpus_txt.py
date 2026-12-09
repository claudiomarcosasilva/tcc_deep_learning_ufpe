#!/usr/bin/env python3
import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Tuple


def extrair_corpo_json(dados: dict, campo_texto: str = "corpo") -> str:
    """Extrai o texto de secoes.<campo_texto> com fallback seguro para outras estruturas."""
    if isinstance(dados.get("secoes"), dict) and isinstance(dados["secoes"].get(campo_texto), str):
        return dados["secoes"][campo_texto]
    if isinstance(dados.get("texto"), dict) and isinstance(dados["texto"].get(campo_texto), str):
        return dados["texto"][campo_texto]
    if isinstance(dados.get("text"), str):
        return dados["text"]
    return ""


def processar_arquivo_individual(
    nome_arquivo: str,
    pasta_jsons: Path,
    pasta_saida: Path,
    campo_texto: str = "corpo",
) -> Tuple[str, str]:
    """Lê um JSON, extrai secoes.corpo e grava como .txt na pasta de saída."""
    caminho_json = pasta_jsons / nome_arquivo
    if not caminho_json.exists():
        return "ausente", nome_arquivo

    try:
        with open(caminho_json, "r", encoding="utf-8") as f:
            dados = json.load(f)

        texto = extrair_corpo_json(dados, campo_texto=campo_texto).strip()
        if not texto:
            return "vazio", nome_arquivo

        # Substitui apenas a extensão final (.json -> .txt) preservando o restante do nome
        nome_txt = Path(nome_arquivo).with_suffix(".txt").name
        caminho_txt = pasta_saida / nome_txt

        with open(caminho_txt, "w", encoding="utf-8") as f_out:
            f_out.write(texto + "\n")

        return "ok", nome_txt
    except Exception as e:
        return "erro", f"{nome_arquivo} ({e})"


def exportar_corpus_txt(
    caminho_lista: Path,
    pasta_jsons: Path,
    pasta_saida: Path,
    campo_texto: str = "corpo",
    workers: int = 8,
) -> dict:
    """
    Lê a lista de arquivos selecionados, extrai o texto de secoes.<campo_texto>
    de cada JSON em pasta_jsons e salva como .txt em pasta_saida.
    """
    t0 = time.time()
    caminho_lista = Path(caminho_lista)
    pasta_jsons = Path(pasta_jsons)
    pasta_saida = Path(pasta_saida)
    pasta_saida.mkdir(parents=True, exist_ok=True)

    if not caminho_lista.exists():
        raise FileNotFoundError(f"Arquivo de lista não encontrado: {caminho_lista}")

    with open(caminho_lista, "r", encoding="utf-8") as f:
        nomes_arquivos = [linha.strip() for linha in f if linha.strip()]

    total = len(nomes_arquivos)
    print("=" * 80)
    print("[*] EXPORTAÇÃO DE TEXTOS EXTRAÍDOS (JSON -> TXT)")
    print(f"[*] Lista de entrada: {caminho_lista} ({total:,} arquivos)")
    print(f"[*] Pasta de JSONs:   {pasta_jsons}")
    print(f"[*] Pasta de saída:   {pasta_saida}")
    print(f"[*] Campo extraído:   secoes.{campo_texto}")
    print("=" * 80)

    contadores = {"ok": 0, "ausente": 0, "vazio": 0, "erro": 0}
    exemplos_problemas = []

    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = [
            executor.submit(
                processar_arquivo_individual,
                nome,
                pasta_jsons,
                pasta_saida,
                campo_texto,
            )
            for nome in nomes_arquivos
        ]

        for idx, future in enumerate(futures, start=1):
            status, info = future.result()
            contadores[status] += 1
            if status != "ok" and len(exemplos_problemas) < 10:
                exemplos_problemas.append((status, info))

            if idx % 10000 == 0 or idx == total:
                print(
                    f"  └─ Progresso: {idx:,}/{total:,} | "
                    f"Salvos: {contadores['ok']:,} | "
                    f"Ausentes: {contadores['ausente']:,} | "
                    f"Vazios: {contadores['vazio']:,} | "
                    f"Erros: {contadores['erro']:,}"
                )

    tempo_total = time.time() - t0
    print("\n" + "=" * 80)
    print(f"[✓] EXPORTAÇÃO CONCLUÍDA EM {tempo_total:.2f}s!")
    print(f"[*] Arquivos .txt gerados com sucesso: {contadores['ok']:,}")
    if exemplos_problemas:
        print("[!] Exemplos de arquivos não exportados:")
        for st, inf in exemplos_problemas:
            print(f"    - [{st.upper()}] {inf}")
    print(f"[*] Diretório final: {pasta_saida}")
    print("=" * 80)

    return contadores


def main():
    parser = argparse.ArgumentParser(
        description="Extrai secoes.corpo de uma lista de JSONs e salva como .txt."
    )
    parser.add_argument(
        "-l",
        "--lista",
        type=Path,
        default=Path("/tmp/resultado_interpolado/amostra_70k_shuffle.txt"),
        help="Caminho para o arquivo .txt contendo os nomes dos JSONs",
    )
    parser.add_argument(
        "-i",
        "--pasta-jsons",
        type=Path,
        default=Path("/tmp/json"),
        help="Diretório contendo os arquivos JSON originais (padrão: /tmp/json)",
    )
    parser.add_argument(
        "-o",
        "--saida",
        type=Path,
        default=Path("/tmp/receita_saida"),
        help="Diretório de saída onde os arquivos .txt serão gravados",
    )
    parser.add_argument(
        "-c",
        "--campo",
        type=str,
        default="corpo",
        help="Subcampo dentro de 'secoes' a ser extraído (padrão: corpo)",
    )
    parser.add_argument(
        "-w",
        "--workers",
        type=int,
        default=8,
        help="Número de threads paralelas para I/O (padrão: 8)",
    )

    args = parser.parse_args()
    exportar_corpus_txt(
        caminho_lista=args.lista,
        pasta_jsons=args.pasta_jsons,
        pasta_saida=args.saida,
        campo_texto=args.campo,
        workers=args.workers,
    )


if __name__ == "__main__":
    main()
