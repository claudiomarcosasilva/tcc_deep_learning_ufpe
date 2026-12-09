#!/usr/bin/env python3
import argparse
import json
import random
import time
from pathlib import Path
from typing import List


def amostrar_round_robin(
    caminho_entrada: Path,
    caminho_saida: Path,
    limite: int = 70000,
    embaralhar_dentro_do_grupo: bool = False,
    seed: int = 42,
) -> dict:
    """
    Percorre os grupos do resumo agrupado em varreduras circulares (Round-Robin):
    - Na 1ª passada, pega 1 item de cada grupo (parando imediatamente se atingir o limite).
    - Se o limite ainda não foi atingido e restarem arquivos nos grupos, inicia a 2ª passada,
      3ª passada, etc., até atingir o limite exato ou esgotar todos os arquivos disponíveis.
    """
    t0 = time.time()
    caminho_entrada = Path(caminho_entrada)
    caminho_saida = Path(caminho_saida)
    caminho_saida.parent.mkdir(parents=True, exist_ok=True)

    if not caminho_entrada.exists():
        raise FileNotFoundError(f"Arquivo de entrada não encontrado: {caminho_entrada}")

    print("=" * 80)
    print("[*] AMOSTRAGEM ESTRATIFICADA ROUND-ROBIN POR GRUPOS")
    print(f"[*] Arquivo de entrada: {caminho_entrada}")
    print(f"[*] Arquivo de saída:   {caminho_saida}")
    print(f"[*] Limite alvo:        {limite:,} linhas")
    print("=" * 80)

    with open(caminho_entrada, "r", encoding="utf-8") as f:
        grupos_dict = json.load(f)

    listas_por_grupo: List[List[str]] = []
    total_disponivel = 0
    rng = random.Random(seed)

    for grupo_id, dados in grupos_dict.items():
        arqs = list(dados.get("arquivos", []))
        if not arqs:
            continue
        if embaralhar_dentro_do_grupo:
            rng.shuffle(arqs)
        listas_por_grupo.append(arqs)
        total_disponivel += len(arqs)

    num_grupos = len(listas_por_grupo)
    print(f"[✓] {num_grupos:,} grupos carregados ({total_disponivel:,} arquivos disponíveis no total).")

    if limite <= 0 or num_grupos == 0:
        caminho_saida.write_text("", encoding="utf-8")
        return {"selecionados": 0, "rodadas": 0, "grupos_cobertos": 0}

    selecionados: List[str] = []
    grupos_cobertos = set()
    rodada = 0

    while len(selecionados) < limite:
        adicionados_na_rodada = 0

        for idx_grupo, lista_arqs in enumerate(listas_por_grupo):
            if rodada < len(lista_arqs):
                selecionados.append(lista_arqs[rodada])
                grupos_cobertos.add(idx_grupo)
                adicionados_na_rodada += 1

                if len(selecionados) >= limite:
                    break

        rodada += 1

        if adicionados_na_rodada == 0:
            print(f"[!] Aviso: Todos os {total_disponivel:,} arquivos disponíveis foram coletados antes de atingir o limite de {limite:,}.")
            break

    with open(caminho_saida, "w", encoding="utf-8") as f_out:
        f_out.write("\n".join(selecionados) + ("\n" if selecionados else ""))

    tempo_total = time.time() - t0
    print("\n" + "=" * 80)
    print(f"[✓] AMOSTRAGEM CONCLUÍDA EM {tempo_total:.2f}s!")
    print(f"[*] Total de linhas gravadas:   {len(selecionados):,}")
    print(f"[*] Grupos distintos cobertos:  {len(grupos_cobertos):,} de {num_grupos:,}")
    print(f"[*] Rodadas completas/parciais: {rodada}")
    print(f"[*] Arquivo gerado em:          {caminho_saida}")
    print("=" * 80)

    return {
        "selecionados": len(selecionados),
        "rodadas": rodada,
        "grupos_cobertos": len(grupos_cobertos),
        "total_grupos": num_grupos,
        "tempo_segundos": round(tempo_total, 2),
    }


def main():
    parser = argparse.ArgumentParser(
        description="Seleciona amostras balanceadas em Round-Robin a partir do resumo agrupado."
    )
    parser.add_argument(
        "-i",
        "--entrada",
        type=Path,
        required=True,
        help="Caminho para o JSON de resumo agrupado (ex: resumo_agrupado_profiling.json)",
    )
    parser.add_argument(
        "-o",
        "--saida",
        type=Path,
        required=True,
        help="Caminho para o arquivo .txt de saída com a lista selecionada",
    )
    parser.add_argument(
        "-l",
        "--limit",
        type=int,
        default=70000,
        help="Número máximo de linhas/arquivos a selecionar (padrão: 70000)",
    )
    parser.add_argument(
        "--embaralhar",
        action="store_true",
        help="Embaralha a ordem dos arquivos dentro de cada grupo antes de amostrar (opcional)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Semente aleatória caso --embaralhar seja ativado (padrão: 42)",
    )

    args = parser.parse_args()
    amostrar_round_robin(
        caminho_entrada=args.entrada,
        caminho_saida=args.saida,
        limite=args.limit,
        embaralhar_dentro_do_grupo=args.embaralhar,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
