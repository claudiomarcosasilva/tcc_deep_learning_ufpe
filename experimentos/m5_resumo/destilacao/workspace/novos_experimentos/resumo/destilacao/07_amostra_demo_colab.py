#!/usr/bin/env python3
"""Gera amostra JSONL de demonstracao para o Google Colab com campos `texto` e `tipo`.

Seleciona em uma unica varredura de `dados_experimentos/segmentados/json/`:
  1. `--n-enormes` (padrao 250): maiores pecas por tamanho de arquivo com `secoes.corpo` valido;
  2. `--n-diversos` (padrao 250): garantindo pelo menos 1 documento de cada tipo distinto e
     completando em round-robin pelos tipos;
  3. `--n-aleatorios` (padrao 250): amostra aleatoria livre de documentos restantes.

Cada linha do JSONL de saida contem exatamente `{"texto": ..., "tipo": ...}`, com
`tipo` formatado de maneira elegante para dropdown (`#@param`) no Colab.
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


import argparse
import hashlib
import heapq
import json
import os
import random
import re
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_PASTA_ATUAL = Path(__file__).resolve().parent
if str(_PASTA_ATUAL) not in sys.path:
    sys.path.insert(0, str(_PASTA_ATUAL))

from telemetria_resumo import (  # noqa: E402
    escrever_jsonl,
    gravar_json_atomico,
    normalizar_tipo_legivel,
    remover_acentos,
)

REPO_PADRAO = Path(os.environ.get("TCC_REPO") or Path(__file__).resolve().parents[3])
SEGMENTADOS_PADRAO = adiado(lambda: acervo('segmentados', 'json'))
SAIDA_PADRAO = adiado(lambda: deposito('m5_resumo', 'destilacao', 'amostra_demo_colab_750.jsonl'))

RX_TIPO_NOME = re.compile(r"_\(([^()]+)\)\.json$")

PREPOSICOES_MIN = {
    "de", "da", "do", "das", "dos", "em", "por", "com", "sem", "para",
    "e", "a", "o", "ao", "à", "às", "aos", "no", "na", "nos", "nas",
    "sobre", "perante", "contra", "sob", "entre", "até", "ou",
}

SIGLAS_EXATAS = {
    "inss": "INSS",
    "pje": "PJe",
    "trf3": "TRF3",
    "trf": "TRF",
    "stj": "STJ",
    "stf": "STF",
    "tnu": "TNU",
    "rpv": "RPV",
    "cnj": "CNJ",
    "cpf": "CPF",
    "cnpj": "CNPJ",
    "oab": "OAB",
    "ppp": "PPP",
    "nb": "NB",
    "jef": "JEF",
    "cpc": "CPC",
    "loas": "LOAS",
    "bpc": "BPC",
    "fgts": "FGTS",
    "pdf": "PDF",
    "mpf": "MPF",
    "dpu": "DPU",
    "agu": "AGU",
    "whatsapp": "WhatsApp",
    "e-mail": "e-mail",
    "email": "e-mail",
    "ajg": "AJG",
    "ctc": "CTC",
    "cnis": "CNIS",
    "der": "DER",
    "dib": "DIB",
    "rmi": "RMI",
    "rma": "RMA",
    "dpu": "DPU",
}


def recusar_destino_proibido(caminho: Path) -> None:
    texto = str(Path(caminho).resolve())
    for proibido in ("dados_experimentos", "/datasets", "/volume/sdb2"):
        if proibido in texto:
            raise SystemExit(
                f"Destino proibido ({caminho}). Grave em resumo_experimentos/ ou /tmp."
            )


def formatar_tipo_elegante(tipo_doc: str | None, nome_arquivo: str | None = None) -> str:
    """Normaliza e aplica capitalizacao juridica elegante ao tipo documental."""
    base = normalizar_tipo_legivel(tipo_doc, nome_arquivo=nome_arquivo)
    base = re.sub(r"\s*[-_]+\s*", lambda m: " - " if "-" in m.group(0) else " ", base)
    base = re.sub(r"\s+", " ", base).strip()
    if not base:
        return "Documento Judicial"

    tokens = base.split(" ")
    saida: list[str] = []
    for idx, tok in enumerate(tokens):
        if tok == "-":
            saida.append("-")
            continue
        # Preserva sufixo "tipo A/B/C/M"
        if (
            idx > 0
            and idx + 1 < len(tokens)
            and remover_acentos(tok.lower()) == "tipo"
            and len(tokens[idx + 1]) == 1
            and tokens[idx + 1].isalpha()
        ):
            saida.append("tipo")
            continue
        if (
            idx > 0
            and remover_acentos(tokens[idx - 1].lower()) == "tipo"
            and len(tok) == 1
            and tok.isalpha()
        ):
            saida.append(tok.upper())
            continue

        chave = remover_acentos(tok.lower())
        if chave in SIGLAS_EXATAS:
            saida.append(SIGLAS_EXATAS[chave])
            continue

        # Numerais romanos (I, II, III, IV, V...)
        if re.fullmatch(r"[ivxlcdm]+", chave) and len(chave) <= 5 and chave not in {"em", "de", "di"}:
            saida.append(tok.upper())
            continue

        low = tok.lower()
        if idx > 0 and tokens[idx - 1] != "-" and low in PREPOSICOES_MIN:
            saida.append(low)
        else:
            saida.append(low[:1].upper() + low[1:])

    return " ".join(saida)


def _extrair_chave_tipo_nome(nome: str) -> str:
    m = RX_TIPO_NOME.search(nome)
    return m.group(1) if m else "DESCONHECIDO"


def _hash_texto(texto: str) -> str:
    norm = re.sub(r"\s+", " ", texto.lower()).strip()
    return hashlib.sha1(norm.encode("utf-8", errors="ignore")).hexdigest()


def _carregar_ids_excluidos(caminho: Path | None) -> set[str]:
    if caminho is None:
        return set()
    if not caminho.is_file():
        raise SystemExit(f"Arquivo --excluir-ids-json nao encontrado: {caminho}")
    bruto = json.loads(caminho.read_text(encoding="utf-8"))
    ids: set[str] = set()
    if isinstance(bruto, list):
        ids.update(str(x) for x in bruto)
    elif isinstance(bruto, dict):
        if isinstance(bruto.get("doc_ids"), dict):
            for lst in bruto["doc_ids"].values():
                if isinstance(lst, list):
                    ids.update(str(x) for x in lst)
        for chave in ("ids", "train", "validation", "test", "train_ids", "val_loss_ids", "val_gen_ids"):
            val = bruto.get(chave)
            if isinstance(val, list):
                ids.update(str(x) for x in val)
    return ids


def _ler_peca_valida(
    caminho: Path,
    min_corpo: int,
    ids_usados: set[str],
    hashes_usados: set[str],
) -> dict[str, Any] | None:
    stem = caminho.stem
    if stem in ids_usados:
        return None
    try:
        bruto = json.loads(caminho.read_text(encoding="utf-8", errors="replace"))
    except Exception:
        return None
    if not isinstance(bruto, dict):
        return None
    secoes = bruto.get("secoes")
    if not isinstance(secoes, dict):
        return None
    corpo = (secoes.get("corpo") or "").strip()
    if len(corpo) < min_corpo:
        return None
    h = _hash_texto(corpo)
    if h in hashes_usados:
        return None

    doc_id = str(bruto.get("id") or stem)
    if doc_id in ids_usados:
        return None

    tipo_raw = str(bruto.get("tipo_documento") or "")
    tipo_elegante = formatar_tipo_elegante(tipo_raw, nome_arquivo=caminho.name)
    ids_usados.add(stem)
    ids_usados.add(doc_id)
    hashes_usados.add(h)
    return {
        "id": doc_id,
        "texto": corpo,
        "tipo": tipo_elegante,
        "len_texto": len(corpo),
        "tamanho_arquivo": int(caminho.stat().st_size),
    }


def gerar_amostra_demo(args: argparse.Namespace) -> dict[str, Any]:
    t0 = time.time()
    seg_dir = Path(args.segmentados)
    saida_path = Path(args.saida)
    recusar_destino_proibido(saida_path)
    if not seg_dir.is_dir():
        raise SystemExit(f"Diretorio --segmentados nao encontrado: {seg_dir}")

    ids_excluidos = _carregar_ids_excluidos(args.excluir_ids_json)
    rng = random.Random(args.seed)

    cap_enormes = max(args.n_enormes * 3, 600)
    cap_por_tipo = 16
    cap_aleatorios = max(args.n_aleatorios * 3, 750)

    heap_enormes: list[tuple[int, str, str]] = []
    res_por_tipo: dict[str, list[str]] = defaultdict(list)
    cont_por_tipo: Counter = Counter()
    res_aleatorios: list[str] = []

    n_varridos = 0
    with os.scandir(seg_dir) as it:
        for entry in it:
            if not entry.name.endswith(".json"):
                continue
            stem = entry.name[:-5]
            if stem in ids_excluidos:
                continue
            try:
                if not entry.is_file():
                    continue
                sz = int(entry.stat().st_size)
            except OSError:
                continue

            n_varridos += 1
            caminho_str = entry.path

            # 1) Heap dos maiores arquivos
            if args.n_enormes > 0:
                if len(heap_enormes) < cap_enormes:
                    heapq.heappush(heap_enormes, (sz, caminho_str, entry.name))
                elif sz > heap_enormes[0][0]:
                    heapq.heapreplace(heap_enormes, (sz, caminho_str, entry.name))

            # 2) Reservoir por tipo de arquivo
            if args.n_diversos > 0:
                tipo_chave = _extrair_chave_tipo_nome(entry.name)
                cont_por_tipo[tipo_chave] += 1
                c_tipo = cont_por_tipo[tipo_chave]
                bucket = res_por_tipo[tipo_chave]
                if len(bucket) < cap_por_tipo:
                    bucket.append(caminho_str)
                else:
                    j = rng.randrange(c_tipo)
                    if j < cap_por_tipo:
                        bucket[j] = caminho_str

            # 3) Reservoir aleatorio global
            if args.n_aleatorios > 0:
                if len(res_aleatorios) < cap_aleatorios:
                    res_aleatorios.append(caminho_str)
                else:
                    j = rng.randrange(n_varridos)
                    if j < cap_aleatorios:
                        res_aleatorios[j] = caminho_str

            if args.limite_varredura > 0 and n_varridos >= args.limite_varredura:
                break

    ids_usados = set(ids_excluidos)
    hashes_usados: set[str] = set()

    # --- Bloco 1: Enormes ---
    enormes: list[dict[str, Any]] = []
    for _, path_str, _ in sorted(heap_enormes, key=lambda x: x[0], reverse=True):
        if len(enormes) >= args.n_enormes:
            break
        item = _ler_peca_valida(Path(path_str), args.min_corpo, ids_usados, hashes_usados)
        if item is not None:
            enormes.append(item)

    # --- Bloco 2: Diversos (>=1 de cada tipo, completando round-robin) ---
    diversos: list[dict[str, Any]] = []
    filas_tipos: dict[str, list[str]] = {}
    for tk, caminhos in res_por_tipo.items():
        copia = list(caminhos)
        rng.shuffle(copia)
        filas_tipos[tk] = copia

    # Primeiro: 1 valido de cada tipo (ordenado do mais frequente para manter cobertura caso n_tipos > n_diversos)
    tipos_ordenados = [t for t, _ in cont_por_tipo.most_common()]
    tipos_cobertos_div: set[str] = set()
    for tk in tipos_ordenados:
        if len(diversos) >= args.n_diversos:
            break
        fila = filas_tipos[tk]
        while fila:
            p_str = fila.pop()
            item = _ler_peca_valida(Path(p_str), args.min_corpo, ids_usados, hashes_usados)
            if item is not None:
                diversos.append(item)
                tipos_cobertos_div.add(item["tipo"])
                break

    # Segundo: completa ate n_diversos em round-robin pelos tipos
    rng.shuffle(tipos_ordenados)
    while len(diversos) < args.n_diversos:
        progrediu = False
        for tk in tipos_ordenados:
            if len(diversos) >= args.n_diversos:
                break
            fila = filas_tipos[tk]
            while fila:
                p_str = fila.pop()
                item = _ler_peca_valida(Path(p_str), args.min_corpo, ids_usados, hashes_usados)
                if item is not None:
                    diversos.append(item)
                    tipos_cobertos_div.add(item["tipo"])
                    progrediu = True
                    break
        if not progrediu:
            break

    # --- Bloco 3: Aleatorios livres ---
    aleatorios: list[dict[str, Any]] = []
    rng.shuffle(res_aleatorios)
    for p_str in res_aleatorios:
        if len(aleatorios) >= args.n_aleatorios:
            break
        item = _ler_peca_valida(Path(p_str), args.min_corpo, ids_usados, hashes_usados)
        if item is not None:
            aleatorios.append(item)

    combinado = enormes + diversos + aleatorios
    if args.embaralhar:
        rng.shuffle(combinado)

    registros_jsonl = [{"texto": x["texto"], "tipo": x["tipo"]} for x in combinado]
    escrever_jsonl(saida_path, registros_jsonl)

    def _stats_bloco(lst: list[dict[str, Any]]) -> dict[str, Any]:
        if not lst:
            return {"n": 0, "min_chars": 0, "media_chars": 0.0, "max_chars": 0}
        lens = [x["len_texto"] for x in lst]
        return {
            "n": len(lst),
            "min_chars": min(lens),
            "media_chars": round(sum(lens) / len(lens), 1),
            "max_chars": max(lens),
            "tipos_distintos": len({x["tipo"] for x in lst}),
        }

    todos_tipos = sorted({x["tipo"] for x in combinado})
    relatorio = {
        "criado_em_utc": datetime.now(timezone.utc).isoformat(),
        "segmentados": str(seg_dir),
        "saida_jsonl": str(saida_path),
        "arquivos_varridos": n_varridos,
        "tipos_brutos_encontrados_varredura": len(cont_por_tipo),
        "total_exportado": len(registros_jsonl),
        "embaralhado": bool(args.embaralhar),
        "blocos": {
            "enormes": {
                "faixa_indices": [0, max(0, len(enormes) - 1)] if not args.embaralhar else None,
                **_stats_bloco(enormes),
            },
            "diversos": {
                "faixa_indices": [len(enormes), len(enormes) + max(0, len(diversos) - 1)] if not args.embaralhar else None,
                **_stats_bloco(diversos),
            },
            "aleatorios": {
                "faixa_indices": [
                    len(enormes) + len(diversos),
                    len(enormes) + len(diversos) + max(0, len(aleatorios) - 1),
                ] if not args.embaralhar else None,
                **_stats_bloco(aleatorios),
            },
        },
        "tipos_elegantes_unicos": len(todos_tipos),
        "lista_tipos_elegantes": todos_tipos,
        "duracao_s": round(time.time() - t0, 2),
    }
    rel_path = saida_path.with_suffix(".relatorio.json")
    gravar_json_atomico(rel_path, relatorio)
    print(json.dumps(relatorio, ensure_ascii=False, indent=2))
    return relatorio


def construir_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Gera amostra JSONL (`texto`, `tipo`) para demonstracao no Colab")
    p.add_argument("--segmentados", type=Path, default=SEGMENTADOS_PADRAO)
    p.add_argument("--saida", type=Path, default=SAIDA_PADRAO)
    p.add_argument("--n-enormes", type=int, default=250)
    p.add_argument("--n-diversos", type=int, default=250)
    p.add_argument("--n-aleatorios", type=int, default=250)
    p.add_argument("--min-corpo", type=int, default=200)
    p.add_argument("--excluir-ids-json", type=Path, default=None)
    p.add_argument("--embaralhar", action="store_true")
    p.add_argument("--limite-varredura", type=int, default=0, help="0 = varre todo segmentados/json")
    p.add_argument("--seed", type=int, default=42)
    return p


def main() -> None:
    args = construir_parser().parse_args()
    gerar_amostra_demo(args)


if __name__ == "__main__":
    main()
