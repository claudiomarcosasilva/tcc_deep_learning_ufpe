#!/usr/bin/env python3
"""Gera amostra JSONL de demonstracao para o Google Colab a partir de textos_limpos_total/.

Seleciona em uma unica varredura de `dados_experimentos/textos_limpos_total/` (arquivos `.txt`):
  1. `--n-enormes` (padrao 250): maiores pecas por tamanho de arquivo com texto valido;
  2. `--n-diversos` (padrao 250): garantindo pelo menos 1 documento de cada tipo distinto
     extraido do nome do arquivo e completando em round-robin pelos tipos;
  3. `--n-aleatorios` (padrao 250): amostra aleatoria livre de documentos restantes.

Cada linha do JSONL de saida contem exatamente `{"texto": ..., "tipo": ...}`, com
`texto` trazendo o documento completo (cabecalho + corpo + assinatura) e `tipo` formatado
de maneira elegante a partir do nome do arquivo.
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
import time
import unicodedata
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

REPO_PADRAO = Path(os.environ.get("TCC_REPO") or Path(__file__).resolve().parents[2])
TEXTOS_PADRAO = adiado(lambda: acervo('textos_limpos_total'))
SAIDA_PADRAO = adiado(lambda: deposito('m5_ner', 'amostra_demo_ner_colab_750.jsonl'))

RX_TIPO_NOME = re.compile(r"_\(([^()]+)\)\.txt$", re.IGNORECASE)
RX_TIPO_FALLBACK = re.compile(r"_-_\d{4}-\d{2}-\d{2}_[0-9:.]+_-_(.+)\.txt$", re.IGNORECASE)

MAPA_TIPOS_LEGIVEIS = {
    "_sentenca": "Sentença",
    "sentenca": "Sentença",
    "_sentencatipoa": "Sentença tipo A",
    "sentencatipoa": "Sentença tipo A",
    "_sentencatipob": "Sentença tipo B",
    "sentencatipob": "Sentença tipo B",
    "_sentencatipoc": "Sentença tipo C",
    "sentencatipoc": "Sentença tipo C",
    "_sentencatipoe": "Sentença tipo E",
    "sentencatipoe": "Sentença tipo E",
    "_sentencatipom": "Sentença tipo M",
    "sentencatipom": "Sentença tipo M",
    "_sentencaextintiva": "Sentença Extintiva",
    "sentencaextintiva": "Sentença Extintiva",
    "_decisao": "Decisão",
    "decisao": "Decisão",
    "_decisaomonocraticaterminativacomresolucaodemerito": "Decisão Monocrática Terminativa com Resolução de Mérito",
    "decisaomonocraticaterminativacomresolucaodemerito": "Decisão Monocrática Terminativa com Resolução de Mérito",
    "_decisaomonocraticaterminativasemresolucaodemerito": "Decisão Monocrática Terminativa sem Resolução de Mérito",
    "decisaomonocraticaterminativasemresolucaodemerito": "Decisão Monocrática Terminativa sem Resolução de Mérito",
    "_decisaoextintivaemrecursoinominado": "Decisão Extintiva em Recurso Inominado",
    "decisaoextintivaemrecursoinominado": "Decisão Extintiva em Recurso Inominado",
    "_despacho": "Despacho",
    "despacho": "Despacho",
    "_despachodeinspecao": "Despacho de Inspeção",
    "despachodeinspecao": "Despacho de Inspeção",
    "_despachodeprevencao": "Despacho de Prevenção",
    "despachodeprevencao": "Despacho de Prevenção",
    "_acordao": "Acórdão",
    "acordao": "Acórdão",
    "_atoordinatorio": "Ato Ordinatório",
    "atoordinatorio": "Ato Ordinatório",
    "_certidao": "Certidão",
    "certidao": "Certidão",
    "_certidaotransitoemjulgado": "Certidão de Trânsito em Julgado",
    "certidaotransitoemjulgado": "Certidão de Trânsito em Julgado",
    "_certidaodetransitoemjulgado": "Certidão de Trânsito em Julgado",
    "certidaodetransitoemjulgado": "Certidão de Trânsito em Julgado",
    "_certidaodeintimacao": "Certidão de Intimação",
    "certidaodeintimacao": "Certidão de Intimação",
    "_certidaodecorreicao": "Certidão de Correição",
    "certidaodecorreicao": "Certidão de Correição",
    "_certidaodemovimentacaoprocessualsobrestamento": "Certidão de Movimentação Processual - Sobrestamento",
    "certidaodemovimentacaoprocessualsobrestamento": "Certidão de Movimentação Processual - Sobrestamento",
    "_termodeaudiencia": "Termo de Audiência",
    "termodeaudiencia": "Termo de Audiência",
    "_intimacaodepauta": "Intimação de Pauta",
    "intimacaodepauta": "Intimação de Pauta",
    "_admissibilidadedopedidodeuniformizacao": "Admissibilidade do Pedido de Uniformização",
    "admissibilidadedopedidodeuniformizacao": "Admissibilidade do Pedido de Uniformização",
}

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
}


def recusar_destino_proibido(caminho: Path) -> None:
    texto = str(Path(caminho).resolve())
    for proibido in ("dados_experimentos", "/datasets", "/volume/sdb2"):
        if proibido in texto:
            raise SystemExit(
                f"Destino proibido ({caminho}). Grave em resumo_experimentos/ ou /tmp."
            )


def remover_acentos(texto: str) -> str:
    nfkd = unicodedata.normalize("NFKD", texto)
    return "".join(ch for ch in nfkd if not unicodedata.combining(ch))


def gravar_json_atomico(caminho: Path, payload: Any) -> None:
    caminho = Path(caminho)
    caminho.parent.mkdir(parents=True, exist_ok=True)
    tmp = caminho.with_name(f".{caminho.name}.{os.getpid()}.tmp")
    try:
        with tmp.open("w", encoding="utf-8") as fh:
            json.dump(payload, fh, ensure_ascii=False, indent=2)
            fh.write("\n")
        os.replace(tmp, caminho)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


def escrever_jsonl(caminho: Path, registros: Iterable[dict[str, Any]]) -> int:
    caminho = Path(caminho)
    caminho.parent.mkdir(parents=True, exist_ok=True)
    tmp = caminho.with_name(f".{caminho.name}.{os.getpid()}.tmp")
    n = 0
    try:
        with tmp.open("w", encoding="utf-8") as fh:
            for reg in registros:
                fh.write(json.dumps(reg, ensure_ascii=False) + "\n")
                n += 1
        os.replace(tmp, caminho)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise
    return n


def _extrair_chave_tipo_nome(nome: str) -> str:
    m = RX_TIPO_NOME.search(nome)
    if m and m.group(1).strip():
        return m.group(1).strip()
    m2 = RX_TIPO_FALLBACK.search(nome)
    if m2 and m2.group(1).strip():
        candidato = re.sub(r"_\([^()]+\)$", "", m2.group(1)).strip()
        if candidato:
            return candidato
    return "DESCONHECIDO"


def normalizar_tipo_legivel(tipo_documento: str | None, nome_arquivo: str | None = None) -> str:
    """Converte tipo bruto extraido do arquivo em rotulo legivel."""
    raw = (tipo_documento or "").strip()
    if not raw and nome_arquivo:
        chave_nome = _extrair_chave_tipo_nome(nome_arquivo)
        if chave_nome != "DESCONHECIDO":
            raw = chave_nome

    chave = re.sub(r"[^a-z0-9_]", "", remover_acentos(raw.lower())).replace("_", "")
    if chave in MAPA_TIPOS_LEGIVEIS:
        return MAPA_TIPOS_LEGIVEIS[chave]
    chave_und = "_" + chave
    if chave_und in MAPA_TIPOS_LEGIVEIS:
        return MAPA_TIPOS_LEGIVEIS[chave_und]

    if raw and (" " in raw or any(ord(c) > 127 for c in raw)):
        return raw.lstrip("_").replace("_", " ").strip()

    limpo = raw.lstrip("_").replace("_", " ").strip()
    if not limpo or limpo.upper() == "DESCONHECIDO":
        return "Documento Judicial"
    return limpo[:1].upper() + limpo[1:]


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

        if re.fullmatch(r"[ivxlcdm]+", chave) and len(chave) <= 5 and chave not in {"em", "de", "di"}:
            saida.append(tok.upper())
            continue

        low = tok.lower()
        if idx > 0 and tokens[idx - 1] != "-" and low in PREPOSICOES_MIN:
            saida.append(low)
        else:
            saida.append(low[:1].upper() + low[1:])

    return " ".join(saida)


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
    min_texto: int,
    ids_usados: set[str],
    hashes_usados: set[str],
) -> dict[str, Any] | None:
    stem = caminho.stem
    if stem in ids_usados:
        return None
    try:
        texto = caminho.read_text(encoding="utf-8", errors="replace").strip()
    except Exception:
        return None
    if len(texto) < min_texto:
        return None

    h = _hash_texto(texto)
    if h in hashes_usados:
        return None

    tipo_bruto = _extrair_chave_tipo_nome(caminho.name)
    tipo_elegante = formatar_tipo_elegante(tipo_bruto, nome_arquivo=caminho.name)
    ids_usados.add(stem)
    hashes_usados.add(h)
    return {
        "id": stem,
        "texto": texto,
        "tipo": tipo_elegante,
        "len_texto": len(texto),
        "tamanho_arquivo": int(caminho.stat().st_size),
    }


def gerar_amostra_demo(args: argparse.Namespace) -> dict[str, Any]:
    t0 = time.time()
    textos_dir = Path(args.textos_dir)
    saida_path = Path(args.saida)
    recusar_destino_proibido(saida_path)
    if not textos_dir.is_dir():
        raise SystemExit(f"Diretorio --textos-dir nao encontrado: {textos_dir}")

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
    with os.scandir(textos_dir) as it:
        for entry in it:
            if not entry.name.endswith(".txt"):
                continue
            stem = entry.name[:-4]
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

            # 2) Reservoir por tipo extraido do nome do arquivo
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
        item = _ler_peca_valida(Path(path_str), args.min_texto, ids_usados, hashes_usados)
        if item is not None:
            enormes.append(item)

    # --- Bloco 2: Diversos (>=1 de cada tipo, completando round-robin) ---
    diversos: list[dict[str, Any]] = []
    filas_tipos: dict[str, list[str]] = {}
    for tk, caminhos in res_por_tipo.items():
        copia = list(caminhos)
        rng.shuffle(copia)
        filas_tipos[tk] = copia

    tipos_ordenados = [t for t, _ in cont_por_tipo.most_common()]
    for tk in tipos_ordenados:
        if len(diversos) >= args.n_diversos:
            break
        fila = filas_tipos[tk]
        while fila:
            p_str = fila.pop()
            item = _ler_peca_valida(Path(p_str), args.min_texto, ids_usados, hashes_usados)
            if item is not None:
                diversos.append(item)
                break

    rng.shuffle(tipos_ordenados)
    while len(diversos) < args.n_diversos:
        progrediu = False
        for tk in tipos_ordenados:
            if len(diversos) >= args.n_diversos:
                break
            fila = filas_tipos[tk]
            while fila:
                p_str = fila.pop()
                item = _ler_peca_valida(Path(p_str), args.min_texto, ids_usados, hashes_usados)
                if item is not None:
                    diversos.append(item)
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
        item = _ler_peca_valida(Path(p_str), args.min_texto, ids_usados, hashes_usados)
        if item is not None:
            aleatorios.append(item)

    combinado = enormes + diversos + aleatorios
    if args.embaralhar:
        rng.shuffle(combinado)

    registros_jsonl = [{"texto": x["texto"], "tipo": x["tipo"]} for x in combinado]
    escrever_jsonl(saida_path, registros_jsonl)

    def _stats_bloco(lst: list[dict[str, Any]]) -> dict[str, Any]:
        if not lst:
            return {"n": 0, "min_chars": 0, "media_chars": 0.0, "max_chars": 0, "tipos_distintos": 0}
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
        "textos_dir": str(textos_dir),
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
    p = argparse.ArgumentParser(
        description="Gera amostra JSONL (`texto`, `tipo`) a partir de textos_limpos_total/ (.txt)"
    )
    p.add_argument("--textos-dir", type=Path, default=TEXTOS_PADRAO)
    p.add_argument("--saida", type=Path, default=SAIDA_PADRAO)
    p.add_argument("--n-enormes", type=int, default=250)
    p.add_argument("--n-diversos", type=int, default=250)
    p.add_argument("--n-aleatorios", type=int, default=250)
    p.add_argument("--min-texto", type=int, default=200)
    p.add_argument("--excluir-ids-json", type=Path, default=None)
    p.add_argument("--embaralhar", action="store_true")
    p.add_argument("--limite-varredura", type=int, default=0, help="0 = varre todo textos_limpos_total")
    p.add_argument("--seed", type=int, default=42)
    return p


def main() -> None:
    args = construir_parser().parse_args()
    gerar_amostra_demo(args)


if __name__ == "__main__":
    main()
