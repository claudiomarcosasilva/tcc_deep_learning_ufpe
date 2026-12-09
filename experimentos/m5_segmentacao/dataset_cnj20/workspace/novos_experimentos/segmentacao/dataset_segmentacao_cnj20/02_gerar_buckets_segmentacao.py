#!/usr/bin/env python3
"""SEG-D02. Gerador de buckets binarios (`np.memmap`) para segmentacao estrutural (3 estados).

Pre-tokeniza os splits gerados por `01_preparar_dataset_segmentacao_cnj20.py` (`train.jsonl`,
opcionalmente `validation.jsonl`, e `test.jsonl`) para os modelos `stjiris`, `bertimbau_large`
e `stjiris_desotimizado` (ou qualquer pasta local via `--modelo <caminho>`).

Premissas de projeto:
  - Texto plano limpo (nunca injeta marcas [CABECALHO]/[CORPO]/[ASSINATURA_RODAPE]).
  - Tokenizacao com `return_offsets_mapping=True` e janela deslizante (`512`, `stride=64`).
  - Rotulo por subtoken derivado diretamente das fronteiras em caracteres:
      0 = CABECALHO, 1 = CORPO, 2 = ASSINATURA, -100 = especiais ([CLS], [SEP], [PAD]).
  - Preserva `char_starts`, `char_ends`, `doc_idx`, `win_idx`, `tem_fronteira` e `docs_meta_{split}.jsonl`
    para permitir Viterbi Monotonico (0 -> 1 -> 2) e avaliacao exata em caracteres na inferencia.
"""

from __future__ import annotations

import argparse
import errno
import gc
import hashlib
import json
import os
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

_BASE_COMUM = Path(__file__).resolve().parents[2] / "base_comum"
if str(_BASE_COMUM) not in sys.path:
    sys.path.insert(1, str(_BASE_COMUM))

from protocolo import REPO, em_demiurgo, gravar  # noqa: E402


def _hosts():
    import sys

    raiz = str(REPO / "scripts_experimentos")
    if raiz not in sys.path:
        sys.path.insert(0, raiz)
    from _comum.hosts import deposito, deposito_workspace

    return deposito, deposito_workspace


def presets_modelo(raiz: Path) -> dict[str, Path]:
    dapt = raiz / "m3_dapt" / "dapt_bert"
    return {
        "stjiris_desotimizado": dapt / "modelo_stj_desotimizado",
        "bertimbau_large": dapt / "modelo_bert",
        "stjiris": dapt / "modelo_stj",
    }


def saida_padrao() -> Path:
    _, deposito_workspace = _hosts()
    return deposito_workspace(Path(__file__), "buckets_cnj20")


LIMITE_SONDA_DEMIURGO = 20_000

LABELS_SEGMENTACAO = ["CABECALHO", "CORPO", "ASSINATURA"]
LABEL2ID_SEGMENTACAO = {"CABECALHO": 0, "CORPO": 1, "ASSINATURA": 2}
ORDEM_CURRICULUM = {"facil": 0, "intermediario": 1, "dificil": 2}


def gravar_json_atomico(caminho: Path, payload: Any) -> None:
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


def _mover_atomico_ou_copiar(src: Path, dst: Path) -> None:
    """Move `src` para `dst`, com fallback atomico via copia caso `--staging-dir` esteja em outro filesystem."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.replace(src, dst)
    except OSError as exc:
        if exc.errno != errno.EXDEV:
            raise
        tmp_dst = dst.with_name(f".{dst.name}.{os.getpid()}.tmp")
        try:
            shutil.copyfile(src, tmp_dst)
            os.replace(tmp_dst, dst)
            src.unlink(missing_ok=True)
        except Exception:
            tmp_dst.unlink(missing_ok=True)
            raise


def _configurar_threads_ambiente(threads: int) -> None:
    """Limita threads do tokenizador Rust (Rayon) e BLAS antes de carregar o tokenizer."""
    if threads <= 0:
        return
    valor = str(threads)
    for var in ("RAYON_NUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(var, valor)
    if threads == 1:
        os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


def sha256_arquivo(caminho: Path, chunk_bytes: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with caminho.open("rb") as fh:
        while bloco := fh.read(chunk_bytes):
            h.update(bloco)
    return h.hexdigest()


def ler_vocab_tokenizer_json(pasta: Path) -> dict[str, int]:
    arquivo = pasta if pasta.is_file() else (pasta / "tokenizer.json")
    if not arquivo.is_file():
        raise FileNotFoundError(f"tokenizer.json nao encontrado em {pasta}")
    bruto = json.loads(arquivo.read_text(encoding="utf-8"))
    modelo = bruto.get("model") or {}
    vocab = dict(modelo.get("vocab") or bruto.get("vocab") or {})
    for item in bruto.get("added_tokens") or []:
        c = item.get("content")
        idx = item.get("id")
        if isinstance(c, str) and isinstance(idx, int):
            vocab[c] = idx
    if not vocab:
        raise ValueError(f"Vocabulario vazio em {arquivo}")
    return vocab


def tamanho_vocab(vocab: dict[str, int]) -> int:
    return max(vocab.values()) + 1 if vocab else 0


def resolver_alvos_modelo(modelo_arg: str, raiz: Path | None = None) -> list[tuple[str, Path]]:
    if raiz is None:
        deposito, _ = _hosts()
        raiz = deposito("m3_dapt", "dapt_bert").parents[1]
    presets = presets_modelo(raiz)
    if modelo_arg == "todos":
        return [(nome, caminho) for nome, caminho in presets.items()]
    if modelo_arg in presets:
        return [(modelo_arg, presets[modelo_arg])]
    p = Path(modelo_arg).resolve()
    return [(p.name, p)]


def validar_seguranca(
    *,
    saida: Path,
    conferir: bool,
    limite_train: int,
    confirmar: bool,
    permitir_demiurgo: bool,
) -> None:
    if conferir:
        return
    try:
        res_saida = saida.resolve()
        res_padrao = saida_padrao().resolve()
        em_deposito = res_saida == res_padrao or res_padrao in res_saida.parents
    except (OSError, SystemExit):
        em_deposito = False
    if em_demiurgo() and not permitir_demiurgo:
        if limite_train <= 0 or limite_train > LIMITE_SONDA_DEMIURGO:
            raise SystemExit(
                f"No Demiurgo-dev use --conferir, ou informe --limite-train <= {LIMITE_SONDA_DEMIURGO} "
                f"(ou rode no Neuron 192.168.15.15; ou use --permitir-demiurgo)."
            )
    if em_deposito and not confirmar:
        raise SystemExit(
            "Destino no deposito oficial exige --confirmar explicito."
        )


def _limitar_janelas_miolo(
    janelas: list[dict[str, Any]],
    max_miolo: int,
) -> list[dict[str, Any]]:
    """Mantem 100% das janelas com fronteira/CAB/ASS e reduz excesso 100% CORPO se solicitado."""
    if max_miolo <= 0:
        return janelas
    miolo_idxs = [i for i, j in enumerate(janelas) if j["tem_fronteira"] == 0]
    if len(miolo_idxs) <= max_miolo:
        return janelas
    passo = len(miolo_idxs) / max_miolo
    escolhidos = {miolo_idxs[int(k * passo)] for k in range(max_miolo)}
    return [j for i, j in enumerate(janelas) if j["tem_fronteira"] == 1 or i in escolhidos]


def _tokenizar_split_para_staging(
    *,
    jsonl_path: Path,
    staging_dir: Path,
    tokenizer: Any,
    max_length: int,
    stride: int,
    limite_docs: int,
    max_janelas_miolo: int,
    docs_meta_destino: Path | None,
    lote_tokenizacao: int = 64,
    log_cada: int = 10_000,
    prefixo_log: str = "",
) -> dict[str, Any]:
    """Tokeniza um JSONL de segmentacao sem truncamento silencioso, gravando em `staging_dir`."""
    usable = max_length - 2
    if usable <= 0:
        raise ValueError(f"max_length invalido ({max_length}); deve ser >= 3.")
    if stride < 0 or stride >= usable:
        raise ValueError(f"stride invalido ({stride}); deve satisfazer 0 <= stride < {usable}.")
    step = usable - stride

    staging_dir.mkdir(parents=True, exist_ok=True)
    pad_id = int(tokenizer.pad_token_id if getattr(tokenizer, "pad_token_id", None) is not None else 0)
    cls_raw = getattr(tokenizer, "cls_token_id", None)
    if cls_raw is None:
        cls_raw = getattr(tokenizer, "bos_token_id", None)
    cls_id = int(cls_raw if cls_raw is not None else 101)
    sep_raw = getattr(tokenizer, "sep_token_id", None)
    if sep_raw is None:
        sep_raw = getattr(tokenizer, "eos_token_id", None)
    sep_id = int(sep_raw if sep_raw is not None else 102)

    buf_bin = 1024 * 1024
    f_ids = (staging_dir / "input_ids.bin").open("wb", buffering=buf_bin)
    f_len = (staging_dir / "len.bin").open("wb", buffering=buf_bin)
    f_lbl = (staging_dir / "labels.bin").open("wb", buffering=buf_bin)
    f_cs = (staging_dir / "char_starts.bin").open("wb", buffering=buf_bin)
    f_ce = (staging_dir / "char_ends.bin").open("wb", buffering=buf_bin)
    f_doc = (staging_dir / "doc_idx.bin").open("wb", buffering=buf_bin)
    f_win = (staging_dir / "win_idx.bin").open("wb", buffering=buf_bin)
    f_tf = (staging_dir / "tem_fronteira.bin").open("wb", buffering=buf_bin)
    f_curr = (staging_dir / "curr_rank.bin").open("wb", buffering=buf_bin)
    f_meta = docs_meta_destino.open("w", encoding="utf-8", buffering=buf_bin) if docs_meta_destino is not None else None

    lote_textos: list[str] = []
    lote_regs: list[dict[str, Any]] = []
    doc_idx = 0
    n_janelas_total = 0
    n_janelas_fronteira = 0
    max_janelas_doc = 0
    max_janelas_doc_bruto = 0
    docs_esperam_cab = 0
    docs_com_cab = 0
    docs_esperam_ass = 0
    docs_com_ass = 0
    t_inicio = time.monotonic()
    proximo_log = log_cada if log_cada > 0 else 0
    tag_log = prefixo_log or jsonl_path.stem

    def _flush_lote() -> None:
        nonlocal doc_idx, n_janelas_total, n_janelas_fronteira
        nonlocal max_janelas_doc, max_janelas_doc_bruto
        nonlocal docs_esperam_cab, docs_com_cab, docs_esperam_ass, docs_com_ass
        nonlocal proximo_log
        if not lote_textos:
            return
        # `transformers 5.x` trunca strings longas silenciosamente com `truncation=True` +
        # `return_overflowing_tokens=True`; tokenizamos inteiro e fatiaremos explicitamente.
        enc = tokenizer(
            lote_textos,
            add_special_tokens=False,
            truncation=False,
            padding=False,
            return_offsets_mapping=True,
            return_attention_mask=False,
            return_token_type_ids=False,
        )
        input_ids_all = enc["input_ids"]
        offsets_all = enc["offset_mapping"]

        for sample_i, reg in enumerate(lote_regs):
            fc = reg.get("fronteiras_char") or {}
            corpo_ini = int(fc["corpo"])
            ass_ini = int(fc["assinatura"])
            tam_chars = int(reg.get("tamanho_chars") or len(reg["texto"]))
            curr_rank = int(ORDEM_CURRICULUM.get(str(reg.get("faixa_curriculum") or "intermediario"), 1))

            full_ids = input_ids_all[sample_i]
            full_offs = offsets_all[sample_i]
            n_total = len(full_ids)

            janelas_doc: list[dict[str, Any]] = []
            if n_total == 0:
                ids = np.full(max_length, pad_id, dtype=np.int32)
                ids[0] = cls_id
                ids[1] = sep_id
                janelas_doc.append(
                    {
                        "ids": ids,
                        "len": 2,
                        "lbl": np.full(max_length, -100, dtype=np.int16),
                        "cs": np.full(max_length, -1, dtype=np.int32),
                        "ce": np.full(max_length, -1, dtype=np.int32),
                        "tem_fronteira": 0,
                        "tem_cab": False,
                        "tem_ass": False,
                    }
                )
            else:
                ini = 0
                while True:
                    fim = min(ini + usable, n_total)
                    seg_ids = full_ids[ini:fim]
                    seg_offs = full_offs[ini:fim]
                    n_tok = len(seg_ids)

                    ids = np.full(max_length, pad_id, dtype=np.int32)
                    ids[0] = cls_id
                    if n_tok > 0:
                        ids[1 : 1 + n_tok] = np.asarray(seg_ids, dtype=np.int32)
                    ids[1 + n_tok] = sep_id

                    lbl = np.full(max_length, -100, dtype=np.int16)
                    cs = np.full(max_length, -1, dtype=np.int32)
                    ce = np.full(max_length, -1, dtype=np.int32)

                    tem_cab = False
                    tem_ass = False
                    tem_fr = 0
                    if n_tok > 0:
                        offs_arr = np.asarray(seg_offs, dtype=np.int32)
                        s_arr = offs_arr[:, 0]
                        e_arr = offs_arr[:, 1]
                        valido = (s_arr != 0) | (e_arr != 0)
                        cls_arr = np.where(
                            s_arr < corpo_ini,
                            0,
                            np.where(s_arr < ass_ini, 1, 2),
                        ).astype(np.int16)
                        lbl[1 : 1 + n_tok] = np.where(valido, cls_arr, np.int16(-100))
                        cs[1 : 1 + n_tok] = np.where(valido, s_arr, np.int32(-1))
                        ce[1 : 1 + n_tok] = np.where(valido, e_arr, np.int32(-1))

                        cls_validos = cls_arr[valido]
                        tem_cab = bool(np.any(cls_validos == 0))
                        tem_corpo = bool(np.any(cls_validos == 1))
                        tem_ass = bool(np.any(cls_validos == 2))
                        n_distintas = int(tem_cab) + int(tem_corpo) + int(tem_ass)
                        # Janela e de fronteira se tiver >1 estado ou tocar CABECALHO (0) / ASSINATURA (2)
                        tem_fr = 1 if (n_distintas > 1 or tem_cab or tem_ass) else 0

                    janelas_doc.append(
                        {
                            "ids": ids,
                            "len": n_tok + 2,
                            "lbl": lbl,
                            "cs": cs,
                            "ce": ce,
                            "tem_fronteira": tem_fr,
                            "tem_cab": tem_cab,
                            "tem_ass": tem_ass,
                        }
                    )
                    if fim >= n_total:
                        break
                    ini += step

            n_janelas_bruto = len(janelas_doc)
            if n_janelas_bruto > max_janelas_doc_bruto:
                max_janelas_doc_bruto = n_janelas_bruto
            janelas_doc = _limitar_janelas_miolo(janelas_doc, max_janelas_miolo)
            if len(janelas_doc) > max_janelas_doc:
                max_janelas_doc = len(janelas_doc)

            if corpo_ini > 0:
                docs_esperam_cab += 1
                if any(j["tem_cab"] for j in janelas_doc):
                    docs_com_cab += 1
            if ass_ini < tam_chars:
                docs_esperam_ass += 1
                if any(j["tem_ass"] for j in janelas_doc):
                    docs_com_ass += 1

            if f_meta is not None:
                f_meta.write(
                    json.dumps(
                        {
                            "doc_idx": doc_idx,
                            "id": reg.get("id"),
                            "cnj20": reg.get("cnj20"),
                            "tipo_documento": reg.get("tipo_documento"),
                            "faixa_curriculum": reg.get("faixa_curriculum"),
                            "classe_densidade": reg.get("classe_densidade"),
                            "tamanho_chars": tam_chars,
                            "fronteiras_char": {"corpo": corpo_ini, "assinatura": ass_ini},
                            "spans": reg.get("spans"),
                            "n_janelas": len(janelas_doc),
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )

            for w_idx, jd in enumerate(janelas_doc):
                jd["ids"].tofile(f_ids)
                np.asarray([jd["len"]], dtype=np.int32).tofile(f_len)
                jd["lbl"].tofile(f_lbl)
                jd["cs"].tofile(f_cs)
                jd["ce"].tofile(f_ce)
                np.asarray([doc_idx], dtype=np.int32).tofile(f_doc)
                np.asarray([w_idx], dtype=np.int16).tofile(f_win)
                np.asarray([jd["tem_fronteira"]], dtype=np.uint8).tofile(f_tf)
                np.asarray([curr_rank], dtype=np.int8).tofile(f_curr)
                n_janelas_total += 1
                n_janelas_fronteira += int(jd["tem_fronteira"])

            doc_idx += 1

        lote_textos.clear()
        lote_regs.clear()

        if proximo_log > 0 and doc_idx >= proximo_log:
            elapsed = max(time.monotonic() - t_inicio, 1e-6)
            cob_ass = (docs_com_ass / docs_esperam_ass) if docs_esperam_ass > 0 else 1.0
            print(
                f"[{tag_log}] docs={doc_idx} janelas={n_janelas_total} "
                f"max_jan_doc={max_janelas_doc} cob_ass={cob_ass:.4f} "
                f"({doc_idx / elapsed:.1f} docs/s)",
                file=sys.stderr,
                flush=True,
            )
            while proximo_log <= doc_idx:
                proximo_log += log_cada

    batch_lim = max(1, int(lote_tokenizacao))
    try:
        with jsonl_path.open("r", encoding="utf-8") as orig:
            for linha in orig:
                bruta = linha.strip()
                if not bruta:
                    continue
                reg = json.loads(bruta)
                texto = reg.get("texto")
                if texto is None:
                    texto = reg.get("text") or ""
                reg["texto"] = texto
                lote_textos.append(texto)
                lote_regs.append(reg)
                if len(lote_regs) >= batch_lim:
                    _flush_lote()
                if limite_docs and (doc_idx + len(lote_regs)) >= limite_docs:
                    if len(lote_regs) > limite_docs - doc_idx:
                        rest = limite_docs - doc_idx
                        lote_regs = lote_regs[:rest]
                        lote_textos = lote_textos[:rest]
                    _flush_lote()
                    break
            _flush_lote()
    finally:
        for fh in (f_ids, f_len, f_lbl, f_cs, f_ce, f_doc, f_win, f_tf, f_curr):
            fh.close()
        if f_meta is not None:
            f_meta.close()

    cob_cab = (docs_com_cab / docs_esperam_cab) if docs_esperam_cab > 0 else 1.0
    cob_ass = (docs_com_ass / docs_esperam_ass) if docs_esperam_ass > 0 else 1.0
    return {
        "n_docs": doc_idx,
        "n_janelas": n_janelas_total,
        "n_janelas_fronteira": n_janelas_fronteira,
        "max_janelas_doc": max_janelas_doc,
        "max_janelas_doc_bruto": max_janelas_doc_bruto,
        "docs_esperam_cabecalho": docs_esperam_cab,
        "docs_com_cabecalho": docs_com_cab,
        "cobertura_cabecalho": round(cob_cab, 6),
        "docs_esperam_assinatura": docs_esperam_ass,
        "docs_com_assinatura": docs_com_ass,
        "cobertura_assinatura": round(cob_ass, 6),
    }


def _materializar_buckets_de_staging(
    *,
    staging_dir: Path,
    pasta_buckets: Path,
    n_docs_split: int,
    n_janelas: int,
    max_length: int,
    pad_token_id: int,
    num_buckets: int,
    agrupamento: str,
    fase: str,
    docs_meta_tmp: Path | None,
    prefixo_log: str = "",
) -> list[dict[str, Any]]:
    pasta_buckets.mkdir(parents=True, exist_ok=True)
    if n_janelas == 0:
        return []

    lens_np = np.fromfile(staging_dir / "len.bin", dtype=np.int32)
    curr_np = np.fromfile(staging_dir / "curr_rank.bin", dtype=np.int8)
    if len(lens_np) != n_janelas or len(curr_np) != n_janelas:
        raise RuntimeError(
            f"Staging inconsistente em {staging_dir}: esperado {n_janelas} janelas, "
            f"len={len(lens_np)} curr={len(curr_np)}."
        )
    n_shards = min(max(1, num_buckets), n_janelas)

    if agrupamento == "por_comprimento":
        ordem = np.argsort(lens_np, kind="mergesort")
        particoes = [arr for arr in np.array_split(ordem, n_shards) if len(arr) > 0]
    elif agrupamento == "por_curriculum":
        ordem = np.lexsort((lens_np, curr_np))
        particoes = [arr for arr in np.array_split(ordem, n_shards) if len(arr) > 0]
    else:
        todos = np.arange(n_janelas, dtype=np.int64)
        particoes = [todos[b::n_shards] for b in range(n_shards) if len(todos[b::n_shards]) > 0]

    n_efetivos = len(particoes)
    chunk_sz = 4096
    tag_log = prefixo_log or fase

    if n_efetivos <= 32:
        # Varredura sequencial unica sobre os arquivos de staging: evita random I/O / thrashing de memmap.
        bucket_of_row = np.empty(n_janelas, dtype=np.int32)
        min_lens: list[int] = []
        max_lens: list[int] = []
        expected_counts: list[int] = []
        for b_idx, idxs in enumerate(particoes):
            bucket_of_row[idxs] = b_idx
            min_lens.append(int(lens_np[idxs].min()))
            max_lens.append(int(lens_np[idxs].max()))
            expected_counts.append(len(idxs))

        arquivos_por_b: list[dict[str, Path]] = []
        tmps_por_b: list[dict[str, Path]] = []
        handles_por_b: list[dict[str, Any]] = []
        tokens_uteis = [0] * n_efetivos
        fronteiras_qtd = [0] * n_efetivos
        docs_unicos: list[set[int]] = [set() for _ in range(n_efetivos)]
        escritos = [0] * n_efetivos

        buf_w = 1024 * 1024
        buf_r = 4 * 1024 * 1024
        for b_idx in range(n_efetivos):
            nome = f"bucket_{b_idx:03d}"
            arqs = {
                "bin": pasta_buckets / f"{nome}.bin",
                "len": pasta_buckets / f"{nome}.len",
                "labels": pasta_buckets / f"{nome}.labels",
                "char_starts": pasta_buckets / f"{nome}.char_starts",
                "char_ends": pasta_buckets / f"{nome}.char_ends",
                "doc_idx": pasta_buckets / f"{nome}.doc_idx",
                "win_idx": pasta_buckets / f"{nome}.win_idx",
                "tem_fronteira": pasta_buckets / f"{nome}.tem_fronteira",
            }
            tmps = {k: p.with_name(f".{p.name}.{os.getpid()}.tmp") for k, p in arqs.items()}
            arquivos_por_b.append(arqs)
            tmps_por_b.append(tmps)
            handles_por_b.append({k: p.open("wb", buffering=buf_w) for k, p in tmps.items()})

        sr_ids = (staging_dir / "input_ids.bin").open("rb", buffering=buf_r)
        sr_len = (staging_dir / "len.bin").open("rb", buffering=buf_r)
        sr_lbl = (staging_dir / "labels.bin").open("rb", buffering=buf_r)
        sr_cs = (staging_dir / "char_starts.bin").open("rb", buffering=buf_r)
        sr_ce = (staging_dir / "char_ends.bin").open("rb", buffering=buf_r)
        sr_doc = (staging_dir / "doc_idx.bin").open("rb", buffering=buf_r)
        sr_win = (staging_dir / "win_idx.bin").open("rb", buffering=buf_r)
        sr_tf = (staging_dir / "tem_fronteira.bin").open("rb", buffering=buf_r)

        try:
            for ini in range(0, n_janelas, chunk_sz):
                cnt = min(chunk_sz, n_janelas - ini)
                bl_ids = np.fromfile(sr_ids, dtype=np.int32, count=cnt * max_length).reshape(cnt, max_length)
                bl_len = np.fromfile(sr_len, dtype=np.int32, count=cnt)
                bl_lbl = np.fromfile(sr_lbl, dtype=np.int16, count=cnt * max_length).reshape(cnt, max_length)
                bl_cs = np.fromfile(sr_cs, dtype=np.int32, count=cnt * max_length).reshape(cnt, max_length)
                bl_ce = np.fromfile(sr_ce, dtype=np.int32, count=cnt * max_length).reshape(cnt, max_length)
                bl_doc = np.fromfile(sr_doc, dtype=np.int32, count=cnt)
                bl_win = np.fromfile(sr_win, dtype=np.int16, count=cnt)
                bl_tf = np.fromfile(sr_tf, dtype=np.uint8, count=cnt)

                b_chunk = bucket_of_row[ini : ini + cnt]
                for b_idx in np.unique(b_chunk):
                    b_i = int(b_idx)
                    mask = b_chunk == b_i
                    h_b = handles_por_b[b_i]
                    bl_ids[mask].tofile(h_b["bin"])
                    bl_len_b = bl_len[mask]
                    bl_len_b.tofile(h_b["len"])
                    bl_lbl[mask].tofile(h_b["labels"])
                    bl_cs[mask].tofile(h_b["char_starts"])
                    bl_ce[mask].tofile(h_b["char_ends"])
                    bl_doc_b = bl_doc[mask]
                    bl_doc_b.tofile(h_b["doc_idx"])
                    bl_win[mask].tofile(h_b["win_idx"])
                    bl_tf_b = bl_tf[mask]
                    bl_tf_b.tofile(h_b["tem_fronteira"])

                    tokens_uteis[b_i] += int(bl_len_b.sum())
                    fronteiras_qtd[b_i] += int(bl_tf_b.sum())
                    docs_unicos[b_i].update(int(x) for x in np.unique(bl_doc_b))
                    escritos[b_i] += int(mask.sum())
        finally:
            for fh in (sr_ids, sr_len, sr_lbl, sr_cs, sr_ce, sr_doc, sr_win, sr_tf):
                fh.close()
            for h_b in handles_por_b:
                for fh in h_b.values():
                    fh.close()

        metas: list[dict[str, Any]] = []
        for b_idx in range(n_efetivos):
            nb = expected_counts[b_idx]
            if escritos[b_idx] != nb:
                raise RuntimeError(
                    f"Bucket {b_idx:03d} recebeu {escritos[b_idx]} janelas (esperado {nb})."
                )
            arqs = arquivos_por_b[b_idx]
            for k, tmp_p in tmps_por_b[b_idx].items():
                os.replace(tmp_p, arqs[k])

            b_bin = arqs["bin"].stat().st_size
            b_len = arqs["len"].stat().st_size
            b_lbl = arqs["labels"].stat().st_size
            b_cs = arqs["char_starts"].stat().st_size
            b_ce = arqs["char_ends"].stat().st_size
            b_doc = arqs["doc_idx"].stat().st_size
            b_win = arqs["win_idx"].stat().st_size
            b_tf = arqs["tem_fronteira"].stat().st_size

            integridade_ok = (
                b_bin == nb * max_length * 4
                and b_len == nb * 4
                and b_lbl == nb * max_length * 2
                and b_cs == nb * max_length * 4
                and b_ce == nb * max_length * 4
                and b_doc == nb * 4
                and b_win == nb * 2
                and b_tf == nb
            )
            if not integridade_ok:
                raise RuntimeError(f"Falha de integridade fisica em {arqs['bin']}")

            nome = f"bucket_{b_idx:03d}"
            meta = {
                "nome_bucket": nome,
                "n_documentos": len(docs_unicos[b_idx]),
                "n_documentos_split": n_docs_split,
                "n_janelas": nb,
                "n_janelas_fronteira": fronteiras_qtd[b_idx],
                "dtype": "int32",
                "pad_token_id": pad_token_id,
                "max_length": max_length,
                "min_len_real": min_lens[b_idx],
                "max_len_real": max_lens[b_idx],
                "arquivos": {k: p.name for k, p in arqs.items()},
                "bytes": {
                    "bin": b_bin,
                    "len": b_len,
                    "labels": b_lbl,
                    "char_starts": b_cs,
                    "char_ends": b_ce,
                    "doc_idx": b_doc,
                    "win_idx": b_win,
                    "tem_fronteira": b_tf,
                },
                "integridade_bytes_ok": integridade_ok,
                "tokens_uteis_totais": tokens_uteis[b_idx],
                "taxa_preenchimento_media": round(tokens_uteis[b_idx] / max(nb * max_length, 1), 4),
                "arquitetura": "bert_segmentacao_3estados",
                "fase": fase,
                "packing": "doc_sentences_stride",
                "agrupamento": agrupamento,
            }
            gravar_json_atomico(pasta_buckets / f"{nome}.meta.json", meta)
            metas.append(meta)
            print(
                f"[{tag_log}] bucket {b_idx + 1}/{n_efetivos} ({nome}): "
                f"janelas={nb} docs={len(docs_unicos[b_idx])} len=[{min_lens[b_idx]},{max_lens[b_idx]}]",
                file=sys.stderr,
                flush=True,
            )
    else:
        mm_ids = np.memmap(staging_dir / "input_ids.bin", dtype=np.int32, mode="r", shape=(n_janelas, max_length))
        mm_len = np.memmap(staging_dir / "len.bin", dtype=np.int32, mode="r", shape=(n_janelas,))
        mm_lbl = np.memmap(staging_dir / "labels.bin", dtype=np.int16, mode="r", shape=(n_janelas, max_length))
        mm_cs = np.memmap(staging_dir / "char_starts.bin", dtype=np.int32, mode="r", shape=(n_janelas, max_length))
        mm_ce = np.memmap(staging_dir / "char_ends.bin", dtype=np.int32, mode="r", shape=(n_janelas, max_length))
        mm_doc = np.memmap(staging_dir / "doc_idx.bin", dtype=np.int32, mode="r", shape=(n_janelas,))
        mm_win = np.memmap(staging_dir / "win_idx.bin", dtype=np.int16, mode="r", shape=(n_janelas,))
        mm_tf = np.memmap(staging_dir / "tem_fronteira.bin", dtype=np.uint8, mode="r", shape=(n_janelas,))

        metas = []
        for b_idx, idxs_raw in enumerate(particoes):
            idxs = np.sort(idxs_raw)
            nome = f"bucket_{b_idx:03d}"
            nb = len(idxs)
            arquivos = {
                "bin": pasta_buckets / f"{nome}.bin",
                "len": pasta_buckets / f"{nome}.len",
                "labels": pasta_buckets / f"{nome}.labels",
                "char_starts": pasta_buckets / f"{nome}.char_starts",
                "char_ends": pasta_buckets / f"{nome}.char_ends",
                "doc_idx": pasta_buckets / f"{nome}.doc_idx",
                "win_idx": pasta_buckets / f"{nome}.win_idx",
                "tem_fronteira": pasta_buckets / f"{nome}.tem_fronteira",
            }
            tmps = {k: p.with_name(f".{p.name}.{os.getpid()}.tmp") for k, p in arquivos.items()}
            handles = {k: p.open("wb", buffering=1024 * 1024) for k, p in tmps.items()}

            tokens_uteis_b = 0
            fronteiras_qtd_b = 0
            min_len = int(lens_np[idxs].min())
            max_len = int(lens_np[idxs].max())
            docs_unicos_b: set[int] = set()

            try:
                for ini in range(0, nb, chunk_sz):
                    sl = idxs[ini : ini + chunk_sz]
                    np.asarray(mm_ids[sl], dtype=np.int32).tofile(handles["bin"])
                    bl_len = np.asarray(mm_len[sl], dtype=np.int32)
                    bl_len.tofile(handles["len"])
                    np.asarray(mm_lbl[sl], dtype=np.int16).tofile(handles["labels"])
                    np.asarray(mm_cs[sl], dtype=np.int32).tofile(handles["char_starts"])
                    np.asarray(mm_ce[sl], dtype=np.int32).tofile(handles["char_ends"])
                    bl_doc = np.asarray(mm_doc[sl], dtype=np.int32)
                    bl_doc.tofile(handles["doc_idx"])
                    np.asarray(mm_win[sl], dtype=np.int16).tofile(handles["win_idx"])
                    bl_tf = np.asarray(mm_tf[sl], dtype=np.uint8)
                    bl_tf.tofile(handles["tem_fronteira"])
                    tokens_uteis_b += int(bl_len.sum())
                    fronteiras_qtd_b += int(bl_tf.sum())
                    docs_unicos_b.update(int(x) for x in np.unique(bl_doc))
            finally:
                for fh in handles.values():
                    fh.close()

            for k, tmp_p in tmps.items():
                os.replace(tmp_p, arquivos[k])

            b_bin = arquivos["bin"].stat().st_size
            b_len = arquivos["len"].stat().st_size
            b_lbl = arquivos["labels"].stat().st_size
            b_cs = arquivos["char_starts"].stat().st_size
            b_ce = arquivos["char_ends"].stat().st_size
            b_doc = arquivos["doc_idx"].stat().st_size
            b_win = arquivos["win_idx"].stat().st_size
            b_tf = arquivos["tem_fronteira"].stat().st_size

            integridade_ok = (
                b_bin == nb * max_length * 4
                and b_len == nb * 4
                and b_lbl == nb * max_length * 2
                and b_cs == nb * max_length * 4
                and b_ce == nb * max_length * 4
                and b_doc == nb * 4
                and b_win == nb * 2
                and b_tf == nb
            )
            if not integridade_ok:
                raise RuntimeError(f"Falha de integridade fisica em {arquivos['bin']}")

            meta = {
                "nome_bucket": nome,
                "n_documentos": len(docs_unicos_b),
                "n_documentos_split": n_docs_split,
                "n_janelas": nb,
                "n_janelas_fronteira": fronteiras_qtd_b,
                "dtype": "int32",
                "pad_token_id": pad_token_id,
                "max_length": max_length,
                "min_len_real": min_len,
                "max_len_real": max_len,
                "arquivos": {k: p.name for k, p in arquivos.items()},
                "bytes": {
                    "bin": b_bin,
                    "len": b_len,
                    "labels": b_lbl,
                    "char_starts": b_cs,
                    "char_ends": b_ce,
                    "doc_idx": b_doc,
                    "win_idx": b_win,
                    "tem_fronteira": b_tf,
                },
                "integridade_bytes_ok": integridade_ok,
                "tokens_uteis_totais": tokens_uteis_b,
                "taxa_preenchimento_media": round(tokens_uteis_b / max(nb * max_length, 1), 4),
                "arquitetura": "bert_segmentacao_3estados",
                "fase": fase,
                "packing": "doc_sentences_stride",
                "agrupamento": agrupamento,
            }
            gravar_json_atomico(pasta_buckets / f"{nome}.meta.json", meta)
            metas.append(meta)
            print(
                f"[{tag_log}] bucket {b_idx + 1}/{n_efetivos} ({nome}): "
                f"janelas={nb} docs={len(docs_unicos_b)} len=[{min_len},{max_len}]",
                file=sys.stderr,
                flush=True,
            )

        del mm_ids, mm_len, mm_lbl, mm_cs, mm_ce, mm_doc, mm_win, mm_tf

    if docs_meta_tmp is not None and docs_meta_tmp.is_file():
        _mover_atomico_ou_copiar(docs_meta_tmp, pasta_buckets / "docs_meta.jsonl")

    return metas


def gerar_buckets_segmentacao(
    *,
    modelo_nome: str,
    modelo_dir: Path,
    tokenizador_dir: Path,
    dados_dir: Path,
    saida_dir: Path,
    max_length: int,
    stride: int,
    num_buckets_treino: int,
    num_buckets_eval: int,
    agrupamento: str,
    max_janelas_miolo_treino: int,
    seed: int,
    limite_train: int,
    limite_val: int,
    limite_test: int,
    calcular_sha256: bool = True,
    tokenizer_override: Any | None = None,
    lote_tokenizacao: int = 64,
    staging_base_dir: Path | None = None,
    log_cada: int = 10_000,
    min_cobertura_assinatura: float = 0.98,
) -> dict[str, Any]:
    """Pipeline completo de geracao dos buckets `treino`, `validacao` (se houver) e `teste`."""
    t0 = time.monotonic()
    train_path = (dados_dir / "train.jsonl").resolve()
    val_path = (dados_dir / "validation.jsonl").resolve()
    test_path = (dados_dir / "test.jsonl").resolve()

    if not train_path.is_file():
        raise FileNotFoundError(f"train.jsonl nao encontrado em {dados_dir}")
    if not test_path.is_file():
        raise FileNotFoundError(f"test.jsonl nao encontrado em {dados_dir}")

    if tokenizer_override is None:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(str(tokenizador_dir), use_fast=True)
    else:
        tokenizer = tokenizer_override

    if hasattr(tokenizer, "model_max_length"):
        tokenizer.model_max_length = 10_000_000
    backend = getattr(tokenizer, "backend_tokenizer", None)
    if backend is not None:
        if hasattr(backend, "no_truncation"):
            backend.no_truncation()
        if hasattr(backend, "no_padding"):
            backend.no_padding()

    pad_id = int(tokenizer.pad_token_id if getattr(tokenizer, "pad_token_id", None) is not None else 0)
    cls_id = getattr(tokenizer, "cls_token_id", None)
    sep_id = getattr(tokenizer, "sep_token_id", None)
    vocab_size = len(tokenizer)

    saida_dir.mkdir(parents=True, exist_ok=True)
    gravar_json_atomico(
        saida_dir / "label_map.json",
        {"labels": LABELS_SEGMENTACAO, "label2id": LABEL2ID_SEGMENTACAO},
    )

    splits_spec: list[tuple[str, str, Path, int, int, int, str]] = [
        ("treino", "buckets_treino", train_path, limite_train, max_janelas_miolo_treino, num_buckets_treino, agrupamento),
    ]
    if val_path.is_file():
        splits_spec.append(
            ("validacao", "buckets_validacao", val_path, limite_val, 0, num_buckets_eval, "por_comprimento")
        )
    splits_spec.append(
        ("teste", "buckets_teste", test_path, limite_test, 0, num_buckets_eval, "por_comprimento")
    )

    resultados_splits: dict[str, list[dict[str, Any]]] = {}
    totais_splits: dict[str, dict[str, Any]] = {}
    staging_root = staging_base_dir.resolve() if staging_base_dir is not None else None

    for sp_chave, subpasta, path_jsonl, lim, max_miolo, n_b, agrup in splits_spec:
        staging = (
            (staging_root / f".staging_{modelo_nome}_{sp_chave}_{os.getpid()}")
            if staging_root is not None
            else (saida_dir / f".staging_{sp_chave}_{os.getpid()}")
        )
        pasta_b = saida_dir / subpasta
        if pasta_b.exists():
            shutil.rmtree(pasta_b)
        docs_meta_tmp = staging / "docs_meta.jsonl"
        prefixo = f"{modelo_nome}/{sp_chave}"
        try:
            stats = _tokenizar_split_para_staging(
                jsonl_path=path_jsonl,
                staging_dir=staging,
                tokenizer=tokenizer,
                max_length=max_length,
                stride=stride,
                limite_docs=lim,
                max_janelas_miolo=max_miolo,
                docs_meta_destino=docs_meta_tmp,
                lote_tokenizacao=lote_tokenizacao,
                log_cada=log_cada,
                prefixo_log=prefixo,
            )
            n_docs = int(stats["n_docs"])
            n_jan = int(stats["n_janelas"])
            n_front = int(stats["n_janelas_fronteira"])
            print(
                f"[{prefixo}] tokenizacao concluida: docs={n_docs} janelas={n_jan} "
                f"max_jan_doc={stats['max_janelas_doc']} (bruto={stats['max_janelas_doc_bruto']}) "
                f"cob_cab={stats['cobertura_cabecalho']:.4f} cob_ass={stats['cobertura_assinatura']:.4f}",
                file=sys.stderr,
                flush=True,
            )
            if (
                int(stats["docs_esperam_assinatura"]) >= 20
                and float(stats["cobertura_assinatura"]) < float(min_cobertura_assinatura)
            ):
                raise RuntimeError(
                    f"[{prefixo}] Truncamento detectado: cobertura_assinatura="
                    f"{stats['cobertura_assinatura']:.4f} ({stats['docs_com_assinatura']}/"
                    f"{stats['docs_esperam_assinatura']}) < min={min_cobertura_assinatura:.4f}. "
                    f"Abortando para evitar buckets truncados."
                )

            metas = _materializar_buckets_de_staging(
                staging_dir=staging,
                pasta_buckets=pasta_b,
                n_docs_split=n_docs,
                n_janelas=n_jan,
                max_length=max_length,
                pad_token_id=pad_id,
                num_buckets=n_b,
                agrupamento=agrup,
                fase=f"segmentacao_{sp_chave}",
                docs_meta_tmp=docs_meta_tmp,
                prefixo_log=prefixo,
            )
        finally:
            if staging.exists():
                shutil.rmtree(staging, ignore_errors=True)
            gc.collect()

        resultados_splits[subpasta] = metas
        totais_splits[sp_chave] = {
            "n_documentos": n_docs,
            "n_janelas": n_jan,
            "n_janelas_fronteira": n_front,
            "max_janelas_doc": stats["max_janelas_doc"],
            "max_janelas_doc_bruto": stats["max_janelas_doc_bruto"],
            "cobertura_cabecalho": stats["cobertura_cabecalho"],
            "cobertura_assinatura": stats["cobertura_assinatura"],
            "n_buckets": len(metas),
            "tokens_uteis_totais": sum(m["tokens_uteis_totais"] for m in metas),
            "integridade_ok": all(m["integridade_bytes_ok"] for m in metas),
        }

    entradas_info: dict[str, Any] = {
        "dados_dir": str(dados_dir),
        "train_jsonl": str(train_path),
        "validation_jsonl": str(val_path) if val_path.is_file() else None,
        "test_jsonl": str(test_path),
    }
    if calcular_sha256:
        entradas_info["train_sha256"] = sha256_arquivo(train_path)
        if val_path.is_file():
            entradas_info["validation_sha256"] = sha256_arquivo(val_path)
        entradas_info["test_sha256"] = sha256_arquivo(test_path)

    manifesto = {
        "criado_em": datetime.now(timezone.utc).isoformat(),
        "duracao_segundos": round(time.monotonic() - t0, 2),
        "arquitetura": "bert_segmentacao_3estados",
        "eh_mlm": False,
        "fase": "finetune_segmentacao",
        "packing": "doc_sentences_stride",
        "descarta_spillover": False,
        "sem_marcas_no_texto": True,
        "seed": seed,
        "modelo_preset": modelo_nome,
        "modelo_referencia": str(modelo_dir),
        "tokenizador": {
            "referencia": str(tokenizador_dir),
            "vocab_size": vocab_size,
            "pad_token_id": pad_id,
            "cls_token_id": cls_id,
            "sep_token_id": sep_id,
            "dtype_binario": "int32",
        },
        "receita": {
            "max_length": max_length,
            "stride": stride,
            "num_buckets_treino": num_buckets_treino,
            "num_buckets_eval": num_buckets_eval,
            "agrupamento_treino": agrupamento,
            "max_janelas_miolo_treino": max_janelas_miolo_treino,
            "lote_tokenizacao": lote_tokenizacao,
            "min_cobertura_assinatura": min_cobertura_assinatura,
        },
        "entradas": entradas_info,
        "label_map": {"labels": LABELS_SEGMENTACAO, "label2id": LABEL2ID_SEGMENTACAO},
        "totais": totais_splits,
        "buckets_treino": resultados_splits.get("buckets_treino", []),
        "buckets_validacao": resultados_splits.get("buckets_validacao", []),
        "buckets_teste": resultados_splits.get("buckets_teste", []),
    }
    gravar_json_atomico(saida_dir / "receita_manifesto.json", manifesto)
    return manifesto


def executar_conferir(args: argparse.Namespace) -> None:
    dados = args.dados.resolve()
    train_path = dados / "train.jsonl"
    val_path = dados / "validation.jsonl"
    test_path = dados / "test.jsonl"
    for p in (train_path, test_path):
        if not p.is_file():
            raise FileNotFoundError(f"Arquivo nao encontrado: {p}")

    n_train = sum(1 for _ in train_path.open("rb"))
    n_val = sum(1 for _ in val_path.open("rb")) if val_path.is_file() else 0
    n_test = sum(1 for _ in test_path.open("rb"))

    planos: list[dict[str, Any]] = []
    for nome, mod_dir in resolver_alvos_modelo(args.modelo, args.deposito):
        tok_dir = args.tokenizador.resolve() if args.tokenizador is not None else mod_dir.resolve()
        cfg = json.loads((mod_dir / "config.json").read_text(encoding="utf-8"))
        vocab_tok = tamanho_vocab(ler_vocab_tokenizer_json(tok_dir))
        destino = args.saida.resolve() if args.sem_subpasta_modelo else (args.saida.resolve() / nome)
        planos.append(
            {
                "modelo_preset": nome,
                "modelo_dir": str(mod_dir),
                "tokenizador_dir": str(tok_dir),
                "vocab_config": cfg.get("vocab_size"),
                "vocab_tokenizador": vocab_tok,
                "compativel_vocab": cfg.get("vocab_size") == vocab_tok,
                "saida_buckets": str(destino),
                "staging_dir": str(args.staging_dir.resolve()) if args.staging_dir is not None else str(destino),
                "train_docs_efetivos": min(n_train, args.limite_train) if args.limite_train > 0 else n_train,
                "val_docs_efetivos": min(n_val, args.limite_val) if args.limite_val > 0 else n_val,
                "test_docs_efetivos": min(n_test, args.limite_test) if args.limite_test > 0 else n_test,
                "max_length": args.max_length,
                "stride": args.stride,
                "lote_tokenizacao": args.lote_tokenizacao,
                "threads_tokenizer": args.threads_tokenizer,
                "num_buckets_treino": args.num_buckets_treino,
                "agrupamento": args.agrupamento,
                "max_janelas_miolo_treino": args.max_janelas_miolo_treino,
            }
        )
    print(json.dumps({"planos": planos}, ensure_ascii=False, indent=2))


def construir_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="SEG-D02: Gera buckets np.memmap de segmentacao (3 estados + offset_mapping)."
    )
    p.add_argument(
        "--modelo",
        type=str,
        default="todos",
        help="stjiris | bertimbau_large | stjiris_desotimizado | todos | <caminho_modelo>",
    )
    p.add_argument("--tokenizador", type=Path, default=None)
    p.add_argument(
        "--deposito",
        type=Path,
        default=None,
        help="Raiz TCC_DEPOSITO. O encoder padrão fica em m3_dapt/dapt_bert.",
    )
    p.add_argument("--dados", type=Path, default=None, help="Padrão: $TCC_DEPOSITO/m5_segmentacao/dataset_cnj20")
    p.add_argument("--saida", type=Path, default=None, help="Padrão: $TCC_DEPOSITO/<fase>/<experimento>/buckets_cnj20")
    p.add_argument("--sem-subpasta-modelo", action="store_true")
    p.add_argument("--max-length", type=int, default=512)
    p.add_argument("--stride", type=int, default=64)
    p.add_argument("--num-buckets-treino", type=int, default=8)
    p.add_argument("--num-buckets-eval", type=int, default=2)
    p.add_argument(
        "--agrupamento",
        choices=("por_comprimento", "por_curriculum", "intercalado"),
        default="por_comprimento",
    )
    p.add_argument(
        "--max-janelas-miolo-treino",
        type=int,
        default=0,
        help="Opcional: limita janelas 100%% CORPO por doc no treino (0 = mantem todas).",
    )
    p.add_argument(
        "--lote-tokenizacao",
        type=int,
        default=64,
        help="Quantidade de documentos por lote de tokenizacao (default: 64).",
    )
    p.add_argument(
        "--staging-dir",
        type=Path,
        default=None,
        help="Diretorio local rapido para staging temporario (ex: /tmp/seg_staging). Default: dentro de --saida.",
    )
    p.add_argument(
        "--threads-tokenizer",
        type=int,
        default=4,
        help="Limite de threads para Rayon/OMP/BLAS (0 = nao sobrescrever; 1 = desativa paralelismo do tokenizador).",
    )
    p.add_argument(
        "--log-cada",
        type=int,
        default=10000,
        help="Intervalo de documentos para log de progresso em stderr (0 = silencioso).",
    )
    p.add_argument(
        "--min-cobertura-assinatura",
        type=float,
        default=0.98,
        help="Cobertura minima exigida de docs com ASSINATURA (label 2) por split para bloquear truncamento silencioso.",
    )
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--limite-train", type=int, default=0)
    p.add_argument("--limite-val", type=int, default=0)
    p.add_argument("--limite-test", type=int, default=0)
    p.add_argument("--sem-sha256", action="store_true")
    p.add_argument("--conferir", action="store_true")
    p.add_argument("--confirmar", action="store_true")
    p.add_argument("--permitir-demiurgo", action="store_true")
    return p


def main() -> None:
    args = construir_parser().parse_args()
    deposito, deposito_workspace = _hosts()
    if args.deposito is None:
        args.deposito = deposito("m3_dapt", "dapt_bert").parents[1]
    if args.dados is None:
        args.dados = deposito("m5_segmentacao", "dataset_cnj20")
    if args.saida is None:
        args.saida = deposito_workspace(Path(__file__), "buckets_cnj20")
    saida_base = args.saida.resolve()
    validar_seguranca(
        saida=saida_base,
        conferir=args.conferir,
        limite_train=args.limite_train,
        confirmar=args.confirmar,
        permitir_demiurgo=args.permitir_demiurgo,
    )
    if args.sem_subpasta_modelo and args.modelo == "todos":
        raise SystemExit("--sem-subpasta-modelo nao pode ser usado com --modelo todos.")

    if args.conferir:
        executar_conferir(args)
        return

    _configurar_threads_ambiente(args.threads_tokenizer)

    alvos = resolver_alvos_modelo(args.modelo, args.deposito)
    corridas: list[dict[str, Any]] = []
    por_modelo_tokens: dict[str, int] = {}
    por_modelo_janelas_treino: dict[str, int] = {}
    tudo_ok = True

    for nome, mod_dir in alvos:
        tok_dir = args.tokenizador.resolve() if args.tokenizador is not None else mod_dir.resolve()
        destino = saida_base if args.sem_subpasta_modelo else (saida_base / nome)
        man = gerar_buckets_segmentacao(
            modelo_nome=nome,
            modelo_dir=mod_dir.resolve(),
            tokenizador_dir=tok_dir,
            dados_dir=args.dados.resolve(),
            saida_dir=destino,
            max_length=args.max_length,
            stride=args.stride,
            num_buckets_treino=args.num_buckets_treino,
            num_buckets_eval=args.num_buckets_eval,
            agrupamento=args.agrupamento,
            max_janelas_miolo_treino=args.max_janelas_miolo_treino,
            seed=args.seed,
            limite_train=args.limite_train,
            limite_val=args.limite_val,
            limite_test=args.limite_test,
            calcular_sha256=not args.sem_sha256,
            lote_tokenizacao=args.lote_tokenizacao,
            staging_base_dir=args.staging_dir,
            log_cada=args.log_cada,
            min_cobertura_assinatura=args.min_cobertura_assinatura,
        )
        tudo_ok = tudo_ok and all(sp.get("integridade_ok", False) for sp in man["totais"].values())
        por_modelo_tokens[nome] = sum(sp["tokens_uteis_totais"] for sp in man["totais"].values())
        por_modelo_janelas_treino[nome] = man["totais"]["treino"]["n_janelas"]
        corridas.append(
            {
                "modelo": nome,
                "saida": str(destino),
                "vocab_size": man["tokenizador"]["vocab_size"],
                "totais": man["totais"],
                "duracao_segundos": man["duracao_segundos"],
            }
        )
        gc.collect()

    if args.confirmar:
        tok_stj = por_modelo_tokens.get("stjiris")
        tok_des = por_modelo_tokens.get("stjiris_desotimizado")
        reducao_pct = (
            round(100.0 * (tok_des - tok_stj) / tok_des, 2)
            if tok_stj is not None and tok_des
            else None
        )
        metricas_ret: dict[str, Any] = {
            "buckets_integridade_ok": 1 if tudo_ok else 0,
            "modelos_gerados": len(corridas),
        }
        if reducao_pct is not None:
            metricas_ret["reducao_pct_tokens_stjiris_vs_original"] = reducao_pct
        for nome_m, n_jan in por_modelo_janelas_treino.items():
            metricas_ret[f"janelas_treino_{nome_m}"] = n_jan
        gravar(
            saida_base,
            {
                "id": "SEG-D02",
                "categoria": "segmentacao",
                "experimento": "dataset_segmentacao_cnj20",
                "ponto": "experimento_02",
                "nome": "Buckets np.memmap de segmentacao por familia",
                "grupo": "segmentacao",
                "fase": "resultado",
                "metricas": metricas_ret,
            },
        )

    print(json.dumps({"corridas": corridas}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

