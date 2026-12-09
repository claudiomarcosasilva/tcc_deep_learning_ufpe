#!/usr/bin/env python3
"""Gerador de buckets binários (`np.memmap`) para NER BIOES pós-DAPT.

Segue o contrato arquitetural de `dataset_creator_bert_mlm.py` (`buckets_treino/`,
`buckets_validacao/`, `buckets_teste/`, `bucket_NNN.bin`, `.len`, `.meta.json` e
`receita_manifesto.json`), estendido com `labels`, `word_ids`, `doc_idx` e `win_idx`
e respeitando as premissas do NER:
  - Sem packing entre documentos (`doc_sentences` com janela deslizante `stride=64`);
  - Sem descarte de spillover curto (para preservar `MAGISTRADO` / `DATA_HORA` no fim);
  - Alinhamento no 1º subtoken de cada palavra (`-100` nos demais).

Presets suportados em `--modelo`:
  - `stjiris_desotimizado` -> `dapt_bert/modelo_stj_desotimizado` (vocab 29.794)
  - `bertimbau_large`      -> `dapt_bert/modelo_bert` (vocab 67.030)
  - `stjiris`              -> `dapt_bert/modelo_stj` (vocab 67.212)
  - `todos`                -> gera os 3 conjuntos sequencialmente

Exemplos:
  # Conferir plano sem carregar transformers (funciona no Demiurgo-dev)
  python3 novos_experimentos/base_comum/dataset_creator/dataset_creator_bert_ner.py \\
    --modelo todos --conferir

  # Gerar os 3 conjuntos de buckets no Neuron (192.168.15.15)
  python3 novos_experimentos/base_comum/dataset_creator/dataset_creator_bert_ner.py \\
    --modelo todos \\
    --dados $TCC_DEPOSITO/m5_ner/bioes_cnj20 \\
    --saida $TCC_DEPOSITO/m5_ner/bioes_buckets \\
    --confirmar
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

from protocolo import REPO, em_demiurgo  # noqa: E402

DAPT_DIR = adiado(lambda: deposito('m3_dapt', 'dapt_bert'))
PRESETS_MODELO: dict[str, Path] = {
    "stjiris_desotimizado": DAPT_DIR / "modelo_stj_desotimizado",
    "bertimbau_large": DAPT_DIR / "modelo_bert",
    "stjiris": DAPT_DIR / "modelo_stj",
}
DADOS_CNJ20_PADRAO = adiado(lambda: deposito('m5_ner', 'bioes_cnj20'))
SAIDA_BUCKETS_PADRAO = adiado(lambda: deposito('m5_ner', 'bioes_buckets'))
LIMITE_SONDA_DEMIURGO = 20_000


# ---------------------------------------------------------------------------
# Utilitários atômicos, segurança e leitura de metadados
# ---------------------------------------------------------------------------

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


def sha256_arquivo(caminho: Path, chunk_bytes: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with caminho.open("rb") as fh:
        while bloco := fh.read(chunk_bytes):
            h.update(bloco)
    return h.hexdigest()


def ler_vocab_tokenizer_json(pasta: Path) -> dict[str, int]:
    """Lê o vocabulário de `tokenizer.json` sem importar `transformers`."""
    arquivo = pasta if pasta.is_file() else (pasta / "tokenizer.json")
    if not arquivo.is_file():
        raise FileNotFoundError(f"tokenizer.json não encontrado em {pasta}")
    bruto = json.loads(arquivo.read_text(encoding="utf-8"))
    modelo = bruto.get("model") or {}
    vocab = dict(modelo.get("vocab") or bruto.get("vocab") or {})
    for item in bruto.get("added_tokens") or []:
        conteudo = item.get("content")
        indice = item.get("id")
        if isinstance(conteudo, str) and isinstance(indice, int):
            vocab[conteudo] = indice
    if not vocab:
        raise ValueError(f"Vocabulário vazio em {arquivo}")
    return vocab


def tamanho_vocab(vocab: dict[str, int]) -> int:
    return max(vocab.values()) + 1 if vocab else 0


def resolver_alvos_modelo(modelo_arg: str) -> list[tuple[str, Path]]:
    """Resolve `--modelo` para uma lista de `(nome_preset_ou_pasta, caminho_dir)`."""
    if modelo_arg == "todos":
        return [(nome, caminho) for nome, caminho in PRESETS_MODELO.items()]
    if modelo_arg in PRESETS_MODELO:
        return [(modelo_arg, PRESETS_MODELO[modelo_arg])]
    p = Path(modelo_arg).resolve()
    return [(p.name, p)]


def validar_seguranca(
    saida: Path,
    conferir: bool,
    limite_train: int,
    confirmar: bool,
    permitir_demiurgo: bool,
) -> None:
    saida_str = str(saida.resolve())
    for proibido in ("/dados_experimentos", "/datasets", "/volume/sdb2"):
        if proibido in saida_str:
            raise SystemExit(
                f"ERRO: saída proibida ({saida}). Nunca grave em dados_experimentos/, /datasets ou /volume/sdb2."
            )
    if conferir:
        return
    eh_sonda = 0 < limite_train <= LIMITE_SONDA_DEMIURGO
    if em_demiurgo() and not eh_sonda and not (confirmar and permitir_demiurgo):
        raise SystemExit(
            "No Demiurgo-dev use --conferir ou sonda (--limite-train <= 20000). "
            "Para passe cheio aqui, passe --confirmar --permitir-demiurgo (preferência: Neuron 192.168.15.15)."
        )
    if not eh_sonda and not confirmar:
        raise SystemExit(
            "Passe cheio de geração de buckets exige --confirmar (ou use --limite-train <= 20000 para sonda)."
        )


def descobrir_rotulos_bioes(train_jsonl: Path, limite: int = 0) -> list[str]:
    """Descobre tags BIOES ordenadas no treino ('O' = índice 0)."""
    tags: set[str] = set()
    with train_jsonl.open("r", encoding="utf-8") as fh:
        for i, line in enumerate(fh):
            if limite > 0 and i >= limite:
                break
            if not line.strip():
                continue
            tags.update(json.loads(line)["ner_tags"])
    tags.discard("O")
    return ["O"] + sorted(tags)


# ---------------------------------------------------------------------------
# Tokenização em streaming + sharding em buckets `np.memmap`
# ---------------------------------------------------------------------------

def _tokenizar_split_para_staging(
    jsonl_path: Path,
    staging_dir: Path,
    tokenizer: Any,
    label2id: dict[str, int],
    max_length: int,
    stride: int,
    limite_docs: int,
    guardar_docs_meta: bool,
) -> tuple[int, int]:
    """Tokeniza um JSONL para arrays contínuos em disco e retorna `(n_docs, n_janelas)`."""
    if staging_dir.exists():
        shutil.rmtree(staging_dir)
    staging_dir.mkdir(parents=True, exist_ok=True)

    pad_id = int(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0)
    f_ids = (staging_dir / "input_ids.bin").open("wb")
    f_len = (staging_dir / "len.bin").open("wb")
    f_lbl = (staging_dir / "labels.bin").open("wb")
    f_wid = (staging_dir / "word_ids.bin").open("wb")
    f_doc = (staging_dir / "doc_idx.bin").open("wb")
    f_win = (staging_dir / "win_idx.bin").open("wb")
    f_meta = (staging_dir / "docs_meta.jsonl").open("w", encoding="utf-8") if guardar_docs_meta else None

    n_docs = 0
    n_janelas = 0
    lote_tokens: list[list[str]] = []
    lote_tags: list[list[str]] = []
    lote_doc_indices: list[int] = []

    def _flush() -> None:
        nonlocal n_janelas
        if not lote_tokens:
            return
        enc = tokenizer(
            lote_tokens,
            is_split_into_words=True,
            truncation=True,
            padding="max_length",
            max_length=max_length,
            stride=stride,
            return_overflowing_tokens=True,
        )
        sample_map = enc["overflow_to_sample_mapping"]
        m = len(sample_map)
        arr_ids = np.asarray(enc["input_ids"], dtype=np.int32)
        arr_mask = np.asarray(enc["attention_mask"], dtype=np.uint8)
        arr_len = arr_mask.sum(axis=1, dtype=np.int32)
        arr_lbl = np.full((m, max_length), -100, dtype=np.int16)
        arr_wid = np.full((m, max_length), -1, dtype=np.int32)
        arr_doc = np.empty(m, dtype=np.int32)
        arr_win = np.empty(m, dtype=np.int16)

        win_por_src: dict[int, int] = {}
        for w_idx in range(m):
            src = int(sample_map[w_idx])
            win_i = win_por_src.get(src, 0)
            win_por_src[src] = win_i + 1
            arr_doc[w_idx] = lote_doc_indices[src]
            arr_win[w_idx] = win_i

            tags_doc = lote_tags[src]
            wids = enc.word_ids(batch_index=w_idx)
            prev_wid = None
            for pos, wid in enumerate(wids):
                if wid is None:
                    continue
                if wid != prev_wid:
                    arr_lbl[w_idx, pos] = label2id.get(tags_doc[wid], 0)
                    arr_wid[w_idx, pos] = wid
                prev_wid = wid

        if pad_id != 0:
            arr_ids[arr_mask == 0] = pad_id

        arr_ids.tofile(f_ids)
        arr_len.tofile(f_len)
        arr_lbl.tofile(f_lbl)
        arr_wid.tofile(f_wid)
        arr_doc.tofile(f_doc)
        arr_win.tofile(f_win)

        n_janelas += m
        lote_tokens.clear()
        lote_tags.clear()
        lote_doc_indices.clear()

    try:
        with jsonl_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                if limite_docs > 0 and n_docs >= limite_docs:
                    break
                if not line.strip():
                    continue
                d = json.loads(line)
                toks = d["tokens"]
                tags = d["ner_tags"]
                if f_meta is not None:
                    meta_doc = {
                        "doc_idx": n_docs,
                        "id": d["id"],
                        "cnj20": d.get("cnj20"),
                        "tipo_documento": d.get("tipo_documento"),
                        "eh_deduplicado": bool(d.get("eh_deduplicado", False)),
                        "faixa_curriculum": d.get("faixa_curriculum"),
                        "n_tokens": len(toks),
                        "ner_tags": tags,
                    }
                    f_meta.write(json.dumps(meta_doc, ensure_ascii=False) + "\n")

                lote_tokens.append(toks)
                lote_tags.append(tags)
                lote_doc_indices.append(n_docs)
                n_docs += 1
                if len(lote_tokens) >= 512:
                    _flush()
            _flush()
    finally:
        f_ids.close()
        f_len.close()
        f_lbl.close()
        f_wid.close()
        f_doc.close()
        f_win.close()
        if f_meta is not None:
            f_meta.close()

    return n_docs, n_janelas


def _materializar_buckets_de_staging(
    staging_dir: Path,
    pasta_buckets: Path,
    n_docs_split: int,
    n_janelas: int,
    max_length: int,
    pad_token_id: int,
    num_buckets: int,
    agrupamento: str,
    fase: str,
    guardar_docs_meta: bool,
) -> list[dict[str, Any]]:
    """Particiona janelas de `staging_dir` em shards `bucket_NNN.*` com validação física."""
    pasta_buckets.mkdir(parents=True, exist_ok=True)
    if n_janelas == 0:
        return []

    mm_ids = np.memmap(staging_dir / "input_ids.bin", dtype=np.int32, mode="r", shape=(n_janelas, max_length))
    mm_len = np.memmap(staging_dir / "len.bin", dtype=np.int32, mode="r", shape=(n_janelas,))
    mm_lbl = np.memmap(staging_dir / "labels.bin", dtype=np.int16, mode="r", shape=(n_janelas, max_length))
    mm_wid = np.memmap(staging_dir / "word_ids.bin", dtype=np.int32, mode="r", shape=(n_janelas, max_length))
    mm_doc = np.memmap(staging_dir / "doc_idx.bin", dtype=np.int32, mode="r", shape=(n_janelas,))
    mm_win = np.memmap(staging_dir / "win_idx.bin", dtype=np.int16, mode="r", shape=(n_janelas,))

    lens_np = np.array(mm_len, dtype=np.int32, copy=True)
    n_shards = min(max(1, num_buckets), n_janelas)
    if agrupamento == "por_comprimento":
        ordem = np.argsort(lens_np, kind="mergesort")
        particoes = [arr for arr in np.array_split(ordem, n_shards) if len(arr) > 0]
    else:
        todos = np.arange(n_janelas, dtype=np.int64)
        particoes = [todos[b::n_shards] for b in range(n_shards) if len(todos[b::n_shards]) > 0]

    metas_buckets: list[dict[str, Any]] = []
    chunk_sz = 4096

    for b_idx, idxs in enumerate(particoes):
        nome = f"bucket_{b_idx:03d}"
        nb = len(idxs)
        arquivos = {
            "bin": pasta_buckets / f"{nome}.bin",
            "len": pasta_buckets / f"{nome}.len",
            "labels": pasta_buckets / f"{nome}.labels",
            "word_ids": pasta_buckets / f"{nome}.word_ids",
            "doc_idx": pasta_buckets / f"{nome}.doc_idx",
            "win_idx": pasta_buckets / f"{nome}.win_idx",
        }
        tmps = {k: p.with_name(f".{p.name}.{os.getpid()}.tmp") for k, p in arquivos.items()}
        handles = {k: p.open("wb") for k, p in tmps.items()}

        tokens_uteis = 0
        min_len = int(lens_np[idxs].min())
        max_len = int(lens_np[idxs].max())
        docs_unicos: set[int] = set()

        try:
            for ini in range(0, nb, chunk_sz):
                sl = idxs[ini : ini + chunk_sz]
                np.asarray(mm_ids[sl], dtype=np.int32).tofile(handles["bin"])
                bl_len = np.asarray(mm_len[sl], dtype=np.int32)
                bl_len.tofile(handles["len"])
                np.asarray(mm_lbl[sl], dtype=np.int16).tofile(handles["labels"])
                np.asarray(mm_wid[sl], dtype=np.int32).tofile(handles["word_ids"])
                bl_doc = np.asarray(mm_doc[sl], dtype=np.int32)
                bl_doc.tofile(handles["doc_idx"])
                np.asarray(mm_win[sl], dtype=np.int16).tofile(handles["win_idx"])
                tokens_uteis += int(bl_len.sum())
                docs_unicos.update(int(x) for x in np.unique(bl_doc))
        finally:
            for fh in handles.values():
                fh.close()

        for k, tmp_p in tmps.items():
            os.replace(tmp_p, arquivos[k])

        bytes_bin = arquivos["bin"].stat().st_size
        bytes_len = arquivos["len"].stat().st_size
        bytes_labels = arquivos["labels"].stat().st_size
        bytes_word_ids = arquivos["word_ids"].stat().st_size
        bytes_doc_idx = arquivos["doc_idx"].stat().st_size
        bytes_win_idx = arquivos["win_idx"].stat().st_size

        integridade_ok = (
            bytes_bin == nb * max_length * 4
            and bytes_len == nb * 4
            and bytes_labels == nb * max_length * 2
            and bytes_word_ids == nb * max_length * 4
            and bytes_doc_idx == nb * 4
            and bytes_win_idx == nb * 2
        )
        if not integridade_ok:
            raise RuntimeError(f"Falha de integridade física em {arquivos['bin']}")

        meta = {
            "nome_bucket": nome,
            "n_documentos": len(docs_unicos),
            "n_documentos_split": n_docs_split,
            "n_janelas": nb,
            "dtype": "int32",
            "itemsize": 4,
            "pad_token_id": pad_token_id,
            "max_length": max_length,
            "min_len_real": min_len,
            "max_len_real": max_len,
            "arquivo_bin": arquivos["bin"].name,
            "arquivo_len": arquivos["len"].name,
            "arquivo_labels": arquivos["labels"].name,
            "arquivo_word_ids": arquivos["word_ids"].name,
            "arquivo_doc_idx": arquivos["doc_idx"].name,
            "arquivo_win_idx": arquivos["win_idx"].name,
            "bytes_bin": bytes_bin,
            "bytes_len": bytes_len,
            "bytes_labels": bytes_labels,
            "bytes_word_ids": bytes_word_ids,
            "bytes_doc_idx": bytes_doc_idx,
            "bytes_win_idx": bytes_win_idx,
            "integridade_bytes_ok": integridade_ok,
            "tokens_uteis_totais": tokens_uteis,
            "taxa_preenchimento_media": round(tokens_uteis / max(nb * max_length, 1), 4),
            "arquitetura": "bert_ner_bioes",
            "fase": fase,
            "packing": "doc_sentences_stride",
            "agrupamento": agrupamento,
        }
        gravar_json_atomico(pasta_buckets / f"{nome}.meta.json", meta)
        metas_buckets.append(meta)

    if guardar_docs_meta and (staging_dir / "docs_meta.jsonl").is_file():
        os.replace(staging_dir / "docs_meta.jsonl", pasta_buckets / "docs_meta.jsonl")

    del mm_ids, mm_len, mm_lbl, mm_wid, mm_doc, mm_win
    return metas_buckets


def gerar_buckets_ner(
    modelo_nome: str,
    modelo_dir: Path,
    tokenizador_dir: Path,
    dados_dir: Path,
    saida_dir: Path,
    arquivo_train: str,
    arquivo_val: str,
    arquivo_test: str,
    max_length: int,
    stride: int,
    num_buckets: int,
    agrupamento: str,
    seed: int,
    limite_train: int,
    limite_val: int,
    limite_test: int,
    calcular_sha256: bool = True,
    tokenizer_override: Any | None = None,
) -> dict[str, Any]:
    """Pipeline completo de geração dos buckets `treino`, `validacao` e `teste` para um modelo."""
    t0 = time.monotonic()
    train_path = (dados_dir / arquivo_train).resolve()
    val_path = (dados_dir / arquivo_val).resolve()
    test_path = (dados_dir / arquivo_test).resolve()

    if not train_path.is_file():
        raise FileNotFoundError(f"Arquivo de treino não encontrado: {train_path}")
    if not val_path.is_file():
        raise FileNotFoundError(f"Arquivo de validação não encontrado: {val_path}")

    if tokenizer_override is None:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(str(tokenizador_dir), use_fast=True)
    else:
        tokenizer = tokenizer_override

    pad_id = int(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0)
    cls_id = getattr(tokenizer, "cls_token_id", None)
    sep_id = getattr(tokenizer, "sep_token_id", None)
    vocab_size = len(tokenizer)

    rotulos = descobrir_rotulos_bioes(train_path, limite=limite_train)
    label2id = {lbl: idx for idx, lbl in enumerate(rotulos)}
    saida_dir.mkdir(parents=True, exist_ok=True)
    gravar_json_atomico(saida_dir / "label_map.json", {"labels": rotulos, "label2id": label2id})

    splits_spec: list[tuple[str, str, Path, int, bool, int, str]] = [
        ("treino", "buckets_treino", train_path, limite_train, False, num_buckets, agrupamento),
        ("validacao", "buckets_validacao", val_path, limite_val, True, max(1, min(4, num_buckets)), "por_comprimento"),
    ]
    if test_path.is_file():
        splits_spec.append(
            ("teste", "buckets_teste", test_path, limite_test, True, max(1, min(4, num_buckets)), "por_comprimento")
        )

    resultados_splits: dict[str, list[dict[str, Any]]] = {}
    totais_splits: dict[str, dict[str, int]] = {}

    for split_chave, subpasta, path_jsonl, lim, guardar_meta, n_b, agrup in splits_spec:
        staging = saida_dir / f".staging_{split_chave}_{os.getpid()}"
        pasta_b = saida_dir / subpasta
        if pasta_b.exists():
            shutil.rmtree(pasta_b)
        try:
            n_docs, n_jan = _tokenizar_split_para_staging(
                jsonl_path=path_jsonl,
                staging_dir=staging,
                tokenizer=tokenizer,
                label2id=label2id,
                max_length=max_length,
                stride=stride,
                limite_docs=lim,
                guardar_docs_meta=guardar_meta,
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
                fase=f"ner_{split_chave}",
                guardar_docs_meta=guardar_meta,
            )
        finally:
            if staging.exists():
                shutil.rmtree(staging, ignore_errors=True)

        resultados_splits[subpasta] = metas
        totais_splits[split_chave] = {
            "n_documentos": n_docs,
            "n_janelas": n_jan,
            "n_buckets": len(metas),
            "tokens_uteis_totais": sum(m["tokens_uteis_totais"] for m in metas),
        }

    entradas_info: dict[str, Any] = {
        "dados_dir": str(dados_dir),
        "train_jsonl": str(train_path),
        "validation_jsonl": str(val_path),
        "test_jsonl": str(test_path) if test_path.is_file() else None,
    }
    if calcular_sha256:
        entradas_info["train_sha256"] = sha256_arquivo(train_path)
        entradas_info["validation_sha256"] = sha256_arquivo(val_path)
        if test_path.is_file():
            entradas_info["test_sha256"] = sha256_arquivo(test_path)

    manifesto = {
        "criado_em": datetime.now(timezone.utc).isoformat(),
        "duracao_segundos": round(time.monotonic() - t0, 2),
        "arquitetura": "bert_ner_bioes",
        "eh_mlm": False,
        "fase": "finetune_ner",
        "packing": "doc_sentences_stride",
        "descarta_spillover": False,
        "modo_sonda": 0 < limite_train <= LIMITE_SONDA_DEMIURGO,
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
            "num_buckets_treino": num_buckets,
            "agrupamento_treino": agrupamento,
            "limite_train": limite_train,
            "limite_val": limite_val,
            "limite_test": limite_test,
        },
        "entradas": entradas_info,
        "label_map": {
            "arquivo": "label_map.json",
            "n_labels": len(rotulos),
            "labels": rotulos,
        },
        "totais": totais_splits,
        "buckets_treino": resultados_splits.get("buckets_treino", []),
        "buckets_validacao": resultados_splits.get("buckets_validacao", []),
        "buckets_teste": resultados_splits.get("buckets_teste", []),
    }
    gravar_json_atomico(saida_dir / "receita_manifesto.json", manifesto)
    return manifesto


def executar_conferir(args: argparse.Namespace) -> None:
    dados = args.dados.resolve()
    train_path = (dados / args.arquivo_train).resolve()
    val_path = (dados / args.arquivo_val).resolve()
    test_path = (dados / args.arquivo_test).resolve()

    for p in (train_path, val_path):
        if not p.is_file():
            raise FileNotFoundError(f"Arquivo de dados não encontrado: {p}")

    alvos = resolver_alvos_modelo(args.modelo)
    n_train = sum(1 for _ in train_path.open("rb"))
    n_val = sum(1 for _ in val_path.open("rb"))
    n_test = sum(1 for _ in test_path.open("rb")) if test_path.is_file() else 0

    planos: list[dict[str, Any]] = []
    for nome, mod_dir in alvos:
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
                "train_docs_efetivos": min(n_train, args.limite_train) if args.limite_train > 0 else n_train,
                "val_docs_efetivos": min(n_val, args.limite_val) if args.limite_val > 0 else n_val,
                "test_docs_efetivos": min(n_test, args.limite_test) if args.limite_test > 0 else n_test,
                "max_length": args.max_length,
                "stride": args.stride,
                "num_buckets": args.num_buckets,
                "agrupamento": args.agrupamento,
            }
        )
    print(json.dumps({"planos": planos}, ensure_ascii=False, indent=2))


def construir_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Gera buckets np.memmap para NER BIOES nos modelos stjiris_desotimizado, bertimbau_large e stjiris."
    )
    p.add_argument(
        "--modelo",
        type=str,
        default="todos",
        help="stjiris_desotimizado | bertimbau_large | stjiris | todos | <caminho_modelo>",
    )
    p.add_argument("--tokenizador", type=Path, default=None, help="Sobrescreve a pasta do tokenizador")
    p.add_argument("--dados", type=Path, default=DADOS_CNJ20_PADRAO)
    p.add_argument("--arquivo-train", type=str, default="train_balanceado.jsonl")
    p.add_argument("--arquivo-val", type=str, default="validation.jsonl")
    p.add_argument("--arquivo-test", type=str, default="test.jsonl")
    p.add_argument("--saida", type=Path, default=SAIDA_BUCKETS_PADRAO)
    p.add_argument(
        "--sem-subpasta-modelo",
        action="store_true",
        help="Grava direto em --saida (somente quando --modelo não for 'todos')",
    )
    p.add_argument("--max-length", type=int, default=512)
    p.add_argument("--stride", type=int, default=64)
    p.add_argument("--num-buckets", type=int, default=8)
    p.add_argument(
        "--agrupamento",
        choices=("por_comprimento", "estratificados"),
        default="por_comprimento",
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
    saida_base = args.saida.resolve()
    validar_seguranca(
        saida=saida_base,
        conferir=args.conferir,
        limite_train=args.limite_train,
        confirmar=args.confirmar,
        permitir_demiurgo=args.permitir_demiurgo,
    )
    if args.sem_subpasta_modelo and args.modelo == "todos":
        raise SystemExit("--sem-subpasta-modelo não pode ser usado com --modelo todos.")

    if args.conferir:
        executar_conferir(args)
        return

    alvos = resolver_alvos_modelo(args.modelo)
    resumo_corridas: list[dict[str, Any]] = []
    for nome, mod_dir in alvos:
        tok_dir = args.tokenizador.resolve() if args.tokenizador is not None else mod_dir.resolve()
        destino = saida_base if args.sem_subpasta_modelo else (saida_base / nome)
        manifesto = gerar_buckets_ner(
            modelo_nome=nome,
            modelo_dir=mod_dir.resolve(),
            tokenizador_dir=tok_dir,
            dados_dir=args.dados.resolve(),
            saida_dir=destino,
            arquivo_train=args.arquivo_train,
            arquivo_val=args.arquivo_val,
            arquivo_test=args.arquivo_test,
            max_length=args.max_length,
            stride=args.stride,
            num_buckets=args.num_buckets,
            agrupamento=args.agrupamento,
            seed=args.seed,
            limite_train=args.limite_train,
            limite_val=args.limite_val,
            limite_test=args.limite_test,
            calcular_sha256=not args.sem_sha256,
        )
        resumo_corridas.append(
            {
                "modelo": nome,
                "saida": str(destino),
                "vocab_size": manifesto["tokenizador"]["vocab_size"],
                "n_labels": manifesto["label_map"]["n_labels"],
                "totais": manifesto["totais"],
                "duracao_segundos": manifesto["duracao_segundos"],
            }
        )
    print(json.dumps({"corridas": resumo_corridas}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

