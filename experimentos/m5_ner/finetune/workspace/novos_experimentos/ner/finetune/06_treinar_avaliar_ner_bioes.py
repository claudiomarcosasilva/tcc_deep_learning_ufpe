#!/usr/bin/env python3
"""Treino (Full FT / LoRA), smoke test e avaliação completa de NER BIOES pós-DAPT.

Pipeline portável e autocontido: pode ser copiado (pasta `finetune/` + pasta do
modelo + pasta de `bioes_buckets/`) e executado diretamente em qualquer servidor
ou máquina alugada, sem depender do restante do repositório TCC.

Exemplos (em qualquer servidor):
  # 1. Conferir modelo e buckets sem carregar GPU
  python3 finetune/06_treinar_avaliar_ner_bioes.py --conferir \\
    --modelo /workspace/modelos/modelo_stj \\
    --buckets /workspace/bioes_buckets/stjiris \\
    --saida /workspace/saidas/ner_stjiris

  # 2. Smoke test rápido (15k treino / 3k val, 1 época, eval a cada 0.5 época)
  python3 finetune/06_treinar_avaliar_ner_bioes.py --smoke --avaliar-teste \\
    --modelo /workspace/modelos/modelo_stj \\
    --buckets /workspace/bioes_buckets/stjiris \\
    --saida /workspace/saidas/ner_smoke_stjiris

  # 3. Treino oficial completo + avaliação cega + telemetria completa em JSON
  python3 finetune/06_treinar_avaliar_ner_bioes.py \\
    --treinar --confirmar --avaliar-teste \\
    --modelo /workspace/modelos/modelo_stj \\
    --buckets /workspace/bioes_buckets/stjiris \\
    --saida /workspace/saidas/ner_full_stjiris \\
    --epocas 3 --batch 16 --accum 2 --batch-eval 64 --workers 6 \\
    --sem-gradient-checkpointing

  # 4. Avaliação standalone de checkpoint salvo usando buckets de teste
  python3 finetune/06_treinar_avaliar_ner_bioes.py --avaliar \\
    --modelo /workspace/saidas/ner_full_stjiris/melhor_checkpoint \\
    --buckets /workspace/bioes_buckets/stjiris \\
    --split-eval test \\
    --saida /workspace/saidas/ner_full_stjiris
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
import bisect
import gc
import hashlib
import json
import math
import multiprocessing as mp
import os
import random
import socket
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

_PASTA_ATUAL = Path(__file__).resolve().parent
if str(_PASTA_ATUAL) not in sys.path:
    sys.path.insert(0, str(_PASTA_ATUAL))

from telemetria_ner import (  # noqa: E402
    AcumuladorTelemetriaNER,
    calcular_tamanho_pasta_mb,
    coletar_perfil_ambiente,
    contar_parametros,
    entidades,
    ler_vram_mb,
    metricas_estritas,
    metricas_parciais,
    metricas_por_faixa_comprimento,
    resumir_latencias_ms,
    transicoes_invalidas,
)

_BASE_COMUM = Path(__file__).resolve().parents[2] / "base_comum"
NO_REPOSITORIO_TCC = False
if _BASE_COMUM.is_dir() and str(_BASE_COMUM) not in sys.path:
    sys.path.insert(1, str(_BASE_COMUM))

try:
    from protocolo import REPO, em_demiurgo, gravar  # noqa: E402

    NO_REPOSITORIO_TCC = True
except ImportError:
    REPO = Path.cwd()

    def em_demiurgo() -> bool:
        return socket.gethostname().lower().startswith("demiurgo")

    def gravar(pasta_saida: Path, registro: dict[str, Any]) -> None:
        destino = Path(pasta_saida) / "ponto_experimento.jsonl"
        destino.parent.mkdir(parents=True, exist_ok=True)
        with destino.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(registro, ensure_ascii=False) + "\n")


MODELO_BERT_PADRAO = (
    adiado(lambda: deposito('m3_dapt', 'dapt_bert', 'modelo_bert'))
)
MODELO_STJ_PADRAO = (
    adiado(lambda: deposito('m3_dapt', 'dapt_bert', 'modelo_stj'))
)
MODELO_STJ_DESOTIMIZADO_PADRAO = (
    adiado(lambda: deposito('m3_dapt', 'dapt_bert', 'modelo_stj_desotimizado'))
)
PRESETS_MODELO: dict[str, Path] = {
    "bertimbau_large": MODELO_BERT_PADRAO,
    "stjiris": MODELO_STJ_PADRAO,
    "stjiris_desotimizado": MODELO_STJ_DESOTIMIZADO_PADRAO,
}
DADOS_CNJ20_PADRAO = adiado(lambda: deposito('m5_ner', 'bioes_cnj20'))
FOCO_CAUDA = ("POLO_ATIVO", "ADVOGADO", "MAGISTRADO")
ROTULOS_RAROS_TCC = ("VALOR_CAUSA", "ORGAO_JULGADOR", "TERCEIRO", "PRAZO")


def resolver_modelo_path(valor: str | Path) -> Path:
    """Resolve `--modelo` priorizando caminho explícito de pasta."""
    texto = str(valor)
    candidato = Path(texto).expanduser()
    if candidato.exists():
        return candidato.resolve()
    if NO_REPOSITORIO_TCC and texto in PRESETS_MODELO and PRESETS_MODELO[texto].exists():
        return PRESETS_MODELO[texto].resolve()
    return candidato.resolve()


# ---------------------------------------------------------------------------
# Utilitários atômicos e segurança
# ---------------------------------------------------------------------------

def _sanitizar_json(obj: Any) -> Any:
    if obj is None or isinstance(obj, (bool, str, int)):
        return obj
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        val = float(obj)
        return val if math.isfinite(val) else None
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return _sanitizar_json(obj.tolist())
    if isinstance(obj, dict):
        return {str(k): _sanitizar_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitizar_json(v) for v in obj]
    return str(obj)


def gravar_json_atomico(caminho: Path, payload: Any) -> None:
    caminho.parent.mkdir(parents=True, exist_ok=True)
    tmp = caminho.with_name(f".{caminho.name}.{os.getpid()}.tmp")
    limpo = _sanitizar_json(payload)
    try:
        with tmp.open("w", encoding="utf-8") as fh:
            json.dump(limpo, fh, ensure_ascii=False, indent=2, allow_nan=False)
            fh.write("\n")
        os.replace(tmp, caminho)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


def gravar_texto_atomico(caminho: Path, texto: str) -> None:
    caminho.parent.mkdir(parents=True, exist_ok=True)
    tmp = caminho.with_name(f".{caminho.name}.{os.getpid()}.tmp")
    try:
        tmp.write_text(texto, encoding="utf-8")
        os.replace(tmp, caminho)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


def validar_caminhos_seguros(saida: Path, modo: str, permitir_demiurgo: bool) -> None:
    saida_str = str(saida.resolve())
    for proibido in ("/dados_experimentos", "/datasets", "/volume/sdb2"):
        if proibido in saida_str:
            raise SystemExit(
                f"ERRO: saída proibida ({saida}). Nunca grave em dados_experimentos/, /datasets ou /volume/sdb2."
            )
    if modo != "conferir" and em_demiurgo() and not permitir_demiurgo:
        raise SystemExit(
            "Treino/smoke/avaliação em GPU rodam no Neuron (192.168.15.15, RTX 5060 Ti). "
            "No Demiurgo-dev use --conferir (ou passe --permitir-demiurgo explicitamente)."
        )


def _assinatura_arquivo(caminho: Path, limite: int) -> str:
    st = caminho.stat()
    raw = f"{caminho.resolve()}|{st.st_size}|{st.st_mtime_ns}|{limite}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def descobrir_rotulos_bioes(train_jsonl: Path, limite: int = 0) -> list[str]:
    """Descobre todas as tags BIOES observadas no JSONL de treino ('O' = índice 0)."""
    tags: set[str] = set()
    with train_jsonl.open("r", encoding="utf-8") as fh:
        for i, line in enumerate(fh):
            if limite > 0 and i >= limite:
                break
            if not line.strip():
                continue
            d = json.loads(line)
            tags.update(d["ner_tags"])
    tags.discard("O")
    return ["O"] + sorted(tags)


def carregar_ou_descobrir_rotulos(
    modelo_dir: Path,
    train_jsonl: Path | None,
    saida: Path,
    limite_train: int = 0,
) -> list[str]:
    """Carrega rótulos de label_map.json/config.json ou descobre no train_jsonl."""
    for cand in (modelo_dir / "label_map.json", saida / "label_map.json"):
        if cand.is_file():
            data = json.loads(cand.read_text(encoding="utf-8"))
            if isinstance(data, dict) and isinstance(data.get("labels"), list):
                return list(data["labels"])
    cfg_path = modelo_dir / "config.json"
    if cfg_path.is_file():
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        id2label = cfg.get("id2label")
        if isinstance(id2label, dict) and len(id2label) > 2:
            # Verifica se são rótulos BIOES reais (não LABEL_0 / LABEL_1)
            vals = [str(id2label[str(i)]) for i in range(len(id2label)) if str(i) in id2label]
            if vals and ("O" in vals or any("-" in v for v in vals)):
                return vals
    if train_jsonl is None or not train_jsonl.is_file():
        raise FileNotFoundError(
            "Não foi possível resolver os rótulos BIOES (nem label_map.json nem --train disponível)."
        )
    rotulos = descobrir_rotulos_bioes(train_jsonl, limite=limite_train)
    return rotulos


# ---------------------------------------------------------------------------
# Decodificador Viterbi BIOES (NumPy puro) e reconciliação de janelas
# ---------------------------------------------------------------------------

class ViterbiBIOES:
    """Decodificador Viterbi que garante transições 100% válidas no esquema BIOES."""

    NEG_INF = -1e9

    def __init__(self, rotulos: list[str]) -> None:
        self.rotulos = list(rotulos)
        self.n_labels = len(rotulos)
        self.label2id = {lbl: idx for idx, lbl in enumerate(rotulos)}

        parsed: list[tuple[str, str]] = []
        for lbl in rotulos:
            if lbl == "O":
                parsed.append(("O", ""))
            else:
                p, t = lbl.split("-", 1)
                parsed.append((p, t))
        self._parsed = parsed

        # Transições permitidas: prev_id -> cur_id
        trans = np.full((self.n_labels, self.n_labels), self.NEG_INF, dtype=np.float64)
        start_scores = np.full(self.n_labels, self.NEG_INF, dtype=np.float64)
        end_scores = np.full(self.n_labels, self.NEG_INF, dtype=np.float64)

        for i, (pi, ti) in enumerate(parsed):
            if pi in ("O", "B", "S"):
                start_scores[i] = 0.0
            if pi in ("O", "E", "S"):
                end_scores[i] = 0.0
            for j, (pj, tj) in enumerate(parsed):
                valido = False
                if pi in ("O", "E", "S"):
                    valido = pj in ("O", "B", "S")
                elif pi in ("B", "I"):
                    valido = (pj in ("I", "E")) and (ti == tj)
                if valido:
                    trans[i, j] = 0.0

        self.trans = trans
        self.start_scores = start_scores
        self.end_scores = end_scores

    def decodificar_indices(self, emissao: np.ndarray) -> list[int]:
        """Decodifica matriz (T, C) de log-probs/escores para sequência válida de IDs."""
        t_len, c_len = emissao.shape
        if t_len == 0:
            return []
        if c_len != self.n_labels:
            raise ValueError(f"Esperado {self.n_labels} classes, recebido {c_len}")

        dp = np.empty((t_len, c_len), dtype=np.float64)
        back = np.zeros((t_len, c_len), dtype=np.int32)

        dp[0] = self.start_scores + emissao[0]
        for t in range(1, t_len):
            # scores[prev, cur] = dp[t-1, prev] + trans[prev, cur]
            scores = dp[t - 1][:, None] + self.trans
            best_prev = np.argmax(scores, axis=0)
            back[t] = best_prev
            dp[t] = scores[best_prev, np.arange(c_len)] + emissao[t]

        last_scores = dp[t_len - 1] + self.end_scores
        cur = int(np.argmax(last_scores))
        caminho = [0] * t_len
        caminho[t_len - 1] = cur
        for t in range(t_len - 1, 0, -1):
            cur = int(back[t, cur])
            caminho[t - 1] = cur
        return caminho

    def decodificar_tags(self, emissao: np.ndarray) -> list[str]:
        return [self.rotulos[idx] for idx in self.decodificar_indices(emissao)]


def reconciliar_janelas_documento(
    janelas_logits: list[tuple[np.ndarray, np.ndarray]],
    n_palavras: int,
    n_labels: int,
) -> np.ndarray:
    """Agrega logits/log-probs de janelas sobrepostas para cada palavra do documento.

    `janelas_logits` é uma lista de `(word_ids_1d, logits_2d)` com uma entrada por
    janela do documento em ordem sequencial. `word_ids_1d[pos]` vale `>= 0` apenas
    no 1º subtoken de cada palavra e `-1` fora disso.
    """
    if n_palavras <= 0:
        return np.zeros((0, n_labels), dtype=np.float64)

    soma_scores = np.zeros((n_palavras, n_labels), dtype=np.float64)
    soma_pesos = np.zeros((n_palavras, 1), dtype=np.float64)
    n_janelas = len(janelas_logits)

    for j_idx, (word_ids, logits) in enumerate(janelas_logits):
        pos_validas = np.flatnonzero(word_ids >= 0)
        if pos_validas.size == 0:
            continue

        # Log-softmax numericamente estável na janela
        sub_logits = logits[pos_validas].astype(np.float64)
        mx = np.max(sub_logits, axis=1, keepdims=True)
        log_probs = sub_logits - mx - np.log(np.sum(np.exp(sub_logits - mx), axis=1, keepdims=True))

        # Ponderação triangular centrada: reduz peso nas bordas truncadas por stride,
        # preservando peso máximo no início real (j_idx == 0) e no fim real (j_idx == n_janelas - 1).
        n_pos = len(pos_validas)
        ranks = np.arange(n_pos, dtype=np.float64)
        dist_esq = np.full(n_pos, float(n_pos), dtype=np.float64) if j_idx == 0 else (ranks + 1.0)
        dist_dir = (
            np.full(n_pos, float(n_pos), dtype=np.float64)
            if j_idx == n_janelas - 1
            else (n_pos - ranks)
        )
        pesos = np.minimum(dist_esq, dist_dir)[:, None]

        w_ids = word_ids[pos_validas]
        np.add.at(soma_scores, w_ids, log_probs * pesos)
        np.add.at(soma_pesos, w_ids, pesos)

    cobertos = soma_pesos[:, 0] > 0
    saida = np.zeros((n_palavras, n_labels), dtype=np.float64)
    if np.any(cobertos):
        saida[cobertos] = soma_scores[cobertos] / soma_pesos[cobertos]
    if not np.all(cobertos):
        # Fallback neutro para eventual palavra sem subtoken válido (ex.: whitespace estranho)
        saida[~cobertos, 0] = 0.0
        saida[~cobertos, 1:] = -10.0
    return saida


# ---------------------------------------------------------------------------
# Cache em np.memmap para pré-tokenização rápida e baixa RAM
# ---------------------------------------------------------------------------

class CacheJanelasNER:
    """Gera e lê janelas tokenizadas (`512`, `stride=64`) em `np.memmap`."""

    def __init__(self, pasta_cache: Path) -> None:
        self.pasta = pasta_cache
        self.meta = json.loads((pasta_cache / "meta.json").read_text(encoding="utf-8"))
        self.n_janelas = int(self.meta["n_janelas"])
        self.max_length = int(self.meta["max_length"])
        self.n_docs = int(self.meta["n_docs"])
        self._input_ids = None
        self._attention_mask = None
        self._labels = None
        self._word_ids = None
        self._doc_idx = None

    def _abrir(self) -> None:
        if self._input_ids is not None:
            return
        shape_2d = (self.n_janelas, self.max_length)
        self._input_ids = np.memmap(
            self.pasta / "input_ids.bin", dtype=np.int32, mode="r", shape=shape_2d
        )
        self._attention_mask = np.memmap(
            self.pasta / "attention_mask.bin", dtype=np.uint8, mode="r", shape=shape_2d
        )
        self._labels = np.memmap(
            self.pasta / "labels.bin", dtype=np.int16, mode="r", shape=shape_2d
        )
        self._word_ids = np.memmap(
            self.pasta / "word_ids.bin", dtype=np.int32, mode="r", shape=shape_2d
        )
        self._doc_idx = np.memmap(
            self.pasta / "doc_idx.bin", dtype=np.int32, mode="r", shape=(self.n_janelas,)
        )

    def __getstate__(self) -> dict[str, Any]:
        st = dict(self.__dict__)
        st["_input_ids"] = None
        st["_attention_mask"] = None
        st["_labels"] = None
        st["_word_ids"] = None
        st["_doc_idx"] = None
        return st

    def __len__(self) -> int:
        return self.n_janelas

    def item(self, idx: int) -> dict[str, Any]:
        self._abrir()
        mask = np.array(self._attention_mask[idx], dtype=np.int64, copy=True)
        return {
            "input_ids": np.array(self._input_ids[idx], dtype=np.int64, copy=True),
            "attention_mask": mask,
            "seq_len": int(mask.sum()),
            "labels": np.array(self._labels[idx], dtype=np.int64, copy=True),
            "word_ids": np.array(self._word_ids[idx], dtype=np.int32, copy=True),
            "doc_idx": int(self._doc_idx[idx]),
            "win_idx": int(idx),
        }

    def carregar_docs_meta(self) -> list[dict[str, Any]]:
        docs: list[dict[str, Any]] = []
        with (self.pasta / "docs_meta.jsonl").open("r", encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    docs.append(json.loads(line))
        return docs

    @classmethod
    def preparar(
        cls,
        jsonl_path: Path,
        pasta_cache: Path,
        tokenizer: Any,
        label2id: dict[str, int],
        max_length: int,
        stride: int,
        limite_docs: int,
        guardar_gold_tags: bool,
    ) -> "CacheJanelasNER":
        assinatura = {
            "arquivo": _assinatura_arquivo(jsonl_path, limite_docs),
            "max_length": max_length,
            "stride": stride,
            "vocab_size": len(tokenizer),
            "n_labels": len(label2id),
            "guardar_gold_tags": guardar_gold_tags,
        }
        meta_path = pasta_cache / "meta.json"
        if meta_path.is_file():
            try:
                antiga = json.loads(meta_path.read_text(encoding="utf-8"))
                if antiga.get("assinatura") == assinatura and (pasta_cache / "input_ids.bin").is_file():
                    return cls(pasta_cache)
            except Exception:
                pass

        pasta_cache.mkdir(parents=True, exist_ok=True)
        pad_id = int(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0)

        f_ids = (pasta_cache / ".input_ids.bin.tmp").open("wb")
        f_mask = (pasta_cache / ".attention_mask.bin.tmp").open("wb")
        f_lbl = (pasta_cache / ".labels.bin.tmp").open("wb")
        f_wid = (pasta_cache / ".word_ids.bin.tmp").open("wb")
        f_doc = (pasta_cache / ".doc_idx.bin.tmp").open("wb")
        f_meta = (pasta_cache / ".docs_meta.jsonl.tmp").open("w", encoding="utf-8")

        n_docs = 0
        n_janelas = 0
        lote_tokens: list[list[int]] = []
        lote_tags: list[list[str]] = []
        lote_doc_indices: list[int] = []

        def _flush_lote() -> None:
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
            arr_lbl = np.full((m, max_length), -100, dtype=np.int16)
            arr_wid = np.full((m, max_length), -1, dtype=np.int32)
            arr_doc = np.empty(m, dtype=np.int32)

            for w_idx in range(m):
                src = int(sample_map[w_idx])
                arr_doc[w_idx] = lote_doc_indices[src]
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

            # Garante pad_id consistente (caso tokenizer tenha pad diferente)
            if pad_id != 0 and int(tokenizer.pad_token_id or 0) != pad_id:
                arr_ids[arr_mask == 0] = pad_id

            arr_ids.tofile(f_ids)
            arr_mask.tofile(f_mask)
            arr_lbl.tofile(f_lbl)
            arr_wid.tofile(f_wid)
            arr_doc.tofile(f_doc)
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
                    meta_doc: dict[str, Any] = {
                        "doc_idx": n_docs,
                        "id": d["id"],
                        "cnj20": d.get("cnj20"),
                        "tipo_documento": d.get("tipo_documento"),
                        "eh_deduplicado": bool(d.get("eh_deduplicado", False)),
                        "faixa_curriculum": d.get("faixa_curriculum"),
                        "n_tokens": len(toks),
                    }
                    if guardar_gold_tags:
                        meta_doc["ner_tags"] = tags
                    f_meta.write(json.dumps(meta_doc, ensure_ascii=False) + "\n")

                    lote_tokens.append(toks)
                    lote_tags.append(tags)
                    lote_doc_indices.append(n_docs)
                    n_docs += 1

                    if len(lote_tokens) >= 512:
                        _flush_lote()
                _flush_lote()
        finally:
            f_ids.close()
            f_mask.close()
            f_lbl.close()
            f_wid.close()
            f_doc.close()
            f_meta.close()

        for nome in ("input_ids.bin", "attention_mask.bin", "labels.bin", "word_ids.bin", "doc_idx.bin", "docs_meta.jsonl"):
            os.replace(pasta_cache / f".{nome}.tmp", pasta_cache / nome)

        gravar_json_atomico(
            meta_path,
            {
                "assinatura": assinatura,
                "n_docs": n_docs,
                "n_janelas": n_janelas,
                "max_length": max_length,
                "stride": stride,
            },
        )
        return cls(pasta_cache)


def configurar_multiprocessamento() -> None:
    """Mantém compatibilidade do DataLoader entre Python 3.11 e 3.14+ no Linux."""
    if sys.version_info >= (3, 14) and sys.platform.startswith("linux"):
        if mp.get_start_method(allow_none=True) != "fork":
            try:
                mp.set_start_method("fork", force=True)
            except RuntimeError:
                pass


class CorpusBucketsNER:
    """Leitor multi-shard (`bucket_NNN.*`) compatível com `np.memmap` e Python 3.11–3.14."""

    def __init__(self, pasta_buckets: Path, limite_docs: int = 0) -> None:
        self.pasta = Path(pasta_buckets)
        metas_arquivos = sorted(self.pasta.glob("bucket_*.meta.json"))
        if not metas_arquivos:
            raise FileNotFoundError(f"Nenhum bucket_*.meta.json encontrado em {self.pasta}")

        self.metas = [json.loads(p.read_text(encoding="utf-8")) for p in metas_arquivos]
        self.max_length = int(self.metas[0]["max_length"])
        self.limite_docs = int(limite_docs)
        self.n_docs = sum(int(m["n_documentos"]) for m in self.metas)
        if self.metas[0].get("n_documentos_split") is not None:
            self.n_docs = int(self.metas[0]["n_documentos_split"])
        if self.limite_docs > 0:
            self.n_docs = min(self.n_docs, self.limite_docs)

        self._shard_indices: list[np.ndarray | None] = []
        self._tamanhos: list[int] = []
        self._cum_offsets: list[int] = [0]
        self._mm: list[dict[str, Any] | None] = [None] * len(self.metas)

        total = 0
        for meta in self.metas:
            nj = int(meta["n_janelas"])
            if self.limite_docs > 0:
                mm_doc = np.memmap(
                    self.pasta / meta["arquivo_doc_idx"],
                    dtype=np.int32,
                    mode="r",
                    shape=(nj,),
                )
                ativos = np.flatnonzero(mm_doc < self.limite_docs).astype(np.int32)
                del mm_doc
                self._shard_indices.append(ativos)
                qtd = int(len(ativos))
            else:
                self._shard_indices.append(None)
                qtd = nj
            self._tamanhos.append(qtd)
            total += qtd
            self._cum_offsets.append(total)

        self.n_janelas = total
        self.bucket_ranges: list[tuple[int, int]] = []
        for idx_s in range(len(self.metas)):
            ini = self._cum_offsets[idx_s]
            fim = self._cum_offsets[idx_s + 1]
            if fim > ini:
                self.bucket_ranges.append((ini, fim))

    def _abrir_shard(self, shard_idx: int) -> dict[str, Any]:
        if self._mm[shard_idx] is not None:
            return self._mm[shard_idx]  # type: ignore[return-value]
        meta = self.metas[shard_idx]
        nj = int(meta["n_janelas"])
        shape_2d = (nj, self.max_length)
        handles = {
            "bin": np.memmap(self.pasta / meta["arquivo_bin"], dtype=np.int32, mode="r", shape=shape_2d),
            "len": np.memmap(self.pasta / meta["arquivo_len"], dtype=np.int32, mode="r", shape=(nj,)),
            "labels": np.memmap(self.pasta / meta["arquivo_labels"], dtype=np.int16, mode="r", shape=shape_2d),
            "word_ids": np.memmap(self.pasta / meta["arquivo_word_ids"], dtype=np.int32, mode="r", shape=shape_2d),
            "doc_idx": np.memmap(self.pasta / meta["arquivo_doc_idx"], dtype=np.int32, mode="r", shape=(nj,)),
            "win_idx": np.memmap(self.pasta / meta["arquivo_win_idx"], dtype=np.int16, mode="r", shape=(nj,)),
        }
        self._mm[shard_idx] = handles
        return handles

    def __getstate__(self) -> dict[str, Any]:
        st = dict(self.__dict__)
        st["_mm"] = [None] * len(self.metas)
        return st

    def __len__(self) -> int:
        return self.n_janelas

    def item(self, idx: int) -> dict[str, Any]:
        shard_idx = bisect.bisect_right(self._cum_offsets, idx) - 1
        local_pos = idx - self._cum_offsets[shard_idx]
        ativos = self._shard_indices[shard_idx]
        pos_real = int(ativos[local_pos]) if ativos is not None else local_pos

        sh = self._abrir_shard(shard_idx)
        seq_len = int(sh["len"][pos_real])
        mask = np.zeros(self.max_length, dtype=np.int64)
        mask[:seq_len] = 1
        return {
            "input_ids": np.array(sh["bin"][pos_real], dtype=np.int64, copy=True),
            "attention_mask": mask,
            "seq_len": seq_len,
            "labels": np.array(sh["labels"][pos_real], dtype=np.int64, copy=True),
            "word_ids": np.array(sh["word_ids"][pos_real], dtype=np.int32, copy=True),
            "doc_idx": int(sh["doc_idx"][pos_real]),
            "win_idx": int(sh["win_idx"][pos_real]),
        }

    def carregar_docs_meta(self) -> list[dict[str, Any]]:
        docs: list[dict[str, Any]] = []
        meta_path = self.pasta / "docs_meta.jsonl"
        with meta_path.open("r", encoding="utf-8") as fh:
            for i, line in enumerate(fh):
                if self.limite_docs > 0 and i >= self.limite_docs:
                    break
                if line.strip():
                    docs.append(json.loads(line))
        return docs


class BucketBatchSampler:
    """Sampler que forma batches dentro de cada bucket de comprimento e embaralha os lotes."""

    def __init__(self, bucket_ranges: list[tuple[int, int]], batch_size: int, seed: int = 42) -> None:
        self.bucket_ranges = list(bucket_ranges)
        self.batch_size = int(batch_size)
        self.seed = int(seed)
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __iter__(self):
        rng = random.Random(self.seed + self.epoch)
        lotes: list[list[int]] = []
        for ini, fim in self.bucket_ranges:
            idxs = list(range(ini, fim))
            rng.shuffle(idxs)
            for pos in range(0, len(idxs), self.batch_size):
                lotes.append(idxs[pos : pos + self.batch_size])
        rng.shuffle(lotes)
        for lote in lotes:
            yield lote

    def __len__(self) -> int:
        return sum((fim - ini + self.batch_size - 1) // self.batch_size for ini, fim in self.bucket_ranges)


class DatasetJanelasNER:
    """Dataset map-style picklável em nível de módulo para Python 3.11–3.14."""

    def __init__(self, cache: CacheJanelasNER | CorpusBucketsNER) -> None:
        self.cache = cache

    def __len__(self) -> int:
        return len(self.cache)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        return self.cache.item(idx)


def _comprimento_dinamico_lote(itens: list[dict[str, Any]]) -> int:
    max_seq = int(itens[0]["input_ids"].shape[0])
    max_real = max(int(x.get("seq_len") or x["attention_mask"].sum()) for x in itens)
    alinhado = ((max(1, max_real) + 7) // 8) * 8
    return min(max_seq, max(8, alinhado))


def collate_treino_ner(itens: list[dict[str, Any]]) -> dict[str, Any]:
    """Collate picklável com Dynamic Padding múltiplo de 8 para janelas de treino."""
    import torch

    comp = _comprimento_dinamico_lote(itens)
    return {
        "input_ids": torch.tensor(np.stack([x["input_ids"][:comp] for x in itens]), dtype=torch.long),
        "attention_mask": torch.tensor(np.stack([x["attention_mask"][:comp] for x in itens]), dtype=torch.long),
        "labels": torch.tensor(np.stack([x["labels"][:comp] for x in itens]), dtype=torch.long),
    }


def collate_eval_ner(itens: list[dict[str, Any]]) -> dict[str, Any]:
    """Collate picklável com Dynamic Padding múltiplo de 8 para avaliação deslizante."""
    import torch

    comp = _comprimento_dinamico_lote(itens)
    return {
        "input_ids": torch.tensor(np.stack([x["input_ids"][:comp] for x in itens]), dtype=torch.long),
        "attention_mask": torch.tensor(np.stack([x["attention_mask"][:comp] for x in itens]), dtype=torch.long),
        "word_ids": np.stack([x["word_ids"][:comp] for x in itens]),
        "doc_idx": np.array([x["doc_idx"] for x in itens], dtype=np.int32),
        "win_idx": np.array([x.get("win_idx", 0) for x in itens], dtype=np.int32),
    }


# ---------------------------------------------------------------------------
# Avaliação completa e fatiada (usando telemetria/avaliacao.py)
# ---------------------------------------------------------------------------

def _avaliar_subconjunto(
    pares_entidades: list[tuple[list, list]],
    tags_ouro: list[list[str]],
    tags_pred_viterbi: list[list[str]],
    trans_invalidas_raw: int,
) -> dict[str, Any]:
    if not pares_entidades:
        return {"documentos": 0}
    estritas, por_tipo = metricas_estritas(pares_entidades)
    parcial, tipo_f1, fronteiras = metricas_parciais(pares_entidades)
    for tipo, bloco in por_tipo.items():
        bloco["boundary_error_rate"] = round(float(fronteiras.get(tipo, 0.0)), 6)

    f1_foco: dict[str, float] = {}
    for cls_nome in FOCO_CAUDA:
        f1_foco[cls_nome] = float((por_tipo.get(cls_nome) or {}).get("f1", 0.0))
    f1_cauda = sum(f1_foco.values()) / len(FOCO_CAUDA)

    raros_f1 = [float((por_tipo.get(r) or {}).get("f1", 0.0)) for r in ROTULOS_RAROS_TCC if r in por_tipo]
    f1_macro_raros = sum(raros_f1) / len(raros_f1) if raros_f1 else 0.0

    trans_viterbi = sum(transicoes_invalidas(t, "BIOES") for t in tags_pred_viterbi)
    return {
        "documentos": len(pares_entidades),
        "f1_cauda": round(f1_cauda, 6),
        "foco_cauda": {k: round(v, 6) for k, v in f1_foco.items()},
        "f1_macro_raros": round(f1_macro_raros, 6),
        "strict": {k: round(float(v), 6) for k, v in estritas.items()},
        "relaxed": {
            "partial_match_f1": round(float(parcial), 6),
            "type_match_ignoring_boundaries_f1": round(float(tipo_f1), 6),
        },
        "transicoes_invalidas_argmax_cru": int(trans_invalidas_raw),
        "transicoes_invalidas_viterbi": int(trans_viterbi),
        "por_classe": {
            k: {
                "support": int(v["support"]),
                "precision": round(float(v["precision"]), 6),
                "recall": round(float(v["recall"]), 6),
                "f1": round(float(v["f1"]), 6),
                "boundary_error_rate": float(v["boundary_error_rate"]),
            }
            for k, v in sorted(por_tipo.items())
        },
    }


def avaliar_predicoes_bioes(
    docs_meta: list[dict[str, Any]],
    tags_pred_viterbi: list[list[str]],
    trans_invalidas_raw_por_doc: list[int],
) -> dict[str, Any]:
    """Calcula métricas globais e fatiadas sobre `docs_meta` e predições Viterbi."""
    pares_todos: list[tuple[list, list]] = []
    ouro_todos: list[list[str]] = []

    grupos_indices: dict[str, list[int]] = defaultdict(list)

    for idx, (meta, pred) in enumerate(zip(docs_meta, tags_pred_viterbi)):
        ouro = meta["ner_tags"]
        if len(ouro) != len(pred):
            raise ValueError(f"Doc {meta.get('id')}: len(ouro)={len(ouro)} != len(pred)={len(pred)}")
        ouro_todos.append(ouro)
        pares_todos.append((entidades(ouro), entidades(pred)))

        grupos_indices["geral"].append(idx)
        if meta.get("eh_deduplicado"):
            grupos_indices["deduplicado"].append(idx)
        else:
            grupos_indices["nao_deduplicado"].append(idx)
        if int(meta.get("n_tokens", len(ouro))) > 510:
            grupos_indices["longos_gt_510"].append(idx)
        else:
            grupos_indices["curtos_ate_510"].append(idx)
        faixa = meta.get("faixa_curriculum")
        if faixa:
            grupos_indices[f"curriculum_{faixa}"].append(idx)

    fatias: dict[str, Any] = {}
    for nome_fatia, idxs in grupos_indices.items():
        fatias[nome_fatia] = _avaliar_subconjunto(
            pares_entidades=[pares_todos[i] for i in idxs],
            tags_ouro=[ouro_todos[i] for i in idxs],
            tags_pred_viterbi=[tags_pred_viterbi[i] for i in idxs],
            trans_invalidas_raw=sum(trans_invalidas_raw_por_doc[i] for i in idxs),
        )
    return fatias


def _fmt_opt(val: Any, fmt: str = ".4f") -> str:
    if val is None:
        return "n/d"
    return format(float(val), fmt)


def formatar_relatorio_md(relatorio: dict[str, Any]) -> str:
    geral = relatorio["fatias"]["geral"]
    calib = relatorio.get("calibration_and_ranking") or {}
    faixas_comp = relatorio.get("errors_by_sequence_length_bucket") or {}
    linhas = [
        f"# Relatório de Avaliação NER BIOES — {relatorio.get('split', 'eval')}",
        "",
        f"- **Modelo:** `{relatorio.get('modelo')}`",
        f"- **Arquivo avaliado:** `{relatorio.get('arquivo_eval')}`",
        f"- **Documentos:** `{geral['documentos']}`",
        f"- **Latência:** `{relatorio.get('docs_por_segundo', 0.0):.2f}` docs/s (`{relatorio.get('ms_por_doc', 0.0):.2f}` ms/doc)",
        f"- **Pico VRAM (MB):** `{relatorio.get('pico_vram_mb', 0.0):.1f}`",
        f"- **Transições inválidas (argmax cru → Viterbi):** `{geral['transicoes_invalidas_argmax_cru']}` → `{geral['transicoes_invalidas_viterbi']}`",
    ]
    if "oov_unk_token_rate" in relatorio:
        linhas.append(f"- **Taxa `[UNK]` (OOV subtokens):** `{relatorio['oov_unk_token_rate']:.6f}`")
    linhas.extend(
        [
            "",
            "## Métricas globais e foco de cauda",
            "",
            "| Métrica | Valor |",
            "|---|---:|",
            f"| `f1_cauda` (média `POLO_ATIVO`, `ADVOGADO`, `MAGISTRADO`) | {geral['f1_cauda']:.4f} |",
            f"| `f1_polo_ativo` | {geral['foco_cauda']['POLO_ATIVO']:.4f} |",
            f"| `f1_advogado` | {geral['foco_cauda']['ADVOGADO']:.4f} |",
            f"| `f1_magistrado` | {geral['foco_cauda']['MAGISTRADO']:.4f} |",
            f"| `strict_micro_f1` | {geral['strict']['micro_f1']:.4f} |",
            f"| `strict_macro_f1` | {geral['strict']['macro_f1']:.4f} |",
            f"| `strict_weighted_f1` | {geral['strict']['weighted_f1']:.4f} |",
            f"| `partial_match_f1` | {geral['relaxed']['partial_match_f1']:.4f} |",
            f"| `type_match_f1` | {geral['relaxed']['type_match_ignoring_boundaries_f1']:.4f} |",
        ]
    )
    if calib:
        linhas.extend(
            [
                "",
                "## Calibração, ranking (ROC / PR) e diagnósticos",
                "",
                "| Métrica | Valor |",
                "|---|---:|",
                f"| `eval_loss_nll` | {_fmt_opt(calib.get('eval_loss_nll'))} |",
                f"| `token_accuracy` | {_fmt_opt(calib.get('token_accuracy'))} |",
                f"| `roc_auc_macro_ovr` | {_fmt_opt(calib.get('roc_auc_macro_ovr'))} |",
                f"| `roc_auc_macro_entidades` | {_fmt_opt(calib.get('roc_auc_macro_entidades'))} |",
                f"| `roc_auc_micro_ovr` | {_fmt_opt(calib.get('roc_auc_micro_ovr'))} |",
                f"| `roc_auc_micro_entidades` | {_fmt_opt(calib.get('roc_auc_micro_entidades'))} |",
                f"| `pr_auc_macro` | {_fmt_opt(calib.get('pr_auc_macro'))} |",
                f"| `expected_calibration_error_ece` | {_fmt_opt(calib.get('expected_calibration_error_ece'))} |",
                f"| `brier_score` | {_fmt_opt(calib.get('brier_score'))} |",
            ]
        )

    linhas.extend(
        [
            "",
            "## Por classe (IOBES estrito)",
            "",
            "| Entidade | Suporte | Precisão | Recall | F1 | Boundary Error | ROC-AUC | PR-AUC |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for cls_nome, bl in geral["por_classe"].items():
        linhas.append(
            f"| `{cls_nome}` | {bl['support']} | {bl['precision']:.4f} | {bl['recall']:.4f} | "
            f"{bl['f1']:.4f} | {bl['boundary_error_rate']:.4f} | "
            f"{_fmt_opt(bl.get('roc_auc'))} | {_fmt_opt(bl.get('pr_auc'))} |"
        )

    if faixas_comp:
        linhas.extend(
            [
                "",
                "## Micro-F1 por faixa de comprimento (palavras)",
                "",
                "| Faixa | Micro-F1 |",
                "|---|---:|",
            ]
        )
        for faixa_k, faixa_v in faixas_comp.items():
            linhas.append(f"| `{faixa_k}` | {_fmt_opt(faixa_v)} |")

    linhas.extend(
        [
            "",
            "## Fatias de generalização e comprimento",
            "",
            "| Fatia | Docs | `f1_cauda` | `strict_micro_f1` | `strict_macro_f1` | `POLO_ATIVO` | `ADVOGADO` | `MAGISTRADO` |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for nome_fatia, bl in relatorio["fatias"].items():
        if bl.get("documentos", 0) == 0:
            continue
        foco = bl["foco_cauda"]
        linhas.append(
            f"| `{nome_fatia}` | {bl['documentos']} | {bl['f1_cauda']:.4f} | {bl['strict']['micro_f1']:.4f} | "
            f"{bl['strict']['macro_f1']:.4f} | {foco['POLO_ATIVO']:.4f} | {foco['ADVOGADO']:.4f} | {foco['MAGISTRADO']:.4f} |"
        )
    return "\n".join(linhas) + "\n"


# ---------------------------------------------------------------------------
# Execução em PyTorch / Transformers (lazy import)
# ---------------------------------------------------------------------------

def _executar_avaliacao_gpu(
    model: Any,
    cache_eval: CacheJanelasNER | CorpusBucketsNER,
    docs_meta: list[dict[str, Any]],
    rotulos: list[str],
    label2id: dict[str, int],
    viterbi: ViterbiBIOES,
    batch_eval: int,
    num_workers: int,
    device: Any,
    usar_bf16: bool,
    unk_token_id: int | None = None,
    salvar_predicoes_path: Path | None = None,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    import torch
    from torch.utils.data import DataLoader

    loader_kwargs: dict[str, Any] = {
        "batch_size": batch_eval,
        "shuffle": False,
        "num_workers": num_workers,
        "pin_memory": (device.type == "cuda"),
        "collate_fn": collate_eval_ner,
    }
    if num_workers > 0:
        loader_kwargs["persistent_workers"] = True
        loader_kwargs["prefetch_factor"] = 4

    loader = DataLoader(DatasetJanelasNER(cache_eval), **loader_kwargs)

    acum = AcumuladorTelemetriaNER(rotulos)
    model.eval()
    janelas_por_doc: dict[int, list[tuple[int, np.ndarray, np.ndarray]]] = defaultdict(list)
    batch_lats_ms: list[float] = []
    post_lats_ms: list[float] = []
    t0 = time.monotonic()

    with torch.no_grad():
        for batch in loader:
            ids_cpu = batch["input_ids"]
            mask_cpu = batch["attention_mask"]
            acum.atualizar_subtokens(ids_cpu.numpy(), mask_cpu.numpy(), unk_token_id)

            tb0 = time.monotonic()
            input_ids = ids_cpu.to(device, non_blocking=True)
            attention_mask = mask_cpu.to(device, non_blocking=True)
            with torch.autocast(
                device_type=device.type,
                dtype=torch.bfloat16,
                enabled=(device.type == "cuda" and usar_bf16),
            ):
                out = model(input_ids=input_ids, attention_mask=attention_mask)
            logits_np = out.logits.detach().float().cpu().numpy()
            batch_lats_ms.append((time.monotonic() - tb0) * 1000.0)

            wids_np = batch["word_ids"]
            doc_idxs = batch["doc_idx"]
            win_idxs = batch["win_idx"]
            for k in range(len(doc_idxs)):
                d_idx = int(doc_idxs[k])
                janelas_por_doc[d_idx].append((int(win_idxs[k]), wids_np[k], logits_np[k]))

    n_labels = len(rotulos)
    tags_pred_viterbi: list[list[str]] = []
    trans_raw_doc: list[int] = []
    pares_geral: list[tuple[list[tuple[str, int, int]], list[tuple[str, int, int]]]] = []
    comprimentos_geral: list[int] = []

    pred_tmp = None
    f_pred = None
    if salvar_predicoes_path is not None:
        salvar_predicoes_path.parent.mkdir(parents=True, exist_ok=True)
        pred_tmp = salvar_predicoes_path.with_name(f".{salvar_predicoes_path.name}.{os.getpid()}.tmp")
        f_pred = pred_tmp.open("w", encoding="utf-8")

    try:
        for meta in docs_meta:
            tp0 = time.monotonic()
            d_idx = int(meta["doc_idx"])
            n_pal = int(meta["n_tokens"])
            bruto_j = janelas_por_doc.get(d_idx, [])
            bruto_j.sort(key=lambda item: item[0])
            janelas = [(wids_arr, logits_arr) for _, wids_arr, logits_arr in bruto_j]
            escores = reconciliar_janelas_documento(janelas, n_palavras=n_pal, n_labels=n_labels)

            raw_ids = np.argmax(escores, axis=1).tolist() if n_pal > 0 else []
            raw_tags = [rotulos[i] for i in raw_ids]
            trans_raw_doc.append(transicoes_invalidas(raw_tags, "BIOES"))

            pred_ids = np.asarray(viterbi.decodificar_indices(escores), dtype=np.int64)
            vit_tags = [rotulos[int(i)] for i in pred_ids]
            tags_pred_viterbi.append(vit_tags)

            gold_tags = meta["ner_tags"]
            gold_ids = np.array([label2id.get(t, 0) for t in gold_tags], dtype=np.int64)
            acum.atualizar_documento(escores, gold_ids, pred_ids)
            post_lats_ms.append((time.monotonic() - tp0) * 1000.0)

            spans_ouro = entidades(gold_tags)
            spans_pred = entidades(vit_tags)
            pares_geral.append((spans_ouro, spans_pred))
            comprimentos_geral.append(int(meta.get("n_tokens", len(gold_tags))))

            if f_pred is not None:
                f_pred.write(
                    json.dumps(
                        {
                            "id": meta["id"],
                            "cnj20": meta.get("cnj20"),
                            "ner_tags": gold_tags,
                            "pred_tags": vit_tags,
                            "spans_ouro": spans_ouro,
                            "spans_pred": spans_pred,
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
    finally:
        if f_pred is not None:
            f_pred.close()
    if pred_tmp is not None and salvar_predicoes_path is not None:
        os.replace(pred_tmp, salvar_predicoes_path)

    dur = max(time.monotonic() - t0, 1e-6)
    docs_s = len(docs_meta) / dur
    ms_doc = 1000.0 * dur / max(len(docs_meta), 1)
    fatias = avaliar_predicoes_bioes(docs_meta, tags_pred_viterbi, trans_raw_doc)
    telemetria_eval = acum.finalizar()
    telemetria_eval["errors_by_sequence_length_bucket"] = metricas_por_faixa_comprimento(
        pares_geral, comprimentos_geral
    )

    por_cls_roc = telemetria_eval["curve_coordinates_downsampled"]["por_classe_roc"]
    por_cls_pr = telemetria_eval["curve_coordinates_downsampled"]["por_classe_pr"]
    for cls_nome, bloco in fatias["geral"]["por_classe"].items():
        bloco["roc_auc"] = (por_cls_roc.get(cls_nome) or {}).get("roc_auc")
        bloco["pr_auc"] = (por_cls_pr.get(cls_nome) or {}).get("pr_auc")

    stats_inferencia = {
        "docs_avaliados": len(docs_meta),
        "janelas_avaliadas": len(cache_eval),
        "duracao_eval_segundos": round(dur, 4),
        "docs_por_segundo": round(docs_s, 2),
        "ms_por_doc": round(ms_doc, 4),
        "batch_eval_latencia_ms": resumir_latencias_ms(batch_lats_ms),
        "pos_processamento_doc_latencia_ms": resumir_latencias_ms(post_lats_ms),
    }
    return fatias, telemetria_eval, stats_inferencia


def _carregar_modelo_ner(
    modelo_path: Path,
    rotulos: list[str],
    modo_treino: str,
    lora_r: int,
    lora_alpha: int,
    lora_dropout: float,
    gradient_checkpointing: bool,
    apenas_inferencia: bool,
) -> Any:
    import torch
    from transformers import AutoModelForTokenClassification

    id2label = {i: lbl for i, lbl in enumerate(rotulos)}
    label2id = {lbl: i for i, lbl in enumerate(rotulos)}

    # Suporte direto a checkpoint LoRA salvo (adapter_config.json) na avaliação
    if apenas_inferencia and (modelo_path / "adapter_config.json").is_file():
        from peft import AutoPeftModelForTokenClassification

        model = AutoPeftModelForTokenClassification.from_pretrained(
            str(modelo_path),
            num_labels=len(rotulos),
            id2label=id2label,
            label2id=label2id,
            ignore_mismatched_sizes=True,
        )
        return model

    dtype_modelo = (
        torch.bfloat16
        if (apenas_inferencia and torch.cuda.is_available() and torch.cuda.is_bf16_supported())
        else torch.float32
    )
    kwargs_modelo: dict[str, Any] = {
        "num_labels": len(rotulos),
        "id2label": id2label,
        "label2id": label2id,
        "ignore_mismatched_sizes": True,
        "dtype": dtype_modelo,
    }
    try:
        model = AutoModelForTokenClassification.from_pretrained(
            str(modelo_path),
            attn_implementation="sdpa",
            **kwargs_modelo,
        )
    except (TypeError, ValueError):
        model = AutoModelForTokenClassification.from_pretrained(
            str(modelo_path),
            **kwargs_modelo,
        )

    if not apenas_inferencia and gradient_checkpointing:
        model.gradient_checkpointing_enable()

    if not apenas_inferencia and modo_treino == "lora":
        from peft import LoraConfig, TaskType, get_peft_model

        peft_cfg = LoraConfig(
            task_type=TaskType.TOKEN_CLS,
            r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            target_modules=["query", "key", "value", "dense"],
            modules_to_save=["classifier"],
        )
        model = get_peft_model(model, peft_cfg)

    return model


def _fixar_sementes(seed: int) -> None:
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _validar_manifesto_buckets(modelo_path: Path, buckets_dir: Path) -> dict[str, Any]:
    manifesto_path = buckets_dir / "receita_manifesto.json"
    if not manifesto_path.is_file():
        raise FileNotFoundError(
            f"receita_manifesto.json não encontrado em {buckets_dir}. "
            "Gere antes com novos_experimentos/base_comum/dataset_creator/dataset_creator_bert_ner.py"
        )
    manifesto = json.loads(manifesto_path.read_text(encoding="utf-8"))
    cfg = json.loads((modelo_path / "config.json").read_text(encoding="utf-8"))
    vocab_mod = int(cfg.get("vocab_size") or 0)
    vocab_bkt = int((manifesto.get("tokenizador") or {}).get("vocab_size") or 0)
    if vocab_mod and vocab_bkt and vocab_mod != vocab_bkt:
        raise ValueError(
            f"Vocabulário incompatível: modelo={modelo_path.name} ({vocab_mod}) != "
            f"buckets={buckets_dir.name} ({vocab_bkt})."
        )
    return manifesto


def _ler_json_opcional(caminho: Path) -> dict[str, Any] | None:
    if not caminho.is_file():
        return None
    try:
        return json.loads(caminho.read_text(encoding="utf-8"))
    except Exception:
        return None


def _extrair_curvas_para_json(
    split_nome: str,
    modelo_ref: str,
    fonte_eval: str,
    step: int | None,
    epoca: float | None,
    telemetria_eval: dict[str, Any],
    estatisticas_inferencia: dict[str, Any],
    hardware_profile: dict[str, Any] | None = None,
    model_profile: dict[str, Any] | None = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "schema_version": "ner_curvas_roc_pr_v1",
        "gerado_em_utc": datetime.now(timezone.utc).isoformat(),
        "split": split_nome,
        "modelo": modelo_ref,
        "arquivo_eval": fonte_eval,
        "step": step,
        "epoca": epoca,
        "total_tokens_avaliados": telemetria_eval.get("total_tokens_avaliados"),
        "oov_unk_token_rate": telemetria_eval.get("oov_unk_token_rate"),
        "calibration_and_ranking": telemetria_eval.get("calibration_and_ranking"),
        "reliability_diagram": telemetria_eval.get("reliability_diagram"),
        "confusion_matrix": telemetria_eval.get("confusion_matrix"),
        "curve_coordinates_downsampled": telemetria_eval.get("curve_coordinates_downsampled"),
        "errors_by_sequence_length_bucket": telemetria_eval.get("errors_by_sequence_length_bucket"),
        "estatisticas_inferencia": estatisticas_inferencia,
    }
    if hardware_profile is not None:
        payload["hardware_and_environment_profile"] = hardware_profile
    if model_profile is not None:
        payload["model_profile"] = model_profile
    return payload


def executar_conferir(args: argparse.Namespace) -> None:
    modelo = resolver_modelo_path(args.modelo)

    if not (modelo / "config.json").is_file():
        raise FileNotFoundError(f"config.json não encontrado em {modelo}")
    tem_tok_json = (modelo / "tokenizer.json").is_file()
    tem_vocab_txt = (modelo / "vocab.txt").is_file()
    if not (tem_tok_json or tem_vocab_txt):
        raise FileNotFoundError(f"Nem tokenizer.json nem vocab.txt encontrado em {modelo}")

    cfg = json.loads((modelo / "config.json").read_text(encoding="utf-8"))
    if tem_tok_json:
        tok_raw = json.loads((modelo / "tokenizer.json").read_text(encoding="utf-8"))
        vocab_map = dict((tok_raw.get("model") or {}).get("vocab") or {})
        for item in tok_raw.get("added_tokens") or []:
            if isinstance(item.get("content"), str) and isinstance(item.get("id"), int):
                vocab_map[item["content"]] = item["id"]
        vocab_size = (max(vocab_map.values()) + 1) if vocab_map else 0
    else:
        vocab_size = sum(1 for _ in (modelo / "vocab.txt").open("rb"))

    if args.buckets is not None:
        buckets_dir = args.buckets.resolve()
        manifesto = _validar_manifesto_buckets(modelo, buckets_dir)
        rotulos = (manifesto.get("label_map") or {}).get("labels") or []
        tot_tr = (manifesto.get("totais") or {}).get("treino") or {}
        tot_va = (manifesto.get("totais") or {}).get("validacao") or {}
        n_train_ef = int(tot_tr.get("n_documentos") or 0)
        n_val_ef = int(tot_va.get("n_documentos") or 0)
        if args.limite_train > 0:
            n_train_ef = min(n_train_ef, args.limite_train)
            janelas_est = int(round(n_train_ef * 2.15))
        else:
            janelas_est = int(tot_tr.get("n_janelas") or round(n_train_ef * 2.15))
        if args.limite_val > 0:
            n_val_ef = min(n_val_ef, args.limite_val)
        fonte_dados = {"buckets": str(buckets_dir), "n_buckets_treino": tot_tr.get("n_buckets")}
    else:
        if args.train is None or args.validation is None:
            raise FileNotFoundError("Informe --buckets ou --dados / --train e --validation.")
        train_path = args.train.resolve()
        val_path = args.validation.resolve()
        test_path = args.test.resolve() if args.test is not None else None
        for p in (train_path, val_path):
            if not p.is_file():
                raise FileNotFoundError(f"Arquivo de dados não encontrado: {p}")
        rotulos = carregar_ou_descobrir_rotulos(
            modelo_dir=modelo,
            train_jsonl=train_path,
            saida=args.saida.resolve(),
            limite_train=min(args.limite_train, 5000) if args.limite_train > 0 else 5000,
        )
        n_train = sum(1 for _ in train_path.open("rb"))
        n_val = sum(1 for _ in val_path.open("rb"))
        n_train_ef = min(n_train, args.limite_train) if args.limite_train > 0 else n_train
        n_val_ef = min(n_val, args.limite_val) if args.limite_val > 0 else n_val
        janelas_est = int(round(n_train_ef * 2.15))
        fonte_dados = {
            "train_jsonl": str(train_path),
            "validation_jsonl": str(val_path),
            "test_jsonl": str(test_path) if (test_path is not None and test_path.is_file()) else None,
        }

    batch_efetivo = args.batch * args.accum
    steps_epoca = max(1, math.ceil(janelas_est / max(batch_efetivo, 1)))
    total_steps = steps_epoca * args.epocas

    plano = {
        "modo": "smoke" if args.smoke else "oficial",
        "nome_experimento": args.nome_experimento or modelo.name,
        "no_repositorio_tcc": NO_REPOSITORIO_TCC,
        "modelo": str(modelo),
        "arquitetura": cfg.get("model_type"),
        "hidden_size": cfg.get("hidden_size"),
        "vocab_config": cfg.get("vocab_size"),
        "vocab_tokenizer": vocab_size,
        "modo_treino": args.modo_treino,
        "n_labels": len(rotulos),
        **fonte_dados,
        "docs_train_efetivos": n_train_ef,
        "docs_val_efetivos": n_val_ef,
        "max_length": args.max_length,
        "stride": args.stride,
        "epocas": args.epocas,
        "eval_cada_epoca": args.eval_cada_epoca,
        "batch_micro": args.batch,
        "accum": args.accum,
        "batch_efetivo": batch_efetivo,
        "dynamic_padding_mult8": True,
        "sdpa": True,
        "janelas_treino_estimadas": janelas_est,
        "steps_por_epoca_est": steps_epoca,
        "total_steps_est": total_steps,
        "lr_encoder": args.lr,
        "lr_cabeca": args.lr_cabeca,
        "warmup_ratio": args.warmup_ratio,
        "weight_decay": args.weight_decay,
        "seed": args.seed,
        "saida": str(args.saida.resolve()),
        "vram_estimada_gb": (
            "~10-14 GB (fp32+bf16 autocast, sem grad_ckpt)"
            if args.sem_gradient_checkpointing and args.modo_treino == "full"
            else ("~6-10 GB (fp32+bf16 autocast + grad_ckpt)" if args.modo_treino == "full" else "~5-7 GB (LoRA)")
        ),
    }
    print(json.dumps(plano, ensure_ascii=False, indent=2))


def executar_treino_e_eval(args: argparse.Namespace) -> None:
    import torch
    from torch.utils.data import DataLoader
    from transformers import AutoTokenizer, get_cosine_schedule_with_warmup

    configurar_multiprocessamento()
    ts_inicio = datetime.now(timezone.utc)

    modelo_path = resolver_modelo_path(args.modelo)
    if not (modelo_path / "config.json").is_file():
        raise FileNotFoundError(f"config.json não encontrado em {modelo_path}")
    buckets_dir = args.buckets.resolve() if args.buckets is not None else None
    train_path = args.train.resolve() if args.train is not None else None
    val_path = args.validation.resolve() if args.validation is not None else None
    saida = args.saida.resolve()
    saida.mkdir(parents=True, exist_ok=True)

    _fixar_sementes(args.seed)
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.cuda.reset_peak_memory_stats()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    usar_bf16 = bool(device.type == "cuda" and torch.cuda.is_bf16_supported() and not args.sem_bf16)
    raiz_git = REPO if NO_REPOSITORIO_TCC else _PASTA_ATUAL
    hardware_profile = coletar_perfil_ambiente(
        precision_mode="bf16" if usar_bf16 else "fp32",
        attention_backend="sdpa",
        raiz_git=raiz_git,
    )

    tokenizer = AutoTokenizer.from_pretrained(str(modelo_path), use_fast=True)
    unk_token_id = getattr(tokenizer, "unk_token_id", None)

    manifesto_buckets: dict[str, Any] | None = None
    if buckets_dir is not None:
        manifesto_buckets = _validar_manifesto_buckets(modelo_path, buckets_dir)
        rotulos = list((manifesto_buckets.get("label_map") or {}).get("labels") or [])
        if not rotulos:
            rotulos = carregar_ou_descobrir_rotulos(buckets_dir, None, saida)
        label2id = {lbl: i for i, lbl in enumerate(rotulos)}
        gravar_json_atomico(saida / "label_map.json", {"labels": rotulos, "label2id": label2id})
        cache_train: CacheJanelasNER | CorpusBucketsNER = CorpusBucketsNER(
            buckets_dir / "buckets_treino", limite_docs=args.limite_train
        )
        cache_val: CacheJanelasNER | CorpusBucketsNER = CorpusBucketsNER(
            buckets_dir / "buckets_validacao", limite_docs=args.limite_val
        )
        fonte_train_ref = str(buckets_dir / "buckets_treino")
        fonte_eval_ref = str(buckets_dir / "buckets_validacao")
    else:
        if train_path is None or val_path is None or not train_path.is_file() or not val_path.is_file():
            raise FileNotFoundError(
                "Sem --buckets informado, é obrigatório ter --dados / --train e --validation válidos."
            )
        rotulos = descobrir_rotulos_bioes(train_path, limite=args.limite_train)
        label2id = {lbl: i for i, lbl in enumerate(rotulos)}
        gravar_json_atomico(saida / "label_map.json", {"labels": rotulos, "label2id": label2id})
        cache_train = CacheJanelasNER.preparar(
            jsonl_path=train_path,
            pasta_cache=saida / "cache_janelas" / f"train_lim{args.limite_train}",
            tokenizer=tokenizer,
            label2id=label2id,
            max_length=args.max_length,
            stride=args.stride,
            limite_docs=args.limite_train,
            guardar_gold_tags=False,
        )
        cache_val = CacheJanelasNER.preparar(
            jsonl_path=val_path,
            pasta_cache=saida / "cache_janelas" / f"val_lim{args.limite_val}",
            tokenizer=tokenizer,
            label2id=label2id,
            max_length=args.max_length,
            stride=args.stride,
            limite_docs=args.limite_val,
            guardar_gold_tags=True,
        )
        fonte_train_ref = str(train_path)
        fonte_eval_ref = str(val_path)

    docs_val_meta = cache_val.carregar_docs_meta()
    viterbi = ViterbiBIOES(rotulos)

    model = _carregar_modelo_ner(
        modelo_path=modelo_path,
        rotulos=rotulos,
        modo_treino=args.modo_treino,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        gradient_checkpointing=not args.sem_gradient_checkpointing,
        apenas_inferencia=False,
    )
    model.to(device)

    cfg_modelo = _ler_json_opcional(modelo_path / "config.json") or {}
    receita_origem = _ler_json_opcional(modelo_path / "receita_treino.json")
    relatorio_dapt_origem = _ler_json_opcional(modelo_path / "experiment_report.json")
    param_stats = contar_parametros(model)
    model_profile = {
        "modelo_pai": str(modelo_path),
        "modelo_nome": modelo_path.name,
        "arquitetura": cfg_modelo.get("model_type"),
        "hidden_size": cfg_modelo.get("hidden_size"),
        "num_hidden_layers": cfg_modelo.get("num_hidden_layers"),
        "num_attention_heads": cfg_modelo.get("num_attention_heads"),
        "vocab_size": cfg_modelo.get("vocab_size") or len(tokenizer),
        "tokenizer_vocab_size": len(tokenizer),
        "unk_token_id": unk_token_id,
        "model_disk_size_mb": calcular_tamanho_pasta_mb(modelo_path),
        **param_stats,
        "receita_origem": receita_origem,
        "dapt_experiment_id": (
            ((relatorio_dapt_origem or {}).get("experiment_metadata") or {}).get("experiment_id")
            if relatorio_dapt_origem
            else None
        ),
    }

    bucket_sampler: BucketBatchSampler | None = None
    loader_train_kwargs: dict[str, Any] = {
        "num_workers": args.workers,
        "pin_memory": (device.type == "cuda"),
        "collate_fn": collate_treino_ner,
    }
    if args.workers > 0:
        loader_train_kwargs["persistent_workers"] = True
        loader_train_kwargs["prefetch_factor"] = 4

    if isinstance(cache_train, CorpusBucketsNER):
        bucket_sampler = BucketBatchSampler(
            cache_train.bucket_ranges, batch_size=args.batch, seed=args.seed
        )
        train_loader = DataLoader(
            DatasetJanelasNER(cache_train),
            batch_sampler=bucket_sampler,
            **loader_train_kwargs,
        )
    else:
        train_loader = DataLoader(
            DatasetJanelasNER(cache_train),
            batch_size=args.batch,
            shuffle=True,
            **loader_train_kwargs,
        )

    # Grupos de parâmetros com LR diferenciada para a cabeça classificadora
    no_decay = ("bias", "LayerNorm.weight", "LayerNorm.bias")
    grupos_raw: list[tuple[str, dict[str, Any]]] = [
        ("encoder", {"params": [], "weight_decay": args.weight_decay, "lr": args.lr}),
        ("encoder", {"params": [], "weight_decay": 0.0, "lr": args.lr}),
        ("head", {"params": [], "weight_decay": args.weight_decay, "lr": args.lr_cabeca}),
        ("head", {"params": [], "weight_decay": 0.0, "lr": args.lr_cabeca}),
    ]
    for nome, param in model.named_parameters():
        if not param.requires_grad:
            continue
        eh_cabeca = "classifier" in nome
        sem_decay = any(nd in nome for nd in no_decay)
        idx_g = (2 if eh_cabeca else 0) + (1 if sem_decay else 0)
        grupos_raw[idx_g][1]["params"].append(param)

    grupos_opt: list[dict[str, Any]] = []
    idx_lr_enc: int | None = None
    idx_lr_cab: int | None = None
    for papel, g in grupos_raw:
        if not g["params"]:
            continue
        pos_g = len(grupos_opt)
        grupos_opt.append(g)
        if papel == "encoder" and idx_lr_enc is None:
            idx_lr_enc = pos_g
        if papel == "head" and idx_lr_cab is None:
            idx_lr_cab = pos_g

    def _lrs_atuais(opt: Any) -> tuple[float, float]:
        lr_e = float(opt.param_groups[idx_lr_enc]["lr"]) if idx_lr_enc is not None else float(opt.param_groups[0]["lr"])
        lr_c = float(opt.param_groups[idx_lr_cab]["lr"]) if idx_lr_cab is not None else lr_e
        return lr_e, lr_c

    optim_kwargs: dict[str, Any] = {}
    if device.type == "cuda":
        optim_kwargs["fused"] = True
    try:
        optimizer = torch.optim.AdamW(grupos_opt, **optim_kwargs)
    except TypeError:
        optimizer = torch.optim.AdamW(grupos_opt)

    updates_por_epoca = max(1, math.ceil(len(train_loader) / max(args.accum, 1)))
    total_updates = updates_por_epoca * args.epocas
    warmup_steps = max(1, int(round(total_updates * args.warmup_ratio)))
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_updates
    )

    eval_cada_updates = max(1, int(round(updates_por_epoca * args.eval_cada_epoca)))
    curvas_path = saida / "curvas_treino.jsonl"
    steps_path = saida / "telemetria_steps.jsonl"
    melhor_ckpt = saida / "melhor_checkpoint"
    melhor_f1_cauda = -1.0
    melhor_step = 0
    melhor_epoca = 0.0
    melhor_rel_val: dict[str, Any] | None = None
    sem_melhora = 0
    global_step = 0
    tokens_totais_treino = 0
    janelas_totais_treino = 0
    tempo_eval_total_s = 0.0
    step_history: list[dict[str, Any]] = []
    eval_checkpoints: list[dict[str, Any]] = []
    t_inicio = time.monotonic()

    for p_limpar in (curvas_path, steps_path):
        if p_limpar.exists():
            p_limpar.unlink()

    def _rodar_checkpoint_eval(epoca_atual: float, loss_media: float) -> bool:
        nonlocal melhor_f1_cauda, melhor_step, melhor_epoca, melhor_rel_val, sem_melhora, tempo_eval_total_s
        t_ev0 = time.monotonic()
        fatias, telemetria_eval, stats_eval = _executar_avaliacao_gpu(
            model=model,
            cache_eval=cache_val,
            docs_meta=docs_val_meta,
            rotulos=rotulos,
            label2id=label2id,
            viterbi=viterbi,
            batch_eval=max(args.batch, args.batch_eval),
            num_workers=args.workers,
            device=device,
            usar_bf16=usar_bf16,
            unk_token_id=unk_token_id,
            salvar_predicoes_path=None,
        )
        eval_dur = round(time.monotonic() - t_ev0, 4)
        tempo_eval_total_s += eval_dur
        geral = fatias["geral"]
        calib = telemetria_eval["calibration_and_ranking"]
        f1_cauda = float(geral["f1_cauda"])
        vram_info = ler_vram_mb()
        lr_enc, lr_cab = _lrs_atuais(optimizer)
        eh_melhor = f1_cauda > melhor_f1_cauda

        ponto_curva = {
            "step": global_step,
            "epoca": round(epoca_atual, 4),
            "train_loss": round(loss_media, 6),
            "val_loss": calib.get("eval_loss_nll"),
            "token_accuracy": calib.get("token_accuracy"),
            "f1_cauda": f1_cauda,
            "f1_polo_ativo": geral["foco_cauda"]["POLO_ATIVO"],
            "f1_advogado": geral["foco_cauda"]["ADVOGADO"],
            "f1_magistrado": geral["foco_cauda"]["MAGISTRADO"],
            "strict_micro_f1": geral["strict"]["micro_f1"],
            "strict_macro_f1": geral["strict"]["macro_f1"],
            "weighted_f1": geral["strict"]["weighted_f1"],
            "partial_match_f1": geral["relaxed"]["partial_match_f1"],
            "roc_auc_macro_ovr": calib.get("roc_auc_macro_ovr"),
            "roc_auc_macro_entidades": calib.get("roc_auc_macro_entidades"),
            "roc_auc_micro_ovr": calib.get("roc_auc_micro_ovr"),
            "pr_auc_macro": calib.get("pr_auc_macro"),
            "ece": calib.get("expected_calibration_error_ece"),
            "brier_score": calib.get("brier_score"),
            "transicoes_invalidas_argmax_cru": geral["transicoes_invalidas_argmax_cru"],
            "transicoes_invalidas_viterbi": geral["transicoes_invalidas_viterbi"],
            "lr_encoder": lr_enc,
            "lr_head": lr_cab,
            "pico_vram_mb": vram_info["peak_allocated_mb"],
            "peak_vram_reserved_mb": vram_info["peak_reserved_mb"],
            "docs_por_segundo_eval": stats_eval["docs_por_segundo"],
            "eval_seconds": eval_dur,
            "elapsed_seconds": round(time.monotonic() - t_inicio, 2),
            "eh_melhor_checkpoint": eh_melhor,
        }
        ponto_limpo = _sanitizar_json(ponto_curva)
        eval_checkpoints.append(ponto_limpo)
        with curvas_path.open("a", encoding="utf-8") as fc:
            fc.write(json.dumps(ponto_limpo, ensure_ascii=False, allow_nan=False) + "\n")
        print(json.dumps(ponto_limpo, ensure_ascii=False, allow_nan=False), flush=True)

        if eh_melhor:
            melhor_f1_cauda = f1_cauda
            melhor_step = global_step
            melhor_epoca = round(epoca_atual, 4)
            sem_melhora = 0
            melhor_ckpt.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(str(melhor_ckpt))
            tokenizer.save_pretrained(str(melhor_ckpt))
            gravar_json_atomico(melhor_ckpt / "label_map.json", {"labels": rotulos, "label2id": label2id})
            rel_val = {
                "split": "validation",
                "modelo": str(modelo_path),
                "checkpoint_salvo": str(melhor_ckpt),
                "arquivo_eval": fonte_eval_ref,
                "step": global_step,
                "epoca": round(epoca_atual, 4),
                "docs_por_segundo": stats_eval["docs_por_segundo"],
                "ms_por_doc": stats_eval["ms_por_doc"],
                "pico_vram_mb": vram_info["peak_allocated_mb"],
                "estatisticas_inferencia": stats_eval,
                "oov_unk_token_rate": telemetria_eval["oov_unk_token_rate"],
                "calibration_and_ranking": telemetria_eval["calibration_and_ranking"],
                "errors_by_sequence_length_bucket": telemetria_eval["errors_by_sequence_length_bucket"],
                "fatias": fatias,
                "reliability_diagram": telemetria_eval["reliability_diagram"],
                "confusion_matrix": telemetria_eval["confusion_matrix"],
                "curve_coordinates_downsampled": telemetria_eval["curve_coordinates_downsampled"],
            }
            melhor_rel_val = rel_val
            gravar_json_atomico(saida / "relatorio_avaliacao_validation.json", rel_val)
            gravar_texto_atomico(saida / "relatorio_avaliacao_validation.md", formatar_relatorio_md(rel_val))
            gravar_json_atomico(
                saida / "curvas_roc_pr_validation.json",
                _extrair_curvas_para_json(
                    split_nome="validation",
                    modelo_ref=str(melhor_ckpt),
                    fonte_eval=fonte_eval_ref,
                    step=global_step,
                    epoca=round(epoca_atual, 4),
                    telemetria_eval=telemetria_eval,
                    estatisticas_inferencia=stats_eval,
                    hardware_profile=hardware_profile,
                    model_profile=model_profile,
                ),
            )
        else:
            sem_melhora += 1
        model.train()
        return args.early_stopping_patience > 0 and sem_melhora >= args.early_stopping_patience

    loss_janela = 0.0
    n_micro_janela = 0
    tokens_janela = 0
    janelas_janela = 0
    grad_norm_janela = 0.0
    n_updates_janela = 0
    t_step_janela = time.monotonic()

    loss_eval_acum = 0.0
    n_micro_eval = 0
    margem_fim_epoca = max(1, eval_cada_updates // 4)
    parar = False
    model.train()

    for ep in range(args.epocas):
        if parar:
            break
        if bucket_sampler is not None:
            bucket_sampler.set_epoch(ep)
        optimizer.zero_grad(set_to_none=True)
        for micro_idx, batch in enumerate(train_loader):
            mask_cpu = batch["attention_mask"]
            tokens_batch = int(mask_cpu.sum().item())
            janelas_batch = int(mask_cpu.shape[0])
            tokens_janela += tokens_batch
            janelas_janela += janelas_batch
            tokens_totais_treino += tokens_batch
            janelas_totais_treino += janelas_batch

            input_ids = batch["input_ids"].to(device, non_blocking=True)
            attention_mask = mask_cpu.to(device, non_blocking=True)
            labels = batch["labels"].to(device, non_blocking=True)

            with torch.autocast(
                device_type=device.type,
                dtype=torch.bfloat16,
                enabled=usar_bf16,
            ):
                out = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
                loss = out.loss / args.accum

            loss.backward()
            val_loss = float(out.loss.detach().item())
            loss_janela += val_loss
            n_micro_janela += 1
            loss_eval_acum += val_loss
            n_micro_eval += 1

            eh_fim_epoca = (micro_idx + 1) == len(train_loader)
            if (micro_idx + 1) % args.accum == 0 or eh_fim_epoca:
                grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm))
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1
                if math.isfinite(grad_norm):
                    grad_norm_janela += grad_norm
                    n_updates_janela += 1

                if global_step % max(1, args.log_cada_steps) == 0:
                    agora = time.monotonic()
                    dt_jan = max(agora - t_step_janela, 1e-6)
                    media_j = loss_janela / max(n_micro_janela, 1)
                    gn_medio = grad_norm_janela / max(n_updates_janela, 1)
                    lr_enc, lr_cab = _lrs_atuais(optimizer)
                    vram_step = ler_vram_mb()
                    ponto_step = _sanitizar_json(
                        {
                            "step": global_step,
                            "epoca": round(ep + (micro_idx + 1) / len(train_loader), 4),
                            "train_loss": round(media_j, 6),
                            "lr_encoder": lr_enc,
                            "lr_head": lr_cab,
                            "grad_norm_medio": round(gn_medio, 4),
                            "tokens_por_segundo": round(tokens_janela / dt_jan, 2),
                            "janelas_por_segundo": round(janelas_janela / dt_jan, 2),
                            "elapsed_seconds": round(agora - t_inicio, 2),
                            "vram_allocated_mb": vram_step["allocated_mb"],
                            "peak_vram_allocated_mb": vram_step["peak_allocated_mb"],
                        }
                    )
                    step_history.append(ponto_step)
                    with steps_path.open("a", encoding="utf-8") as fs:
                        fs.write(json.dumps(ponto_step, ensure_ascii=False, allow_nan=False) + "\n")
                    loss_janela = 0.0
                    n_micro_janela = 0
                    tokens_janela = 0
                    janelas_janela = 0
                    grad_norm_janela = 0.0
                    n_updates_janela = 0
                    t_step_janela = agora
                    print(
                        f"[ep={ponto_step['epoca']:.2f} step={global_step}/{total_updates}] "
                        f"loss={media_j:.4f} lr={lr_enc:.2e} tok/s={ponto_step['tokens_por_segundo']:.0f}",
                        flush=True,
                    )

                updates_restantes_epoca = math.ceil(
                    (len(train_loader) - (micro_idx + 1)) / max(args.accum, 1)
                )
                deve_eval_intermediaria = (
                    (global_step % eval_cada_updates == 0)
                    and (updates_restantes_epoca >= margem_fim_epoca)
                )
                if eh_fim_epoca or deve_eval_intermediaria:
                    media_e = loss_eval_acum / max(n_micro_eval, 1)
                    loss_eval_acum = 0.0
                    n_micro_eval = 0
                    epoca_atual = ep + (micro_idx + 1) / len(train_loader)
                    parar = _rodar_checkpoint_eval(epoca_atual, media_e)
                    # Desconta tempo de eval da janela de steps seguinte para não distorcer tok/s
                    t_step_janela = time.monotonic()
                    if parar:
                        print(f"Early stopping acionado no step {global_step}.", flush=True)
                        break

    vram_final = ler_vram_mb()
    vram_final_mb = vram_final["peak_allocated_mb"]
    dur_treino = round(time.monotonic() - t_inicio, 2)
    dur_treino_liquida = max(0.01, round(dur_treino - tempo_eval_total_s, 2))
    rel_val_final = melhor_rel_val or json.loads(
        (saida / "relatorio_avaliacao_validation.json").read_text(encoding="utf-8")
    )
    melhor_ckpt_size_mb = calcular_tamanho_pasta_mb(melhor_ckpt)

    resumo_treino = {
        "criado_em_utc": datetime.now(timezone.utc).isoformat(),
        "nome_experimento": args.nome_experimento or modelo_path.name,
        "duracao_segundos": dur_treino,
        "duracao_treino_liquida_segundos": dur_treino_liquida,
        "duracao_eval_val_segundos": round(tempo_eval_total_s, 2),
        "modo": "smoke" if args.smoke else "oficial",
        "modo_treino": args.modo_treino,
        "modelo_pai": str(modelo_path),
        "melhor_checkpoint": str(melhor_ckpt),
        "melhor_checkpoint_step": melhor_step,
        "melhor_checkpoint_epoca": melhor_epoca,
        "melhor_checkpoint_disk_size_mb": melhor_ckpt_size_mb,
        "seed": args.seed,
        "n_labels": len(rotulos),
        "docs_treino": cache_train.n_docs,
        "janelas_treino": cache_train.n_janelas,
        "docs_val": cache_val.n_docs,
        "janelas_val": cache_val.n_janelas,
        "tokens_reais_treino_total": tokens_totais_treino,
        "avg_tokens_per_second_treino": round(tokens_totais_treino / dur_treino_liquida, 2),
        "avg_samples_per_second_treino": round(janelas_totais_treino / dur_treino_liquida, 2),
        "total_steps_executados": global_step,
        "melhor_f1_cauda_val": melhor_f1_cauda,
        "melhor_val_loss": (rel_val_final.get("calibration_and_ranking") or {}).get("eval_loss_nll"),
        "melhor_roc_auc_macro_ovr_val": (rel_val_final.get("calibration_and_ranking") or {}).get("roc_auc_macro_ovr"),
        "melhor_pr_auc_macro_val": (rel_val_final.get("calibration_and_ranking") or {}).get("pr_auc_macro"),
        "melhor_ece_val": (rel_val_final.get("calibration_and_ranking") or {}).get("expected_calibration_error_ece"),
        "melhor_brier_val": (rel_val_final.get("calibration_and_ranking") or {}).get("brier_score"),
        "pico_vram_mb": vram_final_mb,
        "peak_vram_reserved_mb": vram_final["peak_reserved_mb"],
    }

    del _rodar_checkpoint_eval, model, optimizer, scheduler, train_loader
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    rel_test: dict[str, Any] | None = None
    tem_buckets_teste = buckets_dir is not None and (buckets_dir / "buckets_teste").is_dir()
    test_path_resolved = args.test.resolve() if args.test is not None else None
    tem_jsonl_teste = test_path_resolved is not None and test_path_resolved.is_file()
    if args.avaliar_teste and (tem_buckets_teste or tem_jsonl_teste):
        rel_test = executar_avaliacao_standalone(
            checkpoint_dir=melhor_ckpt,
            arquivo_eval=test_path_resolved,
            saida=saida,
            split_nome="test",
            limite_eval=args.limite_test,
            max_length=args.max_length,
            stride=args.stride,
            batch_eval=max(args.batch, args.batch_eval),
            workers=args.workers,
            sem_bf16=args.sem_bf16,
            salvar_predicoes=args.salvar_predicoes,
            buckets_dir=buckets_dir,
            hardware_profile=hardware_profile,
        )
        resumo_treino["f1_cauda_test"] = rel_test["fatias"]["geral"]["f1_cauda"]
        resumo_treino["strict_micro_f1_test"] = rel_test["fatias"]["geral"]["strict"]["micro_f1"]
        resumo_treino["strict_macro_f1_test"] = rel_test["fatias"]["geral"]["strict"]["macro_f1"]
        calib_test = rel_test.get("calibration_and_ranking") or {}
        resumo_treino["roc_auc_macro_ovr_test"] = calib_test.get("roc_auc_macro_ovr")
        resumo_treino["pr_auc_macro_test"] = calib_test.get("pr_auc_macro")
        resumo_treino["ece_test"] = calib_test.get("expected_calibration_error_ece")
        resumo_treino["brier_test"] = calib_test.get("brier_score")

    ts_fim = datetime.now(timezone.utc)
    dur_wall_total = round((ts_fim - ts_inicio).total_seconds(), 2)
    resumo_treino["duracao_wall_total_segundos"] = dur_wall_total

    arquivos_gerados = {
        "telemetria_completa_treino": str(saida / "telemetria_completa_treino.json"),
        "resumo_treino_ner": str(saida / "resumo_treino_ner.json"),
        "curvas_treino_jsonl": str(curvas_path),
        "telemetria_steps_jsonl": str(steps_path),
        "label_map": str(saida / "label_map.json"),
        "melhor_checkpoint": str(melhor_ckpt),
        "relatorio_validation_json": str(saida / "relatorio_avaliacao_validation.json"),
        "relatorio_validation_md": str(saida / "relatorio_avaliacao_validation.md"),
        "curvas_roc_pr_validation": str(saida / "curvas_roc_pr_validation.json"),
        "relatorio_test_json": str(saida / "relatorio_avaliacao_test.json") if rel_test else None,
        "relatorio_test_md": str(saida / "relatorio_avaliacao_test.md") if rel_test else None,
        "curvas_roc_pr_test": str(saida / "curvas_roc_pr_test.json") if rel_test else None,
        "predicoes_test_jsonl": (
            str(saida / "predicoes_test.jsonl") if (rel_test and args.salvar_predicoes) else None
        ),
    }

    telemetria_completa = {
        "schema_version": "ner_telemetria_completa_v1",
        "experiment_metadata": {
            "nome_experimento": args.nome_experimento or modelo_path.name,
            "id_protocolo": args.registrar_ponto,
            "modo": "smoke" if args.smoke else "oficial",
            "modo_treino": args.modo_treino,
            "timestamp_start_utc": ts_inicio.isoformat(),
            "timestamp_end_utc": ts_fim.isoformat(),
            "total_wall_time_seconds": dur_wall_total,
            "train_plus_val_seconds": dur_treino,
            "train_net_seconds": dur_treino_liquida,
            "val_eval_total_seconds": round(tempo_eval_total_s, 2),
            "random_seed": args.seed,
            "git_commit_hash": hardware_profile.get("git_commit_hash"),
            "no_repositorio_tcc": NO_REPOSITORIO_TCC,
            "notas": args.notas,
            "comando_cli": sys.argv,
        },
        "hardware_and_environment_profile": hardware_profile,
        "model_profile": {
            **model_profile,
            "melhor_checkpoint_dir": str(melhor_ckpt),
            "melhor_checkpoint_disk_size_mb": melhor_ckpt_size_mb,
        },
        "dataset_and_preprocessing_profile": {
            "fonte_tipo": "bioes_buckets" if buckets_dir is not None else "jsonl_cache",
            "buckets_dir": str(buckets_dir) if buckets_dir is not None else None,
            "fonte_treino": fonte_train_ref,
            "fonte_validacao": fonte_eval_ref,
            "fonte_teste": (
                str(buckets_dir / "buckets_teste")
                if tem_buckets_teste
                else (str(test_path_resolved) if tem_jsonl_teste else None)
            ),
            "n_labels": len(rotulos),
            "labels": rotulos,
            "max_length": args.max_length,
            "stride": args.stride,
            "docs_treino": cache_train.n_docs,
            "janelas_treino": cache_train.n_janelas,
            "docs_validacao": cache_val.n_docs,
            "janelas_validacao": cache_val.n_janelas,
            "docs_teste": (rel_test["fatias"]["geral"]["documentos"] if rel_test else None),
            "manifesto_buckets_totais": (manifesto_buckets.get("totais") if manifesto_buckets else None),
            "manifesto_buckets_entradas": (manifesto_buckets.get("entradas") if manifesto_buckets else None),
        },
        "hyperparameters": {
            "epocas_planejadas": args.epocas,
            "eval_cada_epoca": args.eval_cada_epoca,
            "early_stopping_patience": args.early_stopping_patience,
            "batch_micro": args.batch,
            "accum": args.accum,
            "batch_efetivo": args.batch * args.accum,
            "batch_eval": max(args.batch, args.batch_eval),
            "workers": args.workers,
            "lr_encoder": args.lr,
            "lr_cabeca": args.lr_cabeca,
            "warmup_ratio": args.warmup_ratio,
            "warmup_steps": warmup_steps,
            "scheduler": "cosine_with_warmup",
            "weight_decay": args.weight_decay,
            "max_grad_norm": args.max_grad_norm,
            "gradient_checkpointing": not args.sem_gradient_checkpointing,
            "bf16_autocast": usar_bf16,
            "tf32": bool(torch.cuda.is_available()),
            "lora_config": (
                {
                    "r": args.lora_r,
                    "alpha": args.lora_alpha,
                    "dropout": args.lora_dropout,
                }
                if args.modo_treino == "lora"
                else None
            ),
        },
        "computational_profiling": {
            "peak_vram_allocated_mb": vram_final_mb,
            "peak_vram_reserved_mb": vram_final["peak_reserved_mb"],
            "tokens_reais_treino_total": tokens_totais_treino,
            "janelas_treino_processadas_total": janelas_totais_treino,
            "avg_tokens_per_second_treino": round(tokens_totais_treino / dur_treino_liquida, 2),
            "avg_samples_per_second_treino": round(janelas_totais_treino / dur_treino_liquida, 2),
            "updates_por_epoca": updates_por_epoca,
            "total_steps_planejados": total_updates,
            "total_steps_executados": global_step,
            "inference_benchmark_validation": rel_val_final.get("estatisticas_inferencia"),
            "inference_benchmark_test": (rel_test.get("estatisticas_inferencia") if rel_test else None),
        },
        "training_summary": {
            "criterio_melhor_checkpoint": "f1_cauda_validation (média POLO_ATIVO, ADVOGADO, MAGISTRADO)",
            "melhor_checkpoint_step": melhor_step,
            "melhor_checkpoint_epoca": melhor_epoca,
            "early_stopping_disparado": parar,
            "melhor_validacao": {
                "f1_cauda": rel_val_final["fatias"]["geral"]["f1_cauda"],
                "foco_cauda": rel_val_final["fatias"]["geral"]["foco_cauda"],
                "f1_macro_raros": rel_val_final["fatias"]["geral"]["f1_macro_raros"],
                "strict": rel_val_final["fatias"]["geral"]["strict"],
                "relaxed": rel_val_final["fatias"]["geral"]["relaxed"],
                "calibration_and_ranking": rel_val_final.get("calibration_and_ranking"),
            },
            "teste_cego": (
                {
                    "f1_cauda": rel_test["fatias"]["geral"]["f1_cauda"],
                    "foco_cauda": rel_test["fatias"]["geral"]["foco_cauda"],
                    "f1_macro_raros": rel_test["fatias"]["geral"]["f1_macro_raros"],
                    "strict": rel_test["fatias"]["geral"]["strict"],
                    "relaxed": rel_test["fatias"]["geral"]["relaxed"],
                    "calibration_and_ranking": rel_test.get("calibration_and_ranking"),
                }
                if rel_test
                else None
            ),
        },
        "training_dynamics_history": {
            "eval_checkpoints": eval_checkpoints,
            "step_history": step_history,
        },
        "evaluation_validation": rel_val_final,
        "evaluation_test": rel_test,
        "arquivos_gerados": arquivos_gerados,
    }

    gravar_json_atomico(saida / "telemetria_completa_treino.json", telemetria_completa)
    gravar_json_atomico(saida / "resumo_treino_ner.json", resumo_treino)

    if args.registrar_ponto:
        geral_val = rel_val_final["fatias"]["geral"]
        calib_val = rel_val_final.get("calibration_and_ranking") or {}
        gravar(
            saida,
            {
                "id": args.registrar_ponto,
                "nome": f"NER BIOES ({'smoke' if args.smoke else args.modo_treino}) sobre {modelo_path.name}",
                "modelo": str(modelo_path),
                "seed": args.seed,
                "f1_cauda": geral_val["f1_cauda"],
                "f1_polo_ativo": geral_val["foco_cauda"]["POLO_ATIVO"],
                "f1_advogado": geral_val["foco_cauda"]["ADVOGADO"],
                "f1_magistrado": geral_val["foco_cauda"]["MAGISTRADO"],
                "f1_strict_micro": geral_val["strict"]["micro_f1"],
                "f1_strict_macro": geral_val["strict"]["macro_f1"],
                "roc_auc_macro_ovr": calib_val.get("roc_auc_macro_ovr"),
                "pr_auc_macro": calib_val.get("pr_auc_macro"),
                "ece": calib_val.get("expected_calibration_error_ece"),
                "brier_score": calib_val.get("brier_score"),
                "pico_vram_mb": vram_final_mb,
                "duracao_segundos": dur_treino,
            },
        )


def executar_avaliacao_standalone(
    checkpoint_dir: Path,
    arquivo_eval: Path | None,
    saida: Path,
    split_nome: str,
    limite_eval: int,
    max_length: int,
    stride: int,
    batch_eval: int,
    workers: int,
    sem_bf16: bool,
    salvar_predicoes: bool,
    buckets_dir: Path | None = None,
    hardware_profile: dict[str, Any] | None = None,
) -> dict[str, Any]:
    import torch
    from transformers import AutoTokenizer

    configurar_multiprocessamento()
    checkpoint_dir = resolver_modelo_path(checkpoint_dir)
    saida = saida.resolve()
    saida.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    usar_bf16 = bool(device.type == "cuda" and torch.cuda.is_bf16_supported() and not sem_bf16)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    if hardware_profile is None:
        hardware_profile = coletar_perfil_ambiente(
            precision_mode="bf16" if usar_bf16 else "fp32",
            attention_backend="sdpa",
            raiz_git=REPO if NO_REPOSITORIO_TCC else _PASTA_ATUAL,
        )

    rotulos = carregar_ou_descobrir_rotulos(
        modelo_dir=checkpoint_dir,
        train_jsonl=None,
        saida=saida,
    )
    label2id = {lbl: i for i, lbl in enumerate(rotulos)}
    viterbi = ViterbiBIOES(rotulos)
    tokenizer = AutoTokenizer.from_pretrained(str(checkpoint_dir), use_fast=True)
    unk_token_id = getattr(tokenizer, "unk_token_id", None)

    sub_bucket = "buckets_teste" if "test" in split_nome.lower() else "buckets_validacao"
    if buckets_dir is not None and (buckets_dir / sub_bucket).is_dir():
        _validar_manifesto_buckets(checkpoint_dir, buckets_dir)
        cache_eval: CacheJanelasNER | CorpusBucketsNER = CorpusBucketsNER(
            buckets_dir / sub_bucket, limite_docs=limite_eval
        )
        fonte_eval_str = str(buckets_dir / sub_bucket)
    else:
        if arquivo_eval is None:
            raise FileNotFoundError(
                f"Informe --arquivo-eval ou --buckets contendo `{sub_bucket}` para avaliar `{split_nome}`."
            )
        arquivo_eval = arquivo_eval.resolve()
        if not arquivo_eval.is_file():
            raise FileNotFoundError(f"Arquivo de avaliação não encontrado: {arquivo_eval}")
        cache_eval = CacheJanelasNER.preparar(
            jsonl_path=arquivo_eval,
            pasta_cache=saida / "cache_janelas" / f"eval_{split_nome}_lim{limite_eval}",
            tokenizer=tokenizer,
            label2id=label2id,
            max_length=max_length,
            stride=stride,
            limite_docs=limite_eval,
            guardar_gold_tags=True,
        )
        fonte_eval_str = str(arquivo_eval)

    docs_meta = cache_eval.carregar_docs_meta()
    model = _carregar_modelo_ner(
        modelo_path=checkpoint_dir,
        rotulos=rotulos,
        modo_treino="full",
        lora_r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        gradient_checkpointing=False,
        apenas_inferencia=True,
    )
    model.to(device)
    model_profile = {
        "checkpoint": str(checkpoint_dir),
        "model_disk_size_mb": calcular_tamanho_pasta_mb(checkpoint_dir),
        **contar_parametros(model),
    }

    pred_path = (saida / f"predicoes_{split_nome}.jsonl") if salvar_predicoes else None
    fatias, telemetria_eval, stats_eval = _executar_avaliacao_gpu(
        model=model,
        cache_eval=cache_eval,
        docs_meta=docs_meta,
        rotulos=rotulos,
        label2id=label2id,
        viterbi=viterbi,
        batch_eval=batch_eval,
        num_workers=workers,
        device=device,
        usar_bf16=usar_bf16,
        unk_token_id=unk_token_id,
        salvar_predicoes_path=pred_path,
    )
    vram_info = ler_vram_mb()
    relatorio = {
        "split": split_nome,
        "modelo": str(checkpoint_dir),
        "arquivo_eval": fonte_eval_str,
        "docs_por_segundo": stats_eval["docs_por_segundo"],
        "ms_por_doc": stats_eval["ms_por_doc"],
        "pico_vram_mb": vram_info["peak_allocated_mb"],
        "peak_vram_reserved_mb": vram_info["peak_reserved_mb"],
        "estatisticas_inferencia": stats_eval,
        "oov_unk_token_rate": telemetria_eval["oov_unk_token_rate"],
        "calibration_and_ranking": telemetria_eval["calibration_and_ranking"],
        "errors_by_sequence_length_bucket": telemetria_eval["errors_by_sequence_length_bucket"],
        "fatias": fatias,
        "reliability_diagram": telemetria_eval["reliability_diagram"],
        "confusion_matrix": telemetria_eval["confusion_matrix"],
        "curve_coordinates_downsampled": telemetria_eval["curve_coordinates_downsampled"],
        "hardware_and_environment_profile": hardware_profile,
        "model_profile": model_profile,
    }
    gravar_json_atomico(saida / f"relatorio_avaliacao_{split_nome}.json", relatorio)
    gravar_texto_atomico(saida / f"relatorio_avaliacao_{split_nome}.md", formatar_relatorio_md(relatorio))
    gravar_json_atomico(
        saida / f"curvas_roc_pr_{split_nome}.json",
        _extrair_curvas_para_json(
            split_nome=split_nome,
            modelo_ref=str(checkpoint_dir),
            fonte_eval=fonte_eval_str,
            step=None,
            epoca=None,
            telemetria_eval=telemetria_eval,
            estatisticas_inferencia=stats_eval,
            hardware_profile=hardware_profile,
            model_profile=model_profile,
        ),
    )
    print(
        json.dumps(
            {
                **relatorio["fatias"]["geral"],
                "calibration_and_ranking": telemetria_eval["calibration_and_ranking"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return relatorio


def construir_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Treino, smoke test e avaliação portável de NER BIOES pós-DAPT."
    )
    p.add_argument("--conferir", action="store_true", help="Confere modelo/dados e imprime o plano sem GPU")
    modo = p.add_mutually_exclusive_group(required=False)
    modo.add_argument("--smoke", action="store_true", help="Smoke test rápido (15k treino / 3k val / 1 época)")
    modo.add_argument("--treinar", action="store_true", help="Treino oficial completo (exige --confirmar)")
    modo.add_argument("--avaliar", action="store_true", help="Avalia checkpoint salvo sobre --buckets ou --arquivo-eval")

    p.add_argument(
        "--modelo",
        type=str,
        default=None,
        help="Caminho para a pasta do modelo ou checkpoint (ex.: /workspace/modelos/modelo_stj).",
    )
    p.add_argument(
        "--buckets",
        type=Path,
        default=None,
        help="Pasta de buckets pré-processados (ex.: /workspace/bioes_buckets/stjiris)",
    )
    p.add_argument("--dados", type=Path, default=None, help="Pasta com JSONLs BIOES (opcional quando --buckets é usado)")
    p.add_argument("--train", type=Path, default=None)
    p.add_argument("--validation", type=Path, default=None)
    p.add_argument("--test", type=Path, default=None)
    p.add_argument("--arquivo-eval", type=Path, default=None)
    p.add_argument(
        "--split-eval",
        choices=("validation", "test"),
        default=None,
        help="Split usado com --avaliar --buckets sem precisar informar --arquivo-eval",
    )
    p.add_argument("--saida", type=Path, default=None, help="Padrão: $TCC_DEPOSITO/m5_ner/finetune")

    p.add_argument("--nome-experimento", type=str, default=None, help="Nome descritivo salvo na telemetria JSON")
    p.add_argument("--notas", type=str, default="", help="Notas livres registradas no JSON de telemetria")
    p.add_argument("--modo-treino", choices=("full", "lora"), default="full")
    p.add_argument("--lora-r", type=int, default=16)
    p.add_argument("--lora-alpha", type=int, default=32)
    p.add_argument("--lora-dropout", type=float, default=0.05)

    p.add_argument("--max-length", type=int, default=512)
    p.add_argument("--stride", type=int, default=64)
    p.add_argument("--epocas", type=int, default=None)
    p.add_argument("--eval-cada-epoca", type=float, default=0.5)
    p.add_argument("--early-stopping-patience", type=int, default=2)
    p.add_argument("--log-cada-steps", type=int, default=50)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--batch-eval", type=int, default=16)
    p.add_argument("--accum", type=int, default=4)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--lr-cabeca", type=float, default=1e-4)
    p.add_argument("--warmup-ratio", type=float, default=0.06)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--max-grad-norm", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=42)

    p.add_argument("--limite-train", type=int, default=None)
    p.add_argument("--limite-val", type=int, default=None)
    p.add_argument("--limite-test", type=int, default=0)
    p.add_argument("--sem-bf16", action="store_true")
    p.add_argument("--sem-gradient-checkpointing", action="store_true")
    p.add_argument("--avaliar-teste", action="store_true")
    p.add_argument("--salvar-predicoes", action="store_true")
    p.add_argument("--registrar-ponto", type=str, default=None, help="Ex.: NER-16")
    p.add_argument("--confirmar", action="store_true")
    p.add_argument("--permitir-demiurgo", action="store_true")
    return p


def _resolver_defaults(args: argparse.Namespace) -> argparse.Namespace:
    if args.saida is None:
        import sys
        for pai in Path(__file__).resolve().parents:
            host = pai / "scripts_experimentos" / "_comum" / "hosts.py"
            if host.is_file():
                raiz = str(pai / "scripts_experimentos")
                if raiz not in sys.path:
                    sys.path.insert(0, raiz)
                from _comum.hosts import deposito
                args.saida = deposito("m5_ner", "finetune")
                break
        else:
            raise SystemExit("Defina a variável TCC_DEPOSITO.")
    if args.modelo is None:
        if NO_REPOSITORIO_TCC and MODELO_BERT_PADRAO.is_dir():
            args.modelo = str(MODELO_BERT_PADRAO)
        else:
            raise SystemExit(
                "Informe --modelo /caminho/para/pasta_do_modelo (ex.: --modelo ./modelos/modelo_stj)."
            )

    dados_dir: Path | None = None
    if args.dados is not None:
        dados_dir = args.dados.resolve()
    elif args.buckets is None and NO_REPOSITORIO_TCC and DADOS_CNJ20_PADRAO.is_dir():
        dados_dir = DADOS_CNJ20_PADRAO

    if dados_dir is not None:
        if args.train is None:
            args.train = dados_dir / "train_balanceado.jsonl"
        if args.validation is None:
            args.validation = dados_dir / "validation.jsonl"
        if args.test is None:
            args.test = dados_dir / "test.jsonl"
    if args.arquivo_eval is None and args.split_eval is None and args.validation is not None:
        args.arquivo_eval = args.validation

    if args.smoke:
        if args.epocas is None:
            args.epocas = 1
        if args.limite_train is None:
            args.limite_train = 15_000
        if args.limite_val is None:
            args.limite_val = 3_000
    else:
        if args.epocas is None:
            args.epocas = 3
        if args.limite_train is None:
            args.limite_train = 0
        if args.limite_val is None:
            args.limite_val = 0
    return args


def main() -> None:
    args = _resolver_defaults(construir_parser().parse_args())
    if not (args.conferir or args.smoke or args.treinar or args.avaliar):
        raise SystemExit("Informe um modo: --conferir, --smoke, --treinar ou --avaliar.")
    modo_str = (
        "conferir"
        if args.conferir
        else ("smoke" if args.smoke else ("treinar" if args.treinar else "avaliar"))
    )
    validar_caminhos_seguros(args.saida, modo_str, args.permitir_demiurgo)

    if args.conferir:
        executar_conferir(args)
        return
    if args.treinar and not args.confirmar:
        raise SystemExit("Treino oficial completo exige --confirmar (ou use --smoke para rodada curta).")
    if args.avaliar:
        if args.split_eval is not None:
            split_nome = args.split_eval
        elif args.arquivo_eval is not None:
            split_nome = args.arquivo_eval.stem
        else:
            split_nome = "validation"
        executar_avaliacao_standalone(
            checkpoint_dir=args.modelo,
            arquivo_eval=args.arquivo_eval,
            saida=args.saida,
            split_nome=split_nome,
            limite_eval=args.limite_val,
            max_length=args.max_length,
            stride=args.stride,
            batch_eval=max(args.batch, args.batch_eval),
            workers=args.workers,
            sem_bf16=args.sem_bf16,
            salvar_predicoes=args.salvar_predicoes,
            buckets_dir=args.buckets.resolve() if args.buckets is not None else None,
        )
        return
    executar_treino_e_eval(args)


if __name__ == "__main__":
    main()
