#!/usr/bin/env python3
"""Gerador de buckets binários (`np.memmap`) e schedules virtuais para classificação.

Espelha o contrato arquitetural de `dataset_creator_bert_ner.py`, gerando uma única
cópia física dos shards `np.memmap` (`buckets_treino/`, `buckets_validacao/`,
`buckets_teste/`) e 4 schedules virtuais leves por época (`schedules/<nome>/epoca_E.npy`):
  1. `disperso_equilibrado`      — 60 classes e 4 quartis de PPL dispersos em todas as épocas;
  2. `curriculo_ppl_suave`       — Época 1 rampa easy->hard intra-classe; Épocas 2..E dispersas;
  3. `fases_clean_first`         — Época 1 só nos 70% mais limpos (rank_ppl<=0.70); Épocas 2..E 100%;
  4. `curriculo_ppl_com_cap_md5` — Cap por md5 re-amostrado por época + rampa Época 1.

Presets suportados em `--modelo`:
  - `stjiris`         -> `workspace_tapt_l40/saida/modelo_tapt_stj` (vocab 67.212; AB-01..03)
  - `bertimbau_large` -> `dapt_bert/modelo_bert` (vocab 67.030; AB-04)
  - `todos`           -> gera ambos sequencialmente
"""

from __future__ import annotations

import argparse
import bisect
import hashlib
import json
import math
import os
import random
import shutil
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

_BASE_COMUM = Path(__file__).resolve().parents[1]
if str(_BASE_COMUM) not in sys.path:
    sys.path.insert(1, str(_BASE_COMUM))

from protocolo import REPO, em_demiurgo  # noqa: E402


def _hosts():
    import sys

    raiz = str(REPO / "scripts_experimentos")
    if raiz not in sys.path:
        sys.path.insert(0, raiz)
    from _comum.hosts import acervo, deposito_workspace, raiz_deposito

    return acervo, deposito_workspace, raiz_deposito


def presets_modelo(raiz: Path) -> dict[str, Path]:
    dapt = raiz / "m3_dapt" / "dapt_bert"
    tapt = raiz / "m4_tapt" / "tapt_classificacao" / "saida" / "modelo_tapt_stj"
    return {
        "stjiris": tapt,
        "stjiris_desotimizado": dapt / "modelo_stj_desotimizado",
        "bertimbau_large": dapt / "modelo_bert",
    }

LIMITE_SONDA_DEMIURGO = 20_000
MARCADORES_SECAO = ("[CABECALHO]", "[CORPO]", "[ASSINATURA_RODAPE]")
PROIBIDOS = ("dados_experimentos", "/datasets", "/volume/sdb2")

ORIGEM_COD = {
    "cabeca_direta": 0,
    "cabeca_alias": 1,
    "cauda_reconvergida": 2,
}
ESTRATEGIAS_SCHEDULE = (
    "disperso_equilibrado",
    "curriculo_ppl_suave",
    "fases_clean_first",
    "curriculo_ppl_com_cap_md5",
)


# ---------------------------------------------------------------------------
# Leitor memmap leve (reutilizável no treino sem depender de torch/datasets)
# ---------------------------------------------------------------------------

class _BucketCls:
    """Um shard `bucket_NNN` de classificação aberto sob demanda via memmap."""

    def __init__(self, pasta: Path, nome: str) -> None:
        self.pasta = Path(pasta)
        self.nome = nome
        meta_path = self.pasta / f"{nome}.meta.json"
        if not meta_path.is_file():
            raise FileNotFoundError(f"Metadado do bucket ausente: {meta_path}")
        self.meta = json.loads(meta_path.read_text(encoding="utf-8"))
        self.n_docs = int(self.meta["n_docs"])
        self.max_length = int(self.meta["max_length"])
        self._bin = str(self.pasta / self.meta["arquivo_bin"])
        self._len = str(self.pasta / self.meta["arquivo_len"])
        self._labels = str(self.pasta / self.meta["arquivo_labels"])
        self._ppl = str(self.pasta / self.meta["arquivo_ppl"])
        self._rank = str(self.pasta / self.meta["arquivo_rank_ppl"])
        self._flags = str(self.pasta / self.meta["arquivo_flags"])
        self._mm_bin = None
        self._mm_len = None
        self._mm_labels = None
        self._mm_ppl = None
        self._mm_rank = None
        self._mm_flags = None

    def __getstate__(self) -> dict[str, Any]:
        st = dict(self.__dict__)
        for k in ("_mm_bin", "_mm_len", "_mm_labels", "_mm_ppl", "_mm_rank", "_mm_flags"):
            st[k] = None
        return st

    def _abrir(self) -> None:
        if self._mm_bin is not None:
            return
        n, l = self.n_docs, self.max_length
        self._mm_bin = np.memmap(self._bin, dtype=np.int32, mode="r", shape=(n, l))
        self._mm_len = np.memmap(self._len, dtype=np.int32, mode="r", shape=(n,))
        self._mm_labels = np.memmap(self._labels, dtype=np.int32, mode="r", shape=(n,))
        self._mm_ppl = np.memmap(self._ppl, dtype=np.float32, mode="r", shape=(n,))
        self._mm_rank = np.memmap(self._rank, dtype=np.float32, mode="r", shape=(n,))
        self._mm_flags = np.memmap(self._flags, dtype=np.uint8, mode="r", shape=(n, 4))

    def item(self, idx_local: int) -> dict[str, Any]:
        self._abrir()
        comp = int(self._mm_len[idx_local])
        return {
            "input_ids": np.array(self._mm_bin[idx_local, :comp], dtype=np.int64, copy=True),
            "length": comp,
            "label": int(self._mm_labels[idx_local]),
            "ppl": float(self._mm_ppl[idx_local]),
            "rank_ppl": float(self._mm_rank[idx_local]),
            "flags": np.array(self._mm_flags[idx_local], dtype=np.uint8, copy=True),
        }


class CorpusBucketsCls:
    """Dataset indexado por inteiro sobre `buckets_{treino,validacao,teste}/`."""

    def __init__(self, pasta: Path, split: str = "treino") -> None:
        self.pasta = Path(pasta)
        self.split = split
        manifesto_path = self.pasta / "receita_manifesto.json"
        if not manifesto_path.is_file():
            raise FileNotFoundError(f"receita_manifesto.json não encontrado em {self.pasta}")
        self.manifesto = json.loads(manifesto_path.read_text(encoding="utf-8"))
        mapa_chave = {
            "treino": "buckets_treino",
            "validacao": "buckets_validacao",
            "teste": "buckets_teste",
        }
        if split not in mapa_chave:
            raise ValueError(f"Split inválido: {split}")
        chave = mapa_chave[split]
        sub = self.pasta / chave
        self.buckets: list[_BucketCls] = []
        self.offsets: list[int] = []
        acum = 0
        for item in self.manifesto.get(chave) or []:
            if int(item.get("n_docs", 0)) <= 0:
                continue
            bkt = _BucketCls(sub, str(item["nome_bucket"]))
            self.buckets.append(bkt)
            self.offsets.append(acum)
            acum += bkt.n_docs
        self._total = acum

    def __len__(self) -> int:
        return self._total

    def __getitem__(self, indice: int) -> dict[str, Any]:
        if indice < 0 or indice >= self._total:
            raise IndexError(indice)
        lo, hi = 0, len(self.offsets) - 1
        while lo <= hi:
            mid = (lo + hi) // 2
            off = self.offsets[mid]
            nxt = self.offsets[mid + 1] if (mid + 1) < len(self.offsets) else self._total
            if indice < off:
                hi = mid - 1
            elif indice >= nxt:
                lo = mid + 1
            else:
                return self.buckets[mid].item(indice - off)
        raise IndexError(indice)


def carregar_schedule(pasta_dataset: Path, estrategia: str, epoca_1_idx: int) -> np.ndarray:
    """Carrega `schedules/<estrategia>/epoca_<E>.npy` (índices int32 globais)."""
    pasta = Path(pasta_dataset) / "schedules" / estrategia
    arq = pasta / f"epoca_{epoca_1_idx}.npy"
    if not arq.is_file():
        disponiveis = sorted(pasta.glob("epoca_*.npy"))
        if not disponiveis:
            raise FileNotFoundError(f"Nenhum schedule encontrado em {pasta}")
        arq = disponiveis[-1]
    return np.load(arq)


# ---------------------------------------------------------------------------
# Utilitários gerais
# ---------------------------------------------------------------------------

def gravar_json_atomico(caminho: Path, payload: Any) -> None:
    caminho.parent.mkdir(parents=True, exist_ok=True)
    tmp = caminho.with_name(f".{caminho.name}.{os.getpid()}.tmp")
    try:
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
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


def resolver_alvos_modelo(modelo_arg: str, raiz: Path | None = None) -> list[tuple[str, Path]]:
    if raiz is None:
        _, _, raiz_deposito = _hosts()
        raiz = raiz_deposito()
    presets = presets_modelo(raiz)
    if modelo_arg == "todos":
        return list(presets.items())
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
    resolvido = str(saida.resolve())
    for item in PROIBIDOS:
        if item in resolvido:
            raise SystemExit(f"Destino proibido para gravação: {saida}")
    if conferir:
        return
    eh_tmp = resolvido == "/tmp" or resolvido.startswith("/tmp/")
    if em_demiurgo() and not eh_tmp and not permitir_demiurgo:
        raise SystemExit(
            "No Demiurgo-dev use --conferir (ou --saida /tmp/... para testes).\n"
            "Para gerar os buckets completos no Neuron, rode:\n"
            "/srv/virtual_env/tcc/bin/python3 "
            "novos_experimentos/base_comum/dataset_creator/dataset_creator_bert_cls.py "
            "--modelo stjiris --confirmar"
        )
    if not eh_tmp and (limite_train == 0 or limite_train > LIMITE_SONDA_DEMIURGO) and not confirmar:
        raise SystemExit(
            "Execução completa (>20.000 docs ou limite=0) fora de /tmp exige --confirmar."
        )


def extrair_corpo_limpo(dados: dict[str, Any]) -> str:
    secoes = dados.get("secoes") or dados.get("textos")
    corpo = ""
    if isinstance(secoes, dict):
        val = secoes.get("corpo")
        if isinstance(val, str):
            corpo = val.strip()
    if not corpo and isinstance(dados.get("corpo"), str):
        corpo = dados["corpo"].strip()
    if not corpo and isinstance(dados.get("text"), str):
        corpo = dados["text"].strip()
    for marcador in MARCADORES_SECAO:
        if marcador in corpo:
            corpo = corpo.replace(marcador, "").strip()
    return corpo


def aplicar_cabeca_cauda(
    ids_brutos: list[int],
    cls_id: int,
    sep_id: int,
    max_length: int,
    proporcao_cabeca: float,
) -> tuple[list[int], bool]:
    capacidade = max_length - 2
    n = len(ids_brutos)
    if n <= capacidade:
        return [cls_id] + list(ids_brutos) + [sep_id], False
    prop = min(0.85, max(0.15, float(proporcao_cabeca)))
    n_cab = max(1, min(capacidade - 1, int(round(capacidade * prop))))
    n_cau = capacidade - n_cab
    miolo = list(ids_brutos[:n_cab]) + list(ids_brutos[-n_cau:])
    return [cls_id] + miolo + [sep_id], True


# ---------------------------------------------------------------------------
# Carregamento de registros, PPL sem vazamento e particionamento estratificado
# ---------------------------------------------------------------------------

def _carregar_ppl_md5(ppl_jsonl: Path) -> dict[str, float]:
    ppl_map: dict[str, float] = {}
    if not ppl_jsonl.is_file():
        return ppl_map
    with ppl_jsonl.open("r", encoding="utf-8") as fh:
        for ln in fh:
            s = ln.strip()
            if not s:
                continue
            obj = json.loads(s)
            m = obj.get("md5")
            v = obj.get("ppl")
            if isinstance(m, str) and m and v is not None:
                ppl_map[m] = float(v)
    return ppl_map


def _amostrar_estratificado(
    registros: list[dict[str, Any]],
    limite: int,
    seed: int,
) -> list[dict[str, Any]]:
    if limite <= 0 or limite >= len(registros):
        return registros
    rng = random.Random(seed)
    por_classe: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for r in registros:
        por_classe[int(r["label_id"])].append(r)
    for lst in por_classe.values():
        rng.shuffle(lst)

    total = len(registros)
    aloc: dict[int, int] = {}
    restos: list[tuple[float, int]] = []
    soma = 0
    for c, lst in sorted(por_classe.items()):
        quota = (len(lst) / total) * limite
        q = min(len(lst), max(1 if limite >= len(por_classe) else 0, int(math.floor(quota))))
        aloc[c] = q
        soma += q
        restos.append((quota - int(math.floor(quota)), c))
    while soma < limite:
        restos.sort(key=lambda x: (-x[0], x[1]))
        progrediu = False
        for _frac, c in restos:
            if soma >= limite:
                break
            if aloc[c] < len(por_classe[c]):
                aloc[c] += 1
                soma += 1
                progrediu = True
        if not progrediu:
            break
    while soma > limite:
        maior_c = max((c for c, q in aloc.items() if q > 1), key=lambda c: aloc[c])
        aloc[maior_c] -= 1
        soma -= 1

    out: list[dict[str, Any]] = []
    for c in sorted(por_classe.keys()):
        out.extend(por_classe[c][: aloc[c]])
    return out


def preparar_registros_splits(
    *,
    splits_dir: Path,
    perfil_dir: Path,
    limite_train: int,
    limite_val: int,
    limite_test: int,
    seed: int,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any], dict[int, int]]:
    l2id_60_raw = json.loads((splits_dir / "label2id_60.json").read_text(encoding="utf-8"))
    l2id_57_raw = json.loads((splits_dir / "label2id_57.json").read_text(encoding="utf-8"))
    l2id_60: dict[str, int] = l2id_60_raw["label2id"]
    classes_57_set = set(l2id_57_raw["label2id"].keys())

    perfil_json = json.loads((perfil_dir / "perfil_etiquetas_finetuning.json").read_text(encoding="utf-8"))
    etiquetas_info = perfil_json["etiquetas"]

    caps_por_classe: dict[int, int] = {}
    pesos_g025: dict[str, float] = {}
    pesos_g050: dict[str, float] = {}
    priors_log: dict[str, float] = {}
    for c, idx in l2id_60.items():
        pf = etiquetas_info[c]["parametros_finetuning"]
        caps_por_classe[int(idx)] = int(pf["cap_sugerido_por_md5_bucket"])
        pesos_g025[c] = float(pf["peso_classe_suave_g025"])
        pesos_g050[c] = float(pf["peso_classe_moderado_g050"])
        priors_log[c] = float(pf["prior_log_prob"])

    ppl_map = _carregar_ppl_md5(perfil_dir / "ppl_por_md5.jsonl")

    # 1. Ler treino enriquecido (docs_treino_com_complexidade.jsonl)
    docs_treino_path = perfil_dir / "docs_treino_com_complexidade.jsonl"
    if not docs_treino_path.is_file():
        raise FileNotFoundError(f"Arquivo não encontrado: {docs_treino_path}")

    treino_regs: list[dict[str, Any]] = []
    md5s_treino: set[str] = set()
    ppls_treino_por_classe: dict[int, list[float]] = defaultdict(list)

    with docs_treino_path.open("r", encoding="utf-8") as fh:
        for ln in fh:
            s = ln.strip()
            if not s:
                continue
            r = json.loads(s)
            lid = int(r["label_id"])
            lbl = str(r["label"])
            md5 = str(r["md5"])
            md5s_treino.add(md5)
            ppl_v = r.get("ppl")
            if ppl_v is None:
                ppl_v = ppl_map.get(md5, 0.0)
            ppl_f = float(ppl_v)
            if ppl_f > 0.0:
                ppls_treino_por_classe[lid].append(ppl_f)
            rank_v = r.get("rank_pct_ppl_intraclasse")
            rank_f = float(rank_v) if rank_v is not None else 0.5
            orig_cod = ORIGEM_COD.get(str(r.get("origem_rotulo") or "cabeca_direta"), 0)
            tok_est = float(r.get("tokens_estimados_mlm") or 200.0)
            treino_regs.append(
                {
                    "nome_do_arquivo": str(r["nome_do_arquivo"]),
                    "processo_id": str(r["processo_id"]),
                    "tipo_documento_pje": str(r["tipo_documento_pje"]),
                    "md5": md5,
                    "label": lbl,
                    "label_id": lid,
                    "ppl": ppl_f,
                    "rank_ppl": rank_f,
                    "origem_cod": orig_cod,
                    "eh_57": 1 if lbl in classes_57_set else 0,
                    "md5_inedito": 0,
                    "tokens_est": tok_est,
                }
            )

    for lst in ppls_treino_por_classe.values():
        lst.sort()

    def _rank_contra_treino(lid: int, ppl_f: float) -> float:
        arr = ppls_treino_por_classe.get(lid)
        if not arr or ppl_f <= 0.0:
            return 0.5
        if len(arr) == 1:
            return 0.5
        pos = bisect.bisect_left(arr, ppl_f)
        pos = min(pos, len(arr) - 1)
        return round(pos / (len(arr) - 1), 4)

    # Identificar cauda_set para origem_cod em val/teste
    cauda_recl_path = splits_dir.parent / "reclassificacao_cauda" / "cauda_reclassificada.json"
    cauda_set = set(json.loads(cauda_recl_path.read_text(encoding="utf-8")).keys()) if cauda_recl_path.is_file() else set()

    def _ler_eval(nome_arq: str) -> list[dict[str, Any]]:
        arq = splits_dir / nome_arq
        regs: list[dict[str, Any]] = []
        with arq.open("r", encoding="utf-8") as fh:
            for ln in fh:
                s = ln.strip()
                if not s:
                    continue
                r = json.loads(s)
                lbl = str(r["label"])
                lid = int(r["label_id"])
                md5 = str(r["md5"])
                ppl_f = float(ppl_map.get(md5, 0.0))
                regs.append(
                    {
                        "nome_do_arquivo": str(r["nome_do_arquivo"]),
                        "processo_id": str(r["processo_id"]),
                        "tipo_documento_pje": str(r["tipo_documento_pje"]),
                        "md5": md5,
                        "label": lbl,
                        "label_id": lid,
                        "ppl": ppl_f,
                        "rank_ppl": _rank_contra_treino(lid, ppl_f),
                        "origem_cod": 2 if md5 in cauda_set else 0,
                        "eh_57": 1 if lbl in classes_57_set else 0,
                        "md5_inedito": 0 if md5 in md5s_treino else 1,
                        "tokens_est": 250.0,
                    }
                )
        return regs

    val_regs = _ler_eval("val_60.jsonl")
    test_regs = _ler_eval("teste_60.jsonl")

    treino_regs = _amostrar_estratificado(treino_regs, limite_train, seed)
    val_regs = _amostrar_estratificado(val_regs, limite_val, seed + 1)
    test_regs = _amostrar_estratificado(test_regs, limite_test, seed + 2)

    label_map_info = {
        "n_labels_60": len(l2id_60),
        "n_labels_57": len(classes_57_set),
        "label2id_60": l2id_60,
        "id2label_60": l2id_60_raw["id2label"],
        "label2id_57": l2id_57_raw["label2id"],
        "id2label_57": l2id_57_raw["id2label"],
        "pesos_classe_suave_g025": pesos_g025,
        "pesos_classe_moderado_g050": pesos_g050,
        "prior_log_prob": priors_log,
        "caps_sugeridos_por_md5": {l2id_60_raw["id2label"][str(k)]: v for k, v in caps_por_classe.items()},
    }
    return {"treino": treino_regs, "validacao": val_regs, "teste": test_regs}, label_map_info, caps_por_classe


def particionar_buckets_estratificados(
    registros: list[dict[str, Any]],
    num_buckets: int,
) -> list[list[dict[str, Any]]]:
    """Divide `registros` em `num_buckets` estratificados mantendo ordem por comprimento."""
    nb = max(1, int(num_buckets))
    buckets: list[list[dict[str, Any]]] = [[] for _ in range(nb)]
    por_classe: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for r in registros:
        por_classe[int(r["label_id"])].append(r)

    for c in sorted(por_classe.keys()):
        lst = por_classe[c]
        lst.sort(key=lambda x: (float(x.get("tokens_est", 0.0)), x["nome_do_arquivo"]))
        offset = (c * 7) % nb
        for i, reg in enumerate(lst):
            buckets[(offset + i) % nb].append(reg)

    # Ordena dentro de cada bucket por tokens estimados (eficiência de batch/padding)
    for b in buckets:
        b.sort(key=lambda x: (float(x.get("tokens_est", 0.0)), int(x["label_id"]), x["nome_do_arquivo"]))
    return buckets


# ---------------------------------------------------------------------------
# Schedules virtuais (100% determinísticos sobre arrays alinhados aos buckets)
# ---------------------------------------------------------------------------

def _schedule_disperso_equilibrado(
    indices: np.ndarray,
    labels: np.ndarray,
    ranks: np.ndarray,
    seed: int,
) -> np.ndarray:
    """Dispersa todas as 60 classes e todos os 4 quartis de PPL uniformemente pela época."""
    rng = random.Random(seed)
    grupos: dict[tuple[int, int], list[int]] = defaultdict(list)
    for g_idx in indices.tolist():
        c = int(labels[g_idx])
        q = min(3, max(0, int(float(ranks[g_idx]) * 4.0)))
        grupos[(c, q)].append(g_idx)

    pares: list[tuple[float, int]] = []
    for key in sorted(grupos.keys()):
        lst = grupos[key]
        rng.shuffle(lst)
        n = len(lst)
        for j, g_idx in enumerate(lst):
            pos = (j + rng.random()) / n
            pares.append((pos, g_idx))
    pares.sort(key=lambda x: x[0])
    return np.array([x[1] for x in pares], dtype=np.int32)


def _schedule_curriculo_epoca1(
    indices: np.ndarray,
    labels: np.ndarray,
    ranks: np.ndarray,
    origens: np.ndarray,
    seed: int,
) -> np.ndarray:
    """Ordena intra-classe easy -> hard com leve jitter mantendo 60/60 classes já no decil 1."""
    rng = random.Random(seed)
    por_classe: dict[int, list[tuple[float, int]]] = defaultdict(list)
    for g_idx in indices.tolist():
        c = int(labels[g_idx])
        jitter = rng.uniform(-0.12, 0.12)
        penal_cauda = 0.06 if int(origens[g_idx]) == 2 else 0.0
        score = float(ranks[g_idx]) + jitter + penal_cauda
        por_classe[c].append((score, g_idx))

    pares_globais: list[tuple[float, float, int]] = []
    for c, lst in por_classe.items():
        lst.sort(key=lambda x: x[0])
        n = len(lst)
        for j, (_sc, g_idx) in enumerate(lst):
            pos = (j + 0.5) / n
            pares_globais.append((pos, rng.random(), g_idx))
    pares_globais.sort(key=lambda x: (x[0], x[1]))
    return np.array([x[2] for x in pares_globais], dtype=np.int32)


def _filtrar_cap_md5(
    labels: np.ndarray,
    md5s: list[str],
    caps_por_classe: dict[int, int],
    seed: int,
) -> np.ndarray:
    rng = random.Random(seed)
    por_classe_md5: dict[tuple[int, str], list[int]] = defaultdict(list)
    for g_idx in range(len(labels)):
        por_classe_md5[(int(labels[g_idx]), md5s[g_idx])].append(g_idx)

    selecionados: list[int] = []
    for (c, _m) in sorted(por_classe_md5.keys()):
        lst = por_classe_md5[(c, _m)]
        cap = caps_por_classe.get(c, 0)
        if cap > 0 and len(lst) > cap:
            copia = list(lst)
            rng.shuffle(copia)
            selecionados.extend(copia[:cap])
        else:
            selecionados.extend(lst)
    selecionados.sort()
    return np.array(selecionados, dtype=np.int32)


def _auditar_schedule_epoca(
    ordem: np.ndarray,
    labels: np.ndarray,
    ppls: np.ndarray,
    ranks: np.ndarray,
    origens: np.ndarray,
) -> dict[str, Any]:
    n = int(len(ordem))
    decis = []
    for d in range(10):
        a = int(math.floor(d * n / 10))
        b = int(math.floor((d + 1) * n / 10))
        sub = ordem[a:b]
        sub_lbls = labels[sub]
        sub_ppls = ppls[sub]
        sub_ranks = ranks[sub]
        sub_orig = origens[sub]
        ppls_pos = sub_ppls[sub_ppls > 0]
        decis.append(
            {
                "decil": d + 1,
                "n_docs": int(len(sub)),
                "classes_cobertas": int(len(np.unique(sub_lbls))),
                "ppl_mediana": round(float(np.median(ppls_pos)), 4) if len(ppls_pos) else None,
                "rank_ppl_medio": round(float(np.mean(sub_ranks)), 4) if len(sub) else None,
                "pct_cauda": round(float(np.mean(sub_orig == 2) * 100.0), 2) if len(sub) else 0.0,
            }
        )
    return {
        "n_docs": n,
        "classes_cobertas_total": int(len(np.unique(labels[ordem]))),
        "decis": decis,
    }


def gerar_todos_schedules(
    *,
    pasta_saida: Path,
    labels: np.ndarray,
    ppls: np.ndarray,
    ranks: np.ndarray,
    origens: np.ndarray,
    md5s: list[str],
    caps_por_classe: dict[int, int],
    n_epocas: int,
    seed: int,
) -> dict[str, Any]:
    n_total = len(labels)
    todos_indices = np.arange(n_total, dtype=np.int32)
    relatorio: dict[str, Any] = {
        "n_docs_treino_base": n_total,
        "n_epocas": n_epocas,
        "seed_base": seed,
        "estrategias": {},
    }

    # Pré-seleciona índices clean-first (rank_ppl <= 0.70, mínimo 1 por classe)
    por_classe_ranks: dict[int, list[tuple[float, int]]] = defaultdict(list)
    for g_idx in range(n_total):
        por_classe_ranks[int(labels[g_idx])].append((float(ranks[g_idx]), g_idx))
    clean_idxs: list[int] = []
    for c, lst in sorted(por_classe_ranks.items()):
        lst.sort(key=lambda x: x[0])
        eleg = [idx for rk, idx in lst if rk <= 0.70]
        if not eleg:
            eleg = [lst[0][1]]
        clean_idxs.extend(eleg)
    clean_idxs.sort()
    clean_arr = np.array(clean_idxs, dtype=np.int32)

    sched_root = pasta_saida / "schedules"
    sched_root.mkdir(parents=True, exist_ok=True)

    for estrategia in ESTRATEGIAS_SCHEDULE:
        dir_est = sched_root / estrategia
        dir_est.mkdir(parents=True, exist_ok=True)
        rel_epocas: dict[str, Any] = {}

        for ep in range(1, n_epocas + 1):
            seed_ep = seed + ep * 1009
            if estrategia == "disperso_equilibrado":
                ordem = _schedule_disperso_equilibrado(todos_indices, labels, ranks, seed_ep)
            elif estrategia == "curriculo_ppl_suave":
                if ep == 1:
                    ordem = _schedule_curriculo_epoca1(todos_indices, labels, ranks, origens, seed_ep)
                else:
                    ordem = _schedule_disperso_equilibrado(todos_indices, labels, ranks, seed_ep)
            elif estrategia == "fases_clean_first":
                base_ep = clean_arr if ep == 1 else todos_indices
                ordem = _schedule_disperso_equilibrado(base_ep, labels, ranks, seed_ep)
            elif estrategia == "curriculo_ppl_com_cap_md5":
                subset = _filtrar_cap_md5(labels, md5s, caps_por_classe, seed_ep)
                if ep == 1:
                    ordem = _schedule_curriculo_epoca1(subset, labels, ranks, origens, seed_ep + 17)
                else:
                    ordem = _schedule_disperso_equilibrado(subset, labels, ranks, seed_ep + 17)
            else:
                raise ValueError(estrategia)

            tmp_npy = dir_est / f".epoca_{ep}.{os.getpid()}.tmp.npy"
            np.save(tmp_npy, ordem)
            os.replace(tmp_npy, dir_est / f"epoca_{ep}.npy")
            rel_epocas[f"epoca_{ep}"] = _auditar_schedule_epoca(ordem, labels, ppls, ranks, origens)

        relatorio["estrategias"][estrategia] = rel_epocas

    gravar_json_atomico(sched_root / "relatorio_schedules.json", relatorio)
    return relatorio


# ---------------------------------------------------------------------------
# Materialização física dos buckets (.bin, .len, .labels, .ppl, .rank_ppl, .flags)
# ---------------------------------------------------------------------------

def _gravar_bucket_cls(
    *,
    bucket_regs: list[dict[str, Any]],
    bucket_nome: str,
    pasta_split: Path,
    origem_jsons: Path,
    tokenizer: Any,
    especiais: dict[str, int],
    max_length: int,
    proporcao_cabeca: float,
    guardar_docs_jsonl: bool,
    batch_tok: int = 512,
) -> tuple[dict[str, Any], list[dict[str, Any]], int, int]:
    pasta_split.mkdir(parents=True, exist_ok=True)
    textos_e_regs: list[tuple[str, dict[str, Any]]] = []
    faltantes = 0
    vazios = 0

    for reg in bucket_regs:
        arq = origem_jsons / reg["nome_do_arquivo"]
        try:
            dados = json.loads(arq.read_text(encoding="utf-8"))
        except Exception:
            faltantes += 1
            continue
        corpo = extrair_corpo_limpo(dados)
        if not corpo:
            vazios += 1
            continue
        textos_e_regs.append((corpo, reg))

    n_docs = len(textos_e_regs)
    if n_docs == 0:
        raise SystemExit(f"Bucket {bucket_nome} ficou vazio (faltantes={faltantes}, vazios={vazios}).")

    pad_id = int(especiais["pad_id"])
    cls_id = int(especiais["cls_id"])
    sep_id = int(especiais["sep_id"])

    arq_bin = f"{bucket_nome}.bin"
    arq_len = f"{bucket_nome}.len"
    arq_labels = f"{bucket_nome}.labels"
    arq_ppl = f"{bucket_nome}.ppl"
    arq_rank = f"{bucket_nome}.rank_ppl"
    arq_flags = f"{bucket_nome}.flags"

    mm_bin = np.memmap(pasta_split / arq_bin, dtype=np.int32, mode="w+", shape=(n_docs, max_length))
    mm_len = np.memmap(pasta_split / arq_len, dtype=np.int32, mode="w+", shape=(n_docs,))
    mm_lbl = np.memmap(pasta_split / arq_labels, dtype=np.int32, mode="w+", shape=(n_docs,))
    mm_ppl = np.memmap(pasta_split / arq_ppl, dtype=np.float32, mode="w+", shape=(n_docs,))
    mm_rnk = np.memmap(pasta_split / arq_rank, dtype=np.float32, mode="w+", shape=(n_docs,))
    mm_flg = np.memmap(pasta_split / arq_flags, dtype=np.uint8, mode="w+", shape=(n_docs, 4))

    mm_bin[:] = pad_id

    docs_jsonl_path = pasta_split / f"{bucket_nome}.docs.jsonl"
    docs_fh = docs_jsonl_path.open("w", encoding="utf-8") if guardar_docs_jsonl else None

    tokens_uteis = 0
    truncados = 0
    cnt_classes: Counter[str] = Counter()
    regs_gravados: list[dict[str, Any]] = []

    try:
        idx_out = 0
        for ini in range(0, n_docs, batch_tok):
            lote = textos_e_regs[ini : ini + batch_tok]
            textos = [x[0] for x in lote]
            encs = tokenizer(textos, add_special_tokens=False, truncation=False)["input_ids"]

            for ids_brutos, (_txt, reg) in zip(encs, lote):
                ids_win, trunc = aplicar_cabeca_cauda(
                    ids_brutos=ids_brutos,
                    cls_id=cls_id,
                    sep_id=sep_id,
                    max_length=max_length,
                    proporcao_cabeca=proporcao_cabeca,
                )
                comp = len(ids_win)
                mm_bin[idx_out, :comp] = np.asarray(ids_win, dtype=np.int32)
                mm_len[idx_out] = comp
                mm_lbl[idx_out] = int(reg["label_id"])
                mm_ppl[idx_out] = float(reg["ppl"])
                mm_rnk[idx_out] = float(reg["rank_ppl"])
                mm_flg[idx_out] = np.asarray(
                    [
                        int(reg["origem_cod"]),
                        int(reg["eh_57"]),
                        int(reg["md5_inedito"]),
                        1 if trunc else 0,
                    ],
                    dtype=np.uint8,
                )
                tokens_uteis += comp
                if trunc:
                    truncados += 1
                cnt_classes[reg["label"]] += 1
                regs_gravados.append(reg)
                if docs_fh is not None:
                    docs_fh.write(
                        json.dumps(
                            {
                                "idx_local": idx_out,
                                "nome_do_arquivo": reg["nome_do_arquivo"],
                                "processo_id": reg["processo_id"],
                                "md5": reg["md5"],
                                "tipo_documento_pje": reg["tipo_documento_pje"],
                                "label": reg["label"],
                                "label_id": reg["label_id"],
                                "ppl": reg["ppl"],
                                "rank_ppl": reg["rank_ppl"],
                                "md5_inedito": bool(reg["md5_inedito"]),
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
                idx_out += 1
    finally:
        if docs_fh is not None:
            docs_fh.close()

    for mm in (mm_bin, mm_len, mm_lbl, mm_ppl, mm_rnk, mm_flg):
        mm.flush()
    del mm_bin, mm_len, mm_lbl, mm_ppl, mm_rnk, mm_flg

    bytes_bin = (pasta_split / arq_bin).stat().st_size
    bytes_len = (pasta_split / arq_len).stat().st_size
    bytes_lbl = (pasta_split / arq_labels).stat().st_size
    bytes_ppl = (pasta_split / arq_ppl).stat().st_size
    bytes_rnk = (pasta_split / arq_rank).stat().st_size
    bytes_flg = (pasta_split / arq_flags).stat().st_size
    integridade_ok = (
        bytes_bin == n_docs * max_length * 4
        and bytes_len == n_docs * 4
        and bytes_lbl == n_docs * 4
        and bytes_ppl == n_docs * 4
        and bytes_rnk == n_docs * 4
        and bytes_flg == n_docs * 4
    )

    ppls_pos = [float(r["ppl"]) for r in regs_gravados if float(r["ppl"]) > 0.0]
    meta = {
        "nome_bucket": bucket_nome,
        "n_docs": n_docs,
        "n_classes": len(cnt_classes),
        "max_length": max_length,
        "proporcao_cabeca": proporcao_cabeca,
        "tokens_uteis_totais": tokens_uteis,
        "taxa_preenchimento_media": round(tokens_uteis / max(1, n_docs * max_length), 4),
        "pct_truncados_cabeca_cauda": round(100.0 * truncados / n_docs, 2),
        "pct_md5_inedito": round(100.0 * sum(r["md5_inedito"] for r in regs_gravados) / n_docs, 2),
        "ppl_mediana": round(float(np.median(ppls_pos)), 4) if ppls_pos else None,
        "arquivo_bin": arq_bin,
        "arquivo_len": arq_len,
        "arquivo_labels": arq_labels,
        "arquivo_ppl": arq_ppl,
        "arquivo_rank_ppl": arq_rank,
        "arquivo_flags": arq_flags,
        "arquivo_docs_jsonl": docs_jsonl_path.name if guardar_docs_jsonl else None,
        "bytes_bin": bytes_bin,
        "integridade_bytes_ok": integridade_ok,
        "contagem_classes": dict(cnt_classes.most_common()),
    }
    gravar_json_atomico(pasta_split / f"{bucket_nome}.meta.json", meta)
    return meta, regs_gravados, faltantes, vazios


def gerar_buckets_cls(
    *,
    modelo_nome: str,
    modelo_dir: Path,
    tokenizador_dir: Path,
    splits_dir: Path,
    perfil_dir: Path,
    origem_jsons: Path,
    saida_dir: Path,
    max_length: int,
    proporcao_cabeca: float,
    num_buckets: int,
    epocas_schedules: int,
    seed: int,
    limite_train: int,
    limite_val: int,
    limite_test: int,
    calcular_sha256: bool,
    tokenizer_injetado: Any = None,
) -> dict[str, Any]:
    t0 = time.monotonic()
    if not origem_jsons.is_dir():
        raise FileNotFoundError(f"Diretório de JSONs não encontrado: {origem_jsons}")

    if tokenizer_injetado is not None:
        tokenizer = tokenizer_injetado
    else:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(
            tokenizador_dir, use_fast=True, do_lower_case=False, local_files_only=True
        )

    especiais = {
        "pad_id": int(tokenizer.pad_token_id),
        "cls_id": int(tokenizer.cls_token_id),
        "sep_id": int(tokenizer.sep_token_id),
        "vocab_size": int(len(tokenizer)),
    }

    splits_regs, label_map_info, caps_por_classe = preparar_registros_splits(
        splits_dir=splits_dir,
        perfil_dir=perfil_dir,
        limite_train=limite_train,
        limite_val=limite_val,
        limite_test=limite_test,
        seed=seed,
    )

    saida_dir.mkdir(parents=True, exist_ok=True)
    gravar_json_atomico(saida_dir / "label_map.json", label_map_info)

    config_splits = [
        ("treino", "buckets_treino", "bucket", num_buckets, False),
        ("validacao", "buckets_validacao", "bucket_val", 1, True),
        ("teste", "buckets_teste", "bucket_test", 1, True),
    ]

    metas_splits: dict[str, list[dict[str, Any]]] = {}
    totais_splits: dict[str, Any] = {}
    treino_gravados_ordenados: list[dict[str, Any]] = []

    for chave_split, subpasta, prefixo, nb, guardar_docs in config_splits:
        pasta_split = saida_dir / subpasta
        if pasta_split.exists():
            shutil.rmtree(pasta_split)
        grupos = particionar_buckets_estratificados(splits_regs[chave_split], nb)
        metas: list[dict[str, Any]] = []
        falt_tot = 0
        vaz_tot = 0
        for idx_b, grp in enumerate(grupos):
            nome_b = f"{prefixo}_{idx_b:03d}"
            meta_b, gravados_b, falt, vaz = _gravar_bucket_cls(
                bucket_regs=grp,
                bucket_nome=nome_b,
                pasta_split=pasta_split,
                origem_jsons=origem_jsons,
                tokenizer=tokenizer,
                especiais=especiais,
                max_length=max_length,
                proporcao_cabeca=proporcao_cabeca,
                guardar_docs_jsonl=guardar_docs,
            )
            metas.append(meta_b)
            falt_tot += falt
            vaz_tot += vaz
            if chave_split == "treino":
                treino_gravados_ordenados.extend(gravados_b)
            print(
                f"[cls_buckets:{modelo_nome}:{subpasta}] {nome_b} | docs={meta_b['n_docs']:,} "
                f"| preench={meta_b['taxa_preenchimento_media']:.2%} | trunc={meta_b['pct_truncados_cabeca_cauda']:.1f}%",
                flush=True,
            )
        metas_splits[subpasta] = metas
        totais_splits[chave_split] = {
            "n_docs": sum(m["n_docs"] for m in metas),
            "n_buckets": len(metas),
            "tokens_uteis_totais": sum(m["tokens_uteis_totais"] for m in metas),
            "docs_faltantes": falt_tot,
            "docs_sem_corpo": vaz_tot,
            "integridade_bytes_ok": all(m["integridade_bytes_ok"] for m in metas),
        }

    # Gerar os 4 schedules virtuais alinhados à concatenação de buckets_treino/
    n_tr = len(treino_gravados_ordenados)
    lbls_arr = np.array([int(r["label_id"]) for r in treino_gravados_ordenados], dtype=np.int32)
    ppls_arr = np.array([float(r["ppl"]) for r in treino_gravados_ordenados], dtype=np.float32)
    rnks_arr = np.array([float(r["rank_ppl"]) for r in treino_gravados_ordenados], dtype=np.float32)
    orig_arr = np.array([int(r["origem_cod"]) for r in treino_gravados_ordenados], dtype=np.uint8)
    md5s_lst = [str(r["md5"]) for r in treino_gravados_ordenados]

    relatorio_sched = gerar_todos_schedules(
        pasta_saida=saida_dir,
        labels=lbls_arr,
        ppls=ppls_arr,
        ranks=rnks_arr,
        origens=orig_arr,
        md5s=md5s_lst,
        caps_por_classe=caps_por_classe,
        n_epocas=epocas_schedules,
        seed=seed,
    )

    entradas_info: dict[str, Any] = {
        "splits_dir": str(splits_dir),
        "perfil_dir": str(perfil_dir),
        "origem_jsons": str(origem_jsons),
    }
    if calcular_sha256:
        entradas_info["docs_treino_sha256"] = sha256_arquivo(perfil_dir / "docs_treino_com_complexidade.jsonl")
        entradas_info["val_60_sha256"] = sha256_arquivo(splits_dir / "val_60.jsonl")
        entradas_info["teste_60_sha256"] = sha256_arquivo(splits_dir / "teste_60.jsonl")

    manifesto = {
        "criado_em": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "duracao_segundos": round(time.monotonic() - t0, 2),
        "arquitetura": "bert_cls_tipo_fino",
        "eh_mlm": False,
        "fase": "finetune_classificacao_tipo_fino",
        "packing": "cabeca_cauda_doc_unico",
        "modelo_preset": modelo_nome,
        "modelo_referencia": str(modelo_dir),
        "tokenizador": {
            "referencia": str(tokenizador_dir),
            **especiais,
            "dtype_binario": "int32",
        },
        "receita": {
            "secao_entrada": "secoes.corpo",
            "max_length": max_length,
            "proporcao_cabeca": proporcao_cabeca,
            "num_buckets_treino": num_buckets,
            "epocas_schedules": epocas_schedules,
            "estrategias_schedule": list(ESTRATEGIAS_SCHEDULE),
            "seed": seed,
            "limite_train": limite_train,
            "limite_val": limite_val,
            "limite_test": limite_test,
        },
        "entradas": entradas_info,
        "totais": totais_splits,
        "buckets_treino": metas_splits["buckets_treino"],
        "buckets_validacao": metas_splits["buckets_validacao"],
        "buckets_teste": metas_splits["buckets_teste"],
        "schedules_resumo": {
            est: {
                ep_k: {"n_docs": ep_v["n_docs"], "classes": ep_v["classes_cobertas_total"]}
                for ep_k, ep_v in ep_map.items()
            }
            for est, ep_map in relatorio_sched["estrategias"].items()
        },
    }
    gravar_json_atomico(saida_dir / "receita_manifesto.json", manifesto)

    # Round-trip rápido de verificação com CorpusBucketsCls
    corpus_tr = CorpusBucketsCls(saida_dir, "treino")
    assert len(corpus_tr) == n_tr
    for idx_check in (0, min(n_tr - 1, 1), n_tr - 1):
        am = corpus_tr[idx_check]
        assert int(am["input_ids"].shape[0]) == am["length"]
        assert int(am["input_ids"][0]) == especiais["cls_id"]
        assert int(am["input_ids"][-1]) == especiais["sep_id"]

    return manifesto


def executar_conferir(args: argparse.Namespace) -> None:
    alvos = resolver_alvos_modelo(args.modelo, args.deposito)
    l2id_60 = json.loads((args.splits_dir / "label2id_60.json").read_text(encoding="utf-8"))
    perfil_meta = json.loads((args.perfil_dir / "perfil_etiquetas_finetuning.json").read_text(encoding="utf-8"))["_metadados"]

    n_tr = perfil_meta["n_docs_treino"]
    n_va = perfil_meta["n_docs_val"]
    n_te = perfil_meta["n_docs_teste"]

    planos = []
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
                "n_labels_60": l2id_60["num_labels"],
                "ppl_cobertura_global_pct": perfil_meta["ppl_cobertura_global_pct"],
                "ppl_disponivel_md5s": perfil_meta["ppl_disponivel_md5s"],
                "train_docs_efetivos": min(n_tr, args.limite_train) if args.limite_train > 0 else n_tr,
                "val_docs_efetivos": min(n_va, args.limite_val) if args.limite_val > 0 else n_va,
                "test_docs_efetivos": min(n_te, args.limite_test) if args.limite_test > 0 else n_te,
                "max_length": args.max_length,
                "proporcao_cabeca": args.proporcao_cabeca,
                "num_buckets": args.num_buckets,
                "epocas_schedules": args.epocas_schedules,
                "estrategias_schedule": list(ESTRATEGIAS_SCHEDULE),
                "saida_buckets": str(destino),
            }
        )
    print(json.dumps({"planos": planos}, ensure_ascii=False, indent=2))


def construir_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Gera buckets binários np.memmap + schedules virtuais para classificação (taxonomia_v1)."
    )
    p.add_argument(
        "--modelo",
        default="stjiris",
        help="stjiris | bertimbau_large | todos | <caminho_modelo>",
    )
    p.add_argument("--tokenizador", type=Path, default=None)
    p.add_argument("--origem", type=Path, default=None, help="Padrão: $TCC_ACERVO/json_deduplicado")
    p.add_argument(
        "--deposito",
        type=Path,
        default=None,
        help="Raiz TCC_DEPOSITO. Splits, perfil e checkpoints ficam em <fase>/<experimento>/.",
    )
    p.add_argument("--splits-dir", type=Path, default=None)
    p.add_argument("--perfil-dir", type=Path, default=None)
    p.add_argument("--saida", type=Path, default=None, help="Padrão: $TCC_DEPOSITO/<fase>/<experimento>/cls_buckets")
    p.add_argument("--sem-subpasta-modelo", action="store_true")
    p.add_argument("--max-length", type=int, default=512)
    p.add_argument("--proporcao-cabeca", type=float, default=0.50)
    p.add_argument("--num-buckets", type=int, default=8)
    p.add_argument("--epocas-schedules", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--limite-train", type=int, default=0)
    p.add_argument("--limite-val", type=int, default=0)
    p.add_argument("--limite-test", type=int, default=0)
    p.add_argument("--sem-sha256", action="store_true")
    p.add_argument("--conferir", action="store_true")
    p.add_argument("--confirmar", action="store_true")
    p.add_argument("--permitir-demiurgo", action="store_true")
    return p


def _preencher_caminhos(args: argparse.Namespace) -> None:
    acervo, deposito_workspace, raiz_deposito = _hosts()
    if args.origem is None:
        args.origem = acervo("json_deduplicado")
    if args.deposito is None:
        args.deposito = raiz_deposito()
    if args.splits_dir is None:
        args.splits_dir = (
            args.deposito
            / "m5_classificacao"
            / "preparacao"
            / "template_250000"
            / "agressivo"
            / "taxonomia_v1"
            / "splits"
        )
    if args.perfil_dir is None:
        args.perfil_dir = args.deposito / "m5_classificacao" / "tipo_fino" / "perfil_etiquetas"
    if args.saida is None:
        args.saida = deposito_workspace(Path(__file__), "cls_buckets")


def main() -> int:
    args = construir_parser().parse_args()
    _preencher_caminhos(args)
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
        return 0

    alvos = resolver_alvos_modelo(args.modelo, args.deposito)
    corridas = []
    for nome, mod_dir in alvos:
        tok_dir = args.tokenizador.resolve() if args.tokenizador is not None else mod_dir.resolve()
        destino = saida_base if args.sem_subpasta_modelo else (saida_base / nome)
        man = gerar_buckets_cls(
            modelo_nome=nome,
            modelo_dir=mod_dir.resolve(),
            tokenizador_dir=tok_dir,
            splits_dir=args.splits_dir.resolve(),
            perfil_dir=args.perfil_dir.resolve(),
            origem_jsons=args.origem.resolve(),
            saida_dir=destino,
            max_length=args.max_length,
            proporcao_cabeca=args.proporcao_cabeca,
            num_buckets=args.num_buckets,
            epocas_schedules=args.epocas_schedules,
            seed=args.seed,
            limite_train=args.limite_train,
            limite_val=args.limite_val,
            limite_test=args.limite_test,
            calcular_sha256=not args.sem_sha256,
        )
        corridas.append(
            {
                "modelo": nome,
                "saida": str(destino),
                "vocab_size": man["tokenizador"]["vocab_size"],
                "totais": man["totais"],
                "duracao_segundos": man["duracao_segundos"],
            }
        )
    print(json.dumps({"corridas": corridas}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
