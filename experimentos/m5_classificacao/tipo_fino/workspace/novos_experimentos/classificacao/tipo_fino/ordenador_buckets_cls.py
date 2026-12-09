#!/usr/bin/env python3
"""Leitor memmap e ordenador de buckets por época para classificação (`taxonomia_v1`).

Módulo 100% autocontido (depende apenas de stdlib + NumPy; PyTorch só é importado
sob demanda dentro de `CollatorDinamicoCls.__call__`).

Combina dois níveis de ordenação:
  - Nível macro (pedagógico): carrega `schedules/<estrategia>/epoca_<E>.npy`;
  - Nível micro (hardware): *Mega-Batch Length Bucketing* — ordena por comprimento
    dentro de janelas locais (`mega_batch_mult * batch_size`), monta mini-lotes com
    padding mínimo múltiplo de 8 e embaralha a ordem dos mini-lotes na janela.
"""

from __future__ import annotations

import json
import math
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np


class _BucketCls:
    """Um shard `bucket_NNN` aberto sob demanda via np.memmap."""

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
        self._docs_jsonl = (
            str(self.pasta / self.meta["arquivo_docs_jsonl"])
            if self.meta.get("arquivo_docs_jsonl")
            else None
        )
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
    """Dataset indexado sobre `buckets_{treino,validacao,teste}/` via np.memmap."""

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
                item = self.buckets[mid].item(indice - off)
                item["indice"] = int(indice)
                return item
        raise IndexError(indice)

    def obter_arrays_leves(self) -> dict[str, np.ndarray]:
        """Lê `len`, `labels`, `ppl`, `rank_ppl`, `flags` sem carregar `.bin`."""
        lens, lbls, ppls, rnks, flgs = [], [], [], [], []
        for bkt in self.buckets:
            bkt._abrir()
            lens.append(np.array(bkt._mm_len, dtype=np.int32, copy=True))
            lbls.append(np.array(bkt._mm_labels, dtype=np.int32, copy=True))
            ppls.append(np.array(bkt._mm_ppl, dtype=np.float32, copy=True))
            rnks.append(np.array(bkt._mm_rank, dtype=np.float32, copy=True))
            flgs.append(np.array(bkt._mm_flags, dtype=np.uint8, copy=True))
        return {
            "lengths": np.concatenate(lens) if lens else np.zeros((0,), dtype=np.int32),
            "labels": np.concatenate(lbls) if lbls else np.zeros((0,), dtype=np.int32),
            "ppls": np.concatenate(ppls) if ppls else np.zeros((0,), dtype=np.float32),
            "ranks": np.concatenate(rnks) if rnks else np.zeros((0,), dtype=np.float32),
            "flags": np.vstack(flgs) if flgs else np.zeros((0, 4), dtype=np.uint8),
        }

    def carregar_docs_meta(self) -> list[dict[str, Any]]:
        """Carrega `*.docs.jsonl` (presente em val/teste) alinhado ao índice global."""
        out: list[dict[str, Any]] = []
        for bkt in self.buckets:
            if not bkt._docs_jsonl or not Path(bkt._docs_jsonl).is_file():
                continue
            with Path(bkt._docs_jsonl).open("r", encoding="utf-8") as fh:
                for ln in fh:
                    s = ln.strip()
                    if s:
                        out.append(json.loads(s))
        return out


def carregar_label_map(buckets_dir: Path) -> dict[str, Any]:
    arq = Path(buckets_dir) / "label_map.json"
    if not arq.is_file():
        raise FileNotFoundError(f"label_map.json não encontrado em {buckets_dir}")
    return json.loads(arq.read_text(encoding="utf-8"))


def carregar_schedule(buckets_dir: Path, estrategia: str, epoca_1_idx: int) -> np.ndarray:
    pasta = Path(buckets_dir) / "schedules" / estrategia
    arq = pasta / f"epoca_{epoca_1_idx}.npy"
    if not arq.is_file():
        disponiveis = sorted(pasta.glob("epoca_*.npy"))
        if not disponiveis:
            raise FileNotFoundError(f"Nenhum schedule encontrado em {pasta}")
        arq = disponiveis[-1]
    return np.load(arq)


def subamostrar_estratificado_preservando_ordem(
    indices: np.ndarray,
    labels: np.ndarray,
    limite: int,
    seed: int,
) -> np.ndarray:
    """Seleciona `limite` itens estratificados por classe preservando a ordem do schedule."""
    n = int(len(indices))
    if limite <= 0 or limite >= n:
        return indices

    por_classe: dict[int, list[int]] = defaultdict(list)
    for pos, g_idx in enumerate(indices.tolist()):
        por_classe[int(labels[g_idx])].append(pos)

    rng = random.Random(seed)
    quotas: dict[int, int] = {}
    restos: list[tuple[float, int]] = []
    soma = 0
    for c, posicoes in sorted(por_classe.items()):
        q_float = (len(posicoes) / n) * limite
        q_int = min(len(posicoes), max(1 if limite >= len(por_classe) else 0, int(math.floor(q_float))))
        quotas[c] = q_int
        soma += q_int
        restos.append((q_float - int(math.floor(q_float)), c))

    while soma < limite:
        restos.sort(key=lambda x: (-x[0], x[1]))
        prog = False
        for _frac, c in restos:
            if soma >= limite:
                break
            if quotas[c] < len(por_classe[c]):
                quotas[c] += 1
                soma += 1
                prog = True
        if not prog:
            break

    while soma > limite:
        maior_c = max((c for c, q in quotas.items() if q > 1), key=lambda c: quotas[c])
        quotas[maior_c] -= 1
        soma -= 1

    posicoes_escolhidas: list[int] = []
    for c, q in quotas.items():
        if q <= 0:
            continue
        posicoes = por_classe[c]
        if q >= len(posicoes):
            posicoes_escolhidas.extend(posicoes)
        else:
            # Amostragem estratificada ao longo da própria classe para preservar a rampa easy->hard
            escolhidos = [posicoes[int(math.floor((k + rng.random() * 0.8) * len(posicoes) / q))] for k in range(q)]
            # Garantir unicidade caso arredondamento colida
            vistos = set()
            unicos = []
            for p in escolhidos:
                if p not in vistos:
                    vistos.add(p)
                    unicos.append(p)
            if len(unicos) < q:
                sobras = [p for p in posicoes if p not in vistos]
                rng.shuffle(sobras)
                unicos.extend(sobras[: q - len(unicos)])
            posicoes_escolhidas.extend(unicos)

    posicoes_escolhidas.sort()
    return indices[np.asarray(posicoes_escolhidas, dtype=np.int64)]


def _simular_padding_lotes(
    lotes: list[list[int]],
    lengths: np.ndarray,
    pad_multiplo: int = 8,
    max_length: int = 512,
) -> tuple[int, int]:
    uteis = 0
    pad = 0
    for lote in lotes:
        if not lote:
            continue
        comp = [int(lengths[i]) for i in lote]
        m = max(comp)
        m_align = min(max_length, int(math.ceil(m / pad_multiplo) * pad_multiplo))
        u = sum(comp)
        uteis += u
        pad += (m_align * len(lote)) - u
    return uteis, pad


class BatchSamplerOrdenadoPorEpoca:
    """Gera mini-lotes ordenados por época combinando `schedule/*.npy` + *Mega-Batch Length Bucketing*."""

    def __init__(
        self,
        *,
        corpus: CorpusBucketsCls,
        buckets_dir: Path,
        estrategia: str,
        batch_size: int,
        visao: int = 60,
        limite_docs: int = 0,
        mega_batch_mult: int = 64,
        pad_multiplo: int = 8,
        seed: int = 42,
        drop_last: bool = False,
    ) -> None:
        self.corpus = corpus
        self.buckets_dir = Path(buckets_dir)
        self.estrategia = estrategia
        self.batch_size = max(1, int(batch_size))
        self.visao = int(visao)
        self.limite_docs = max(0, int(limite_docs))
        self.mega_batch_mult = max(1, int(mega_batch_mult))
        self.pad_multiplo = max(1, int(pad_multiplo))
        self.seed = int(seed)
        self.drop_last = bool(drop_last)

        leves = corpus.obter_arrays_leves()
        self.lengths = leves["lengths"]
        self.labels = leves["labels"]
        self.ppls = leves["ppls"]
        self.ranks = leves["ranks"]
        self.flags = leves["flags"]
        self.max_length = int(corpus.manifesto["receita"]["max_length"])

        self.epoca_atual = 1
        self.lotes: list[list[int]] = []
        self.indices_epoca_atual: np.ndarray = np.zeros((0,), dtype=np.int32)
        self.estatisticas_ultima_epoca: dict[str, Any] = {}
        self.definir_epoca(1)

    def definir_epoca(self, epoca_1_idx: int) -> dict[str, Any]:
        self.epoca_atual = max(1, int(epoca_1_idx))
        ordem = carregar_schedule(self.buckets_dir, self.estrategia, self.epoca_atual)

        if self.visao == 57:
            mask_57 = self.flags[ordem, 1] == 1
            ordem = ordem[mask_57]

        if self.limite_docs > 0 and len(ordem) > self.limite_docs:
            ordem = subamostrar_estratificado_preservando_ordem(
                ordem,
                self.labels,
                self.limite_docs,
                seed=self.seed + self.epoca_atual * 97,
            )

        self.indices_epoca_atual = ordem
        n = int(len(ordem))
        if n == 0:
            self.lotes = []
            self.estatisticas_ultima_epoca = {"n_docs": 0, "n_lotes": 0}
            return self.estatisticas_ultima_epoca

        # Base sem ordenação micro (apenas fatiando ordem direta em mini-lotes)
        lotes_sem_ord = [
            ordem[i : i + self.batch_size].tolist()
            for i in range(0, n, self.batch_size)
            if not self.drop_last or (i + self.batch_size) <= n
        ]
        uteis_base, pad_sem = _simular_padding_lotes(
            lotes_sem_ord, self.lengths, self.pad_multiplo, self.max_length
        )

        # Ordenação micro: mega-batches ordenados por comprimento e embaralhados localmente
        rng = random.Random(self.seed + self.epoca_atual * 1009)
        tam_mega = max(self.batch_size, self.mega_batch_mult * self.batch_size)
        lotes_finais: list[list[int]] = []

        for ini in range(0, n, tam_mega):
            bloco = ordem[ini : ini + tam_mega].tolist()
            bloco.sort(key=lambda idx: int(self.lengths[idx]))
            mini_lotes = [
                bloco[j : j + self.batch_size]
                for j in range(0, len(bloco), self.batch_size)
                if not self.drop_last or (j + self.batch_size) <= len(bloco)
            ]
            rng.shuffle(mini_lotes)
            lotes_finais.extend(mini_lotes)

        self.lotes = lotes_finais
        uteis_ord, pad_ord = _simular_padding_lotes(
            self.lotes, self.lengths, self.pad_multiplo, self.max_length
        )
        tot_ord = max(1, uteis_ord + pad_ord)
        econ_pct = 100.0 * (pad_sem - pad_ord) / max(1, pad_sem)

        self.estatisticas_ultima_epoca = {
            "epoca": self.epoca_atual,
            "estrategia": self.estrategia,
            "visao": self.visao,
            "n_docs": sum(len(b) for b in self.lotes),
            "n_lotes": len(self.lotes),
            "tokens_uteis": uteis_ord,
            "tokens_pad_sem_ordenacao": pad_sem,
            "tokens_pad_ordenado": pad_ord,
            "economia_padding_pct": round(econ_pct, 2),
            "preenchimento_medio_lote_pct": round(100.0 * uteis_ord / tot_ord, 2),
        }
        return self.estatisticas_ultima_epoca

    def __iter__(self):
        return iter(self.lotes)

    def __len__(self) -> int:
        return len(self.lotes)


class BatchSamplerEvalCls:
    """Sampler determinístico agrupado por comprimento para validação/teste rápidos."""

    def __init__(
        self,
        *,
        corpus: CorpusBucketsCls,
        batch_size: int,
        visao: int = 60,
        limite_docs: int = 0,
        seed: int = 42,
    ) -> None:
        self.batch_size = max(1, int(batch_size))
        leves = corpus.obter_arrays_leves()
        lengths = leves["lengths"]
        labels = leves["labels"]
        flags = leves["flags"]

        indices = np.arange(len(lengths), dtype=np.int32)
        if visao == 57:
            indices = indices[flags[:, 1] == 1]
        if limite_docs > 0 and len(indices) > limite_docs:
            indices = subamostrar_estratificado_preservando_ordem(indices, labels, limite_docs, seed)

        self.indices_selecionados = indices
        ordenados = sorted(indices.tolist(), key=lambda idx: int(lengths[idx]))
        self.lotes = [ordenados[i : i + self.batch_size] for i in range(0, len(ordenados), self.batch_size)]

    def __iter__(self):
        return iter(self.lotes)

    def __len__(self) -> int:
        return len(self.lotes)


class CollatorDinamicoCls:
    """Aplica padding dinâmico até múltiplo de 8 e monta tensores para classificação."""

    def __init__(
        self,
        *,
        pad_token_id: int = 0,
        max_length: int = 512,
        pad_multiplo: int = 8,
        unk_token_id: int | None = None,
        peso_curriculo: float = 0.0,
    ) -> None:
        self.pad_token_id = int(pad_token_id)
        self.max_length = int(max_length)
        self.pad_multiplo = max(1, int(pad_multiplo))
        self.unk_token_id = int(unk_token_id) if unk_token_id is not None else None
        self.peso_curriculo = float(peso_curriculo)

    def __call__(self, lote: list[dict[str, Any]]) -> dict[str, Any]:
        import torch

        max_comp = max(int(item["length"]) for item in lote)
        comp_alvo = min(
            self.max_length,
            max(self.pad_multiplo, int(math.ceil(max_comp / self.pad_multiplo) * self.pad_multiplo)),
        )
        bs = len(lote)
        ids = np.full((bs, comp_alvo), self.pad_token_id, dtype=np.int64)
        mask = np.zeros((bs, comp_alvo), dtype=np.int64)
        labels = np.empty((bs,), dtype=np.int64)
        ppls = np.empty((bs,), dtype=np.float32)
        ranks = np.empty((bs,), dtype=np.float32)
        flags = np.empty((bs, 4), dtype=np.uint8)
        lengths = np.empty((bs,), dtype=np.int32)
        indices = np.empty((bs,), dtype=np.int64)

        unk_count = 0
        uteis_count = 0
        for row_i, item in enumerate(lote):
            c = min(int(item["length"]), comp_alvo)
            arr = item["input_ids"][:c]
            ids[row_i, :c] = arr
            mask[row_i, :c] = 1
            labels[row_i] = int(item["label"])
            ppls[row_i] = float(item["ppl"])
            ranks[row_i] = float(item["rank_ppl"])
            flags[row_i] = item["flags"]
            lengths[row_i] = c
            indices[row_i] = int(item.get("indice", row_i))
            uteis_count += c
            if self.unk_token_id is not None:
                unk_count += int(np.count_nonzero(arr == self.unk_token_id))

        return {
            "input_ids": torch.from_numpy(ids),
            "attention_mask": torch.from_numpy(mask),
            "labels": torch.from_numpy(labels),
            "ppl": ppls,
            "rank_ppl": ranks,
            "flags": flags,
            "lengths": lengths,
            "indices": indices,
            "subtokens_uteis": uteis_count,
            "subtokens_unk": unk_count,
        }
