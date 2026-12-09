#!/usr/bin/env python3
"""Treino (Full FT / LoRA), smoke test e avaliacao de segmentacao estrutural (3 estados).

Pipeline portavel e autocontido: pode ser copiado para `/workspace` em servidor GPU
alugado junto apenas com a pasta do modelo (`modelo_stj`, `modelo_bert` ou
`modelo_stj_desotimizado`) e a pasta dos buckets (`buckets_cnj20/<modelo>`), sem
depender do restante do repositorio TCC.

Arquitetura:
  - Padrao (`3 estados`): `AutoModelForTokenClassification` (`num_labels=3`:
    `CABECALHO=0, CORPO=1, ASSINATURA=2`), perda `CrossEntropyLoss(ignore_index=-100)`
    no treino e **Viterbi Monotonico (0 -> 1 -> 2)** na inferencia com reconciliacao
    triangular de janelas (`stride=64`) devolvendo offsets exatos em caracteres.
  - Ablacao opcional (`--usar-label-shift`): adiciona cabeca linear binaria auxiliar
    de deteccao de fronteira (Malik et al., NLLP/EMNLP 2022) somando `lambda_shift * BCE`
    na perda e `peso_shift_viterbi` nos arcos `0->1` e `1->2` do Viterbi Monotonico.

Exemplos em `/workspace` (servidor GPU alugado):
  # 1. Conferir modelo e buckets sem GPU
  python3 /workspace/finetune/05_treinar_avaliar_segmentacao.py --conferir \\
    --modelo /workspace/modelos/modelo_stj \\
    --buckets /workspace/buckets_cnj20/stjiris \\
    --saida /workspace/saidas/seg_stjiris

  # 2. Smoke test rapido (15k docs treino / 3k val, 1 epoca)
  python3 /workspace/finetune/05_treinar_avaliar_segmentacao.py --smoke --avaliar-teste \\
    --modelo /workspace/modelos/modelo_stj \\
    --buckets /workspace/buckets_cnj20/stjiris \\
    --saida /workspace/saidas/seg_smoke_stjiris

  # 3. Treino oficial completo + avaliacao cega no test
  python3 /workspace/finetune/05_treinar_avaliar_segmentacao.py \\
    --treinar --confirmar --avaliar-teste \\
    --modelo /workspace/modelos/modelo_stj \\
    --buckets /workspace/buckets_cnj20/stjiris \\
    --saida /workspace/saidas/seg_full_stjiris \\
    --epocas 3 --batch 16 --accum 2 --batch-eval 64 --workers 6 \\
    --sem-gradient-checkpointing

  # 4. Ablacao com cabeca auxiliar Label Shift (Malik et al., 2022)
  python3 /workspace/finetune/05_treinar_avaliar_segmentacao.py \\
    --treinar --confirmar --avaliar-teste --usar-label-shift \\
    --modelo /workspace/modelos/modelo_stj \\
    --buckets /workspace/buckets_cnj20/stjiris \\
    --saida /workspace/saidas/seg_shift_stjiris \\
    --epocas 3 --batch 16 --accum 2 --batch-eval 64 --workers 6 \\
    --sem-gradient-checkpointing
"""

from __future__ import annotations

import argparse
import bisect
import gc
import json
import math
import multiprocessing as mp
import os
import random
import socket
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

_PASTA_ATUAL = Path(__file__).resolve().parent
if str(_PASTA_ATUAL) not in sys.path:
    sys.path.insert(0, str(_PASTA_ATUAL))

from telemetria_segmentacao import (  # noqa: E402
    ESTADOS_SEGMENTACAO,
    AcumuladorTelemetriaSegmentacao,
    calcular_tamanho_pasta_mb,
    coletar_perfil_ambiente,
    contar_parametros,
    contar_violacoes_monotonicas,
    ler_vram_mb,
    metricas_segmentacao_documentos,
    reconciliar_janelas_segmentacao,
    resumir_latencias_ms,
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


LABELS_PADRAO = list(ESTADOS_SEGMENTACAO)
LABEL2ID_PADRAO = {lbl: idx for idx, lbl in enumerate(LABELS_PADRAO)}


# ---------------------------------------------------------------------------
# Utilitarios atomicos e seguranca
# ---------------------------------------------------------------------------

def _sanitizar_json(obj: Any) -> Any:
    if isinstance(obj, float):
        return None if (math.isnan(obj) or math.isinf(obj)) else obj
    if isinstance(obj, np.floating):
        val = float(obj)
        return None if (math.isnan(val) or math.isinf(val)) else val
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.ndarray):
        return [_sanitizar_json(v) for v in obj.tolist()]
    if isinstance(obj, dict):
        return {str(k): _sanitizar_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitizar_json(v) for v in obj]
    return obj


def gravar_json_atomico(caminho: Path, payload: Any) -> None:
    caminho.parent.mkdir(parents=True, exist_ok=True)
    limpo = _sanitizar_json(payload)
    tmp = caminho.with_name(f".{caminho.name}.{os.getpid()}.tmp")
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
                f"ERRO: saida proibida ({saida}). Nunca grave em dados_experimentos/, /datasets ou /volume/sdb2."
            )
    if modo != "conferir" and em_demiurgo() and not permitir_demiurgo:
        raise SystemExit(
            "Treino/smoke/avaliacao em GPU rodam no servidor de execucao (ou GPU alugada em /workspace). "
            "No Demiurgo-dev use --conferir (ou passe --permitir-demiurgo explicitamente)."
        )


def configurar_multiprocessamento() -> None:
    if sys.version_info >= (3, 14) and sys.platform.startswith("linux"):
        if mp.get_start_method(allow_none=True) != "fork":
            try:
                mp.set_start_method("fork", force=True)
            except RuntimeError:
                pass


# ---------------------------------------------------------------------------
# Leitura dos buckets `np.memmap` gerados pelo SEG-D02
# ---------------------------------------------------------------------------

class CorpusBucketsSegmentacao:
    """Leitor multi-shard (`bucket_NNN.*`) dos buckets `SEG-D02`."""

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
            arqs = meta.get("arquivos") or {}
            arq_doc = arqs.get("doc_idx") or f"{meta['nome_bucket']}.doc_idx"
            if self.limite_docs > 0:
                mm_doc = np.memmap(self.pasta / arq_doc, dtype=np.int32, mode="r", shape=(nj,))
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
        nome_b = meta["nome_bucket"]
        arqs = meta.get("arquivos") or {}
        shape_2d = (nj, self.max_length)
        handles = {
            "bin": np.memmap(self.pasta / arqs.get("bin", f"{nome_b}.bin"), dtype=np.int32, mode="r", shape=shape_2d),
            "len": np.memmap(self.pasta / arqs.get("len", f"{nome_b}.len"), dtype=np.int32, mode="r", shape=(nj,)),
            "labels": np.memmap(self.pasta / arqs.get("labels", f"{nome_b}.labels"), dtype=np.int16, mode="r", shape=shape_2d),
            "char_starts": np.memmap(self.pasta / arqs.get("char_starts", f"{nome_b}.char_starts"), dtype=np.int32, mode="r", shape=shape_2d),
            "char_ends": np.memmap(self.pasta / arqs.get("char_ends", f"{nome_b}.char_ends"), dtype=np.int32, mode="r", shape=shape_2d),
            "doc_idx": np.memmap(self.pasta / arqs.get("doc_idx", f"{nome_b}.doc_idx"), dtype=np.int32, mode="r", shape=(nj,)),
            "win_idx": np.memmap(self.pasta / arqs.get("win_idx", f"{nome_b}.win_idx"), dtype=np.int16, mode="r", shape=(nj,)),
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
            "char_starts": np.array(sh["char_starts"][pos_real], dtype=np.int32, copy=True),
            "char_ends": np.array(sh["char_ends"][pos_real], dtype=np.int32, copy=True),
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
    """Forma batches dentro de cada bucket e embaralha a ordem dos lotes."""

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


class DatasetJanelasSeg:
    """Dataset map-style picklavel em nivel de modulo."""

    def __init__(self, corpus: CorpusBucketsSegmentacao) -> None:
        self.corpus = corpus

    def __len__(self) -> int:
        return len(self.corpus)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        return self.corpus.item(idx)


def _comprimento_dinamico_lote(itens: list[dict[str, Any]]) -> int:
    max_seq = int(itens[0]["input_ids"].shape[0])
    max_real = max(int(x.get("seq_len") or x["attention_mask"].sum()) for x in itens)
    alinhado = ((max(1, max_real) + 7) // 8) * 8
    return min(max_seq, max(8, alinhado))


def collate_treino_seg(itens: list[dict[str, Any]]) -> dict[str, Any]:
    import torch

    comp = _comprimento_dinamico_lote(itens)
    return {
        "input_ids": torch.tensor(np.stack([x["input_ids"][:comp] for x in itens]), dtype=torch.long),
        "attention_mask": torch.tensor(np.stack([x["attention_mask"][:comp] for x in itens]), dtype=torch.long),
        "labels": torch.tensor(np.stack([x["labels"][:comp] for x in itens]), dtype=torch.long),
    }


def collate_eval_seg(itens: list[dict[str, Any]]) -> dict[str, Any]:
    import torch

    comp = _comprimento_dinamico_lote(itens)
    return {
        "input_ids": torch.tensor(np.stack([x["input_ids"][:comp] for x in itens]), dtype=torch.long),
        "attention_mask": torch.tensor(np.stack([x["attention_mask"][:comp] for x in itens]), dtype=torch.long),
        "labels": np.stack([x["labels"][:comp] for x in itens]).astype(np.int16),
        "char_starts": np.stack([x["char_starts"][:comp] for x in itens]).astype(np.int32),
        "char_ends": np.stack([x["char_ends"][:comp] for x in itens]).astype(np.int32),
        "doc_idx": np.array([x["doc_idx"] for x in itens], dtype=np.int32),
        "win_idx": np.array([x["win_idx"] for x in itens], dtype=np.int32),
    }


# ---------------------------------------------------------------------------
# Modelo (3 estados padrao + cabeca auxiliar Label Shift opcional)
# ---------------------------------------------------------------------------

def _computar_targets_shift(labels: Any) -> Any:
    """Deriva rotulos binarios de fronteira em memoria a partir de `labels` (B, L).

    Retorna tensor float32 (B, L) com:
      1.0 onde token t e valido (>=0), t > 0, token anterior e valido e labels[t] != labels[t-1];
      0.0 nos demais tokens validos;
     -100.0 em tokens especiais/pad.
    """
    import torch

    alvo = torch.full_like(labels, -100.0, dtype=torch.float32)
    valido = labels >= 0
    alvo[valido] = 0.0
    if labels.shape[1] > 1:
        trans = valido[:, 1:] & valido[:, :-1] & (labels[:, 1:] != labels[:, :-1])
        alvo[:, 1:][trans] = 1.0
    return alvo


def _construir_modelo_seg(
    modelo_dir: Path,
    *,
    usar_label_shift: bool,
    lambda_shift: float,
    pos_weight_shift: float,
    modo_treino: str,
    lora_r: int,
    lora_alpha: int,
    lora_dropout: float,
    usar_sdpa: bool,
    gradient_checkpointing: bool,
) -> tuple[Any, dict[str, Any]]:
    import torch
    import torch.nn as nn
    from transformers import AutoConfig, AutoModel, AutoModelForTokenClassification

    cfg_shift_path = modelo_dir / "segmentacao_label_shift.json"
    if cfg_shift_path.is_file() and not usar_label_shift:
        info_cfg = json.loads(cfg_shift_path.read_text(encoding="utf-8"))
        if info_cfg.get("usar_label_shift"):
            usar_label_shift = True
            lambda_shift = float(info_cfg.get("lambda_shift", lambda_shift))
            pos_weight_shift = float(info_cfg.get("pos_weight_shift", pos_weight_shift))

    cfg = AutoConfig.from_pretrained(str(modelo_dir))
    cfg.num_labels = len(LABELS_PADRAO)
    cfg.id2label = {i: lbl for i, lbl in enumerate(LABELS_PADRAO)}
    cfg.label2id = dict(LABEL2ID_PADRAO)
    if usar_sdpa and hasattr(cfg, "_attn_implementation"):
        cfg._attn_implementation = "sdpa"

    if not usar_label_shift:
        try:
            model = AutoModelForTokenClassification.from_pretrained(
                str(modelo_dir),
                config=cfg,
                ignore_mismatched_sizes=True,
                attn_implementation="sdpa" if usar_sdpa else "eager",
            )
        except TypeError:
            model = AutoModelForTokenClassification.from_pretrained(
                str(modelo_dir),
                config=cfg,
                ignore_mismatched_sizes=True,
            )
        if modo_treino == "lora":
            from peft import LoraConfig, TaskType, get_peft_model

            peft_cfg = LoraConfig(
                task_type=TaskType.TOKEN_CLS,
                r=lora_r,
                lora_alpha=lora_alpha,
                lora_dropout=lora_dropout,
                target_modules=["query", "key", "value", "dense"],
            )
            model = get_peft_model(model, peft_cfg)
        if gradient_checkpointing and hasattr(model, "gradient_checkpointing_enable"):
            model.gradient_checkpointing_enable()
        return model, {"usar_label_shift": False, "backbone": str(modelo_dir)}

    class SegmentadorComLabelShift(nn.Module):
        """Encoder + cabeca 3-estados + cabeca auxiliar Label Shift (Malik et al., 2022)."""

        def __init__(self, encoder: Any, hidden_size: int, dropout_prob: float, l_shift: float, pw_shift: float) -> None:
            super().__init__()
            self.encoder = encoder
            self.dropout = nn.Dropout(dropout_prob)
            self.classifier_estados = nn.Linear(hidden_size, len(LABELS_PADRAO))
            self.classifier_shift = nn.Linear(hidden_size, 1)
            self.lambda_shift = float(l_shift)
            self.pos_weight_shift = float(pw_shift)
            self.ce_loss = nn.CrossEntropyLoss(ignore_index=-100)
            self.config = encoder.config

        def forward(self, input_ids=None, attention_mask=None, labels=None, **kwargs):
            out = self.encoder(input_ids=input_ids, attention_mask=attention_mask, **kwargs)
            seq = self.dropout(out.last_hidden_state)
            logits = self.classifier_estados(seq)
            shift_logits = self.classifier_shift(seq).squeeze(-1)
            loss = None
            if labels is not None:
                loss_ce = self.ce_loss(logits.view(-1, len(LABELS_PADRAO)), labels.view(-1))
                alvos_s = _computar_targets_shift(labels)
                mask_s = alvos_s >= 0.0
                if bool(mask_s.any()):
                    pw = torch.tensor(self.pos_weight_shift, device=logits.device, dtype=torch.float32)
                    bce = nn.functional.binary_cross_entropy_with_logits(
                        shift_logits[mask_s].float(),
                        alvos_s[mask_s].float(),
                        pos_weight=pw,
                    )
                    loss = loss_ce + self.lambda_shift * bce
                else:
                    loss = loss_ce
            return {"loss": loss, "logits": logits, "shift_logits": shift_logits}

        def gradient_checkpointing_enable(self, **kw) -> None:
            if hasattr(self.encoder, "gradient_checkpointing_enable"):
                self.encoder.gradient_checkpointing_enable(**kw)

    pasta_enc = (modelo_dir / "encoder") if (modelo_dir / "encoder").is_dir() else modelo_dir
    try:
        encoder = AutoModel.from_pretrained(
            str(pasta_enc),
            add_pooling_layer=False,
            attn_implementation="sdpa" if usar_sdpa else "eager",
        )
    except TypeError:
        encoder = AutoModel.from_pretrained(str(pasta_enc))

    if modo_treino == "lora":
        from peft import LoraConfig, TaskType, get_peft_model

        peft_cfg = LoraConfig(
            task_type=TaskType.FEATURE_EXTRACTION,
            r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            target_modules=["query", "key", "value", "dense"],
        )
        encoder = get_peft_model(encoder, peft_cfg)

    drop_p = float(getattr(cfg, "hidden_dropout_prob", 0.1) or 0.1)
    model = SegmentadorComLabelShift(encoder, int(cfg.hidden_size), drop_p, lambda_shift, pos_weight_shift)

    pesos_cab = modelo_dir / "cabecas_segmentacao.pt"
    if pesos_cab.is_file():
        estado = torch.load(pesos_cab, map_location="cpu")
        model.classifier_estados.load_state_dict(estado["classifier_estados"])
        model.classifier_shift.load_state_dict(estado["classifier_shift"])

    if gradient_checkpointing:
        model.gradient_checkpointing_enable()

    return model, {
        "usar_label_shift": True,
        "lambda_shift": lambda_shift,
        "pos_weight_shift": pos_weight_shift,
    }


def _salvar_checkpoint_seg(model: Any, tokenizer: Any, pasta: Path, usar_label_shift: bool, lambda_shift: float, pos_weight_shift: float) -> None:
    import torch

    pasta.mkdir(parents=True, exist_ok=True)
    if tokenizer is not None:
        tokenizer.save_pretrained(str(pasta))
    if not usar_label_shift:
        model.save_pretrained(str(pasta))
        return
    enc_dir = pasta / "encoder"
    model.encoder.save_pretrained(str(enc_dir))
    model.config.save_pretrained(str(pasta))
    torch.save(
        {
            "classifier_estados": model.classifier_estados.state_dict(),
            "classifier_shift": model.classifier_shift.state_dict(),
        },
        pasta / "cabecas_segmentacao.pt",
    )
    gravar_json_atomico(
        pasta / "segmentacao_label_shift.json",
        {
            "usar_label_shift": True,
            "lambda_shift": lambda_shift,
            "pos_weight_shift": pos_weight_shift,
        },
    )


# ---------------------------------------------------------------------------
# Avaliacao completa por janelas -> Viterbi Monotonico -> offsets + telemetria
# ---------------------------------------------------------------------------

def avaliar_split_segmentacao(
    *,
    model: Any,
    corpus_eval: CorpusBucketsSegmentacao,
    device: Any,
    batch_eval: int,
    workers: int,
    usar_bf16: bool,
    unk_token_id: int | None,
    peso_shift_viterbi: float = 1.0,
    gravar_predicoes_path: Path | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    import torch
    from torch.utils.data import DataLoader

    model.eval()
    docs_meta = corpus_eval.carregar_docs_meta()
    n_docs = len(docs_meta)

    ds = DatasetJanelasSeg(corpus_eval)
    sampler = BucketBatchSampler(corpus_eval.bucket_ranges, batch_size=batch_eval, seed=0)
    loader = DataLoader(
        ds,
        batch_sampler=sampler,
        num_workers=max(0, workers),
        pin_memory=(device.type == "cuda"),
        collate_fn=collate_eval_seg,
        persistent_workers=False,
    )

    por_doc_janelas: dict[int, list[dict[str, Any]]] = defaultdict(list)
    latencias_ms: list[float] = []
    acum = AcumuladorTelemetriaSegmentacao()

    t_eval_ini = time.monotonic()
    with torch.no_grad():
        for lote in loader:
            input_ids = lote["input_ids"].to(device, non_blocking=True)
            attention_mask = lote["attention_mask"].to(device, non_blocking=True)

            t_b = time.perf_counter()
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=usar_bf16):
                saida = model(input_ids=input_ids, attention_mask=attention_mask)
            if device.type == "cuda":
                torch.cuda.synchronize()
            latencias_ms.append((time.perf_counter() - t_b) * 1000.0)

            logits_np = (saida["logits"] if isinstance(saida, dict) else saida.logits).detach().float().cpu().numpy()
            shift_np = None
            if isinstance(saida, dict) and "shift_logits" in saida and saida["shift_logits"] is not None:
                shift_np = saida["shift_logits"].detach().float().cpu().numpy()

            ids_cpu = lote["input_ids"].numpy()
            mask_cpu = lote["attention_mask"].numpy()
            acum.atualizar_subtokens(ids_cpu, mask_cpu, unk_token_id)

            lbls = lote["labels"]
            cs_arr = lote["char_starts"]
            ce_arr = lote["char_ends"]
            doc_idxs = lote["doc_idx"]
            win_idxs = lote["win_idx"]

            for b in range(len(doc_idxs)):
                d_idx = int(doc_idxs[b])
                if d_idx >= n_docs:
                    continue
                item_j: dict[str, Any] = {
                    "win_idx": int(win_idxs[b]),
                    "logits": logits_np[b],
                    "labels": lbls[b],
                    "char_starts": cs_arr[b],
                    "char_ends": ce_arr[b],
                }
                if shift_np is not None:
                    item_j["shift_logits"] = shift_np[b]
                por_doc_janelas[d_idx].append(item_j)

    registros_doc: list[dict[str, Any]] = []
    f_pred = None
    tmp_pred = None
    if gravar_predicoes_path is not None:
        gravar_predicoes_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_pred = gravar_predicoes_path.with_name(f".{gravar_predicoes_path.name}.{os.getpid()}.tmp")
        f_pred = tmp_pred.open("w", encoding="utf-8")

    try:
        for d_idx, meta in enumerate(docs_meta):
            janelas = por_doc_janelas.get(d_idx) or []
            janelas.sort(key=lambda j: j["win_idx"])
            tam_chars = int(meta["tamanho_chars"])
            fc = meta.get("fronteiras_char") or {}
            ouro_corpo = int(fc["corpo"])
            ouro_ass = int(fc["assinatura"])

            rec = reconciliar_janelas_segmentacao(
                janelas,
                tamanho_chars=tam_chars,
                peso_shift=peso_shift_viterbi,
            )
            acum.atualizar_documento(rec["scores"], rec["gold_labels"], rec["pred_viterbi"])

            v_raw = contar_violacoes_monotonicas(rec["pred_raw"])
            v_vit = contar_violacoes_monotonicas(rec["pred_viterbi"])

            registros_doc.append(
                {
                    "ouro_corpo": ouro_corpo,
                    "ouro_assinatura": ouro_ass,
                    "tamanho_chars": tam_chars,
                    "pred_corpo": rec["fronteira_corpo_char"],
                    "pred_assinatura": rec["fronteira_assinatura_char"],
                    "violacoes_raw": v_raw,
                    "violacoes_viterbi": v_vit,
                    "tipo_documento": meta.get("tipo_documento"),
                    "faixa_curriculum": meta.get("faixa_curriculum"),
                }
            )
            if f_pred is not None:
                f_pred.write(
                    json.dumps(
                        {
                            "id": meta.get("id"),
                            "cnj20": meta.get("cnj20"),
                            "tipo_documento": meta.get("tipo_documento"),
                            "faixa_curriculum": meta.get("faixa_curriculum"),
                            "tamanho_chars": tam_chars,
                            "spans": meta.get("spans"),
                            "spans_pred": rec["spans_pred"],
                            "fronteiras_char": fc,
                            "fronteiras_pred": {
                                "corpo": rec["fronteira_corpo_char"],
                                "assinatura": rec["fronteira_assinatura_char"],
                            },
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
    finally:
        if f_pred is not None:
            f_pred.close()
        if tmp_pred is not None and gravar_predicoes_path is not None:
            os.replace(tmp_pred, gravar_predicoes_path)

    dur_eval = time.monotonic() - t_eval_ini
    metricas_doc = metricas_segmentacao_documentos(registros_doc)
    tel_token = acum.finalizar()
    relatorio = {
        "duracao_segundos": round(dur_eval, 2),
        "janelas_por_segundo": round(len(corpus_eval) / max(dur_eval, 1e-6), 2),
        "documentos_por_segundo": round(n_docs / max(dur_eval, 1e-6), 2),
        "latencia_batch_ms": resumir_latencias_ms(latencias_ms),
        "metricas_segmentacao": metricas_doc,
        "metricas_token": {
            "total_tokens_avaliados": tel_token["total_tokens_avaliados"],
            "oov_unk_token_rate": tel_token["oov_unk_token_rate"],
            "macro_f1_token": tel_token["macro_f1_token"],
            "por_estado_token": tel_token["por_estado_token"],
            "calibration_and_ranking": tel_token["calibration_and_ranking"],
        },
        "confusion_matrix": tel_token["confusion_matrix"],
    }
    curvas = {
        "calibration_and_ranking": tel_token["calibration_and_ranking"],
        "reliability_diagram": tel_token["reliability_diagram"],
        "confusion_matrix": tel_token["confusion_matrix"],
        "curve_coordinates_downsampled": tel_token["curve_coordinates_downsampled"],
    }
    return relatorio, curvas


def _formatar_relatorio_md(split: str, rel: dict[str, Any], args: argparse.Namespace) -> str:
    ms = rel["metricas_segmentacao"]
    mt = rel["metricas_token"]
    cal = mt["calibration_and_ranking"]
    iou = ms["iou"]
    ec = ms["erro_caracteres_corpo"]
    ea = ms["erro_caracteres_assinatura"]
    linhas = [
        f"# Avaliacao de segmentacao estrutural ({split})",
        "",
        f"- **Modelo:** `{args.modelo}`",
        f"- **Buckets:** `{args.buckets}`",
        f"- **Documentos:** `{ms['documentos']:,}` | **Duracao:** `{rel['duracao_segundos']} s` (`{rel['documentos_por_segundo']} docs/s`)",
        f"- **Cabeça auxiliar Label Shift:** `{'sim' if args.usar_label_shift else 'nao'}`",
        "",
        "## Metricas principais de fronteira e estrutura",
        "",
        "| Metrica | Valor |",
        "|---|---:|",
        f"| `taxa_fronteira_corpo` (±80 chars) | **{ms['taxa_fronteira_corpo']:.4f}** |",
        f"| `taxa_fronteira_assinatura` (±80 chars) | **{ms['taxa_fronteira_assinatura']:.4f}** |",
        f"| `taxa_ambas_fronteiras_80` | **{ms['taxa_ambas_fronteiras_80']:.4f}** |",
        f"| `iou_macro` (CAB / CORPO / ASS) | **{iou['macro']:.4f}** ({iou['cabecalho']:.4f} / {iou['corpo']:.4f} / {iou['assinatura']:.4f}) |",
        f"| `span_exato_f1` | {ms['span_exato']['f1']:.4f} |",
        f"| Erro mediano / p95 CORPO (chars) | {ec['mediano_chars']} / {ec['p95_chars']} |",
        f"| Erro mediano / p95 ASSINATURA (chars) | {ea['mediano_chars']} / {ea['p95_chars']} |",
        f"| Violacoes monotonicas (argmax cru -> Viterbi) | {ms['violacoes_monotonicas_argmax_cru']} -> **{ms['violacoes_monotonicas_viterbi']}** |",
        "",
        "## Telemetria probabilistica por token",
        "",
        "| Metrica | Valor |",
        "|---|---:|",
        f"| `token_accuracy` | {cal['token_accuracy']:.4f} |",
        f"| `macro_f1_token` | {mt['macro_f1_token']:.4f} |",
        f"| `eval_loss_nll` | {cal['eval_loss_nll']:.4f} |",
        f"| `roc_auc_macro_ovr` | {cal['roc_auc_macro_ovr']:.4f} |",
        f"| `pr_auc_macro` | {cal['pr_auc_macro']:.4f} |",
        f"| `expected_calibration_error_ece` | {cal['expected_calibration_error_ece']:.4f} |",
        f"| `brier_score` | {cal['brier_score']:.4f} |",
        f"| `oov_unk_token_rate` | {mt['oov_unk_token_rate']:.6f} |",
        "",
    ]
    return "\n".join(linhas)


# ---------------------------------------------------------------------------
# Conferencia (--conferir) e ciclo principal de treino (--treinar / --smoke)
# ---------------------------------------------------------------------------

def executar_conferir(args: argparse.Namespace) -> None:
    modelo_dir = Path(args.modelo).resolve()
    buckets_dir = Path(args.buckets).resolve()
    cfg = json.loads((modelo_dir / "config.json").read_text(encoding="utf-8"))
    rec_path = buckets_dir / "receita_manifesto.json"
    receita = json.loads(rec_path.read_text(encoding="utf-8")) if rec_path.is_file() else {}

    resumo_buckets: dict[str, Any] = {}
    for sp_nome, sub in (("train", "buckets_treino"), ("validation", "buckets_validacao"), ("test", "buckets_teste")):
        p = buckets_dir / sub
        if p.is_dir():
            c = CorpusBucketsSegmentacao(p)
            resumo_buckets[sp_nome] = {"existe": True, "n_docs": c.n_docs, "n_janelas": len(c), "n_buckets": len(c.bucket_ranges)}
        else:
            resumo_buckets[sp_nome] = {"existe": False}

    rel = {
        "modo": "conferir",
        "modelo": str(modelo_dir),
        "vocab_size": cfg.get("vocab_size"),
        "hidden_size": cfg.get("hidden_size"),
        "buckets": str(buckets_dir),
        "arquitetura_receita": receita.get("arquitetura"),
        "splits": resumo_buckets,
        "saida": str(Path(args.saida).resolve()),
    }
    print(json.dumps(rel, ensure_ascii=False, indent=2))


def executar_treino(args: argparse.Namespace, eh_smoke: bool) -> None:
    import torch
    from torch.optim import AdamW
    from torch.utils.data import DataLoader
    from transformers import AutoTokenizer, get_cosine_schedule_with_warmup

    configurar_multiprocessamento()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cuda.matmul.allow_tf32 = True

    modelo_dir = Path(args.modelo).resolve()
    buckets_dir = Path(args.buckets).resolve()
    saida = Path(args.saida).resolve()
    saida.mkdir(parents=True, exist_ok=True)

    p_train = buckets_dir / "buckets_treino"
    p_val = buckets_dir / "buckets_validacao"
    p_test = buckets_dir / "buckets_teste"
    if not p_train.is_dir() or not p_val.is_dir():
        raise SystemExit(
            f"Para treinar com selecao por validacao e Viterbi, {buckets_dir} precisa conter "
            "buckets_treino/ e buckets_validacao/ (gerados com --modo-split 3 no SEG-D01)."
        )

    lim_tr = args.limite_train if args.limite_train > 0 else (15_000 if eh_smoke else 0)
    lim_va = args.limite_val if args.limite_val > 0 else (3_000 if eh_smoke else 0)
    epocas = 1 if (eh_smoke and args.epocas == 3) else args.epocas

    corpus_tr = CorpusBucketsSegmentacao(p_train, limite_docs=lim_tr)
    corpus_va = CorpusBucketsSegmentacao(p_val, limite_docs=lim_va)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    usar_bf16 = bool(device.type == "cuda" and torch.cuda.is_bf16_supported() and not args.sem_bf16)
    precision_mode = "fp32_pesos_bf16_autocast" if usar_bf16 else "fp32"
    attention_backend = "eager" if args.sem_sdpa else "sdpa"

    tokenizer = AutoTokenizer.from_pretrained(str(modelo_dir), use_fast=True)
    unk_id = getattr(tokenizer, "unk_token_id", None)

    model, meta_arq = _construir_modelo_seg(
        modelo_dir,
        usar_label_shift=args.usar_label_shift,
        lambda_shift=args.lambda_shift,
        pos_weight_shift=args.pos_weight_shift,
        modo_treino=args.modo_treino,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        usar_sdpa=not args.sem_sdpa,
        gradient_checkpointing=not args.sem_gradient_checkpointing,
    )
    model.to(device)

    perfil_host = coletar_perfil_ambiente(precision_mode, attention_backend)
    perfil_params = contar_parametros(model)

    sampler_tr = BucketBatchSampler(corpus_tr.bucket_ranges, batch_size=args.batch, seed=args.seed)
    ds_tr = DatasetJanelasSeg(corpus_tr)
    loader_tr = DataLoader(
        ds_tr,
        batch_sampler=sampler_tr,
        num_workers=max(0, args.workers),
        pin_memory=(device.type == "cuda"),
        collate_fn=collate_treino_seg,
        persistent_workers=False,
    )

    batches_por_epoca = len(sampler_tr)
    steps_por_epoca = max(1, (batches_por_epoca + args.accum - 1) // args.accum)
    total_steps = steps_por_epoca * epocas
    warmup_steps = int(round(total_steps * args.warmup_ratio))

    sem_decay = ("bias", "LayerNorm.weight", "layer_norm.weight")
    grupos_otim = [
        {
            "params": [p for n, p in model.named_parameters() if p.requires_grad and not any(nd in n for nd in sem_decay)],
            "weight_decay": args.weight_decay,
        },
        {
            "params": [p for n, p in model.named_parameters() if p.requires_grad and any(nd in n for nd in sem_decay)],
            "weight_decay": 0.0,
        },
    ]
    optimizer = AdamW(grupos_otim, lr=args.lr, betas=(0.9, 0.999), eps=1e-8)
    scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps)

    eval_cada_steps = max(1, steps_por_epoca // 2) if (eh_smoke and args.eval_cada_steps <= 0) else (
        args.eval_cada_steps if args.eval_cada_steps > 0 else steps_por_epoca
    )

    steps_path = saida / "telemetria_steps.jsonl"
    curvas_path = saida / "curvas_treino.jsonl"
    for p_limp in (steps_path, curvas_path):
        if p_limp.exists():
            p_limp.unlink()

    melhor_ckpt_dir = saida / "melhor_checkpoint"
    melhor_escore = (-1.0, -1.0, -1.0)
    melhor_rel_val: dict[str, Any] = {}
    historico_eval: list[dict[str, Any]] = []

    global_step = 0
    tokens_vistos = 0
    t_treino_ini = time.monotonic()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    def _rodar_eval_checkpoint(tag: str) -> None:
        nonlocal melhor_escore, melhor_rel_val
        rel_v, curv_v = avaliar_split_segmentacao(
            model=model,
            corpus_eval=corpus_va,
            device=device,
            batch_eval=args.batch_eval,
            workers=args.workers,
            usar_bf16=usar_bf16,
            unk_token_id=unk_id,
            peso_shift_viterbi=args.peso_shift_viterbi,
            gravar_predicoes_path=None,
        )
        ms = rel_v["metricas_segmentacao"]
        cal = rel_v["metricas_token"]["calibration_and_ranking"]
        escore = (
            float(ms["taxa_ambas_fronteiras_80"]),
            float(ms["taxa_fronteira_media_80"]),
            float(ms["iou"]["macro"]),
        )
        eh_melhor = escore > melhor_escore
        if eh_melhor:
            melhor_escore = escore
            melhor_rel_val = rel_v
            _salvar_checkpoint_seg(
                model,
                tokenizer,
                melhor_ckpt_dir,
                usar_label_shift=args.usar_label_shift,
                lambda_shift=args.lambda_shift,
                pos_weight_shift=args.pos_weight_shift,
            )
            gravar_json_atomico(saida / "curvas_roc_pr_validation.json", curv_v)
            gravar_json_atomico(saida / "relatorio_avaliacao_validation.json", rel_v)
            gravar_texto_atomico(saida / "relatorio_avaliacao_validation.md", _formatar_relatorio_md("validation", rel_v, args))

        registro_eval = {
            "tag": tag,
            "step": global_step,
            "eh_melhor": eh_melhor,
            "taxa_fronteira_corpo": ms["taxa_fronteira_corpo"],
            "taxa_fronteira_assinatura": ms["taxa_fronteira_assinatura"],
            "taxa_ambas_fronteiras_80": ms["taxa_ambas_fronteiras_80"],
            "iou_macro": ms["iou"]["macro"],
            "eval_loss_nll": cal["eval_loss_nll"],
            "ece": cal["expected_calibration_error_ece"],
        }
        historico_eval.append(registro_eval)
        with curvas_path.open("a", encoding="utf-8") as f_cur:
            f_cur.write(json.dumps(registro_eval, ensure_ascii=False) + "\n")
        print(
            f"[eval {tag} | step={global_step}] "
            f"corpo80={ms['taxa_fronteira_corpo']:.4f} ass80={ms['taxa_fronteira_assinatura']:.4f} "
            f"ambas80={ms['taxa_ambas_fronteiras_80']:.4f} iou={ms['iou']['macro']:.4f} "
            f"melhor={eh_melhor}"
        )
        model.train()

    model.train()
    optimizer.zero_grad(set_to_none=True)
    soma_loss = 0.0
    micro_acum = 0
    tokens_janela_log = 0
    t_log = time.monotonic()

    for ep in range(epocas):
        sampler_tr.set_epoch(ep)
        for batch in loader_tr:
            input_ids = batch["input_ids"].to(device, non_blocking=True)
            attention_mask = batch["attention_mask"].to(device, non_blocking=True)
            labels = batch["labels"].to(device, non_blocking=True)
            tokens_lote = int(attention_mask.sum().item())
            tokens_vistos += tokens_lote
            tokens_janela_log += tokens_lote

            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=usar_bf16):
                out = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
                loss_raw = out["loss"] if isinstance(out, dict) else out.loss
                loss_norm = loss_raw / float(args.accum)

            loss_norm.backward()
            soma_loss += float(loss_raw.detach().item())
            micro_acum += 1

            if micro_acum == args.accum:
                grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0))
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1
                micro_acum = 0

                if global_step % args.log_cada_steps == 0 or global_step == 1:
                    dt = max(time.monotonic() - t_log, 1e-6)
                    vram = ler_vram_mb()
                    reg_step = {
                        "step": global_step,
                        "epoch": round(ep + (global_step - ep * steps_por_epoca) / steps_por_epoca, 3),
                        "train_loss": round(soma_loss / args.accum, 5),
                        "lr": float(scheduler.get_last_lr()[0]),
                        "grad_norm": round(grad_norm, 4),
                        "tokens_per_sec": round(tokens_janela_log / dt, 1),
                        "vram_allocated_mb": vram["allocated_mb"],
                    }
                    with steps_path.open("a", encoding="utf-8") as f_st:
                        f_st.write(json.dumps(reg_step, ensure_ascii=False) + "\n")
                    tokens_janela_log = 0
                    t_log = time.monotonic()
                soma_loss = 0.0

                if global_step % eval_cada_steps == 0 and global_step < total_steps:
                    _rodar_eval_checkpoint(f"ep{ep + 1}_s{global_step}")

        _rodar_eval_checkpoint(f"fim_ep{ep + 1}")

    dur_treino = round(time.monotonic() - t_treino_ini, 2)
    vram_pico = ler_vram_mb()

    # Recarrega o melhor checkpoint e gera predicoes finais na validation e opcionalmente no test
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    melhor_modelo, _ = _construir_modelo_seg(
        melhor_ckpt_dir,
        usar_label_shift=args.usar_label_shift,
        lambda_shift=args.lambda_shift,
        pos_weight_shift=args.pos_weight_shift,
        modo_treino="full",
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        usar_sdpa=not args.sem_sdpa,
        gradient_checkpointing=False,
    )
    melhor_modelo.to(device)

    rel_val_final, curv_val_final = avaliar_split_segmentacao(
        model=melhor_modelo,
        corpus_eval=corpus_va,
        device=device,
        batch_eval=args.batch_eval,
        workers=args.workers,
        usar_bf16=usar_bf16,
        unk_token_id=unk_id,
        peso_shift_viterbi=args.peso_shift_viterbi,
        gravar_predicoes_path=saida / "predicoes_validation.jsonl",
    )
    gravar_json_atomico(saida / "relatorio_avaliacao_validation.json", rel_val_final)
    gravar_json_atomico(saida / "curvas_roc_pr_validation.json", curv_val_final)
    gravar_texto_atomico(saida / "relatorio_avaliacao_validation.md", _formatar_relatorio_md("validation", rel_val_final, args))

    rel_test_final = None
    if args.avaliar_teste and p_test.is_dir():
        lim_te = args.limite_test if args.limite_test > 0 else 0
        corpus_te = CorpusBucketsSegmentacao(p_test, limite_docs=lim_te)
        rel_test_final, curv_test_final = avaliar_split_segmentacao(
            model=melhor_modelo,
            corpus_eval=corpus_te,
            device=device,
            batch_eval=args.batch_eval,
            workers=args.workers,
            usar_bf16=usar_bf16,
            unk_token_id=unk_id,
            peso_shift_viterbi=args.peso_shift_viterbi,
            gravar_predicoes_path=saida / "predicoes_test.jsonl",
        )
        gravar_json_atomico(saida / "relatorio_avaliacao_test.json", rel_test_final)
        gravar_json_atomico(saida / "curvas_roc_pr_test.json", curv_test_final)
        gravar_texto_atomico(saida / "relatorio_avaliacao_test.md", _formatar_relatorio_md("test", rel_test_final, args))

    telemetria_completa = {
        "criado_em_utc": datetime.now(timezone.utc).isoformat(),
        "nome_experimento": args.nome_experimento,
        "notas": args.notas,
        "eh_smoke": eh_smoke,
        "modelo": str(modelo_dir),
        "buckets": str(buckets_dir),
        "arquitetura": meta_arq,
        "hiperparametros": {
            "modo_treino": args.modo_treino,
            "epocas": epocas,
            "batch": args.batch,
            "accum": args.accum,
            "lr": args.lr,
            "weight_decay": args.weight_decay,
            "warmup_ratio": args.warmup_ratio,
            "seed": args.seed,
            "usar_bf16": usar_bf16,
            "usar_sdpa": not args.sem_sdpa,
            "gradient_checkpointing": not args.sem_gradient_checkpointing,
            "peso_shift_viterbi": args.peso_shift_viterbi,
        },
        "ambiente": perfil_host,
        "parametros": perfil_params,
        "treino": {
            "docs_treino": corpus_tr.n_docs,
            "janelas_treino": len(corpus_tr),
            "docs_val": corpus_va.n_docs,
            "janelas_val": len(corpus_va),
            "steps_totais": global_step,
            "tokens_vistos": tokens_vistos,
            "duracao_segundos": dur_treino,
            "vram_pico": vram_pico,
            "tamanho_melhor_checkpoint_mb": calcular_tamanho_pasta_mb(melhor_ckpt_dir),
            "historico_eval": historico_eval,
        },
        "avaliacao_validation": rel_val_final,
        "avaliacao_test": rel_test_final,
    }
    gravar_json_atomico(saida / "telemetria_completa_treino.json", telemetria_completa)

    ref_final = rel_test_final if rel_test_final is not None else rel_val_final
    ms_fin = ref_final["metricas_segmentacao"]
    cal_fin = ref_final["metricas_token"]["calibration_and_ranking"]
    resumo = {
        "modelo": str(modelo_dir),
        "eh_smoke": eh_smoke,
        "split_referencia": "test" if rel_test_final is not None else "validation",
        "duracao_treino_segundos": dur_treino,
        "taxa_fronteira_corpo": ms_fin["taxa_fronteira_corpo"],
        "taxa_fronteira_assinatura": ms_fin["taxa_fronteira_assinatura"],
        "taxa_ambas_fronteiras_80": ms_fin["taxa_ambas_fronteiras_80"],
        "iou_macro": ms_fin["iou"]["macro"],
        "violacoes_monotonicas": ms_fin["violacoes_monotonicas_viterbi"],
        "ece_token": cal_fin["expected_calibration_error_ece"],
        "roc_auc_macro_ovr": cal_fin["roc_auc_macro_ovr"],
    }
    gravar_json_atomico(saida / "resumo_treino_segmentacao.json", resumo)
    print(json.dumps(resumo, ensure_ascii=False, indent=2))

    if args.confirmar and not eh_smoke and NO_REPOSITORIO_TCC and args.ponto_id:
        gravar(
            saida,
            {
                "id": args.ponto_id,
                "categoria": "segmentacao",
                "experimento": "finetune",
                "ponto": args.ponto_arquivo,
                "nome": f"Segmentador 3-estados ({Path(args.modelo).name})",
                "grupo": "segmentacao",
                "fase": "resultado",
                "metricas": {
                    "taxa_fronteira_corpo": ms_fin["taxa_fronteira_corpo"],
                    "taxa_fronteira_assinatura": ms_fin["taxa_fronteira_assinatura"],
                    "taxa_ambas_fronteiras_80": ms_fin["taxa_ambas_fronteiras_80"],
                    "iou_macro": ms_fin["iou"]["macro"],
                    "violacoes_monotonicas": ms_fin["violacoes_monotonicas_viterbi"],
                    "ece_token": cal_fin["expected_calibration_error_ece"],
                    "macro_f1_token": ref_final["metricas_token"]["macro_f1_token"],
                    "roc_auc_macro_ovr": cal_fin["roc_auc_macro_ovr"],
                    "duracao_treino_segundos": dur_treino,
                },
            },
        )


def executar_avaliar_standalone(args: argparse.Namespace) -> None:
    import torch
    from transformers import AutoTokenizer

    configurar_multiprocessamento()
    modelo_dir = Path(args.modelo).resolve()
    buckets_dir = Path(args.buckets).resolve()
    saida = Path(args.saida).resolve()
    saida.mkdir(parents=True, exist_ok=True)

    sub = "buckets_validacao" if args.split_eval == "validation" else "buckets_teste"
    pasta_sp = buckets_dir / sub
    if not pasta_sp.is_dir():
        raise FileNotFoundError(f"Pasta do split nao encontrada: {pasta_sp}")

    lim = args.limite_val if args.split_eval == "validation" else args.limite_test
    corpus = CorpusBucketsSegmentacao(pasta_sp, limite_docs=lim)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    usar_bf16 = bool(device.type == "cuda" and torch.cuda.is_bf16_supported() and not args.sem_bf16)

    tokenizer = AutoTokenizer.from_pretrained(str(modelo_dir), use_fast=True)
    model, _ = _construir_modelo_seg(
        modelo_dir,
        usar_label_shift=args.usar_label_shift,
        lambda_shift=args.lambda_shift,
        pos_weight_shift=args.pos_weight_shift,
        modo_treino="full",
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        usar_sdpa=not args.sem_sdpa,
        gradient_checkpointing=False,
    )
    model.to(device)

    rel, curv = avaliar_split_segmentacao(
        model=model,
        corpus_eval=corpus,
        device=device,
        batch_eval=args.batch_eval,
        workers=args.workers,
        usar_bf16=usar_bf16,
        unk_token_id=getattr(tokenizer, "unk_token_id", None),
        peso_shift_viterbi=args.peso_shift_viterbi,
        gravar_predicoes_path=saida / f"predicoes_{args.split_eval}.jsonl",
    )
    gravar_json_atomico(saida / f"relatorio_avaliacao_{args.split_eval}.json", rel)
    gravar_json_atomico(saida / f"curvas_roc_pr_{args.split_eval}.json", curv)
    gravar_texto_atomico(saida / f"relatorio_avaliacao_{args.split_eval}.md", _formatar_relatorio_md(args.split_eval, rel, args))
    print(json.dumps(rel["metricas_segmentacao"], ensure_ascii=False, indent=2))


def construir_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Treino e avaliacao portavel de segmentacao estrutural (3 estados + Viterbi Monotonico)."
    )
    grp = p.add_mutually_exclusive_group(required=True)
    grp.add_argument("--conferir", action="store_true")
    grp.add_argument("--smoke", action="store_true")
    grp.add_argument("--treinar", action="store_true")
    grp.add_argument("--avaliar", action="store_true")

    p.add_argument("--modelo", type=Path, required=True, help="Pasta do encoder ou checkpoint (ex.: /workspace/modelos/modelo_stj).")
    p.add_argument("--buckets", type=Path, required=True, help="Pasta dos buckets SEG-D02 (ex.: /workspace/buckets_cnj20/stjiris).")
    p.add_argument("--saida", type=Path, required=True, help="Pasta de saida (ex.: /workspace/saidas/seg_stjiris).")

    p.add_argument("--modo-treino", choices=("full", "lora"), default="full")
    p.add_argument("--epocas", type=int, default=3)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--accum", type=int, default=2)
    p.add_argument("--batch-eval", type=int, default=64)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--warmup-ratio", type=float, default=0.06)
    p.add_argument("--seed", type=int, default=42)

    p.add_argument("--lora-r", type=int, default=16)
    p.add_argument("--lora-alpha", type=int, default=32)
    p.add_argument("--lora-dropout", type=float, default=0.05)

    p.add_argument("--usar-label-shift", action="store_true", help="Ativa cabeca auxiliar binaria Label Shift (Malik et al., 2022).")
    p.add_argument("--lambda-shift", type=float, default=0.5)
    p.add_argument("--pos-weight-shift", type=float, default=15.0)
    p.add_argument("--peso-shift-viterbi", type=float, default=1.0)

    p.add_argument("--sem-bf16", action="store_true")
    p.add_argument("--sem-sdpa", action="store_true")
    p.add_argument("--sem-gradient-checkpointing", action="store_true")
    p.add_argument("--eval-cada-steps", type=int, default=0)
    p.add_argument("--log-cada-steps", type=int, default=25)
    p.add_argument("--avaliar-teste", action="store_true")
    p.add_argument("--split-eval", choices=("validation", "test"), default="test")
    p.add_argument("--limite-train", type=int, default=0)
    p.add_argument("--limite-val", type=int, default=0)
    p.add_argument("--limite-test", type=int, default=0)

    p.add_argument("--nome-experimento", type=str, default="segmentacao_3estados")
    p.add_argument("--notas", type=str, default="")
    p.add_argument("--ponto-id", type=str, default="SEG-05", help="ID para retorno no repositorio TCC (ex.: SEG-05..08).")
    p.add_argument("--ponto-arquivo", type=str, default="experimento_01", help="Nome do arquivo .jsonl em resumo_experimentos/segmentacao/finetune/.")
    p.add_argument("--confirmar", action="store_true")
    p.add_argument("--permitir-demiurgo", action="store_true")
    return p


def main() -> None:
    args = construir_parser().parse_args()
    modo = "conferir" if args.conferir else ("smoke" if args.smoke else ("treinar" if args.treinar else "avaliar"))
    validar_caminhos_seguros(args.saida, modo=modo, permitir_demiurgo=args.permitir_demiurgo)

    if args.conferir:
        executar_conferir(args)
    elif args.avaliar:
        executar_avaliar_standalone(args)
    else:
        executar_treino(args, eh_smoke=bool(args.smoke))


if __name__ == "__main__":
    main()

