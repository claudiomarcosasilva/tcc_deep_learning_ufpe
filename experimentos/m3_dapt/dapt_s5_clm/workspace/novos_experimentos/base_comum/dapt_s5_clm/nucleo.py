"""Leitura dos buckets CLM e o plano de hiperparâmetros do S5-nano.

Não importa torch, transformers nem peft. `treinar_dapt_s5_clm.py` acrescenta
o LoRA, o congelamento da visão e o laço. O módulo abre em Python 3.11 a 3.14
mesmo numa máquina sem GPU.
"""

from __future__ import annotations

import json
import math
import random
from pathlib import Path
from typing import Any

import numpy as np

MAX_SPANS_PADRAO = 24
LR_PICO_PADRAO = 1e-4
FRACA_MIN_LR = 0.1
RANK_PADRAO = 64
FOLHAS_LORA = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
    "in_proj_qkv",
    "in_proj_z",
    "in_proj_a",
    "in_proj_b",
    "out_proj",
)
PARTES_VISAO = ("visual", "vision_tower", "vision_model", "merger", "multi_modal_projector")


def validar_pasta_dataset(pasta: Path) -> dict[str, Any]:
    """Confere o manifesto. Se faltar, devolve a instrução para gerar o dataset."""
    pasta = Path(pasta)
    manifesto_caminho = pasta / "receita_manifesto.json"
    if not manifesto_caminho.is_file():
        raise FileNotFoundError(
            "Não há receita_manifesto.json em "
            f"{pasta}. Gere os buckets antes do treino, por exemplo:\n"
            "python3 novos_experimentos/base_comum/dataset_creator/dataset_creator_qwen_clm.py \\\n"
            "  --tokenizador maritaca-ai/S5-nano \\\n"
            "  --pasta-profiling <PASTA_DO_PROFILING> \\\n"
            "  --origem-jsons <PASTA_DOS_JSON> \\\n"
            f"  --saida {pasta} \\\n"
            "  --num-documentos 0 --fase dapt --organizacao mista_adaptativa \\\n"
            "  --num-buckets 8 --max-length 4096 --stride 0 \\\n"
            "  --packing doc_sentences --tolerancia-sobra 0.10 --confirmar"
        )
    manifesto = json.loads(manifesto_caminho.read_text(encoding="utf-8"))
    if not manifesto.get("buckets_treino"):
        raise ValueError(f"O manifesto em {manifesto_caminho} não tem buckets_treino.")
    return manifesto


def contrato_clm(manifesto: dict[str, Any]) -> dict[str, Any]:
    """Recusa MLM, packing com vários documentos e janela sem EOS."""
    if manifesto.get("eh_mlm"):
        raise SystemExit(
            "O manifesto é de MLM. O S5-nano lê buckets do dataset_creator_qwen_clm.py."
        )
    receita = manifesto.get("receita") or {}
    packing = str(receita.get("packing") or "")
    if packing != "doc_sentences":
        raise SystemExit(
            f"Packing do manifesto é {packing or 'ausente'}. "
            "O DeltaNet precisa de um documento por janela (doc_sentences). "
            "Uma máscara de atenção não zera o estado recorrente."
        )
    treino = manifesto.get("buckets_treino") or []
    multidoc = sum(int(item.get("janelas_multidoc") or 0) for item in treino)
    if multidoc:
        raise SystemExit(
            f"O treino tem {multidoc} janelas com mais de um documento. "
            "Regenere com --packing doc_sentences."
        )
    tokenizador = manifesto.get("tokenizador") or {}
    if tokenizador.get("eos_token_id") is None:
        raise SystemExit("O manifesto causal não tem eos_token_id.")
    return {
        "packing": packing,
        "max_length": int(receita.get("max_length") or 0),
        "stride": int(receita.get("stride") or 0),
        "vocab_size": int(tokenizador.get("vocab_size") or 0),
        "pad_token_id": int(tokenizador.get("pad_token_id")),
        "eos_token_id": int(tokenizador.get("eos_token_id")),
        "referencia_tokenizador": tokenizador.get("referencia"),
        "janelas_multidoc": multidoc,
    }


def ler_config_local(modelo: str) -> dict[str, Any] | None:
    """Lê config.json se --modelo for uma pasta. Não baixa o hub."""
    caminho = Path(modelo)
    arquivo = caminho / "config.json" if caminho.is_dir() else None
    if arquivo is None or not arquivo.is_file():
        return None
    bruto = json.loads(arquivo.read_text(encoding="utf-8"))
    return bruto if isinstance(bruto, dict) else None


def amarracao_pedida_config(config: dict[str, Any] | None) -> bool | None:
    """None quando o config não foi lido."""
    if not config:
        return None
    if config.get("tie_word_embeddings") is True:
        return True
    texto = config.get("text_config")
    if isinstance(texto, dict) and texto.get("tie_word_embeddings") is True:
        return True
    if config.get("tie_word_embeddings") is False:
        return False
    return None


def vocab_do_config(config: dict[str, Any] | None) -> int | None:
    if not config:
        return None
    for chave in ("vocab_size",):
        valor = config.get(chave)
        if isinstance(valor, int) and valor > 0:
            return valor
    texto = config.get("text_config")
    if isinstance(texto, dict) and isinstance(texto.get("vocab_size"), int):
        return int(texto["vocab_size"])
    return None


class _Bucket:
    """Um shard `.bin` + `.len` + `.spans` aberto sob demanda."""

    def __init__(self, pasta: Path, nome: str) -> None:
        self.pasta = Path(pasta)
        self.nome = nome
        meta_caminho = self.pasta / f"{nome}.meta.json"
        if not meta_caminho.is_file():
            raise FileNotFoundError(f"Metadado do bucket ausente: {meta_caminho}")
        self.meta = json.loads(meta_caminho.read_text(encoding="utf-8"))
        self.n_janelas = int(self.meta["n_janelas"])
        self.max_length = int(self.meta["max_length"])
        self.dtype = np.dtype(self.meta["dtype"])
        self.max_spans = int(self.meta.get("max_spans_por_janela", MAX_SPANS_PADRAO))
        self._bin = str(self.pasta / self.meta["arquivo_bin"])
        self._len = str(self.pasta / self.meta["arquivo_len"])
        spans = self.meta.get("arquivo_spans")
        self._spans = str(self.pasta / spans) if spans else None
        self._mm_ids = None
        self._mm_len = None
        self._mm_spans = None

    def __getstate__(self) -> dict[str, Any]:
        estado = dict(self.__dict__)
        estado["_mm_ids"] = None
        estado["_mm_len"] = None
        estado["_mm_spans"] = None
        return estado

    def _abrir(self) -> None:
        if self._mm_ids is not None:
            return
        self._mm_ids = np.memmap(
            self._bin, dtype=self.dtype, mode="r", shape=(self.n_janelas, self.max_length)
        )
        self._mm_len = np.memmap(self._len, dtype=np.int32, mode="r", shape=(self.n_janelas,))
        if self._spans and Path(self._spans).is_file():
            self._mm_spans = np.memmap(
                self._spans,
                dtype=np.int32,
                mode="r",
                shape=(self.n_janelas, self.max_spans, 2),
            )

    def janela(self, indice: int) -> dict[str, Any]:
        self._abrir()
        comp = int(self._mm_len[indice])
        ids = np.array(self._mm_ids[indice, :comp], dtype=np.int64, copy=True)
        if self._mm_spans is not None:
            bruto = self._mm_spans[indice]
            spans = [(int(a), int(b)) for a, b in bruto if int(a) >= 0 and int(b) > int(a)]
        else:
            spans = []
        if not spans and comp > 0:
            spans = [(0, comp)]
        return {"input_ids": ids, "length": comp, "spans": spans}


class CorpusBuckets:
    """Dataset de índice inteiro sobre os buckets de um split.

    A ordem global é a ordem do manifesto: bucket_000 por completo, depois
    bucket_001, e assim por diante. A mistura entre épocas fica no amostrador.
    """

    def __init__(self, pasta: Path, split: str = "treino") -> None:
        self.pasta = Path(pasta)
        self.split = split
        self.manifesto = validar_pasta_dataset(self.pasta)
        chave = "buckets_treino" if split == "treino" else "buckets_validacao"
        sub = self.pasta / chave
        self.buckets: list[_Bucket] = []
        for item in self.manifesto.get(chave) or []:
            if int(item.get("n_janelas", 0)) <= 0:
                continue
            nome = str(item["nome_bucket"])
            self.buckets.append(_Bucket(sub, nome))
        self.offsets: list[int] = []
        acum = 0
        for bucket in self.buckets:
            self.offsets.append(acum)
            acum += bucket.n_janelas
        self._total = acum

    def __len__(self) -> int:
        return self._total

    def __getitem__(self, indice: int) -> dict[str, Any]:
        if indice < 0 or indice >= self._total:
            raise IndexError(indice)
        lo, hi = 0, len(self.offsets) - 1
        while lo <= hi:
            meio = (lo + hi) // 2
            if self.offsets[meio] <= indice:
                lo = meio + 1
            else:
                hi = meio - 1
        qual = max(0, hi)
        local = indice - self.offsets[qual]
        return self.buckets[qual].janela(local)


def indices_epoca(n: int, epoca: int, semente: int, misturar: bool) -> list[int]:
    """Época 0 segue os buckets. Épocas seguintes embaralham as janelas."""
    if n <= 0:
        return []
    if epoca <= 0 or not misturar:
        return list(range(n))
    ordem = list(range(n))
    random.Random(semente + int(epoca)).shuffle(ordem)
    return ordem


def lr_ibrahim(
    step: int,
    total_steps: int,
    warmup_steps: int,
    lr_pico: float,
    fracao_min: float = FRACA_MIN_LR,
) -> float:
    """Reaquecimento linear e cosseno até `fracao_min` do pico.

    Ibrahim et al. (2024) reaquecem o learning rate no continued pretraining
    e descem de novo até cerca de um décimo do pico, no orçamento desta passagem.
    """
    total = max(1, int(total_steps))
    warmup = max(0, min(int(warmup_steps), total))
    atual = max(0, int(step))
    pico = float(lr_pico)
    piso = pico * float(fracao_min)
    if atual < warmup:
        return pico * float(atual) / float(max(1, warmup))
    progresso = min(1.0, float(atual - warmup) / float(max(1, total - warmup)))
    cosseno = 0.5 * (1.0 + math.cos(math.pi * progresso))
    return piso + (pico - piso) * cosseno


def amostra_lr(
    total_steps: int,
    warmup_steps: int,
    lr_pico: float,
    n: int = 12,
) -> list[dict[str, float]]:
    total = max(1, int(total_steps))
    warmup = max(0, min(int(warmup_steps), total))
    marcas = {0, total}
    if warmup < total:
        marcas.add(warmup)
    amostras = max(2, int(n))
    for i in range(amostras):
        marcas.add(int(round(i * total / (amostras - 1))))
    pontos = []
    for step in sorted(marcas):
        pontos.append(
            {
                "step": int(step),
                "learning_rate": round(lr_ibrahim(step, total, warmup, lr_pico), 10),
            }
        )
    return pontos


def passos_de_merge(total_steps: int, usar_relora: bool) -> list[int]:
    """Três merges, nos quartos do orçamento. Lialin et al. (ICLR 2024)."""
    total = int(total_steps)
    if not usar_relora or total < 8:
        return []
    marcas = []
    for fracao in (0.25, 0.50, 0.75):
        passo = int(total * fracao)
        if 0 < passo < total and passo not in marcas:
            marcas.append(passo)
    return marcas


def compilar_hiperparametros(
    n_janelas_treino: int,
    batch_size: int,
    grad_accum: int,
    epocas: int,
    lr_manual: float | None = None,
    rank: int = RANK_PADRAO,
    alpha: int | None = None,
    usar_relora: bool = True,
    aquecimento_relora: int = 50,
) -> dict[str, Any]:
    """Pico 1e-4 no adaptador, aquecimento de 1% e cosseno até 0,1 do pico.

    O 2,5e-5 do BERT-large não entra: aquele número é ajuste completo de encoder.
    Biderman et al. (TMLR 2024) mediram o CPT com LoRA uma ordem acima do ajuste
    completo, alpha = 2r, em todos os módulos lineares.
    """
    lote = max(1, int(batch_size))
    accum = max(1, int(grad_accum))
    n_epocas = max(1, int(epocas))
    batch_efetivo = lote * accum
    janelas = max(0, int(n_janelas_treino))
    passos_por_epoca = max(1, (janelas + batch_efetivo - 1) // batch_efetivo)
    total_steps = passos_por_epoca * n_epocas
    posto = max(1, int(rank))
    escala = int(alpha) if alpha is not None else posto * 2
    pico = float(lr_manual) if lr_manual is not None else LR_PICO_PADRAO

    if total_steps <= 1:
        warmup_steps = 0
    else:
        warmup_steps = max(1, int(round(total_steps * 0.01)))
        warmup_steps = min(warmup_steps, total_steps - 1)

    merges = passos_de_merge(total_steps, usar_relora)
    aquecimento = max(0, int(aquecimento_relora))
    if merges and aquecimento >= total_steps:
        aquecimento = max(0, total_steps // 10)

    return {
        "objetivo": "clm",
        "otimizacao": "lora_bf16",
        "qlora_4bit": False,
        "batch_efetivo": batch_efetivo,
        "passos_por_epoca": passos_por_epoca,
        "total_steps": total_steps,
        "learning_rate": round(pico, 8),
        "lr_manual": None if lr_manual is None else float(lr_manual),
        "lr_sugerido": LR_PICO_PADRAO,
        "warmup_steps": int(warmup_steps),
        "warmup_fracao": 0.01,
        "lr_scheduler": "cosseno_ibrahim",
        "lr_minimo": round(pico * FRACA_MIN_LR, 10),
        "fracao_min_lr": FRACA_MIN_LR,
        "weight_decay": 0.01,
        "rank": posto,
        "alpha": escala,
        "dropout": 0.0,
        "relora": bool(merges),
        "passos_merge": merges,
        "aquecimento_relora": aquecimento if merges else 0,
        "folhas_lora": list(FOLHAS_LORA),
        "embeddings_treinaveis": False,
        "visao_treinavel": False,
        "sugestao_l40_48gb": {
            "gpus": 1,
            "batch": 1,
            "accum": 32,
            "workers": 4,
            "max_length": 4096,
            "checkpoint_gradiente": True,
            "precisao": "bf16",
        },
        "aviso_lote": (
            "L40 de 48 GB: batch 1, acumulação 32, sequência 4096, "
            "checkpoint de gradiente ligado. Batch 2 só se o pico ficar abaixo de uns 36 GB."
        ),
        "amostra_learning_rate": amostra_lr(total_steps, warmup_steps, pico),
    }


def area_sob_curva(pontos: list[tuple[float, float]]) -> dict[str, float]:
    """Área trapezoidal da curva (x, y). Não é AUC de classificação."""
    ordenados = sorted((float(x), float(y)) for x, y in pontos)
    if not ordenados:
        return {"auc": 0.0, "auc_por_unidade_x": 0.0, "x0": 0.0, "x1": 0.0}
    auc = 0.0
    for (x0, y0), (x1, y1) in zip(ordenados, ordenados[1:]):
        if x1 > x0:
            auc += (x1 - x0) * (y0 + y1) / 2.0
    span = ordenados[-1][0] - ordenados[0][0]
    media = auc / span if span > 0 else ordenados[-1][1]
    return {
        "auc": auc,
        "auc_por_unidade_x": media,
        "x0": ordenados[0][0],
        "x1": ordenados[-1][0],
    }


def eh_visao(nome: str) -> bool:
    partes = nome.split(".")
    return any(parte in PARTES_VISAO for parte in partes)
