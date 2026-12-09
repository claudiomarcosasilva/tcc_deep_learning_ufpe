#!/usr/bin/env python3
"""Smoke test, treino completo, avaliação rica e comparação para classificação de tipo fino.

Pipeline portável e autocontido: lê os buckets `np.memmap` gerados por
`dataset_creator_bert_cls.py` junto aos `schedules/` virtuais por época, usando
`ordenador_buckets_cls.py` (Mega-Batch Length Bucketing) e `telemetria_cls.py`.

Aceita presets ou qualquer pasta de modelo autocontida (`config.json` +
`model.safetensors` + `tokenizer.json` + `tokenizer_config.json`):
  - `stjiris_tapt`         -> `workspace_tapt_l40/saida/modelo_tapt_stj` (67.212)
  - `stjiris_dapt`         -> `dapt_bert/modelo_stj` (67.212)
  - `stjiris_desotimizado` -> `dapt_bert/modelo_stj_desotimizado` (29.794)
  - `bertimbau_dapt`       -> `dapt_bert/modelo_bert` (67.030)

Modos:
  --conferir        Valida modelo, vocabulário, buckets, schedule e LLRD (sem GPU).
  --smoke           Smoke test rápido com estimativa de treino completo na 5060 Ti / L40.
  --treinar         Treino completo (`--confirmar` exigido fora de `/tmp`).
  --avaliar         Avaliação standalone de checkpoint salvo em `validacao` ou `teste`.
  --comparar-raiz   Compara relatórios gerados em `<pasta>/*/relatorio_experimento.json`.
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import os
import random
import shutil
import signal
import socket
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

_PASTA_ATUAL = Path(__file__).resolve().parent
if str(_PASTA_ATUAL) not in sys.path:
    sys.path.insert(0, str(_PASTA_ATUAL))

from ordenador_buckets_cls import (  # noqa: E402
    BatchSamplerEvalCls,
    BatchSamplerOrdenadoPorEpoca,
    CollatorDinamicoCls,
    CorpusBucketsCls,
    carregar_label_map,
)
from telemetria_cls import (  # noqa: E402
    AcumuladorTelemetriaCls,
    calcular_tamanho_pasta_mb,
    coletar_perfil_ambiente,
    contar_parametros,
    diagnosticar_viabilidade_e_melhorias,
    ler_vram_mb,
    otimizar_logit_adjustment,
    resumir_latencias_ms,
)

_BASE_COMUM = _PASTA_ATUAL.parents[1] / "base_comum"
NO_REPOSITORIO_TCC = False
if _BASE_COMUM.is_dir() and str(_BASE_COMUM) not in sys.path:
    sys.path.insert(1, str(_BASE_COMUM))

try:
    from protocolo import REPO, em_demiurgo, gravar  # noqa: E402

    NO_REPOSITORIO_TCC = True
except ImportError:
    REPO = Path(os.environ.get("TCC_REPO") or Path(__file__).resolve().parents[3])

    def em_demiurgo() -> bool:
        host = socket.gethostname().split(".")[0].lower()
        return host.startswith("demiurgo")

    def gravar(pasta_saida: Path, registro: dict[str, Any]) -> None:
        destino = Path(pasta_saida) / "retorno_experimento.jsonl"
        destino.parent.mkdir(parents=True, exist_ok=True)
        with destino.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(registro, ensure_ascii=False) + "\n")


def _ligar_tcc():
    import sys

    for pai in Path(__file__).resolve().parents:
        host = pai / "scripts_experimentos" / "_comum" / "hosts.py"
        if host.is_file():
            raiz = str(pai / "scripts_experimentos")
            if raiz not in sys.path:
                sys.path.insert(0, raiz)
            from _comum.hosts import adiado as _adiado, deposito as _deposito

            return _deposito, _adiado
    raise SystemExit("Defina a variável TCC_DEPOSITO.")


def deposito(*partes):
    return _ligar_tcc()[0](*partes)


def adiado(fabrica):
    return _ligar_tcc()[1](fabrica)


BUCKETS_RAIZ = adiado(lambda: deposito("m5_classificacao", "tipo_fino", "cls_buckets"))
PERFIL_JSON_PADRAO = adiado(
    lambda: deposito(
        "m5_classificacao",
        "tipo_fino",
        "perfil_etiquetas",
        "perfil_etiquetas_finetuning.json",
    )
)

PRESETS_MODELO: dict[str, Path] = {
    "stjiris_tapt": adiado(lambda: deposito("m4_tapt", "tapt_classificacao", "saida", "modelo_tapt_stj")),
    "stjiris_dapt": adiado(lambda: deposito("m3_dapt", "dapt_bert", "modelo_stj")),
    "stjiris_desotimizado": adiado(lambda: deposito("m3_dapt", "dapt_bert", "modelo_stj_desotimizado")),
    "bertimbau_dapt": adiado(lambda: deposito("m3_dapt", "dapt_bert", "modelo_bert")),
}

ESTRATEGIAS_SCHEDULE = (
    "curriculo_ppl_suave",
    "disperso_equilibrado",
    "fases_clean_first",
    "curriculo_ppl_com_cap_md5",
)
PROIBIDOS = ("dados_experimentos", "/datasets", "/volume/sdb2")


# ---------------------------------------------------------------------------
# Utilitários de segurança, I/O e resolução automática de modelo/buckets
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
        tmp.write_text(
            json.dumps(limpo, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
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


def validar_destino_seguro(saida: Path) -> None:
    resolvido = str(saida.resolve())
    for p in PROIBIDOS:
        if p in resolvido:
            raise SystemExit(f"Destino proibido para gravação: {saida}")


def resolver_modelo_e_buckets(
    modelo_arg: str,
    buckets_arg: Path | None,
) -> tuple[str, Path, Path, dict[str, Any], dict[str, Any]]:
    """Resolve preset ou pasta autocontida de modelo e casa com os buckets compatíveis."""
    if modelo_arg in PRESETS_MODELO:
        nome_modelo = modelo_arg
        modelo_dir = PRESETS_MODELO[modelo_arg].resolve()
    else:
        modelo_dir = Path(modelo_arg).resolve()
        nome_modelo = modelo_dir.name

    if not modelo_dir.is_dir():
        raise FileNotFoundError(f"Diretório do modelo não encontrado: {modelo_dir}")

    for req in ("config.json", "tokenizer.json"):
        if not (modelo_dir / req).is_file():
            raise FileNotFoundError(f"Arquivo obrigatório ausente no modelo ({modelo_dir}): {req}")
    if not (modelo_dir / "model.safetensors").is_file() and not (modelo_dir / "pytorch_model.bin").is_file():
        raise FileNotFoundError(f"Pesos ausentes (model.safetensors / pytorch_model.bin) em {modelo_dir}")

    cfg = json.loads((modelo_dir / "config.json").read_text(encoding="utf-8"))
    vocab_modelo = int(cfg.get("vocab_size") or 0)

    if buckets_arg is not None:
        buckets_dir = buckets_arg.resolve()
    else:
        mapa_vocab_padrao = {
            67212: BUCKETS_RAIZ / "stjiris",
            67030: BUCKETS_RAIZ / "bertimbau_large",
            29794: BUCKETS_RAIZ / "stjiris_desotimizado",
        }
        cand = mapa_vocab_padrao.get(vocab_modelo)
        if cand is not None and (cand / "receita_manifesto.json").is_file():
            buckets_dir = cand.resolve()
        else:
            achado = None
            if BUCKETS_RAIZ.is_dir():
                for sub in sorted(BUCKETS_RAIZ.iterdir()):
                    man_p = sub / "receita_manifesto.json"
                    if not man_p.is_file():
                        continue
                    m = json.loads(man_p.read_text(encoding="utf-8"))
                    if int((m.get("tokenizador") or {}).get("vocab_size") or -1) == vocab_modelo:
                        achado = sub
                        break
            if achado is None:
                raise FileNotFoundError(
                    f"Não encontrei buckets compatíveis com vocab_size={vocab_modelo} em {BUCKETS_RAIZ}. "
                    "Informe --buckets explicitamente."
                )
            buckets_dir = achado.resolve()

    man_path = buckets_dir / "receita_manifesto.json"
    if not man_path.is_file():
        raise FileNotFoundError(f"receita_manifesto.json ausente em {buckets_dir}")
    manifesto = json.loads(man_path.read_text(encoding="utf-8"))
    vocab_buckets = int((manifesto.get("tokenizador") or {}).get("vocab_size") or 0)
    if vocab_modelo != vocab_buckets:
        raise SystemExit(
            f"Vocabulário incompatível: modelo ({modelo_dir.name}) tem vocab_size={vocab_modelo}, "
            f"mas buckets ({buckets_dir.name}) usam vocab_size={vocab_buckets}."
        )
    return nome_modelo, modelo_dir, buckets_dir, cfg, manifesto


def _carregar_arquetipos(perfil_json: Path) -> dict[str, str]:
    if not perfil_json.is_file():
        return {}
    bruto = json.loads(perfil_json.read_text(encoding="utf-8"))
    return {
        str(k): str(v.get("arquetipo") or "intermediaria")
        for k, v in (bruto.get("etiquetas") or {}).items()
    }


def _unk_token_id_de_tokenizer_json(modelo_dir: Path) -> int | None:
    tok_cfg = modelo_dir / "tokenizer_config.json"
    unk_tok = "[UNK]"
    if tok_cfg.is_file():
        d = json.loads(tok_cfg.read_text(encoding="utf-8"))
        u = d.get("unk_token")
        if isinstance(u, str) and u:
            unk_tok = u
        elif isinstance(u, dict) and u.get("content"):
            unk_tok = str(u["content"])
    tok_json = json.loads((modelo_dir / "tokenizer.json").read_text(encoding="utf-8"))
    vocab = (tok_json.get("model") or {}).get("vocab") or {}
    if unk_tok in vocab:
        return int(vocab[unk_tok])
    for item in tok_json.get("added_tokens") or []:
        if item.get("content") == unk_tok and isinstance(item.get("id"), int):
            return int(item["id"])
    return None


def _contagem_grupos_llrd(cfg: dict[str, Any], lr: float, lr_cabeca: float, llrd: float) -> dict[str, Any]:
    n_layers = int(cfg.get("num_hidden_layers") or 24)
    lr_emb = lr * (llrd ** n_layers)
    return {
        "num_hidden_layers": n_layers,
        "lr_cabeca": lr_cabeca,
        "lr_topo_encoder": lr,
        "llrd": llrd,
        "lr_base_embeddings": round(lr_emb, 10),
    }


# ---------------------------------------------------------------------------
# Otimizador LLRD, treino, avaliação e Stage-2 cRT
# ---------------------------------------------------------------------------

def construir_otimizador_llrd(
    modelo: Any,
    *,
    lr: float,
    lr_cabeca: float,
    llrd: float,
    weight_decay: float,
) -> Any:
    import torch

    num_layers = int(getattr(modelo.config, "num_hidden_layers", 24))
    no_decay = ("bias", "LayerNorm.weight", "LayerNorm.bias")

    grupos_mapa: dict[tuple[float, float], list[Any]] = {}

    def _add(param: Any, lr_p: float, wd_p: float) -> None:
        grupos_mapa.setdefault((lr_p, wd_p), []).append(param)

    for nome, param in modelo.named_parameters():
        if not param.requires_grad:
            continue
        wd_p = 0.0 if any(nd in nome for nd in no_decay) else weight_decay
        if nome.startswith("classifier") or ".classifier." in nome:
            lr_p = lr_cabeca
        elif "embeddings" in nome:
            lr_p = lr * (llrd ** num_layers)
        elif ".encoder.layer." in nome:
            resto = nome.split(".encoder.layer.", 1)[1]
            idx_str = resto.split(".", 1)[0]
            layer_idx = int(idx_str) if idx_str.isdigit() else 0
            profundidade = max(0, (num_layers - 1) - layer_idx)
            lr_p = lr * (llrd ** profundidade)
        else:
            # pooler / camada intermediária final
            lr_p = lr
        _add(param, lr_p, wd_p)

    spec = [
        {"params": params, "lr": lr_g, "weight_decay": wd_g}
        for (lr_g, wd_g), params in grupos_mapa.items()
        if params
    ]
    if torch.cuda.is_available():
        try:
            return torch.optim.AdamW(spec, fused=True)
        except (TypeError, RuntimeError):
            pass
    return torch.optim.AdamW(spec)


def sondar_lote_otimo_vram(
    *,
    modelo_dir: Path,
    n_labels: int,
    max_len: int,
    device: Any,
    usar_bf16: bool,
    usar_fp16: bool,
    lote_efetivo_alvo: int,
    vram_alvo_frac: float,
    vram_folga_gib: float = 1.0,
    permitir_sem_grad_ckpt: bool = True,
    candidatos: tuple[int, ...] = (8, 10, 12, 14, 16, 18, 20, 24, 32),
) -> dict[str, Any]:
    import torch
    import torch.nn.functional as F
    from transformers import AutoConfig, AutoModelForSequenceClassification

    if not torch.cuda.is_available():
        return {
            "sonda_executada": False,
            "motivo": "CUDA indisponível",
            "batch": int(candidatos[0]),
            "accum": max(1, round(lote_efetivo_alvo / candidatos[0])),
            "lote_efetivo": int(candidatos[0]) * max(1, round(lote_efetivo_alvo / candidatos[0])),
            "usar_gradient_checkpointing": not permitir_sem_grad_ckpt,
            "vram_pico_sonda_gib": 0.0,
            "vram_total_gib": 0.0,
            "vram_folga_gib": float(vram_folga_gib),
            "folga_livre_gib": 0.0,
            "historico": [],
        }

    total_bytes = int(torch.cuda.get_device_properties(device).total_memory)
    total_gib = total_bytes / (1024 ** 3)
    folga_bytes = int(max(0.0, float(vram_folga_gib)) * (1024 ** 3))
    teto_reservado_bytes = max(0, total_bytes - folga_bytes)
    amp_dtype = torch.bfloat16 if usar_bf16 else (torch.float16 if usar_fp16 else torch.float32)
    usar_amp = bool(usar_bf16 or usar_fp16)
    cfg_tmp = AutoConfig.from_pretrained(modelo_dir, num_labels=n_labels, local_files_only=True)
    oom_cls = getattr(torch, "OutOfMemoryError", MemoryError)

    historico: list[dict[str, Any]] = []
    melhor: tuple[int, bool, float, float] | None = None
    modos_ckpt = [False, True] if permitir_sem_grad_ckpt else [True]
    len2 = max(128, (max_len * 3) // 4)

    for usar_ckpt in modos_ckpt:
        modelo_tmp = None
        opt_tmp = None
        try:
            torch.cuda.empty_cache()
            modelo_tmp = AutoModelForSequenceClassification.from_config(cfg_tmp)
            if usar_ckpt and hasattr(modelo_tmp, "gradient_checkpointing_enable"):
                try:
                    modelo_tmp.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
                except TypeError:
                    modelo_tmp.gradient_checkpointing_enable()
            modelo_tmp.to(device)
            modelo_tmp.train()
            try:
                opt_tmp = torch.optim.AdamW(modelo_tmp.parameters(), lr=1e-5, fused=True)
            except (TypeError, RuntimeError):
                opt_tmp = torch.optim.AdamW(modelo_tmp.parameters(), lr=1e-5)

            # Warmup mínimo para materializar estados fp32 do AdamW antes de medir qualquer candidato
            w_inp = w_att = w_lbl = w_out = w_loss = None
            try:
                w_inp = torch.ones((2, 64), dtype=torch.long, device=device)
                w_att = torch.ones((2, 64), dtype=torch.long, device=device)
                w_lbl = torch.zeros((2,), dtype=torch.long, device=device)
                if usar_amp:
                    with torch.autocast("cuda", dtype=amp_dtype):
                        w_out = modelo_tmp(input_ids=w_inp, attention_mask=w_att).logits
                        w_loss = F.cross_entropy(w_out.float(), w_lbl)
                else:
                    w_out = modelo_tmp(input_ids=w_inp, attention_mask=w_att).logits
                    w_loss = F.cross_entropy(w_out.float(), w_lbl)
                w_loss.backward()
                opt_tmp.step()
                opt_tmp.zero_grad(set_to_none=True)
                torch.cuda.synchronize()
            finally:
                del w_inp, w_att, w_lbl, w_out, w_loss
                gc.collect()
                torch.cuda.empty_cache()

            for bs in candidatos:
                try:
                    opt_tmp.zero_grad(set_to_none=True)
                    torch.cuda.empty_cache()
                    torch.cuda.reset_peak_memory_stats()

                    for sub_idx, seq_len in enumerate((max_len, len2)):
                        inp = att = lbls = logits = loss = None
                        try:
                            inp = torch.ones((bs, seq_len), dtype=torch.long, device=device)
                            att = torch.ones((bs, seq_len), dtype=torch.long, device=device)
                            lbls = torch.zeros((bs,), dtype=torch.long, device=device)
                            if usar_amp:
                                with torch.autocast("cuda", dtype=amp_dtype):
                                    logits = modelo_tmp(input_ids=inp, attention_mask=att).logits
                                    loss = F.cross_entropy(logits.float(), lbls)
                            else:
                                logits = modelo_tmp(input_ids=inp, attention_mask=att).logits
                                loss = F.cross_entropy(logits.float(), lbls)
                            loss.backward()
                            if sub_idx == 0:
                                opt_tmp.step()
                            opt_tmp.zero_grad(set_to_none=True)
                        finally:
                            del inp, att, lbls, logits, loss

                    torch.cuda.synchronize()

                    alloc_bytes = int(torch.cuda.max_memory_allocated())
                    res_bytes = int(torch.cuda.max_memory_reserved())
                    alloc_gib = round(alloc_bytes / (1024 ** 3), 3)
                    res_gib = round(res_bytes / (1024 ** 3), 3)
                    folga_livre_gib = round((total_bytes - res_bytes) / (1024 ** 3), 3)
                    frac_alloc = alloc_bytes / max(1, total_bytes)
                    dentro_alvo = (frac_alloc <= vram_alvo_frac) and (res_bytes <= teto_reservado_bytes)

                    print(
                        f"[sonda_vram] grad_ckpt={usar_ckpt} | bs={bs} -> "
                        f"alloc={alloc_gib:.2f} GiB / {total_gib:.2f} GiB ({frac_alloc * 100:.1f}%) "
                        f"| reserved={res_gib:.2f} GiB | folga={folga_livre_gib:.2f} GiB "
                        f"| {'OK' if dentro_alvo else 'ACIMA_ALVO'}",
                        flush=True,
                    )
                    historico.append(
                        {
                            "grad_ckpt": usar_ckpt,
                            "batch": bs,
                            "ok": True,
                            "dentro_alvo": dentro_alvo,
                            "alloc_gib": alloc_gib,
                            "reserved_gib": res_gib,
                            "folga_livre_gib": folga_livre_gib,
                        }
                    )
                    if dentro_alvo:
                        melhor = (bs, usar_ckpt, alloc_gib, folga_livre_gib)
                    else:
                        break
                except Exception as exc:
                    if isinstance(exc, oom_cls) or "out of memory" in str(exc).lower():
                        print(f"[sonda_vram] grad_ckpt={usar_ckpt} | bs={bs} -> OOM", flush=True)
                        historico.append({"grad_ckpt": usar_ckpt, "batch": bs, "ok": False, "oom": True})
                        break
                    raise
                finally:
                    opt_tmp.zero_grad(set_to_none=True)
                    gc.collect()
                    torch.cuda.empty_cache()
        finally:
            del opt_tmp, modelo_tmp
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()

        if melhor is not None:
            break

    if melhor is None:
        melhor = (int(candidatos[0]), True, 0.0, 0.0)

    best_bs, best_ckpt, pico_gib, folga_gib = melhor
    accum = max(1, round(lote_efetivo_alvo / best_bs))
    return {
        "sonda_executada": True,
        "batch": int(best_bs),
        "accum": int(accum),
        "lote_efetivo": int(best_bs * accum),
        "usar_gradient_checkpointing": bool(best_ckpt),
        "vram_pico_sonda_gib": float(pico_gib),
        "vram_total_gib": round(total_gib, 3),
        "vram_alvo_frac": float(vram_alvo_frac),
        "vram_folga_gib": float(vram_folga_gib),
        "folga_livre_gib": float(folga_gib),
        "historico": historico,
    }


def _executar_avaliacao(
    *,
    modelo: Any,
    corpus_eval: CorpusBucketsCls,
    sampler_eval: BatchSamplerEvalCls,
    collator: CollatorDinamicoCls,
    id2label: dict[str, str],
    arquetipos: dict[str, str],
    workers: int,
    device: Any,
    usar_bf16: bool,
    usar_fp16: bool,
    medir_latencia: bool = False,
) -> tuple[dict[str, Any], AcumuladorTelemetriaCls, float, dict[str, Any]]:
    import torch
    from torch.utils.data import DataLoader

    modelo.eval()
    dl_kwargs = {"prefetch_factor": 4} if workers > 0 else {}
    loader = DataLoader(
        corpus_eval,
        batch_sampler=sampler_eval,
        collate_fn=collator,
        num_workers=workers,
        pin_memory=bool(torch.cuda.is_available()),
        persistent_workers=False,
        **dl_kwargs,
    )
    acum = AcumuladorTelemetriaCls(id2label=id2label, arquetipo_por_label=arquetipos)
    amp_dtype = torch.bfloat16 if usar_bf16 else (torch.float16 if usar_fp16 else torch.float32)
    usar_amp = bool(torch.cuda.is_available() and (usar_bf16 or usar_fp16))

    latencias_lote_ms: list[float] = []
    t0 = time.perf_counter()
    with torch.inference_mode():
        for batch in loader:
            inp = batch["input_ids"].to(device, non_blocking=True)
            att = batch["attention_mask"].to(device, non_blocking=True)
            if medir_latencia and torch.cuda.is_available():
                torch.cuda.synchronize()
            tb0 = time.perf_counter()
            if usar_amp:
                with torch.autocast("cuda", dtype=amp_dtype):
                    logits = modelo(input_ids=inp, attention_mask=att).logits
            else:
                logits = modelo(input_ids=inp, attention_mask=att).logits
            if medir_latencia and torch.cuda.is_available():
                torch.cuda.synchronize()
            latencias_lote_ms.append((time.perf_counter() - tb0) * 1000.0)

            acum.atualizar(
                logits_np=logits.float().cpu().numpy(),
                y_true_np=batch["labels"].numpy(),
                flags_np=batch["flags"],
                ppl_np=batch["ppl"],
                rank_ppl_np=batch["rank_ppl"],
                lengths_np=batch["lengths"],
                subtokens_totais=int(batch["subtokens_uteis"]),
                subtokens_unk=int(batch["subtokens_unk"]),
                indices_np=batch["indices"],
            )
    dur_s = max(1e-6, time.perf_counter() - t0)
    metricas = acum.finalizar()

    lat_info: dict[str, Any] = {}
    if medir_latencia:
        # Medir também latência batch=1 (tempo real por peça) em 48 amostras
        lats_bs1: list[float] = []
        n_bs1 = min(48, len(corpus_eval))
        idxs_bs1 = sampler_eval.indices_selecionados[:n_bs1].tolist()
        with torch.inference_mode():
            for idx_item in idxs_bs1:
                b1 = collator([corpus_eval[int(idx_item)]])
                inp = b1["input_ids"].to(device)
                att = b1["attention_mask"].to(device)
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                t1 = time.perf_counter()
                if usar_amp:
                    with torch.autocast("cuda", dtype=amp_dtype):
                        _ = modelo(input_ids=inp, attention_mask=att).logits
                else:
                    _ = modelo(input_ids=inp, attention_mask=att).logits
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                lats_bs1.append((time.perf_counter() - t1) * 1000.0)
        lat_info = {
            "batch_1_ms": resumir_latencias_ms(lats_bs1),
            "batch_eval_ms": resumir_latencias_ms(latencias_lote_ms),
            "docs_por_seg_eval": round(metricas["globais"]["n_docs"] / dur_s, 2),
        }

    return metricas, acum, dur_s, lat_info


def _gerar_grafico_curvas(pontos: list[dict[str, Any]], caminho: Path) -> bool:
    treino = [p for p in pontos if "loss_treino" in p]
    vals = [p for p in pontos if "val_f1_macro" in p]
    if len(treino) < 2:
        return False
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return False

    fig, ax = plt.subplots(2, 1, figsize=(8.5, 6.2), sharex=True)
    ax[0].plot([p["step"] for p in treino], [p["loss_treino"] for p in treino], color="#1f4e79", label="Train loss")
    if vals:
        ax[0].plot([p["step"] for p in vals], [p["val_eval_loss"] for p in vals], "o-", color="#c0392b", label="Val NLL")
    ax[0].set_ylabel("Loss")
    ax[0].legend()
    ax[0].set_title("Loss de Treino e Validação")

    if vals:
        ax[1].plot([p["step"] for p in vals], [p["val_f1_macro"] for p in vals], "o-", color="#1e8449", label="Val F1-Macro")
        ax[1].plot([p["step"] for p in vals], [p["val_f1_inedito"] for p in vals], "s--", color="#d68910", label="Val F1 MD5 inédito")
        ax[1].legend()
    ax[1].set_ylabel("F1-Macro")
    ax[1].set_xlabel("Passo global")
    ax[1].set_title("Evolução de F1-Macro (Global vs MD5 Inéditos)")
    fig.tight_layout()
    caminho.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(caminho, dpi=120)
    plt.close(fig)
    return True


def _gravar_csv_por_classe(por_classe: list[dict[str, Any]], caminho: Path) -> None:
    if not por_classe:
        return
    caminho.parent.mkdir(parents=True, exist_ok=True)
    campos = list(por_classe[0].keys())
    tmp = caminho.with_name(f".{caminho.name}.{os.getpid()}.tmp")
    with tmp.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=campos)
        w.writeheader()
        w.writerows(por_classe)
    os.replace(tmp, caminho)


def _gravar_csv_generico(rows: list[dict[str, Any]], caminho: Path) -> None:
    if not rows:
        return
    caminho.parent.mkdir(parents=True, exist_ok=True)
    campos = list(dict.fromkeys(k for row in rows for k in row.keys()))
    tmp = caminho.with_name(f".{caminho.name}.{os.getpid()}.tmp")
    with tmp.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=campos)
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, caminho)


# ---------------------------------------------------------------------------
# Modo --conferir (sem GPU)
# ---------------------------------------------------------------------------

def executar_conferir(args: argparse.Namespace) -> dict[str, Any]:
    nome_modelo, modelo_dir, buckets_dir, cfg, manifesto = resolver_modelo_e_buckets(
        args.modelo, args.buckets
    )
    label_map = carregar_label_map(buckets_dir)
    n_labels = int(label_map["n_labels_57"] if args.visao == 57 else label_map["n_labels_60"])
    unk_id = _unk_token_id_de_tokenizer_json(modelo_dir)

    corpus_tr = CorpusBucketsCls(buckets_dir, "treino")
    corpus_va = CorpusBucketsCls(buckets_dir, "validacao")
    corpus_te = CorpusBucketsCls(buckets_dir, "teste")

    limite_tr = args.smoke_train_docs if args.smoke else args.limite_train
    limite_va = args.smoke_val_docs if args.smoke else args.limite_val
    limite_te = args.smoke_test_docs if args.smoke else args.limite_test
    epocas = int(args.epocas) if args.epocas is not None else (1 if args.smoke else 3)

    sampler_tr = BatchSamplerOrdenadoPorEpoca(
        corpus=corpus_tr,
        buckets_dir=buckets_dir,
        estrategia=args.schedule,
        batch_size=args.batch,
        visao=args.visao,
        limite_docs=limite_tr,
        mega_batch_mult=args.mega_batch_mult,
        seed=args.seed,
    )
    st_ep1 = sampler_tr.estatisticas_ultima_epoca
    n_passos_epoca = max(1, math.ceil(st_ep1["n_lotes"] / args.accum))

    plano = {
        "modo": "smoke_conferir" if args.smoke else "conferir",
        "modelo_nome": nome_modelo,
        "modelo_dir": str(modelo_dir),
        "tamanho_modelo_mb": calcular_tamanho_pasta_mb(modelo_dir),
        "vocab_size": cfg.get("vocab_size"),
        "unk_token_id": unk_id,
        "buckets_dir": str(buckets_dir),
        "visao_classes": n_labels,
        "schedule": args.schedule,
        "mega_batch_mult": args.mega_batch_mult,
        "epocas": epocas,
        "batch": args.batch,
        "accum": args.accum,
        "lote_efetivo": args.batch * args.accum,
        "passos_otimizacao_epoca1": n_passos_epoca,
        "passos_totais_estimados": n_passos_epoca * epocas,
        "llrd_config": _contagem_grupos_llrd(cfg, args.lr, args.lr_cabeca, args.llrd),
        "label_smoothing": args.label_smoothing,
        "gradient_checkpointing": not args.sem_gradient_checkpointing,
        "docs_disponiveis_buckets": {
            "treino": len(corpus_tr),
            "validacao": len(corpus_va),
            "teste": len(corpus_te),
        },
        "docs_planejados_execucao": {
            "treino": st_ep1["n_docs"],
            "validacao": min(len(corpus_va), limite_va) if limite_va > 0 else len(corpus_va),
            "teste": min(len(corpus_te), limite_te) if limite_te > 0 else len(corpus_te),
        },
        "ordenador_epoca_1": st_ep1,
        "compativel_vocab": True,
    }
    print(json.dumps(plano, ensure_ascii=False, indent=2))
    return plano


# ---------------------------------------------------------------------------
# Execução de treino + smoke + avaliação + relatório
# ---------------------------------------------------------------------------

def _preparar_remapeamento_57(label_map: dict[str, Any]) -> tuple[dict[int, int], dict[str, str]]:
    """Quando --visao 57, remapeia label_id_60 -> 0..56 contíguo."""
    l2id_60 = label_map["label2id_60"]
    l2id_57 = label_map["label2id_57"]
    remap = {int(l2id_60[lbl]): int(idx57) for lbl, idx57 in l2id_57.items()}
    return remap, label_map["id2label_57"]


def _formatar_relatorio_md(rel: dict[str, Any]) -> str:
    viab = rel.get("viabilidade_e_melhorias") or {}
    est_5060 = viab.get("estimativa_treino_completo_gpu_local") or {}
    est_l40 = viab.get("estimativa_l40_48gb_referencia") or {}
    vram = viab.get("vram_gib") or {}
    ev_principal = rel.get("avaliacao_teste") or rel.get("avaliacao_validacao_melhor") or {}
    glob = ev_principal.get("globais") or {}
    md5 = ev_principal.get("por_md5") or {}
    q = ev_principal.get("por_quartil_ppl") or {}
    la = rel.get("logit_adjustment") or {}

    linhas = [
        f"# Relatório Classificação Tipo Fino — `{rel['modelo']['nome']}` ({rel['execucao']['modo']})",
        "",
        f"- **GPU:** {viab.get('gpu_medida')} · **VRAM Pico:** {vram.get('pico_alocado')} / {vram.get('total')} GiB (margem `{vram.get('margem_livre')} GiB`)",
        f"- **Schedule:** `{rel['execucao']['schedule']}` · **Visão:** `{rel['execucao']['visao']}` classes · **Economia padding:** `{rel['ordenador_epoca_1'].get('economia_padding_pct')}%`",
        f"- **Vocab / OOV `[UNK]`:** `{rel['modelo']['vocab_size']}` tokens · taxa `[UNK]` = `{100*float(glob.get('oov_unk_token_rate') or 0):.3f}%`",
        "",
        "## Desempenho",
        "",
        "| Eixo | F1-Macro | Accuracy | Top-3 Acc | NLL |",
        "| --- | ---: | ---: | ---: | ---: |",
        f"| **Global** (`n={glob.get('n_docs')}`) | **{glob.get('f1_macro')}** | {glob.get('accuracy')} | {glob.get('top3_accuracy')} | {glob.get('eval_loss_nll')} |",
        f"| `md5` vistos | {(md5.get('md5_visto') or {}).get('f1_macro')} | {(md5.get('md5_visto') or {}).get('accuracy')} | — | {(md5.get('md5_visto') or {}).get('eval_loss_nll')} |",
        f"| `md5` inéditos | {(md5.get('md5_inedito') or {}).get('f1_macro')} | {(md5.get('md5_inedito') or {}).get('accuracy')} | — | {(md5.get('md5_inedito') or {}).get('eval_loss_nll')} |",
        f"| PPL Q1 (fácil) | {(q.get('Q1_facil') or {}).get('f1_macro')} | {(q.get('Q1_facil') or {}).get('accuracy')} | — | — |",
        f"| PPL Q4 (complexo) | {(q.get('Q4_complexo') or {}).get('f1_macro')} | {(q.get('Q4_complexo') or {}).get('accuracy')} | — | — |",
        "",
        f"- **Calibração:** `ECE = {glob.get('expected_calibration_error_ece')}` · `Brier = {glob.get('brier_score')}` · `ROC-AUC macro = {glob.get('roc_auc_macro_ovr')}` · `PR-AUC macro = {glob.get('pr_auc_macro')}`",
    ]
    if la:
        linhas.append(
            f"- **Logit Adjustment:** `tau* = {la.get('tau_otimo')}` (Val F1-macro `{la.get('f1_macro_sem_ajuste')} -> {la.get('f1_macro_com_ajuste')}`, ganho `{la.get('ganho_f1_macro'):+.4f}`)"
        )
    linhas += [
        "",
        "## Viabilidade & Estimativa de Treino Completo (`198.755` docs)",
        "",
        f"- **Status:** **`{viab.get('status_viabilidade')}`**",
        f"- **Throughput medido:** `{viab['throughput_medido']['docs_por_seg_treino']} docs/s` (`{viab['throughput_medido']['tokens_uteis_por_seg_treino']} tok/s`)",
        f"- **ETA GPU local:** 1 época = **`{est_5060.get('eta_1_epoca_min')} min`** · 3 épocas = **`{est_5060.get('eta_3_epocas_min')} min`** (`{est_5060.get('eta_3_epocas_horas')} h`)",
        f"- **ETA ref. L40 (48 GB):** 3 épocas ≈ **`{est_l40.get('eta_3_epocas_min')} min`**",
        "",
        "### Possíveis melhorias diagnosticadas",
        "",
    ]
    for sug in viab.get("sugestoes_melhoria") or []:
        linhas.append(f"- {sug}")
    return "\n".join(linhas) + "\n"


def executar_treino_ou_smoke(args: argparse.Namespace) -> int:
    import torch
    import torch.nn.functional as F
    from torch.utils.data import DataLoader
    from transformers import AutoModelForSequenceClassification, get_cosine_schedule_with_warmup

    validar_destino_seguro(args.saida)
    if em_demiurgo() and not args.permitir_demiurgo:
        raise SystemExit(
            "O Demiurgo-dev (GPU 6 GB) não roda treino nem smoke em GPU. "
            "Rode no Neuron (/srv/virtual_env/tcc/bin/python3) ou use --conferir aqui."
        )
    if args.treinar and not args.smoke and not str(args.saida.resolve()).startswith("/tmp/") and not args.confirmar:
        raise SystemExit("Treino completo (--treinar) fora de /tmp exige --confirmar.")

    t_global = time.perf_counter()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True

    nome_modelo, modelo_dir, buckets_dir, cfg, manifesto = resolver_modelo_e_buckets(
        args.modelo, args.buckets
    )
    label_map = carregar_label_map(buckets_dir)
    arquetipos = _carregar_arquetipos(PERFIL_JSON_PADRAO)
    unk_id = _unk_token_id_de_tokenizer_json(modelo_dir)
    pad_id = int((manifesto.get("tokenizador") or {}).get("pad_token_id") or 0)
    max_len = int((manifesto.get("receita") or {}).get("max_length") or 512)

    if args.visao == 57:
        remap_57, id2label = _preparar_remapeamento_57(label_map)
        n_labels = 57
        priors_vec = np.array(
            [label_map["prior_log_prob"][id2label[str(i)]] for i in range(57)], dtype=np.float32
        )
    else:
        remap_57 = None
        id2label = label_map["id2label_60"]
        n_labels = int(label_map["n_labels_60"])
        priors_vec = np.array(
            [label_map["prior_log_prob"][id2label[str(i)]] for i in range(n_labels)], dtype=np.float32
        )

    corpus_tr = CorpusBucketsCls(buckets_dir, "treino")
    corpus_va = CorpusBucketsCls(buckets_dir, "validacao")
    corpus_te = CorpusBucketsCls(buckets_dir, "teste")

    eh_smoke = bool(args.smoke)
    epocas = int(args.epocas) if args.epocas is not None else (1 if eh_smoke else 3)
    lim_tr = args.smoke_train_docs if eh_smoke else args.limite_train
    lim_va = args.smoke_val_docs if eh_smoke else args.limite_val
    lim_te = args.smoke_test_docs if eh_smoke else args.limite_test
    usar_logit_adj = eh_smoke or args.logit_adjustment
    if args.sem_logit_adjustment:
        usar_logit_adj = False

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    usar_bf16 = bool(torch.cuda.is_available() and torch.cuda.is_bf16_supported())
    usar_fp16 = bool(torch.cuda.is_available() and not usar_bf16)
    amp_dtype = torch.bfloat16 if usar_bf16 else (torch.float16 if usar_fp16 else torch.float32)

    batch_treino = int(args.batch)
    accum_treino = int(args.accum)
    usar_grad_ckpt = not bool(args.sem_gradient_checkpointing)
    sonda_vram_info: dict[str, Any] | None = None
    if args.auto_batch_vram and torch.cuda.is_available():
        sonda_vram_info = sondar_lote_otimo_vram(
            modelo_dir=modelo_dir,
            n_labels=n_labels,
            max_len=max_len,
            device=device,
            usar_bf16=usar_bf16,
            usar_fp16=usar_fp16,
            lote_efetivo_alvo=args.lote_efetivo_alvo,
            vram_alvo_frac=args.vram_alvo_frac,
            vram_folga_gib=args.vram_folga_gib,
            permitir_sem_grad_ckpt=bool(args.sem_gradient_checkpointing),
        )
        if sonda_vram_info.get("sonda_executada"):
            batch_treino = int(sonda_vram_info["batch"])
            accum_treino = int(sonda_vram_info["accum"])
            usar_grad_ckpt = bool(sonda_vram_info["usar_gradient_checkpointing"])
            print(
                f"[sonda_vram] Selecionado: batch={batch_treino} | accum={accum_treino} | "
                f"lote_efetivo={batch_treino * accum_treino} | grad_ckpt={usar_grad_ckpt} | "
                f"pico_sonda={sonda_vram_info['vram_pico_sonda_gib']} GiB | "
                f"folga={sonda_vram_info['folga_livre_gib']} GiB",
                flush=True,
            )

    sampler_tr = BatchSamplerOrdenadoPorEpoca(
        corpus=corpus_tr,
        buckets_dir=buckets_dir,
        estrategia=args.schedule,
        batch_size=batch_treino,
        visao=args.visao,
        limite_docs=lim_tr,
        mega_batch_mult=args.mega_batch_mult,
        seed=args.seed,
    )
    sampler_va = BatchSamplerEvalCls(
        corpus=corpus_va, batch_size=args.batch_eval, visao=args.visao, limite_docs=lim_va, seed=args.seed
    )
    sampler_te = BatchSamplerEvalCls(
        corpus=corpus_te, batch_size=args.batch_eval, visao=args.visao, limite_docs=lim_te, seed=args.seed
    )

    collator = CollatorDinamicoCls(
        pad_token_id=pad_id, max_length=max_len, pad_multiplo=8, unk_token_id=unk_id
    )

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    modelo = AutoModelForSequenceClassification.from_pretrained(
        modelo_dir,
        num_labels=n_labels,
        id2label={int(k): str(v) for k, v in id2label.items()},
        label2id={str(v): int(k) for k, v in id2label.items()},
        ignore_mismatched_sizes=True,
        local_files_only=True,
    )
    if usar_grad_ckpt and hasattr(modelo, "gradient_checkpointing_enable"):
        try:
            modelo.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        except TypeError:
            modelo.gradient_checkpointing_enable()
    modelo.to(device)

    torch_compile_ativo = False
    if args.torch_compile and hasattr(torch, "compile"):
        try:
            modelo = torch.compile(modelo, dynamic=True)
            torch_compile_ativo = True
            print("[cls] torch.compile(dynamic=True) ativado.", flush=True)
        except Exception as exc:
            print(f"[aviso] torch.compile falhou ({exc}); seguindo sem compilação.", flush=True)

    modelo_base = getattr(modelo, "_orig_mod", modelo)
    otimizador = construir_otimizador_llrd(
        modelo_base, lr=args.lr, lr_cabeca=args.lr_cabeca, llrd=args.llrd, weight_decay=args.weight_decay
    )

    passos_totais = 0
    stats_epocas_sampler = []
    for ep in range(1, epocas + 1):
        st_ep = sampler_tr.definir_epoca(ep)
        stats_epocas_sampler.append(st_ep)
        passos_totais += max(1, math.ceil(st_ep["n_lotes"] / accum_treino))
    sampler_tr.definir_epoca(1)

    warmup_steps = min(passos_totais - 1, max(10, int(passos_totais * args.warmup_ratio))) if passos_totais > 20 else 0
    scheduler = get_cosine_schedule_with_warmup(otimizador, warmup_steps, max(1, passos_totais))

    args.saida.mkdir(parents=True, exist_ok=True)
    melhor_dir = args.saida / "melhor_checkpoint"
    ultimo_dir = args.saida / "ultimo_checkpoint"
    estado_interrupcao = {"parar": False}

    def _on_sig(_sig, _frame):
        estado_interrupcao["parar"] = True
        print("\n[sinal] Interrupção solicitada — finalizando passo e salvando estado...", flush=True)

    for s_nome in ("SIGINT", "SIGTERM"):
        sig_cod = getattr(signal, s_nome, None)
        if sig_cod is not None and signal.getsignal(sig_cod) != signal.SIG_IGN:
            signal.signal(sig_cod, _on_sig)

    curvas: list[dict[str, Any]] = []
    melhor_f1 = -1.0
    melhor_metricas_val: dict[str, Any] = {}
    melhor_acum_val: AcumuladorTelemetriaCls | None = None
    melhor_state_cpu: dict[str, Any] | None = None
    melhor_tempo_val_s = 0.0

    passo_global = 0
    docs_treino_proc = 0
    tokens_uteis_treino_proc = 0
    t_treino_ini = time.perf_counter()

    print(
        f"[cls] Iniciando {'SMOKE' if eh_smoke else 'TREINO'} | modelo={nome_modelo} | "
        f"schedule={args.schedule} | visao={n_labels} | docs_ep1={stats_epocas_sampler[0]['n_docs']:,} | "
        f"passos={passos_totais} | econ_pad={stats_epocas_sampler[0]['economia_padding_pct']}%",
        flush=True,
    )

    for ep in range(1, epocas + 1):
        st_ep = sampler_tr.definir_epoca(ep)
        n_lotes_ep = len(sampler_tr)
        eval_cada_lotes = (
            max(1, int(round(n_lotes_ep * args.eval_cada_frac_epoca)))
            if args.eval_cada_frac_epoca > 0
            else n_lotes_ep
        )

        dl_kwargs_tr = {"prefetch_factor": 4} if args.workers > 0 else {}
        loader_tr = DataLoader(
            corpus_tr,
            batch_sampler=sampler_tr,
            collate_fn=collator,
            num_workers=args.workers,
            pin_memory=bool(torch.cuda.is_available()),
            persistent_workers=False,
            **dl_kwargs_tr,
        )

        modelo.train()
        otimizador.zero_grad(set_to_none=True)
        loss_acum = 0.0
        lotes_desde_log = 0

        for idx_lote, batch in enumerate(loader_tr, 1):
            inp = batch["input_ids"].to(device, non_blocking=True)
            att = batch["attention_mask"].to(device, non_blocking=True)
            lbls = batch["labels"]
            if remap_57 is not None:
                lbls = torch.tensor([remap_57[int(x)] for x in lbls.tolist()], dtype=torch.long)
            lbls = lbls.to(device, non_blocking=True)

            if torch.cuda.is_available() and (usar_bf16 or usar_fp16):
                with torch.autocast("cuda", dtype=amp_dtype):
                    logits = modelo(input_ids=inp, attention_mask=att).logits
                    per_ex = F.cross_entropy(
                        logits.float(), lbls, label_smoothing=args.label_smoothing, reduction="none"
                    )
            else:
                logits = modelo(input_ids=inp, attention_mask=att).logits
                per_ex = F.cross_entropy(
                    logits.float(), lbls, label_smoothing=args.label_smoothing, reduction="none"
                )

            if ep == 1 and args.peso_curriculo > 0.0:
                rnks_t = torch.from_numpy(batch["rank_ppl"]).to(device)
                pesos_ex = torch.clamp(1.0 - args.peso_curriculo * (rnks_t - 0.5), min=0.25, max=1.75)
                loss = (per_ex * pesos_ex).mean()
            else:
                loss = per_ex.mean()

            loss_scaled = loss / accum_treino
            loss_scaled.backward()
            loss_acum += float(loss.item())
            lotes_desde_log += 1
            docs_treino_proc += int(inp.size(0))
            tokens_uteis_treino_proc += int(batch["subtokens_uteis"])

            fechou_accum = (idx_lote % accum_treino == 0) or (idx_lote == n_lotes_ep)
            if fechou_accum:
                torch.nn.utils.clip_grad_norm_(modelo.parameters(), 1.0)
                otimizador.step()
                scheduler.step()
                otimizador.zero_grad(set_to_none=True)
                passo_global += 1

                if passo_global == 1 or passo_global % args.logging_steps == 0:
                    loss_med = loss_acum / max(1, lotes_desde_log)
                    lr_cur = float(scheduler.get_last_lr()[0])
                    curvas.append(
                        {
                            "step": passo_global,
                            "epoch": round(ep - 1 + idx_lote / max(1, n_lotes_ep), 3),
                            "loss_treino": round(loss_med, 5),
                            "lr": lr_cur,
                        }
                    )
                    print(
                        f"  [ep {ep}/{epocas} | step {passo_global}/{passos_totais}] "
                        f"loss={loss_med:.4f} | lr={lr_cur:.2e}",
                        flush=True,
                    )
                    loss_acum = 0.0
                    lotes_desde_log = 0

            deve_eval = (idx_lote % eval_cada_lotes == 0) or (idx_lote == n_lotes_ep) or estado_interrupcao["parar"]
            if deve_eval:
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                m_val, acum_val, t_val_s, _ = _executar_avaliacao(
                    modelo=modelo,
                    corpus_eval=corpus_va,
                    sampler_eval=sampler_va,
                    collator=collator,
                    id2label=id2label,
                    arquetipos=arquetipos,
                    workers=args.workers,
                    device=device,
                    usar_bf16=usar_bf16,
                    usar_fp16=usar_fp16,
                    medir_latencia=False,
                )
                modelo.train()
                f1_val = float(m_val["globais"]["f1_macro"])
                f1_in = (m_val["por_md5"]["md5_inedito"] or {}).get("f1_macro")
                curvas.append(
                    {
                        "step": passo_global,
                        "epoch": round(ep - 1 + idx_lote / max(1, n_lotes_ep), 3),
                        "val_f1_macro": f1_val,
                        "val_f1_inedito": f1_in,
                        "val_accuracy": m_val["globais"]["accuracy"],
                        "val_eval_loss": m_val["globais"]["eval_loss_nll"],
                    }
                )
                print(
                    f"  [EVAL ep {ep} step {passo_global}] val_f1_macro={f1_val:.4f} | "
                    f"val_f1_inedito={f1_in} | val_acc={m_val['globais']['accuracy']:.4f} | t_eval={t_val_s:.1f}s",
                    flush=True,
                )
                if f1_val > melhor_f1:
                    melhor_f1 = f1_val
                    melhor_metricas_val = m_val
                    melhor_acum_val = acum_val
                    melhor_tempo_val_s = t_val_s
                    if args.sem_salvar_checkpoint:
                        melhor_state_cpu = {k: v.detach().cpu() for k, v in modelo_base.state_dict().items()}
                    else:
                        melhor_dir.mkdir(parents=True, exist_ok=True)
                        modelo_base.save_pretrained(melhor_dir)
                        # Copiar arquivos de tokenizador para manter checkpoint 100% autocontido
                        for tok_fn in ("tokenizer.json", "tokenizer_config.json", "vocab.txt", "special_tokens_map.json"):
                            src_t = modelo_dir / tok_fn
                            if src_t.is_file():
                                shutil.copy2(src_t, melhor_dir / tok_fn)

            if estado_interrupcao["parar"]:
                break

        if not args.sem_salvar_checkpoint and not args.sem_salvar_ultimo_checkpoint:
            ultimo_dir.mkdir(parents=True, exist_ok=True)
            modelo_base.save_pretrained(ultimo_dir)
        if estado_interrupcao["parar"]:
            break

    dur_treino_s = max(1e-6, time.perf_counter() - t_treino_ini)
    docs_s_treino = docs_treino_proc / dur_treino_s
    toks_s_treino = tokens_uteis_treino_proc / dur_treino_s

    # Restaurar melhor checkpoint antes do Stage-2 e avaliação de teste
    if melhor_state_cpu is not None:
        modelo_base.load_state_dict(melhor_state_cpu)
        del melhor_state_cpu
    elif not args.sem_salvar_checkpoint and melhor_dir.is_dir():
        del otimizador, scheduler, modelo, modelo_base
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        modelo = AutoModelForSequenceClassification.from_pretrained(melhor_dir, local_files_only=True).to(device)
        modelo_base = getattr(modelo, "_orig_mod", modelo)

    # Logit Adjustment pós-treino otimizado em val
    logit_adj_info = None
    if usar_logit_adj and melhor_acum_val is not None:
        vet_val = melhor_acum_val.obter_vetores()
        y_val_arr = vet_val["y_true"]
        if remap_57 is not None:
            y_val_arr = np.array([remap_57[int(x)] for x in y_val_arr.tolist()], dtype=np.int64)
        logit_adj_info = otimizar_logit_adjustment(
            logits_val=vet_val["logits"],
            y_val=y_val_arr,
            prior_log_prob_vec=priors_vec,
        )
        print(
            f"[logit_adj] tau*={logit_adj_info['tau_otimo']} | "
            f"val F1: {logit_adj_info['f1_macro_sem_ajuste']:.4f} -> "
            f"{logit_adj_info['f1_macro_com_ajuste']:.4f}",
            flush=True,
        )

    # Avaliação no teste
    avaliacao_teste = None
    avaliacao_teste_adj = None
    latencia_info: dict[str, Any] = {}
    erros_nominais: list[dict[str, Any]] = []
    if args.avaliar_teste and len(sampler_te) > 0:
        m_te, acum_te, _t_te_s, latencia_info = _executar_avaliacao(
            modelo=modelo,
            corpus_eval=corpus_te,
            sampler_eval=sampler_te,
            collator=collator,
            id2label=id2label,
            arquetipos=arquetipos,
            workers=args.workers,
            device=device,
            usar_bf16=usar_bf16,
            usar_fp16=usar_fp16,
            medir_latencia=True,
        )
        avaliacao_teste = m_te
        docs_meta_te = corpus_te.carregar_docs_meta()
        erros_nominais = acum_te.extrair_erros_nominais(docs_meta=docs_meta_te, limite=100)

        if logit_adj_info and logit_adj_info["tau_otimo"] != 0.0:
            vet_te = acum_te.obter_vetores()
            logits_adj = vet_te["logits"] - (float(logit_adj_info["tau_otimo"]) * priors_vec[None, :])
            acum_adj = AcumuladorTelemetriaCls(id2label=id2label, arquetipo_por_label=arquetipos)
            acum_adj.atualizar(
                logits_np=logits_adj,
                y_true_np=vet_te["y_true"],
                flags_np=vet_te["flags"],
                ppl_np=vet_te["ppl"],
                rank_ppl_np=vet_te["rank_ppl"],
                lengths_np=vet_te["lengths"],
                subtokens_totais=acum_te.subtokens_totais,
                subtokens_unk=acum_te.subtokens_unk,
            )
            avaliacao_teste_adj = acum_adj.finalizar()

    vram_info = ler_vram_mb()
    perfil_amb = coletar_perfil_ambiente()
    params_info = contar_parametros(modelo_base)

    metricas_para_diag = avaliacao_teste or melhor_metricas_val
    viabilidade = diagnosticar_viabilidade_e_melhorias(
        docs_por_seg_treino=docs_s_treino,
        tokens_uteis_por_seg_treino=toks_s_treino,
        n_docs_treino_total=len(corpus_tr),
        n_docs_val_total=len(corpus_va),
        tempo_eval_val_amostra_s=melhor_tempo_val_s,
        n_docs_val_amostra=(melhor_metricas_val.get("globais") or {}).get("n_docs", 0),
        epocas_alvo=3,
        vram_info=vram_info,
        metricas_principais=metricas_para_diag,
        economia_padding_pct=stats_epocas_sampler[0].get("economia_padding_pct"),
        logit_adj_info=logit_adj_info,
        gpu_nome=(perfil_amb.get("gpu") or {}).get("nome"),
        gradient_checkpointing=usar_grad_ckpt,
        batch_por_passo=batch_treino,
    )

    relatorio = {
        "criado_em": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "duracao_total_segundos": round(time.perf_counter() - t_global, 2),
        "ambiente": perfil_amb,
        "modelo": {
            "nome": nome_modelo,
            "dir": str(modelo_dir),
            "vocab_size": int(cfg.get("vocab_size") or 0),
            "unk_token_id": unk_id,
            "tamanho_pasta_mb": calcular_tamanho_pasta_mb(modelo_dir),
            "parametros": params_info,
        },
        "execucao": {
            "modo": "smoke" if eh_smoke else "treinar",
            "visao": n_labels,
            "buckets_dir": str(buckets_dir),
            "schedule": args.schedule,
            "epocas": epocas,
            "batch": batch_treino,
            "accum": accum_treino,
            "lote_efetivo": batch_treino * accum_treino,
            "lr": args.lr,
            "lr_cabeca": args.lr_cabeca,
            "llrd": args.llrd,
            "label_smoothing": args.label_smoothing,
            "gradient_checkpointing": usar_grad_ckpt,
            "auto_batch_vram": bool(args.auto_batch_vram),
            "sonda_vram": sonda_vram_info,
            "torch_compile": torch_compile_ativo,
            "prefetch_factor": 4 if args.workers > 0 else None,
            "bf16": usar_bf16,
            "docs_treino_processados": docs_treino_proc,
            "tokens_uteis_processados": tokens_uteis_treino_proc,
            "duracao_treino_segundos": round(dur_treino_s, 2),
        },
        "ordenador_epoca_1": stats_epocas_sampler[0],
        "vram_mb": vram_info,
        "latencia_inferencia": latencia_info,
        "curvas": curvas,
        "avaliacao_validacao_melhor": melhor_metricas_val,
        "logit_adjustment": logit_adj_info,
        "avaliacao_teste": avaliacao_teste,
        "avaliacao_teste_logit_adjusted": avaliacao_teste_adj,
        "viabilidade_e_melhorias": viabilidade,
    }

    gravar_json_atomico(args.saida / "relatorio_experimento.json", relatorio)
    gravar_texto_atomico(args.saida / "relatorio_experimento.md", _formatar_relatorio_md(relatorio))
    _gravar_csv_generico(curvas, args.saida / "curvas_treino.csv")
    _gerar_grafico_curvas(curvas, args.saida / "curvas_treino.png")

    por_cls_src = (avaliacao_teste or melhor_metricas_val).get("por_classe") or []
    conf_src = (avaliacao_teste or melhor_metricas_val).get("top_30_confusoes") or []
    _gravar_csv_por_classe(por_cls_src, args.saida / "por_classe.csv")
    _gravar_csv_generico(conf_src, args.saida / "confusoes_top30.csv")

    if erros_nominais:
        err_path = args.saida / "erros_nominais_teste.jsonl"
        err_path.write_text(
            "\n".join(json.dumps(e, ensure_ascii=False) for e in erros_nominais) + "\n",
            encoding="utf-8",
        )

    if (not eh_smoke or args.registrar_retorno) and not args.sem_registrar_retorno:
        m_reg = (avaliacao_teste or melhor_metricas_val).get("globais") or {}
        m_ined = ((avaliacao_teste or melhor_metricas_val).get("por_md5") or {}).get("md5_inedito") or {}
        gravar(
            deposito("m5_classificacao", "tipo_fino"),
            {
                "ponto": f"{nome_modelo}_{args.schedule}_{'smoke' if eh_smoke else 'full'}",
                "registrado_em": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "metricas": {
                    "f1_macro": m_reg.get("f1_macro"),
                    "f1_macro_md5_inedito": m_ined.get("f1_macro"),
                    "f1_weighted": m_reg.get("f1_weighted"),
                    "accuracy": m_reg.get("accuracy"),
                },
            },
        )

    print(
        f"[concluido] {nome_modelo} | f1_macro={(metricas_para_diag.get('globais') or {}).get('f1_macro')} | "
        f"vram_pico={viabilidade['vram_gib']['pico_alocado']} GiB | "
        f"ETA_3ep_5060={viabilidade['estimativa_treino_completo_gpu_local']['eta_3_epocas_min']} min | "
        f"status={viabilidade['status_viabilidade']} -> {args.saida}",
        flush=True,
    )
    del modelo
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return 0


# ---------------------------------------------------------------------------
# Modo --avaliar e Modo --comparar-raiz
# ---------------------------------------------------------------------------

def executar_avaliar_standalone(args: argparse.Namespace) -> int:
    import torch
    from transformers import AutoModelForSequenceClassification

    validar_destino_seguro(args.saida)
    nome_modelo, modelo_dir, buckets_dir, _cfg, manifesto = resolver_modelo_e_buckets(
        args.modelo, args.buckets
    )
    label_map = carregar_label_map(buckets_dir)
    arquetipos = _carregar_arquetipos(PERFIL_JSON_PADRAO)
    unk_id = _unk_token_id_de_tokenizer_json(modelo_dir)
    pad_id = int((manifesto.get("tokenizador") or {}).get("pad_token_id") or 0)
    max_len = int((manifesto.get("receita") or {}).get("max_length") or 512)
    id2label = label_map["id2label_57"] if args.visao == 57 else label_map["id2label_60"]

    split_alvo = "validacao" if args.split_eval in ("val", "validacao") else "teste"
    corpus_ev = CorpusBucketsCls(buckets_dir, split_alvo)
    sampler_ev = BatchSamplerEvalCls(
        corpus=corpus_ev, batch_size=args.batch_eval, visao=args.visao, limite_docs=args.limite_test, seed=args.seed
    )
    collator = CollatorDinamicoCls(pad_token_id=pad_id, max_length=max_len, pad_multiplo=8, unk_token_id=unk_id)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    usar_bf16 = bool(torch.cuda.is_available() and torch.cuda.is_bf16_supported())
    usar_fp16 = bool(torch.cuda.is_available() and not usar_bf16)
    modelo = AutoModelForSequenceClassification.from_pretrained(modelo_dir, local_files_only=True).to(device)

    metricas, acum, dur_s, lat_info = _executar_avaliacao(
        modelo=modelo,
        corpus_eval=corpus_ev,
        sampler_eval=sampler_ev,
        collator=collator,
        id2label=id2label,
        arquetipos=arquetipos,
        workers=args.workers,
        device=device,
        usar_bf16=usar_bf16,
        usar_fp16=usar_fp16,
        medir_latencia=True,
    )
    out = {
        "modelo": nome_modelo,
        "split": split_alvo,
        "duracao_segundos": round(dur_s, 2),
        "latencia_inferencia": lat_info,
        "metricas": metricas,
    }
    gravar_json_atomico(args.saida / f"avaliacao_{split_alvo}.json", out)
    _gravar_csv_por_classe(metricas["por_classe"], args.saida / f"por_classe_{split_alvo}.csv")
    print(json.dumps({"globais": metricas["globais"], "por_md5": metricas["por_md5"]}, ensure_ascii=False, indent=2))
    return 0


def executar_comparacao(args: argparse.Namespace) -> int:
    caminhos: list[Path] = []
    if args.comparar_raiz is not None:
        raiz = args.comparar_raiz.resolve()
        caminhos.extend(sorted(raiz.rglob("relatorio_experimento.json")))
        saida_comp = args.saida if args.saida != Path(".") else raiz
    else:
        for p in args.comparar or []:
            cand = p / "relatorio_experimento.json" if p.is_dir() else p
            if cand.is_file():
                caminhos.append(cand.resolve())
        saida_comp = args.saida

    if not caminhos:
        raise SystemExit("Nenhum relatorio_experimento.json encontrado para comparar.")

    linhas_comp: list[dict[str, Any]] = []
    for rel_p in caminhos:
        r = json.loads(rel_p.read_text(encoding="utf-8"))
        ev = r.get("avaliacao_teste") or r.get("avaliacao_validacao_melhor") or {}
        glob = ev.get("globais") or {}
        md5 = ev.get("por_md5") or {}
        q = ev.get("por_quartil_ppl") or {}
        orig = ev.get("por_origem_rotulo") or {}
        viab = r.get("viabilidade_e_melhorias") or {}
        est_local = viab.get("estimativa_treino_completo_gpu_local") or {}
        est_l40 = viab.get("estimativa_l40_48gb_referencia") or {}
        vram = viab.get("vram_gib") or {}
        lat1 = (r.get("latencia_inferencia") or {}).get("batch_1_ms") or {}
        la = r.get("logit_adjustment") or {}
        ev_adj = (r.get("avaliacao_teste_logit_adjusted") or {}).get("globais") or {}

        linhas_comp.append(
            {
                "modelo": r["modelo"]["nome"],
                "pasta": rel_p.parent.name,
                "vocab_size": r["modelo"]["vocab_size"],
                "oov_unk_pct": round(100.0 * float(glob.get("oov_unk_token_rate") or 0.0), 4),
                "f1_macro": glob.get("f1_macro"),
                "f1_macro_logit_adj": ev_adj.get("f1_macro"),
                "f1_md5_visto": (md5.get("md5_visto") or {}).get("f1_macro"),
                "f1_md5_inedito": (md5.get("md5_inedito") or {}).get("f1_macro"),
                "delta_md5_gap": md5.get("delta_f1_macro_visto_menos_inedito"),
                "f1_q1_facil": (q.get("Q1_facil") or {}).get("f1_macro"),
                "f1_q4_complexo": (q.get("Q4_complexo") or {}).get("f1_macro"),
                "f1_cauda": (orig.get("cauda_reconvergida") or {}).get("f1_macro"),
                "accuracy": glob.get("accuracy"),
                "top3_acc": glob.get("top3_accuracy"),
                "ece": glob.get("expected_calibration_error_ece"),
                "roc_auc_macro": glob.get("roc_auc_macro_ovr"),
                "pr_auc_macro": glob.get("pr_auc_macro"),
                "tau_logit_adj": la.get("tau_otimo"),
                "vram_pico_gib": vram.get("pico_alocado"),
                "docs_seg_treino": (viab.get("throughput_medido") or {}).get("docs_por_seg_treino"),
                "eta_3ep_5060_min": est_local.get("eta_3_epocas_min"),
                "eta_3ep_l40_min": est_l40.get("eta_3_epocas_min"),
                "latencia_b1_p50_ms": lat1.get("p50"),
                "latencia_b1_p95_ms": lat1.get("p95"),
                "status_viabilidade": viab.get("status_viabilidade"),
            }
        )

    linhas_comp.sort(key=lambda x: -(float(x["f1_macro"] or -1.0)))

    validar_destino_seguro(saida_comp)
    saida_comp.mkdir(parents=True, exist_ok=True)
    _gravar_csv_generico(linhas_comp, saida_comp / "comparativo_modelos.csv")
    gravar_json_atomico(
        saida_comp / "comparativo_modelos.json",
        {"gerado_em": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "ranking": linhas_comp},
    )

    def _fmt(val: Any, casas: int = 4) -> str:
        if val is None:
            return "—"
        if isinstance(val, (int, float)):
            return f"{float(val):.{casas}f}"
        return str(val)

    md = [
        "# Comparativo de Modelos — Classificação Tipo Fino (Smoke RTX 5060 Ti)",
        "",
        "| Modelo | Vocab | OOV % | F1-Macro | F1 (+LA) | F1 MD5 inédito | F1 Q4 PPL | ECE | VRAM (GiB) | ETA 3ép 5060 | ETA 3ép L40 | p50 (ms) | Viabilidade |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for r in linhas_comp:
        md.append(
            f"| `{r['modelo']}` | {r['vocab_size']:,} | {r['oov_unk_pct']:.3f}% | "
            f"**{_fmt(r['f1_macro'])}** | {_fmt(r['f1_macro_logit_adj'])} | {_fmt(r['f1_md5_inedito'])} | "
            f"{_fmt(r['f1_q4_complexo'])} | {_fmt(r['ece'])} | {_fmt(r['vram_pico_gib'], 2)} | "
            f"{_fmt(r['eta_3ep_5060_min'], 1)}m | {_fmt(r['eta_3ep_l40_min'], 1)}m | {_fmt(r['latencia_b1_p50_ms'], 1)} | `{r['status_viabilidade']}` |"
        )
    if linhas_comp:
        vencedor = linhas_comp[0]
        md += [
            "",
            f"## Líder atual: `{vencedor['modelo']}` (`F1-Macro = {_fmt(vencedor['f1_macro'])}`, `F1 MD5 inédito = {_fmt(vencedor['f1_md5_inedito'])}`)",
        ]
    md_texto = "\n".join(md) + "\n"
    gravar_texto_atomico(saida_comp / "comparativo_modelos.md", md_texto)
    print(md_texto)
    return 0


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def construir_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Treino, smoke test e comparação de modelos para classificação de tipo fino (taxonomia_v1)."
    )
    p.add_argument(
        "--modelo",
        default="stjiris_tapt",
        help="Preset (stjiris_tapt | stjiris_dapt | stjiris_desotimizado | bertimbau_dapt) ou caminho de pasta autocontida.",
    )
    p.add_argument("--buckets", type=Path, default=None, help="Opcional: força pasta de buckets (auto-detectada via vocab_size).")
    p.add_argument(
        "--saida",
        type=Path,
        default=None,
        help="Padrão: $TCC_DEPOSITO/m5_classificacao/tipo_fino/execucao_padrao",
    )
    p.add_argument("--visao", type=int, choices=(60, 57), default=60)
    p.add_argument("--schedule", choices=ESTRATEGIAS_SCHEDULE, default="curriculo_ppl_suave")
    p.add_argument("--mega-batch-mult", type=int, default=64)

    p.add_argument("--epocas", type=int, default=None)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--accum", type=int, default=8)
    p.add_argument("--batch-eval", type=int, default=64)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--lr-cabeca", type=float, default=1e-4)
    p.add_argument("--llrd", type=float, default=0.95)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--warmup-ratio", type=float, default=0.10)
    p.add_argument("--label-smoothing", type=float, default=0.05)
    p.add_argument("--peso-curriculo", type=float, default=0.0)
    p.add_argument("--eval-cada-frac-epoca", type=float, default=0.5)
    p.add_argument("--logging-steps", type=int, default=25)
    p.add_argument("--sem-gradient-checkpointing", action="store_true")
    p.add_argument(
        "--auto-batch-vram",
        action="store_true",
        help="Sonda micro-batch máximo na GPU dentro de --vram-alvo-frac antes de iniciar o treino.",
    )
    p.add_argument("--lote-efetivo-alvo", type=int, default=64)
    p.add_argument("--vram-alvo-frac", type=float, default=0.85)
    p.add_argument(
        "--vram-folga-gib",
        type=float,
        default=1.0,
        help="Folga mínima de VRAM livre (GiB) exigida na sonda --auto-batch-vram.",
    )
    p.add_argument("--torch-compile", action="store_true")
    p.add_argument("--logit-adjustment", action="store_true")
    p.add_argument("--sem-logit-adjustment", action="store_true")
    p.add_argument("--sem-salvar-checkpoint", action="store_true")
    p.add_argument(
        "--sem-salvar-ultimo-checkpoint",
        action="store_true",
        help="Salva apenas melhor_checkpoint, pulando ultimo_checkpoint para economizar ~1,4 GiB/modelo.",
    )
    p.add_argument("--avaliar-teste", action="store_true")
    p.add_argument("--registrar-retorno", action="store_true")
    p.add_argument("--sem-registrar-retorno", action="store_true")

    # Controles de smoke / limites
    p.add_argument("--smoke-train-docs", type=int, default=15_000)
    p.add_argument("--smoke-val-docs", type=int, default=3_000)
    p.add_argument("--smoke-test-docs", type=int, default=3_000)
    p.add_argument("--limite-train", type=int, default=0)
    p.add_argument("--limite-val", type=int, default=0)
    p.add_argument("--limite-test", type=int, default=0)

    p.add_argument("--split-eval", choices=("val", "validacao", "test", "teste"), default="teste")
    p.add_argument("--comparar", nargs="+", type=Path, default=None)
    p.add_argument("--comparar-raiz", type=Path, default=None)

    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--conferir", action="store_true")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--treinar", action="store_true")
    p.add_argument("--avaliar", action="store_true")
    p.add_argument("--confirmar", action="store_true")
    p.add_argument("--permitir-demiurgo", action="store_true")
    return p


def main() -> int:
    args = construir_parser().parse_args()
    if args.saida is None:
        args.saida = deposito("m5_classificacao", "tipo_fino", "execucao_padrao")
    if args.comparar_raiz is not None or args.comparar is not None:
        return executar_comparacao(args)
    if args.conferir:
        executar_conferir(args)
        return 0
    if args.avaliar:
        return executar_avaliar_standalone(args)
    if args.smoke or args.treinar:
        return executar_treino_ou_smoke(args)
    construir_parser().print_help()
    print("\nInforme um modo: --conferir, --smoke, --treinar, --avaliar ou --comparar-raiz.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
