#!/usr/bin/env python3
"""RES-04: Contraponto / Ablacao com `stjiris` (`modelo_stj`, vocab 67.212, DAPT).

Suporta dois modos avaliados com exatamente a mesma `telemetria_resumo.py`:
  - `--modo bert2bert`: EncoderDecoderModel warm-start (Rothe et al., TACL 2020),
    com `--compartilhar-pesos` (padrao ativo, ~420M params) e entrada Head+Tail 512.
  - `--modo extrativo`: BERTSumExt (pooling por frase + classificador linear sobre
    rotulos oracle greedy de ROUGE-L, alucinacao literal = 0%).
"""

from __future__ import annotations

import argparse
import inspect
import json
import math
import random
import socket
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

_PASTA_ATUAL = Path(__file__).resolve().parent
if str(_PASTA_ATUAL) not in sys.path:
    sys.path.insert(0, str(_PASTA_ATUAL))

from telemetria_resumo import (  # noqa: E402
    amostra_estratificada,
    avaliar_predicoes,
    calcular_rouge_par,
    coletar_perfil_ambiente,
    dividir_frases_pt,
    escrever_jsonl,
    gravar_json_atomico,
    ler_jsonl,
    ler_vram_mb,
    montar_entrada_texto,
    normalizar_tipo_legivel,
    resumir_latencias_ms,
    truncar_head_tail_tokens,
)


def _em_demiurgo() -> bool:
    host = socket.gethostname().split(".")[0].lower()
    if host.startswith("demiurgo"):
        return True
    try:
        ip = socket.gethostbyname(socket.gethostname())
    except OSError:
        ip = ""
    return ip == "192.168.15.27"


def _recusar_destino_proibido(caminho: Path) -> None:
    texto = str(Path(caminho).resolve())
    for proibido in ("dados_experimentos", "/datasets", "/volume/sdb2"):
        if proibido in texto:
            raise SystemExit(
                f"Destino proibido ({caminho}). Grave em resumo_experimentos/ ou /workspace/saidas/."
            )


def _contar_linhas_rapido(caminho: Path) -> int:
    with caminho.open("rb") as fh:
        return sum(1 for _ in fh)


def _ler_config_local(modelo: str) -> dict[str, Any] | None:
    p = Path(modelo)
    cfg = p / "config.json" if p.is_dir() else None
    if cfg is None or not cfg.is_file():
        return None
    bruto = json.loads(cfg.read_text(encoding="utf-8"))
    return bruto if isinstance(bruto, dict) else None


def _argumentos_treino(pedidos: dict[str, Any]) -> Any:
    from transformers import TrainingArguments

    assinatura = inspect.signature(TrainingArguments.__init__)
    nomes = set(assinatura.parameters)
    if "eval_strategy" not in nomes and "evaluation_strategy" in nomes and "eval_strategy" in pedidos:
        pedidos["evaluation_strategy"] = pedidos.pop("eval_strategy")
    filtrados = {k: v for k, v in pedidos.items() if k in nomes}
    return TrainingArguments(**filtrados)


def _score_selecao(metricas: dict[str, Any]) -> float:
    return 0.7 * float(metricas.get("rougeL", 0.0)) + 0.3 * float(
        metricas.get("ancoragem_precisao_com_nums", 1.0)
    )


def conferir(args: argparse.Namespace) -> dict[str, Any]:
    _recusar_destino_proibido(args.saida)
    ds = Path(args.dataset)
    for arq in ("train.jsonl", "validation.jsonl", "test.jsonl"):
        if not (ds / arq).is_file():
            raise SystemExit(f"Arquivo ausente em --dataset: {ds / arq}")

    cfg = _ler_config_local(str(args.modelo))
    n_train = _contar_linhas_rapido(ds / "train.jsonl")
    n_val = _contar_linhas_rapido(ds / "validation.jsonl")
    n_test = _contar_linhas_rapido(ds / "test.jsonl")

    plano = {
        "ponto": "RES-04a" if args.modo == "bert2bert" else "RES-04b",
        "modo": args.modo,
        "compartilhar_pesos": bool(args.compartilhar_pesos),
        "modelo": str(args.modelo),
        "config_local": cfg is not None,
        "vocab_size": cfg.get("vocab_size") if cfg else None,
        "hidden_size": cfg.get("hidden_size") if cfg else None,
        "max_position_embeddings": cfg.get("max_position_embeddings") if cfg else None,
        "dataset": {"caminho": str(ds), "n_train": n_train, "n_validation": n_val, "n_test": n_test},
        "hiperparametros": {
            "max_input_tokens": int(args.max_input_tokens),
            "max_target_tokens": int(args.max_target_tokens),
            "proporcao_head": float(args.proporcao_head),
            "incluir_tipo_cabecalho": bool(args.incluir_tipo_cabecalho),
            "epocas": float(args.epocas),
            "batch": int(args.batch),
            "accum": int(args.accum),
            "lr": float(args.lr),
            "warmup_ratio": float(args.warmup_ratio),
            "label_smoothing": float(args.label_smoothing),
            "num_beams": int(args.num_beams),
            "top_k_frases": int(args.top_k_frases),
        },
        "host_demiurgo_6gb": _em_demiurgo(),
        "ambiente": coletar_perfil_ambiente(),
    }
    print(json.dumps(plano, ensure_ascii=False, indent=2))
    return plano


# ---------------------------------------------------------------------------
# Modo 1: BERT2BERT (EncoderDecoderModel)
# ---------------------------------------------------------------------------

def _preparar_entrada_bert2bert(
    reg: dict[str, Any],
    tokenizer: Any,
    max_input_tokens: int,
    proporcao_head: float,
    incluir_tipo: bool,
) -> list[int]:
    cls_id = int(tokenizer.cls_token_id)
    sep_id = int(tokenizer.sep_token_id)
    tipo_leg = reg.get("tipo_legivel") or normalizar_tipo_legivel(
        reg.get("tipo_documento"), nome_arquivo=reg.get("id")
    )
    prefixo_ids: list[int] = []
    if incluir_tipo and tipo_leg:
        prefixo_ids = tokenizer(f"[TIPO: {tipo_leg}] ", add_special_tokens=False)["input_ids"]

    corpo_ids = tokenizer(str(reg.get("corpo") or "").strip(), add_special_tokens=False)["input_ids"]
    sep_meio = tokenizer(" [...] ", add_special_tokens=False)["input_ids"]
    orcamento = max(32, int(max_input_tokens) - 2 - len(prefixo_ids))
    corpo_trunc, _ = truncar_head_tail_tokens(
        corpo_ids, orcamento, proporcao_head=proporcao_head, sep_ids=sep_meio
    )
    return [cls_id] + prefixo_ids + corpo_trunc + [sep_id]


def _configurar_encoder_decoder(modelo: Any, tokenizer: Any, args: argparse.Namespace) -> None:
    cls_id = int(tokenizer.cls_token_id)
    sep_id = int(tokenizer.sep_token_id)
    pad_id = int(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0)
    vocab = len(tokenizer)

    modelo.config.decoder_start_token_id = cls_id
    modelo.config.bos_token_id = cls_id
    modelo.config.eos_token_id = sep_id
    modelo.config.pad_token_id = pad_id
    modelo.config.vocab_size = vocab
    if hasattr(modelo.config, "decoder") and modelo.config.decoder is not None:
        modelo.config.decoder.vocab_size = vocab
        modelo.config.decoder.bos_token_id = cls_id
        modelo.config.decoder.eos_token_id = sep_id
        modelo.config.decoder.pad_token_id = pad_id
    if hasattr(modelo, "generation_config") and modelo.generation_config is not None:
        modelo.generation_config.decoder_start_token_id = cls_id
        modelo.generation_config.bos_token_id = cls_id
        modelo.generation_config.eos_token_id = sep_id
        modelo.generation_config.pad_token_id = pad_id
        modelo.generation_config.max_length = int(args.max_target_tokens)
        modelo.generation_config.num_beams = int(args.num_beams)
        modelo.generation_config.no_repeat_ngram_size = 3
        modelo.generation_config.length_penalty = 1.0


def _gerar_bert2bert(
    modelo: Any,
    tokenizer: Any,
    registros: list[dict[str, Any]],
    args: argparse.Namespace,
    device: Any,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    import torch

    modelo.eval()
    pad_id = int(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0)
    entradas = [
        _preparar_entrada_bert2bert(
            r, tokenizer, args.max_input_tokens, args.proporcao_head, args.incluir_tipo_cabecalho
        )
        for r in registros
    ]

    saidas: list[dict[str, Any]] = []
    latencias: list[float] = []
    total_tokens = 0
    t_ini = time.perf_counter()

    with torch.inference_mode():
        for i in range(0, len(registros), max(1, int(args.batch_eval))):
            lote_regs = registros[i : i + max(1, int(args.batch_eval))]
            lote_ids = entradas[i : i + max(1, int(args.batch_eval))]
            maior = max(len(x) for x in lote_ids)
            in_ids, msk = [], []
            for seq in lote_ids:
                falta = maior - len(seq)
                in_ids.append(seq + [pad_id] * falta)
                msk.append([1] * len(seq) + [0] * falta)

            t_in = torch.tensor(in_ids, dtype=torch.long, device=device)
            t_mk = torch.tensor(msk, dtype=torch.long, device=device)
            t0 = time.perf_counter()
            gen = modelo.generate(
                input_ids=t_in,
                attention_mask=t_mk,
                max_length=int(args.max_target_tokens),
                num_beams=int(args.num_beams),
                no_repeat_ngram_size=3,
                length_penalty=1.0,
                early_stopping=True,
            )
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            por_doc = ((time.perf_counter() - t0) * 1000.0) / max(len(lote_regs), 1)

            for j, reg in enumerate(lote_regs):
                toks = gen[j].tolist()
                total_tokens += sum(1 for t in toks if t != pad_id)
                pred = tokenizer.decode(toks, skip_special_tokens=True).strip()
                latencias.append(por_doc)
                saidas.append(
                    {
                        "id": reg["id"],
                        "cnj20": reg.get("cnj20", ""),
                        "tipo_documento": reg.get("tipo_documento", ""),
                        "tipo_legivel": reg.get("tipo_legivel", ""),
                        "corpo": reg.get("corpo", ""),
                        "resumo": reg.get("resumo", ""),
                        "predicao": pred,
                    }
                )

    dur = max(time.perf_counter() - t_ini, 1e-6)
    desp = {
        "duracao_total_s": round(dur, 3),
        "tokens_gerados_total": total_tokens,
        "tokens_por_s": round(total_tokens / dur, 2),
        "docs_por_s": round(len(saidas) / dur, 2),
        "latencia": resumir_latencias_ms(latencias),
        "vram": ler_vram_mb(),
    }
    return saidas, desp


def _executar_bert2bert(args: argparse.Namespace, eh_smoke: bool) -> dict[str, Any]:
    import torch
    from transformers import AutoTokenizer, EncoderDecoderModel, Trainer, TrainerCallback

    if not eh_smoke and not args.confirmar and args.treinar:
        raise SystemExit("Treino oficial exige --confirmar (ou use --conferir / --smoke).")
    if (args.treinar or eh_smoke) and _em_demiurgo():
        raise SystemExit("Treino BERT2BERT recusado no Demiurgo (6 GB). Execute na L40 (48 GB).")

    _recusar_destino_proibido(args.saida)
    args.saida.mkdir(parents=True, exist_ok=True)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    torch.backends.cuda.matmul.allow_tf32 = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ds = Path(args.dataset)
    if not (args.treinar or eh_smoke) and (args.avaliar or args.avaliar_teste):
        melhor_dir = args.saida / "melhor_modelo"
        pasta_mod = melhor_dir if melhor_dir.is_dir() else args.saida / "modelo_final"
        if not pasta_mod.is_dir():
            raise SystemExit(f"Modelo BERT2BERT treinado nao encontrado em {args.saida}")
        tokenizer = AutoTokenizer.from_pretrained(str(pasta_mod))
        modelo = EncoderDecoderModel.from_pretrained(str(pasta_mod)).to(device=device, dtype=torch.bfloat16)
        _configurar_encoder_decoder(modelo, tokenizer, args)
        test_raw = ler_jsonl(ds / "test.jsonl")
        if args.amostra_test_gen > 0:
            test_raw = amostra_estratificada(test_raw, args.amostra_test_gen, seed=args.seed)
        saidas, desp = _gerar_bert2bert(modelo, tokenizer, test_raw, args, device)
        met = avaliar_predicoes(saidas, calcular_bertscore=args.calcular_bertscore, modelo_cosseno=args.modelo_cosseno)
        escrever_jsonl(args.saida / "predicoes.jsonl", [{k: x[k] for k in ("id","cnj20","tipo_documento","tipo_legivel","resumo","predicao")} for x in saidas])
        rel = {"ponto": "RES-04a", "modo": "bert2bert", "n_avaliados": len(saidas), "metricas": met, "desempenho": desp}
        gravar_json_atomico(args.saida / "metricas.json", rel)
        print(json.dumps(rel, ensure_ascii=False, indent=2))
        return rel

    treino_raw = ler_jsonl(ds / "train.jsonl")
    val_raw = ler_jsonl(ds / "validation.jsonl")
    if eh_smoke:
        treino_raw = amostra_estratificada(treino_raw, min(800, len(treino_raw)), seed=args.seed)
        val_raw = amostra_estratificada(val_raw, min(160, len(val_raw)), seed=args.seed)
        epocas = 1.0
        val_gen_n = min(40, len(val_raw))
    else:
        epocas = float(args.epocas)
        val_gen_n = min(int(args.amostra_val_gen), len(val_raw))

    val_amostra_gen = amostra_estratificada(val_raw, val_gen_n, seed=args.seed)

    tokenizer = AutoTokenizer.from_pretrained(str(args.modelo))
    if tokenizer.pad_token is None:
        tokenizer.pad_token_id = 0
    modelo = EncoderDecoderModel.from_encoder_decoder_pretrained(
        str(args.modelo),
        str(args.modelo),
        tie_encoder_decoder=bool(args.compartilhar_pesos),
    )
    modelo.encoder.resize_token_embeddings(len(tokenizer))
    modelo.decoder.resize_token_embeddings(len(tokenizer))
    _configurar_encoder_decoder(modelo, tokenizer, args)
    modelo.to(dtype=torch.bfloat16)

    sep_id = int(tokenizer.sep_token_id)
    pad_id = int(tokenizer.pad_token_id)

    def preparar_item(reg: dict[str, Any]) -> dict[str, Any]:
        in_ids = _preparar_entrada_bert2bert(
            reg, tokenizer, args.max_input_tokens, args.proporcao_head, args.incluir_tipo_cabecalho
        )
        tgt_ids = tokenizer(str(reg.get("resumo") or "").strip(), add_special_tokens=False)["input_ids"]
        tgt_ids = tgt_ids[: max(1, int(args.max_target_tokens) - 1)] + [sep_id]
        return {
            "input_ids": in_ids,
            "attention_mask": [1] * len(in_ids),
            "labels": tgt_ids,
            "length": len(in_ids),
        }

    treino_tok = [preparar_item(r) for r in treino_raw]
    val_tok = [preparar_item(r) for r in val_raw]

    class DS(torch.utils.data.Dataset):
        def __init__(self, dados):
            self.dados = dados
        def __len__(self):
            return len(self.dados)
        def __getitem__(self, idx):
            return self.dados[idx]

    def collator(lote: list[dict[str, Any]]) -> dict[str, Any]:
        max_in = max(len(x["input_ids"]) for x in lote)
        max_lb = max(len(x["labels"]) for x in lote)
        in_ids, msk, labs = [], [], []
        for x in lote:
            fi = max_in - len(x["input_ids"])
            fl = max_lb - len(x["labels"])
            in_ids.append(x["input_ids"] + [pad_id] * fi)
            msk.append(x["attention_mask"] + [0] * fi)
            labs.append(x["labels"] + [-100] * fl)
        return {
            "input_ids": torch.tensor(in_ids, dtype=torch.long),
            "attention_mask": torch.tensor(msk, dtype=torch.long),
            "labels": torch.tensor(labs, dtype=torch.long),
        }

    melhor_dir = args.saida / "melhor_modelo"
    hist_eval: list[dict[str, Any]] = []
    estado_melhor = {"score": -1.0, "epoch": 0.0}

    class CbVal(TrainerCallback):
        def on_evaluate(self, t_args, state, control, model=None, metrics=None, **kwargs):
            del t_args, control, kwargs
            if model is None or not val_amostra_gen:
                return
            saidas_v, desp_v = _gerar_bert2bert(model, tokenizer, val_amostra_gen, args, device)
            met_v = avaliar_predicoes(saidas_v, calcular_bertscore=False, modelo_cosseno=args.modelo_cosseno)
            sc = _score_selecao(met_v)
            reg_v = {
                "step": int(state.global_step),
                "epoch": round(float(state.epoch or 0.0), 3),
                "eval_loss": round(float((metrics or {}).get("eval_loss", 0.0)), 4),
                "score_selecao": round(sc, 4),
                "metricas_gen": met_v,
                "desempenho_gen": desp_v,
            }
            hist_eval.append(reg_v)
            gravar_json_atomico(args.saida / "historico_validacao.json", hist_eval)
            if sc > estado_melhor["score"]:
                estado_melhor["score"] = sc
                estado_melhor["epoch"] = reg_v["epoch"]
                melhor_dir.mkdir(parents=True, exist_ok=True)
                model.save_pretrained(str(melhor_dir))
                tokenizer.save_pretrained(str(melhor_dir))

    t_cfg = {
        "output_dir": str(args.saida / "checkpoints"),
        "num_train_epochs": epocas,
        "per_device_train_batch_size": int(args.batch),
        "per_device_eval_batch_size": int(args.batch),
        "gradient_accumulation_steps": int(args.accum),
        "learning_rate": float(args.lr),
        "warmup_ratio": float(args.warmup_ratio),
        "lr_scheduler_type": "cosine",
        "label_smoothing_factor": float(args.label_smoothing),
        "bf16": True,
        "fp16": False,
        "eval_strategy": "epoch",
        "save_strategy": "epoch",
        "save_total_limit": 2,
        "logging_steps": 25,
        "group_by_length": True,
        "length_column_name": "length",
        "dataloader_num_workers": int(args.workers),
        "remove_unused_columns": False,
        "seed": int(args.seed),
        "report_to": [],
    }
    trainer = Trainer(
        model=modelo,
        args=_argumentos_treino(t_cfg),
        train_dataset=DS(treino_tok),
        eval_dataset=DS(val_tok),
        data_collator=collator,
        callbacks=[CbVal()],
    )
    t0 = time.time()
    trainer.train()
    dur_treino = round(time.time() - t0, 2)

    final_dir = args.saida / "modelo_final"
    final_dir.mkdir(parents=True, exist_ok=True)
    modelo.save_pretrained(str(final_dir))
    tokenizer.save_pretrained(str(final_dir))
    if not melhor_dir.is_dir():
        modelo.save_pretrained(str(melhor_dir))
        tokenizer.save_pretrained(str(melhor_dir))

    relatorio: dict[str, Any] = {
        "ponto": "RES-04a",
        "modo": "smoke_bert2bert" if eh_smoke else "bert2bert",
        "compartilhar_pesos": bool(args.compartilhar_pesos),
        "modelo_base": str(args.modelo),
        "n_train": len(treino_tok),
        "n_val": len(val_tok),
        "duracao_treino_s": dur_treino,
        "melhor_validacao": estado_melhor,
        "vram_pico_treino": ler_vram_mb(),
        "ambiente": coletar_perfil_ambiente(),
    }

    if args.avaliar_teste:
        melhor_carregado = EncoderDecoderModel.from_pretrained(str(melhor_dir)).to(device=device, dtype=torch.bfloat16)
        _configurar_encoder_decoder(melhor_carregado, tokenizer, args)
        test_raw = ler_jsonl(ds / "test.jsonl")
        lim = 100 if eh_smoke else int(args.amostra_test_gen)
        if lim > 0:
            test_raw = amostra_estratificada(test_raw, lim, seed=args.seed)
        saidas_t, desp_t = _gerar_bert2bert(melhor_carregado, tokenizer, test_raw, args, device)
        met_t = avaliar_predicoes(saidas_t, calcular_bertscore=args.calcular_bertscore, modelo_cosseno=args.modelo_cosseno)
        escrever_jsonl(
            args.saida / "predicoes.jsonl",
            [{k: x[k] for k in ("id", "cnj20", "tipo_documento", "tipo_legivel", "resumo", "predicao")} for x in saidas_t],
        )
        rel_teste = {
            "ponto": "RES-04a",
            "modo": "bert2bert",
            "compartilhar_pesos": bool(args.compartilhar_pesos),
            "n_avaliados": len(saidas_t),
            "metricas": met_t,
            "desempenho": desp_t,
        }
        gravar_json_atomico(args.saida / "metricas.json", rel_teste)
        relatorio["avaliacao_teste"] = rel_teste

    gravar_json_atomico(args.saida / "relatorio_treino.json", relatorio)
    print(json.dumps(relatorio, ensure_ascii=False, indent=2))
    return relatorio


# ---------------------------------------------------------------------------
# Modo 2: BERTSumExt (Extrativo neural com rotulos oracle ROUGE-L)
# ---------------------------------------------------------------------------

def _rotulos_oracle_frases(frases: list[str], resumo: str, top_k: int) -> list[int]:
    """Selecao gulosa das ate `top_k` frases que maximizam ROUGE-L contra `resumo`."""
    if not frases:
        return []
    escolhidas: list[int] = []
    melhor_rl = -1.0
    for _ in range(min(top_k, len(frases))):
        melhor_idx = -1
        for idx in range(len(frases)):
            if idx in escolhidas:
                continue
            cand = sorted(escolhidas + [idx])
            txt = " ".join(frases[i] for i in cand)
            rl = calcular_rouge_par(txt, resumo)["rougeL"]
            if rl > melhor_rl:
                melhor_rl = rl
                melhor_idx = idx
        if melhor_idx < 0:
            break
        escolhidas.append(melhor_idx)
    return sorted(escolhidas)


def _codificar_frases_bert(
    reg: dict[str, Any],
    tokenizer: Any,
    max_input_tokens: int,
    proporcao_head: float,
    incluir_tipo: bool,
    top_k: int,
    com_rotulos: bool = True,
) -> dict[str, Any]:
    cls_id = int(tokenizer.cls_token_id)
    sep_id = int(tokenizer.sep_token_id)
    frases_orig = dividir_frases_pt(str(reg.get("corpo") or ""))
    if not frases_orig:
        frases_orig = [str(reg.get("corpo") or "").strip()[:300]]

    tipo_leg = reg.get("tipo_legivel") or normalizar_tipo_legivel(
        reg.get("tipo_documento"), nome_arquivo=reg.get("id")
    )
    prefixo: list[int] = []
    if incluir_tipo and tipo_leg:
        prefixo = tokenizer(f"[TIPO: {tipo_leg}] ", add_special_tokens=False)["input_ids"]

    orcamento = max(32, int(max_input_tokens) - 2 - len(prefixo))
    toks_por_frase = [tokenizer(f, add_special_tokens=False)["input_ids"][:128] for f in frases_orig]

    # Seleciona frases Head+Tail que caibam no orcamento de tokens
    head_lim = int(orcamento * proporcao_head)
    indices_head: list[int] = []
    soma_h = 0
    for i, tids in enumerate(toks_por_frase):
        if not tids:
            continue
        if indices_head and soma_h + len(tids) > head_lim:
            break
        indices_head.append(i)
        soma_h += len(tids)

    indices_tail: list[int] = []
    soma_t = 0
    ultimo_h = indices_head[-1] if indices_head else -1
    for i in range(len(toks_por_frase) - 1, ultimo_h, -1):
        tids = toks_por_frase[i]
        if not tids:
            continue
        if soma_h + soma_t + len(tids) > orcamento:
            break
        indices_tail.append(i)
        soma_t += len(tids)
    indices_tail.reverse()

    indices_mantidos = indices_head + indices_tail
    if not indices_mantidos:
        indices_mantidos = [0]
        toks_por_frase[0] = toks_por_frase[0][:orcamento]

    input_ids = [cls_id] + prefixo
    spans: list[tuple[int, int]] = []
    frases_mantidas: list[str] = []
    for idx in indices_mantidos:
        tids = toks_por_frase[idx]
        if len(input_ids) + len(tids) + 1 > int(max_input_tokens):
            break
        ini = len(input_ids)
        input_ids.extend(tids)
        fim = len(input_ids)
        spans.append((ini, fim))
        frases_mantidas.append(frases_orig[idx])
    input_ids.append(sep_id)

    labels_frases: list[int] = []
    if com_rotulos:
        oracle_set = set(_rotulos_oracle_frases(frases_mantidas, str(reg.get("resumo") or ""), top_k=top_k))
        labels_frases = [1 if i in oracle_set else 0 for i in range(len(frases_mantidas))]

    return {
        "input_ids": input_ids,
        "attention_mask": [1] * len(input_ids),
        "spans": spans,
        "labels_frases": labels_frases,
        "frases": frases_mantidas,
    }


def _executar_extrativo_neural(args: argparse.Namespace, eh_smoke: bool) -> dict[str, Any]:
    import torch
    import torch.nn as nn
    from transformers import AutoModel, AutoTokenizer, get_cosine_schedule_with_warmup

    if not eh_smoke and not args.confirmar and args.treinar:
        raise SystemExit("Treino oficial exige --confirmar (ou use --conferir / --smoke).")
    if (args.treinar or eh_smoke) and _em_demiurgo():
        raise SystemExit("Treino BERTSumExt recusado no Demiurgo (6 GB). Execute na L40 (48 GB).")

    class BertSumExt(nn.Module):
        def __init__(self, caminho_modelo: str):
            super().__init__()
            self.encoder = AutoModel.from_pretrained(caminho_modelo)
            self.head = nn.Sequential(
                nn.Dropout(0.1),
                nn.Linear(self.encoder.config.hidden_size, 1),
            )

        def forward(self, input_ids, attention_mask, spans_batch):
            hidden = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
            logits_docs: list[torch.Tensor] = []
            for b, spans in enumerate(spans_batch):
                reps = [hidden[b, ini:fim].mean(dim=0) for (ini, fim) in spans]
                mat = torch.stack(reps, dim=0)
                logits_docs.append(self.head(mat).squeeze(-1))
            return logits_docs

    _recusar_destino_proibido(args.saida)
    args.saida.mkdir(parents=True, exist_ok=True)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ds = Path(args.dataset)
    tokenizer = AutoTokenizer.from_pretrained(str(args.modelo))
    modelo = BertSumExt(str(args.modelo)).to(device=device, dtype=torch.bfloat16)
    pad_id = int(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0)

    def avaliar_ext(registros_eval: list[dict[str, Any]], modelo_eval: BertSumExt) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        modelo_eval.eval()
        saidas: list[dict[str, Any]] = []
        latencias: list[float] = []
        t0_all = time.perf_counter()
        itens = [
            _codificar_frases_bert(
                r, tokenizer, args.max_input_tokens, args.proporcao_head,
                args.incluir_tipo_cabecalho, args.top_k_frases, com_rotulos=False
            )
            for r in registros_eval
        ]
        with torch.inference_mode():
            for i in range(0, len(registros_eval), max(1, int(args.batch_eval))):
                lote_r = registros_eval[i : i + max(1, int(args.batch_eval))]
                lote_it = itens[i : i + max(1, int(args.batch_eval))]
                maior = max(len(x["input_ids"]) for x in lote_it)
                t_in = torch.tensor(
                    [x["input_ids"] + [pad_id] * (maior - len(x["input_ids"])) for x in lote_it],
                    dtype=torch.long, device=device,
                )
                t_mk = torch.tensor(
                    [x["attention_mask"] + [0] * (maior - len(x["attention_mask"])) for x in lote_it],
                    dtype=torch.long, device=device,
                )
                t0 = time.perf_counter()
                logits_docs = modelo_eval(t_in, t_mk, [x["spans"] for x in lote_it])
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                por_doc = ((time.perf_counter() - t0) * 1000.0) / max(len(lote_r), 1)

                for j, reg in enumerate(lote_r):
                    scores = logits_docs[j].float().cpu().tolist()
                    frases = lote_it[j]["frases"]
                    k = min(int(args.top_k_frases), len(frases))
                    top_idx = sorted(
                        sorted(range(len(scores)), key=lambda idx: scores[idx], reverse=True)[:k]
                    )
                    pred = " ".join(frases[idx] for idx in top_idx).strip()
                    latencias.append(por_doc)
                    saidas.append(
                        {
                            "id": reg["id"],
                            "cnj20": reg.get("cnj20", ""),
                            "tipo_documento": reg.get("tipo_documento", ""),
                            "tipo_legivel": reg.get("tipo_legivel", ""),
                            "corpo": reg.get("corpo", ""),
                            "resumo": reg.get("resumo", ""),
                            "predicao": pred,
                        }
                    )
        dur = max(time.perf_counter() - t0_all, 1e-6)
        desp = {
            "duracao_total_s": round(dur, 3),
            "docs_por_s": round(len(saidas) / dur, 2),
            "latencia": resumir_latencias_ms(latencias),
            "vram": ler_vram_mb(),
        }
        return saidas, desp

    if not (args.treinar or eh_smoke) and (args.avaliar or args.avaliar_teste):
        ckpt = args.saida / "melhor_bertsumext.pt"
        if not ckpt.is_file():
            raise SystemExit(f"Checkpoint BERTSumExt nao encontrado: {ckpt}")
        modelo.load_state_dict(torch.load(ckpt, map_location=device))
        test_raw = ler_jsonl(ds / "test.jsonl")
        if args.amostra_test_gen > 0:
            test_raw = amostra_estratificada(test_raw, args.amostra_test_gen, seed=args.seed)
        saidas_t, desp_t = avaliar_ext(test_raw, modelo)
        met_t = avaliar_predicoes(saidas_t, calcular_bertscore=args.calcular_bertscore, modelo_cosseno=args.modelo_cosseno)
        escrever_jsonl(args.saida / "predicoes.jsonl", [{k: x[k] for k in ("id","cnj20","tipo_documento","tipo_legivel","resumo","predicao")} for x in saidas_t])
        rel = {"ponto": "RES-04b", "modo": "extrativo", "n_avaliados": len(saidas_t), "metricas": met_t, "desempenho": desp_t}
        gravar_json_atomico(args.saida / "metricas.json", rel)
        print(json.dumps(rel, ensure_ascii=False, indent=2))
        return rel

    treino_raw = ler_jsonl(ds / "train.jsonl")
    val_raw = ler_jsonl(ds / "validation.jsonl")
    if eh_smoke:
        treino_raw = amostra_estratificada(treino_raw, min(800, len(treino_raw)), seed=args.seed)
        val_raw = amostra_estratificada(val_raw, min(160, len(val_raw)), seed=args.seed)
        epocas = 1
    else:
        epocas = max(1, int(round(float(args.epocas))))

    val_amostra = amostra_estratificada(val_raw, min(int(args.amostra_val_gen), len(val_raw)), seed=args.seed)
    treino_cod = [
        _codificar_frases_bert(
            r, tokenizer, args.max_input_tokens, args.proporcao_head,
            args.incluir_tipo_cabecalho, args.top_k_frases, com_rotulos=True
        )
        for r in treino_raw
    ]

    opt = torch.optim.AdamW(modelo.parameters(), lr=float(args.lr), weight_decay=0.01)
    bs = max(1, int(args.batch))
    total_steps = max(1, math.ceil(len(treino_cod) / bs) * epocas)
    sched = get_cosine_schedule_with_warmup(opt, int(total_steps * float(args.warmup_ratio)), total_steps)
    bce = nn.BCEWithLogitsLoss()

    melhor_score = -1.0
    melhor_ckpt = args.saida / "melhor_bertsumext.pt"
    rng = random.Random(args.seed)
    t0_tr = time.time()

    for ep in range(1, epocas + 1):
        modelo.train()
        rng.shuffle(treino_cod)
        for i in range(0, len(treino_cod), bs):
            lote = treino_cod[i : i + bs]
            maior = max(len(x["input_ids"]) for x in lote)
            t_in = torch.tensor(
                [x["input_ids"] + [pad_id] * (maior - len(x["input_ids"])) for x in lote],
                dtype=torch.long, device=device,
            )
            t_mk = torch.tensor(
                [x["attention_mask"] + [0] * (maior - len(x["attention_mask"])) for x in lote],
                dtype=torch.long, device=device,
            )
            logits_docs = modelo(t_in, t_mk, [x["spans"] for x in lote])
            perdas = [
                bce(ld.float(), torch.tensor(x["labels_frases"], dtype=torch.float32, device=device))
                for ld, x in zip(logits_docs, lote)
                if len(x["labels_frases"]) == ld.numel()
            ]
            if not perdas:
                continue
            loss = torch.stack(perdas).mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(modelo.parameters(), 1.0)
            opt.step()
            sched.step()

        saidas_v, _ = avaliar_ext(val_amostra, modelo)
        met_v = avaliar_predicoes(saidas_v)
        sc = _score_selecao(met_v)
        if sc >= melhor_score:
            melhor_score = sc
            torch.save(modelo.state_dict(), melhor_ckpt)

    dur_tr = round(time.time() - t0_tr, 2)
    relatorio: dict[str, Any] = {
        "ponto": "RES-04b",
        "modo": "smoke_extrativo" if eh_smoke else "extrativo",
        "n_train": len(treino_cod),
        "duracao_treino_s": dur_tr,
        "melhor_score_val": round(melhor_score, 4),
        "vram_pico_treino": ler_vram_mb(),
    }

    if args.avaliar_teste:
        modelo.load_state_dict(torch.load(melhor_ckpt, map_location=device))
        test_raw = ler_jsonl(ds / "test.jsonl")
        lim = 100 if eh_smoke else int(args.amostra_test_gen)
        if lim > 0:
            test_raw = amostra_estratificada(test_raw, lim, seed=args.seed)
        saidas_t, desp_t = avaliar_ext(test_raw, modelo)
        met_t = avaliar_predicoes(saidas_t, calcular_bertscore=args.calcular_bertscore, modelo_cosseno=args.modelo_cosseno)
        escrever_jsonl(
            args.saida / "predicoes.jsonl",
            [{k: x[k] for k in ("id", "cnj20", "tipo_documento", "tipo_legivel", "resumo", "predicao")} for x in saidas_t],
        )
        rel_teste = {"ponto": "RES-04b", "modo": "extrativo", "n_avaliados": len(saidas_t), "metricas": met_t, "desempenho": desp_t}
        gravar_json_atomico(args.saida / "metricas.json", rel_teste)
        relatorio["avaliacao_teste"] = rel_teste

    gravar_json_atomico(args.saida / "relatorio_treino.json", relatorio)
    print(json.dumps(relatorio, ensure_ascii=False, indent=2))
    return relatorio


def construir_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="RES-04: Contraponto stjiris (BERT2BERT / BERTSumExt)")
    p.add_argument("--modo", default="bert2bert", choices=["bert2bert", "extrativo"])
    p.add_argument("--compartilhar-pesos", dest="compartilhar_pesos", action="store_true")
    p.add_argument("--sem-compartilhar-pesos", dest="compartilhar_pesos", action="store_false")
    p.set_defaults(compartilhar_pesos=True)

    p.add_argument("--conferir", action="store_true")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--treinar", action="store_true")
    p.add_argument("--confirmar", action="store_true")
    p.add_argument("--avaliar", action="store_true")
    p.add_argument("--avaliar-teste", action="store_true")

    p.add_argument("--modelo", type=Path, required=True)
    p.add_argument("--dataset", type=Path, default=None, help="Padrão: $TCC_DEPOSITO/m5_resumo/destilacao/dataset_cnj20")
    p.add_argument("--saida", type=Path, required=True)

    p.add_argument("--max-input-tokens", type=int, default=512)
    p.add_argument("--max-target-tokens", type=int, default=160)
    p.add_argument("--proporcao-head", type=float, default=0.35)

    p.add_argument("--epocas", type=float, default=3.0)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--accum", type=int, default=2)
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--warmup-ratio", type=float, default=0.06)
    p.add_argument("--label-smoothing", type=float, default=0.1)
    p.add_argument("--num-beams", type=int, default=4)
    p.add_argument("--top-k-frases", type=int, default=3)

    p.add_argument("--amostra-val-gen", type=int, default=500)
    p.add_argument("--amostra-test-gen", type=int, default=2500)
    p.add_argument("--batch-eval", type=int, default=16)

    p.add_argument("--incluir-tipo-cabecalho", dest="incluir_tipo_cabecalho", action="store_true")
    p.add_argument("--sem-tipo-cabecalho", dest="incluir_tipo_cabecalho", action="store_false")
    p.set_defaults(incluir_tipo_cabecalho=True)

    p.add_argument("--calcular-bertscore", action="store_true")
    p.add_argument("--modelo-cosseno", default=None)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    return p


def main() -> None:
    args = construir_parser().parse_args()
    if args.dataset is None:
        import sys
        for pai in Path(__file__).resolve().parents:
            host = pai / "scripts_experimentos" / "_comum" / "hosts.py"
            if host.is_file():
                raiz = str(pai / "scripts_experimentos")
                if raiz not in sys.path:
                    sys.path.insert(0, raiz)
                from _comum.hosts import deposito
                args.dataset = deposito("m5_resumo", "destilacao", "dataset_cnj20")
                break
        else:
            raise SystemExit("Defina a variável TCC_DEPOSITO.")
    if args.conferir:
        conferir(args)
        return
    if args.modo == "bert2bert":
        _executar_bert2bert(args, eh_smoke=bool(args.smoke))
    else:
        _executar_extrativo_neural(args, eh_smoke=bool(args.smoke))


if __name__ == "__main__":
    main()
