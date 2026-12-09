#!/usr/bin/env python3
"""RES-03: Destilacao SFT LoRA BF16 de `maritaca-ai/S5-nano` para resumo juridico.

Pipeline portavel e autocontido para `/workspace/destilacao/` (L40 48 GB).
Contrato arquitetural do S5-nano (Qwen3.5-4B hibrido Attention + Gated DeltaNet):
  - Base em BF16 (sem QLoRA 4-bit);
  - Torre de visao congelada na CPU (fora da GPU);
  - `embed_tokens` e `lm_head` congelados e fora do LoRA;
  - LoRA nas 12 projecoes textuais (Attention + MLP + Gated DeltaNet);
  - ZERO packing multi-documento (1 documento por sequencia + bucketing por tamanho);
  - Loss mascarada (`-100`) no system, instrucao, corpo e bloco `<think>\\n\\n</think>\\n\\n`;
  - Perda em blocos (pula blocos sem labels validos) para evitar pico FP32 de 248.320 logits.
"""

from __future__ import annotations

import argparse
import inspect
import json
import math
import os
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
    carregar_modelo_s5_bf16,
    carregar_tokenizer_s5,
    coletar_perfil_ambiente,
    eh_visao_s5,
    escrever_jsonl,
    gravar_json_atomico,
    ler_jsonl,
    ler_vram_mb,
    mover_linguagem_s5,
    normalizar_tipo_legivel,
    preparar_prompt_ids_s5,
    resumir_latencias_ms,
)

FOLHAS_LORA_S5 = (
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
FOLHAS_FORA = {"embed_tokens", "lm_head", "wte", "wpe"}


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


def _ler_config_local(modelo: str) -> dict[str, Any] | None:
    p = Path(modelo)
    cfg = p / "config.json" if p.is_dir() else None
    if cfg is None or not cfg.is_file():
        return None
    bruto = json.loads(cfg.read_text(encoding="utf-8"))
    return bruto if isinstance(bruto, dict) else None


def _contar_linhas_rapido(caminho: Path) -> int:
    with caminho.open("rb") as fh:
        return sum(1 for _ in fh)


def _base_modelo(modelo: Any) -> Any:
    return modelo.get_base_model() if hasattr(modelo, "get_base_model") else modelo


def _ponteiros_amarrados(modelo: Any) -> bool | None:
    base = _base_modelo(modelo)
    ent = base.get_input_embeddings() if hasattr(base, "get_input_embeddings") else None
    sai = base.get_output_embeddings() if hasattr(base, "get_output_embeddings") else None
    if ent is None or sai is None:
        return None
    return ent.weight.data_ptr() == sai.weight.data_ptr()


def _listar_alvos_lora_s5(modelo: Any) -> list[str]:
    import torch.nn as nn

    folhas = set(FOLHAS_LORA_S5)
    alvos: list[str] = []
    vistas: set[str] = set()
    for nome, modulo in modelo.named_modules():
        if not isinstance(modulo, nn.Linear):
            continue
        if eh_visao_s5(nome):
            continue
        folha = nome.rsplit(".", 1)[-1]
        vistas.add(folha)
        if folha in FOLHAS_FORA or folha not in folhas:
            continue
        alvos.append(nome)
    if not alvos:
        raise SystemExit("Nenhuma camada linear textual encontrada para LoRA. Vistas: " + ", ".join(sorted(vistas)))
    return alvos


def _instalar_perda_em_blocos(modelo: Any, bloco: int = 256) -> int:
    """Calcula cross-entropy em blocos pulando slices 100% mascarados (-100)."""
    import torch.nn.functional as F

    def perda(logits, labels, vocab_size=None, num_items_in_batch=None, ignore_index=-100, **kwargs):
        del vocab_size, kwargs
        plano_l = logits[..., :-1, :].reshape(-1, logits.size(-1))
        plano_y = labels[..., 1:].reshape(-1)
        soma = plano_l.new_zeros(())
        contagem = 0
        for ini in range(0, plano_l.shape[0], bloco):
            fim = min(ini + bloco, plano_l.shape[0])
            rotulo = plano_y[ini:fim]
            n_val = int(rotulo.ne(ignore_index).sum().item())
            if n_val == 0:
                continue
            soma = soma + F.cross_entropy(
                plano_l[ini:fim], rotulo, ignore_index=ignore_index, reduction="sum"
            )
            contagem += n_val
        if num_items_in_batch is not None:
            return soma / num_items_in_batch
        return soma / max(contagem, 1)

    vistos: set[int] = set()
    instalados = 0
    candidatos = [modelo, _base_modelo(modelo)]
    interno = getattr(getattr(modelo, "base_model", None), "model", None)
    if interno is not None:
        candidatos.append(interno)
    for mod in candidatos:
        if id(mod) in vistos or not hasattr(mod, "loss_function"):
            continue
        vistos.add(id(mod))
        mod.loss_function = perda
        instalados += 1
    return instalados


def _argumentos_treino(pedidos: dict[str, Any]) -> Any:
    from transformers import TrainingArguments

    assinatura = inspect.signature(TrainingArguments.__init__)
    nomes = set(assinatura.parameters)
    if "eval_strategy" not in nomes and "evaluation_strategy" in nomes and "eval_strategy" in pedidos:
        pedidos["evaluation_strategy"] = pedidos.pop("eval_strategy")
    if "activation_checkpointing" in nomes and "gradient_checkpointing" in pedidos:
        pedidos["activation_checkpointing"] = pedidos.pop("gradient_checkpointing")
    filtrados = {k: v for k, v in pedidos.items() if k in nomes}
    return TrainingArguments(**filtrados)


def _tokenizar_registro_sft(
    reg: dict[str, Any],
    tokenizer: Any,
    max_input_tokens: int,
    max_target_tokens: int,
    proporcao_head: float,
    incluir_tipo: bool,
) -> dict[str, Any]:
    tipo_leg = reg.get("tipo_legivel") or normalizar_tipo_legivel(
        reg.get("tipo_documento"), nome_arquivo=reg.get("id")
    )
    prompt_ids, trunc = preparar_prompt_ids_s5(
        tokenizer=tokenizer,
        corpo=str(reg.get("corpo") or ""),
        tipo_legivel=tipo_leg,
        incluir_tipo=incluir_tipo,
        max_input_tokens=max_input_tokens,
        proporcao_head=proporcao_head,
    )
    eos_id = int(tokenizer.eos_token_id)
    alvo_ids = tokenizer(str(reg.get("resumo") or "").strip(), add_special_tokens=False)["input_ids"]
    if len(alvo_ids) > max(1, max_target_tokens - 1):
        alvo_ids = alvo_ids[: max(1, max_target_tokens - 1)]
    alvo_ids = alvo_ids + [eos_id]

    input_ids = prompt_ids + alvo_ids
    labels = [-100] * len(prompt_ids) + alvo_ids
    return {
        "input_ids": input_ids,
        "attention_mask": [1] * len(input_ids),
        "labels": labels,
        "length": len(input_ids),
        "truncado": trunc,
    }


def _gerar_em_lote_s5(
    modelo: Any,
    tokenizer: Any,
    registros: list[dict[str, Any]],
    max_input_tokens: int,
    max_new_tokens: int,
    proporcao_head: float,
    batch_eval: int,
    incluir_tipo: bool,
    device: Any,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    import torch

    pad_side_anterior = tokenizer.padding_side
    use_cache_anterior = getattr(modelo.config, "use_cache", True)
    tokenizer.padding_side = "left"
    modelo.config.use_cache = True
    modelo.eval()

    prompts: list[list[int]] = []
    n_truncados = 0
    for reg in registros:
        tipo_leg = reg.get("tipo_legivel") or normalizar_tipo_legivel(
            reg.get("tipo_documento"), nome_arquivo=reg.get("id")
        )
        p_ids, trunc = preparar_prompt_ids_s5(
            tokenizer=tokenizer,
            corpo=str(reg.get("corpo") or ""),
            tipo_legivel=tipo_leg,
            incluir_tipo=incluir_tipo,
            max_input_tokens=max_input_tokens,
            proporcao_head=proporcao_head,
        )
        prompts.append(p_ids)
        if trunc:
            n_truncados += 1

    pad_id = int(tokenizer.pad_token_id)
    eos_id = int(tokenizer.eos_token_id)
    saidas: list[dict[str, Any]] = []
    latencias: list[float] = []
    total_tokens = 0
    t_ini = time.perf_counter()

    try:
        with torch.inference_mode():
            for i in range(0, len(registros), max(1, batch_eval)):
                lote_regs = registros[i : i + max(1, batch_eval)]
                lote_p = prompts[i : i + max(1, batch_eval)]
                maior = max(len(x) for x in lote_p)
                in_ids, msk = [], []
                for seq in lote_p:
                    falta = maior - len(seq)
                    in_ids.append([pad_id] * falta + seq)
                    msk.append([0] * falta + [1] * len(seq))

                t_in = torch.tensor(in_ids, dtype=torch.long, device=device)
                t_mk = torch.tensor(msk, dtype=torch.long, device=device)

                t0 = time.perf_counter()
                out = modelo.generate(
                    input_ids=t_in,
                    attention_mask=t_mk,
                    max_new_tokens=int(max_new_tokens),
                    do_sample=False,
                    pad_token_id=pad_id,
                    eos_token_id=eos_id,
                    use_cache=True,
                )
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                dt_ms = (time.perf_counter() - t0) * 1000.0
                por_doc = dt_ms / max(len(lote_regs), 1)

                novos = out[:, maior:]
                for j, reg in enumerate(lote_regs):
                    toks = novos[j].tolist()
                    if eos_id in toks:
                        toks = toks[: toks.index(eos_id)]
                    else:
                        toks = [t for t in toks if t != pad_id]
                    total_tokens += len(toks)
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
    finally:
        tokenizer.padding_side = pad_side_anterior
        modelo.config.use_cache = use_cache_anterior

    dur = max(time.perf_counter() - t_ini, 1e-6)
    desempenho = {
        "docs_truncados_head_tail": n_truncados,
        "duracao_total_s": round(dur, 3),
        "tokens_gerados_total": total_tokens,
        "tokens_por_s": round(total_tokens / dur, 2),
        "docs_por_s": round(len(saidas) / dur, 2),
        "latencia": resumir_latencias_ms(latencias),
        "vram": ler_vram_mb(),
    }
    return saidas, desempenho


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

    n_train = _contar_linhas_rapido(ds / "train.jsonl")
    n_val = _contar_linhas_rapido(ds / "validation.jsonl")
    n_test = _contar_linhas_rapido(ds / "test.jsonl")
    n_train_efetivo = min(n_train, int(args.limite_treino)) if int(args.limite_treino) > 0 else n_train
    n_val_loss = min(n_val, int(args.amostra_val_loss)) if int(args.amostra_val_loss) > 0 else n_val

    cfg = _ler_config_local(args.modelo)
    amostra_treino = ler_jsonl(ds / "train.jsonl", limite=100)
    medias = {
        "len_corpo_media_amostra": round(
            sum(len(str(x.get("corpo") or "")) for x in amostra_treino) / max(len(amostra_treino), 1), 1
        ),
        "len_resumo_media_amostra": round(
            sum(len(str(x.get("resumo") or "")) for x in amostra_treino) / max(len(amostra_treino), 1), 1
        ),
    }

    batch_efetivo = max(1, int(args.batch)) * max(1, int(args.accum))
    steps_por_epoca = max(1, math.ceil(n_train_efetivo / batch_efetivo))
    total_steps = max(1, int(math.ceil(steps_por_epoca * float(args.epocas))))
    eval_steps = max(1, int(round(steps_por_epoca * float(args.eval_cada_epoca))))

    plano = {
        "ponto": "RES-03",
        "modelo": args.modelo,
        "config_local_lida": cfg is not None,
        "vocab_config": (cfg.get("vocab_size") or (cfg.get("text_config") or {}).get("vocab_size")) if cfg else None,
        "tie_word_embeddings": (
            cfg.get("tie_word_embeddings")
            if cfg and "tie_word_embeddings" in cfg
            else ((cfg.get("text_config") or {}).get("tie_word_embeddings") if cfg else None)
        ),
        "dataset": {
            "caminho": str(ds),
            "n_train": n_train,
            "n_train_efetivo": n_train_efetivo,
            "n_validation": n_val,
            "n_val_loss": n_val_loss,
            "n_test": n_test,
            **medias,
        },
        "arquitetura_s5_nano": {
            "precisao": "bfloat16 (sem QLoRA 4-bit)",
            "visao_cpu_congelada": True,
            "embeddings_e_lm_head_congelados": True,
            "packing_multidoc": False,
            "bucketing_comprimento": True,
            "perda_em_blocos": bool(args.perda_em_blocos),
            "gradient_checkpointing": bool(args.gradient_checkpointing),
            "alvos_lora": list(FOLHAS_LORA_S5),
            "lora_r": int(args.lora_r),
            "lora_alpha": int(args.lora_alpha),
            "lora_dropout": float(args.lora_dropout),
        },
        "hiperparametros": {
            "max_input_tokens": int(args.max_input_tokens),
            "max_target_tokens": int(args.max_target_tokens),
            "proporcao_head": float(args.proporcao_head),
            "incluir_tipo_cabecalho": bool(args.incluir_tipo_cabecalho),
            "epocas": float(args.epocas),
            "batch_por_gpu": int(args.batch),
            "grad_accum": int(args.accum),
            "batch_efetivo": batch_efetivo,
            "steps_por_epoca_est": steps_por_epoca,
            "total_steps_est": total_steps,
            "eval_steps_est": eval_steps,
            "lr": float(args.lr),
            "warmup_ratio": float(args.warmup_ratio),
            "neftune_alpha": float(args.neftune_alpha),
        },
        "host_demiurgo_6gb": _em_demiurgo(),
        "ambiente": coletar_perfil_ambiente(),
    }
    print(json.dumps(plano, ensure_ascii=False, indent=2))
    return plano


def _construir_dataset_torch(itens: list[dict[str, Any]]):
    import torch

    class DatasetSFT(torch.utils.data.Dataset):
        def __init__(self, dados):
            self.dados = dados

        def __len__(self):
            return len(self.dados)

        def __getitem__(self, idx):
            return self.dados[idx]

    return DatasetSFT(itens)


def _executar_treino(args: argparse.Namespace, eh_smoke: bool) -> dict[str, Any]:
    if not eh_smoke and not args.confirmar:
        raise SystemExit("Treino oficial exige --confirmar (ou use --conferir / --smoke).")
    if _em_demiurgo():
        raise SystemExit(
            "Treino S5-nano BF16 recusado no Demiurgo (RTX 3060 6 GB). Execute na L40 (48 GB) ou 5060 Ti (16 GB)."
        )

    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import Trainer, TrainerCallback

    _recusar_destino_proibido(args.saida)
    args.saida.mkdir(parents=True, exist_ok=True)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    ds = Path(args.dataset)
    treino_raw = ler_jsonl(ds / "train.jsonl")
    val_raw = ler_jsonl(ds / "validation.jsonl")

    if eh_smoke:
        treino_raw = amostra_estratificada(treino_raw, min(1000, len(treino_raw)), seed=args.seed)
        val_raw = amostra_estratificada(val_raw, min(200, len(val_raw)), seed=args.seed)
        epocas = 1.0
        amostra_val_n = min(40, len(val_raw))
        val_amostra_gen = amostra_estratificada(val_raw, amostra_val_n, seed=args.seed)
    else:
        epocas = float(args.epocas)
        if int(args.limite_treino) > 0:
            treino_raw = amostra_estratificada(treino_raw, int(args.limite_treino), seed=args.seed)
        amostra_val_n = min(int(args.amostra_val_gen), len(val_raw))
        val_amostra_gen = amostra_estratificada(val_raw, amostra_val_n, seed=args.seed)
        if int(args.amostra_val_loss) > 0:
            val_raw = amostra_estratificada(val_raw, int(args.amostra_val_loss), seed=args.seed)

    gravar_json_atomico(
        args.saida / "ids_treino_efetivos.json",
        {
            "n_train_efetivo": len(treino_raw),
            "n_val_loss": len(val_raw),
            "n_val_gen": len(val_amostra_gen),
            "seed": int(args.seed),
            "train_ids": [r["id"] for r in treino_raw],
            "val_loss_ids": [r["id"] for r in val_raw],
            "val_gen_ids": [r["id"] for r in val_amostra_gen],
        },
    )

    tokenizer = carregar_tokenizer_s5(args.modelo)
    tokenizer.padding_side = "right"
    modelo, rotulo_classe = carregar_modelo_s5_bf16(
        args.modelo,
        flash=True,
        use_kernels=args.usar_hub_kernels,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    visao_params = mover_linguagem_s5(modelo, device)
    amarrado_antes = _ponteiros_amarrados(modelo)

    alvos = _listar_alvos_lora_s5(modelo)
    lora_cfg = LoraConfig(
        r=int(args.lora_r),
        lora_alpha=int(args.lora_alpha),
        lora_dropout=float(args.lora_dropout),
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=alvos,
    )
    modelo = get_peft_model(modelo, lora_cfg)
    _mover_extra_visao = mover_linguagem_s5(modelo, device)
    del _mover_extra_visao

    if args.gradient_checkpointing:
        modelo.enable_input_require_grads()
        modelo.config.use_cache = False

    if args.perda_em_blocos:
        _instalar_perda_em_blocos(modelo, bloco=256)

    treino_tok = [
        _tokenizar_registro_sft(
            r,
            tokenizer=tokenizer,
            max_input_tokens=args.max_input_tokens,
            max_target_tokens=args.max_target_tokens,
            proporcao_head=args.proporcao_head,
            incluir_tipo=args.incluir_tipo_cabecalho,
        )
        for r in treino_raw
    ]
    val_tok = [
        _tokenizar_registro_sft(
            r,
            tokenizer=tokenizer,
            max_input_tokens=args.max_input_tokens,
            max_target_tokens=args.max_target_tokens,
            proporcao_head=args.proporcao_head,
            incluir_tipo=args.incluir_tipo_cabecalho,
        )
        for r in val_raw
    ]

    pad_id = int(tokenizer.pad_token_id)

    def collator_sft(lote: list[dict[str, Any]]) -> dict[str, Any]:
        maior = max(len(x["input_ids"]) for x in lote)
        maior_mul8 = ((maior + 7) // 8) * 8
        in_ids, msk, labs = [], [], []
        for x in lote:
            falta = maior_mul8 - len(x["input_ids"])
            in_ids.append(x["input_ids"] + [pad_id] * falta)
            msk.append(x["attention_mask"] + [0] * falta)
            labs.append(x["labels"] + [-100] * falta)
        return {
            "input_ids": torch.tensor(in_ids, dtype=torch.long),
            "attention_mask": torch.tensor(msk, dtype=torch.long),
            "labels": torch.tensor(labs, dtype=torch.long),
        }

    batch_efetivo = max(1, int(args.batch)) * max(1, int(args.accum))
    steps_por_epoca = max(1, math.ceil(len(treino_tok) / batch_efetivo))
    eval_steps = max(1, int(round(steps_por_epoca * float(args.eval_cada_epoca))))

    hist_eval: list[dict[str, Any]] = []
    melhor_dir = args.saida / "melhor_adaptador"
    estado_melhor = {"score": -1.0, "step": 0, "metricas": {}}

    class CallbackValidacaoGeracao(TrainerCallback):
        def on_evaluate(self, t_args, state, control, model=None, metrics=None, **kwargs):
            del t_args, control, kwargs
            if model is None or not val_amostra_gen:
                return
            preds_val, desp_val = _gerar_em_lote_s5(
                modelo=model,
                tokenizer=tokenizer,
                registros=val_amostra_gen,
                max_input_tokens=args.max_input_tokens,
                max_new_tokens=args.max_target_tokens,
                proporcao_head=args.proporcao_head,
                batch_eval=args.batch_eval,
                incluir_tipo=args.incluir_tipo_cabecalho,
                device=device,
            )
            met_gen = avaliar_predicoes(
                preds_val,
                calcular_bertscore=False,
                modelo_cosseno=args.modelo_cosseno,
            )
            score = _score_selecao(met_gen)
            reg_eval = {
                "step": int(state.global_step),
                "epoch": round(float(state.epoch or 0.0), 3),
                "eval_loss": round(float((metrics or {}).get("eval_loss", 0.0)), 4),
                "score_selecao": round(score, 4),
                "metricas_gen": met_gen,
                "desempenho_gen": desp_val,
            }
            hist_eval.append(reg_eval)
            gravar_json_atomico(args.saida / "historico_validacao.json", hist_eval)
            if score > estado_melhor["score"]:
                estado_melhor["score"] = score
                estado_melhor["step"] = int(state.global_step)
                estado_melhor["metricas"] = reg_eval
                melhor_dir.mkdir(parents=True, exist_ok=True)
                model.save_pretrained(str(melhor_dir))
                tokenizer.save_pretrained(str(melhor_dir))

    t_args_dict: dict[str, Any] = {
        "output_dir": str(args.saida / "checkpoints"),
        "num_train_epochs": epocas,
        "per_device_train_batch_size": int(args.batch),
        "per_device_eval_batch_size": max(1, int(args.batch)),
        "gradient_accumulation_steps": int(args.accum),
        "learning_rate": float(args.lr),
        "weight_decay": float(args.weight_decay),
        "warmup_ratio": float(args.warmup_ratio),
        "lr_scheduler_type": "cosine",
        "max_grad_norm": 1.0,
        "bf16": True,
        "fp16": False,
        "gradient_checkpointing": bool(args.gradient_checkpointing),
        "eval_strategy": "steps",
        "eval_steps": eval_steps,
        "save_strategy": "steps",
        "save_steps": eval_steps,
        "save_total_limit": 2,
        "logging_steps": max(10, min(50, eval_steps)),
        "group_by_length": True,
        "length_column_name": "length",
        "dataloader_num_workers": int(args.workers),
        "remove_unused_columns": False,
        "seed": int(args.seed),
        "report_to": [],
    }
    if float(args.neftune_alpha) > 0.0:
        t_args_dict["neftune_noise_alpha"] = float(args.neftune_alpha)

    trainer = Trainer(
        model=modelo,
        args=_argumentos_treino(t_args_dict),
        train_dataset=_construir_dataset_torch(treino_tok),
        eval_dataset=_construir_dataset_torch(val_tok),
        data_collator=collator_sft,
        callbacks=[CallbackValidacaoGeracao()],
    )

    t0_treino = time.time()
    trainer.train()
    dur_treino = round(time.time() - t0_treino, 2)

    final_dir = args.saida / "adaptador_final"
    final_dir.mkdir(parents=True, exist_ok=True)
    modelo.save_pretrained(str(final_dir))
    tokenizer.save_pretrained(str(final_dir))

    # Se nenhum callback de avaliacao rodou (ex.: smoke curto), salva melhor_adaptador igual ao final
    if not melhor_dir.is_dir():
        modelo.save_pretrained(str(melhor_dir))
        tokenizer.save_pretrained(str(melhor_dir))

    relatorio_treino = {
        "ponto": "RES-03",
        "modo": "smoke" if eh_smoke else "treino",
        "modelo": args.modelo,
        "classe_carregada": rotulo_classe,
        "visao_params_cpu": visao_params,
        "tie_word_embeddings_antes": amarrado_antes,
        "n_alvos_lora": len(alvos),
        "n_train": len(treino_tok),
        "n_val": len(val_tok),
        "duracao_treino_s": dur_treino,
        "melhor_adaptador": str(melhor_dir),
        "melhor_validacao": estado_melhor,
        "vram_pico_treino": ler_vram_mb(),
        "ambiente": coletar_perfil_ambiente(),
    }

    if eh_smoke and val_amostra_gen:
        # Valida consistencia batch=1 vs batch>1 em 4 exemplos
        sub4 = val_amostra_gen[:4]
        p_b1, _ = _gerar_em_lote_s5(
            modelo, tokenizer, sub4, args.max_input_tokens, args.max_target_tokens,
            args.proporcao_head, 1, args.incluir_tipo_cabecalho, device
        )
        p_b4, _ = _gerar_em_lote_s5(
            modelo, tokenizer, sub4, args.max_input_tokens, args.max_target_tokens,
            args.proporcao_head, 4, args.incluir_tipo_cabecalho, device
        )
        iguais = sum(1 for a, b in zip(p_b1, p_b4) if a["predicao"] == b["predicao"])
        relatorio_treino["smoke_consistencia_batch1_vs_batch4"] = f"{iguais}/{len(sub4)}"

    gravar_json_atomico(args.saida / "relatorio_treino.json", relatorio_treino)

    if args.avaliar_teste:
        args.adaptador = melhor_dir
        rel_teste = _executar_avaliacao_teste(args, modelo_carregado=modelo, tokenizer_carregado=tokenizer, eh_smoke=eh_smoke)
        relatorio_treino["avaliacao_teste"] = rel_teste

    print(json.dumps(relatorio_treino, ensure_ascii=False, indent=2))
    return relatorio_treino


def _executar_avaliacao_teste(
    args: argparse.Namespace,
    modelo_carregado: Any = None,
    tokenizer_carregado: Any = None,
    eh_smoke: bool = False,
) -> dict[str, Any]:
    import torch

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    test_path = Path(args.dataset) / "test.jsonl"
    test_raw = ler_jsonl(test_path)
    limite = 100 if eh_smoke else int(args.amostra_test_gen)
    if limite > 0:
        test_raw = amostra_estratificada(test_raw, limite, seed=args.seed)

    if modelo_carregado is not None and tokenizer_carregado is not None:
        modelo = modelo_carregado
        tokenizer = tokenizer_carregado
        # Se existir melhor_adaptador salvo separado do adaptador em memoria, recarrega se nao for smoke
        if not eh_smoke and (args.saida / "melhor_adaptador").is_dir():
            from peft import PeftModel

            base_limpa, _ = carregar_modelo_s5_bf16(
                args.modelo,
                flash=True,
                use_kernels=args.usar_hub_kernels,
            )
            mover_linguagem_s5(base_limpa, device)
            modelo = PeftModel.from_pretrained(base_limpa, str(args.saida / "melhor_adaptador"))
            mover_linguagem_s5(modelo, device)
    else:
        from peft import PeftModel

        adaptador_dir = args.adaptador
        if adaptador_dir is None:
            for cand in (args.saida / "melhor_adaptador", args.saida / "adaptador_final"):
                if cand.is_dir():
                    adaptador_dir = cand
                    break
        if adaptador_dir is None or not Path(adaptador_dir).is_dir():
            raise SystemExit(f"Adaptador LoRA nao encontrado. Informe --adaptador ou rode --treinar.")
        tokenizer = carregar_tokenizer_s5(str(adaptador_dir))
        base, _ = carregar_modelo_s5_bf16(
            args.modelo,
            flash=True,
            use_kernels=args.usar_hub_kernels,
        )
        mover_linguagem_s5(base, device)
        modelo = PeftModel.from_pretrained(base, str(adaptador_dir))
        mover_linguagem_s5(modelo, device)

    saidas, desempenho = _gerar_em_lote_s5(
        modelo=modelo,
        tokenizer=tokenizer,
        registros=test_raw,
        max_input_tokens=args.max_input_tokens,
        max_new_tokens=args.max_target_tokens,
        proporcao_head=args.proporcao_head,
        batch_eval=args.batch_eval,
        incluir_tipo=args.incluir_tipo_cabecalho,
        device=device,
    )
    metricas = avaliar_predicoes(
        saidas,
        calcular_bertscore=args.calcular_bertscore,
        modelo_cosseno=args.modelo_cosseno,
    )

    args.saida.mkdir(parents=True, exist_ok=True)
    pred_compacta = [
        {
            "id": x["id"],
            "cnj20": x["cnj20"],
            "tipo_documento": x["tipo_documento"],
            "tipo_legivel": x["tipo_legivel"],
            "resumo": x["resumo"],
            "predicao": x["predicao"],
        }
        for x in saidas
    ]
    escrever_jsonl(args.saida / "predicoes.jsonl", pred_compacta)

    rel = {
        "ponto": "RES-03",
        "modelo": args.modelo,
        "adaptador": str(args.adaptador) if args.adaptador else None,
        "n_avaliados": len(saidas),
        "metricas": metricas,
        "desempenho": desempenho,
        "ambiente": coletar_perfil_ambiente(),
    }
    gravar_json_atomico(args.saida / "metricas.json", rel)
    return rel


def _fundir_modelo(args: argparse.Namespace) -> None:
    import shutil
    from peft import PeftModel

    _recusar_destino_proibido(args.saida)
    adaptador = args.adaptador
    if adaptador is None:
        raise SystemExit("Informe --adaptador <pasta_melhor_adaptador> para --fundir-modelo.")
    adaptador_path = Path(adaptador)
    if not adaptador_path.is_dir():
        raise SystemExit(f"Pasta de adaptador nao encontrada: {adaptador}")

    try:
        tokenizer = carregar_tokenizer_s5(str(adaptador_path))
    except Exception:
        tokenizer = carregar_tokenizer_s5(args.modelo)

    base, _ = carregar_modelo_s5_bf16(
        args.modelo,
        flash=False,
        use_kernels=args.usar_hub_kernels,
    )
    peft_mod = PeftModel.from_pretrained(base, str(adaptador_path))
    try:
        fundido = peft_mod.merge_and_unload(safe_merge=True)
    except TypeError:
        fundido = peft_mod.merge_and_unload()
    amarrado = _ponteiros_amarrados(fundido)

    args.saida.mkdir(parents=True, exist_ok=True)
    fundido.save_pretrained(str(args.saida), safe_serialization=True)
    tokenizer.save_pretrained(str(args.saida))
    if getattr(fundido, "generation_config", None) is not None:
        try:
            fundido.generation_config.save_pretrained(str(args.saida))
        except Exception:
            pass

    jinja_src = adaptador_path / "chat_template.jinja"
    jinja_dst = args.saida / "chat_template.jinja"
    if jinja_src.is_file() and not jinja_dst.is_file():
        shutil.copy2(jinja_src, jinja_dst)

    safetensors_arqs = sorted(p.name for p in args.saida.glob("*.safetensors"))
    tamanho_mb = round(
        sum(p.stat().st_size for p in args.saida.iterdir() if p.is_file()) / (1024 * 1024),
        2,
    )
    rel_fusao = {
        "status": "fundido",
        "modelo_base": args.modelo,
        "adaptador": str(adaptador_path),
        "saida": str(args.saida),
        "tie_word_embeddings_pos_fusao": amarrado,
        "arquivos_safetensors": safetensors_arqs,
        "tamanho_total_mb": tamanho_mb,
    }
    gravar_json_atomico(args.saida / "relatorio_fusao.json", rel_fusao)
    print(json.dumps(rel_fusao, ensure_ascii=False, indent=2))


def construir_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="RES-03: LoRA BF16 do S5-nano para sumarizacao")
    p.add_argument("--conferir", action="store_true")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--treinar", action="store_true")
    p.add_argument("--confirmar", action="store_true")
    p.add_argument("--avaliar", action="store_true")
    p.add_argument("--avaliar-teste", action="store_true")
    p.add_argument("--fundir-modelo", action="store_true")

    p.add_argument("--modelo", default="maritaca-ai/S5-nano")
    p.add_argument("--dataset", type=Path, default=None, help="Padrão: $TCC_DEPOSITO/m5_resumo/destilacao/dataset_cnj20")
    p.add_argument("--saida", type=Path, required=True)
    p.add_argument("--adaptador", type=Path, default=None)

    p.add_argument("--max-input-tokens", type=int, default=4096)
    p.add_argument("--max-target-tokens", type=int, default=192)
    p.add_argument("--proporcao-head", type=float, default=0.35)

    p.add_argument("--epocas", type=float, default=1.5)
    p.add_argument("--batch", type=int, default=2)
    p.add_argument("--accum", type=int, default=16)
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--warmup-ratio", type=float, default=0.05)
    p.add_argument("--weight-decay", type=float, default=0.01)

    p.add_argument("--lora-r", type=int, default=32)
    p.add_argument("--lora-alpha", type=int, default=64)
    p.add_argument("--lora-dropout", type=float, default=0.05)

    p.add_argument("--eval-cada-epoca", type=float, default=0.5)
    p.add_argument("--limite-treino", type=int, default=0, help="0 = usa todo train.jsonl; >0 = amostra estratificada.")
    p.add_argument("--amostra-val-loss", type=int, default=1000, help="0 = usa todo validation.jsonl; >0 = amostra estratificada.")
    p.add_argument("--amostra-val-gen", type=int, default=500)
    p.add_argument("--amostra-test-gen", type=int, default=2500)
    p.add_argument("--batch-eval", type=int, default=8)
    p.add_argument("--neftune-alpha", type=float, default=0.0)

    p.add_argument("--perda-em-blocos", dest="perda_em_blocos", action="store_true")
    p.add_argument("--sem-perda-em-blocos", dest="perda_em_blocos", action="store_false")
    p.set_defaults(perda_em_blocos=True)

    p.add_argument("--gradient-checkpointing", dest="gradient_checkpointing", action="store_true")
    p.add_argument("--sem-gradient-checkpointing", dest="gradient_checkpointing", action="store_false")
    p.set_defaults(gradient_checkpointing=True)

    p.add_argument("--incluir-tipo-cabecalho", dest="incluir_tipo_cabecalho", action="store_true")
    p.add_argument("--sem-tipo-cabecalho", dest="incluir_tipo_cabecalho", action="store_false")
    p.set_defaults(incluir_tipo_cabecalho=True)

    p.add_argument("--usar-hub-kernels", dest="usar_hub_kernels", action="store_true")
    p.add_argument("--sem-hub-kernels", dest="usar_hub_kernels", action="store_false")
    p.set_defaults(usar_hub_kernels=False)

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
    if args.fundir_modelo:
        _fundir_modelo(args)
        return
    if args.smoke:
        _executar_treino(args, eh_smoke=True)
        return
    if args.treinar:
        _executar_treino(args, eh_smoke=False)
        return
    if args.avaliar or args.avaliar_teste:
        rel = _executar_avaliacao_teste(args)
        print(json.dumps(rel, ensure_ascii=False, indent=2))
        return
    conferir(args)


if __name__ == "__main__":
    main()
