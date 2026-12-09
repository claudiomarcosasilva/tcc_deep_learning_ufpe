"""Monta, valida e grava `experiment_report.json` de uma vez.

Null é lícito onde a etapa não rodou e onde o artefato não registrou a
medida: pico de VRAM, vazão, latência, máscara, fertilidade, stride, hash e
contagens de split. Uma rodada de span exige F1, curva e calibração finitos.
Uma rodada só de linguagem deixa esses campos null e preenche a perda, a
perplexidade ou a acurácia de token. Zero no lugar de uma medida que não
houve é recusado: zero seria um resultado.
"""

from __future__ import annotations

import json
import math
import os
from datetime import datetime, timezone
from pathlib import Path

from .ambiente import fixar_semente, hash_commit, perfil_hardware
from .erros import RelatorioInvalido


TAREFAS = ("token_classification", "token_classification_ner", "section_segmentation", "causal_sft")
TAREFAS_SPAN = ("token_classification", "token_classification_ner", "section_segmentation")
CABECAS = ("Linear", "Linear_plus_CRF", "LoRA_CausalHead")
OBJETIVOS = ("MLM", "WWM", "MLM_Whole_Word_Masking", "CLM")
PERDAS = ("cross_entropy", "focal_loss", "crf_nll", "crf_negative_log_likelihood")
ESQUEMAS_CPT = (
    ("mlm_or_clm_eval_loss", "token_top1_accuracy"),
    ("mlm_eval_loss", "mlm_top1_accuracy"),
    ("clm_eval_loss", "clm_top1_accuracy"),
)
METODOS_PEFT = ("LoRA", "QLoRA")

CHAVES_RAIZ = {
    "experiment_metadata",
    "hardware_and_environment_profile",
    "dataset_and_preprocessing_profile",
    "training_pipeline_config",
    "computational_profiling",
    "training_dynamics_history",
    "evaluation_metrics_test_set",
}
CHAVES_META = {
    "experiment_id",
    "experiment_group",
    "timestamp_start",
    "timestamp_end",
    "total_wall_time_seconds",
    "random_seed",
    "deterministic_cudnn",
    "git_commit_hash",
    "notes",
}
CHAVES_HISTORIA = {
    "epoch",
    "step",
    "train_loss",
    "val_loss",
    "cpt_perplexity",
    "val_macro_f1",
    "val_micro_f1",
    "learning_rate",
}
CHAVES_CLASSE = {"support", "precision", "recall", "f1", "pr_auc", "boundary_error_rate"}
CHAVES_ESTRITAS = {
    "micro_precision",
    "micro_recall",
    "micro_f1",
    "macro_precision",
    "macro_recall",
    "macro_f1",
    "weighted_f1",
}
FAIXAS = ("0_128_tokens_f1", "129_256_tokens_f1", "257_512_tokens_f1")


def _identificador(valor: str) -> bool:
    return bool(valor) and all(caractere.isalnum() or caractere in "-_" for caractere in valor)


def etapa_cpt(
    *,
    enabled: bool,
    base_model: str,
    objective: str,
    mask_probability: float | None = None,
    corpus_size_docs: int | None = None,
    epochs: float | None = None,
    effective_batch_size: int | None = None,
    learning_rate: float | None = None,
    lr_scheduler: str | None = None,
    warmup_steps: int | None = None,
    weight_decay: float | None = None,
) -> dict:
    return {
        "enabled": enabled,
        "base_model": base_model,
        "objective": objective,
        "mask_probability": mask_probability,
        "corpus_size_docs": corpus_size_docs,
        "epochs": epochs,
        "effective_batch_size": effective_batch_size,
        "learning_rate": learning_rate,
        "lr_scheduler": lr_scheduler,
        "warmup_steps": warmup_steps,
        "weight_decay": weight_decay,
    }


def etapa_finetune_ausente(*, task: str, head_architecture: str) -> dict:
    """Segunda etapa que esta rodada não executou. Os numéricos ficam null."""

    return {
        "task": task,
        "head_architecture": head_architecture,
        "peft_config": {
            "enabled": False,
            "method": None,
            "r": None,
            "alpha": None,
            "target_modules": [],
        },
        "frozen_layers": None,
        "epochs": None,
        "per_device_batch_size": None,
        "gradient_accumulation_steps": None,
        "learning_rate_encoder": None,
        "learning_rate_head": None,
        "loss_function": None,
        "early_stopping_patience": None,
        "best_checkpoint_step": None,
        "best_checkpoint_epoch": None,
    }


def etapa_finetune(
    *,
    task: str,
    head_architecture: str,
    epochs: float,
    per_device_batch_size: int,
    gradient_accumulation_steps: int,
    learning_rate_encoder: float,
    loss_function: str,
    early_stopping_patience: int,
    best_checkpoint_step: int,
    best_checkpoint_epoch: float,
    frozen_layers: int = 0,
    learning_rate_head: float | None = None,
    peft_enabled: bool = False,
    peft_method: str | None = None,
    peft_r: int | None = None,
    peft_alpha: int | None = None,
    peft_target_modules: list[str] | None = None,
) -> dict:
    return {
        "task": task,
        "head_architecture": head_architecture,
        "peft_config": {
            "enabled": peft_enabled,
            "method": peft_method,
            "r": peft_r,
            "alpha": peft_alpha,
            "target_modules": list(peft_target_modules or []),
        },
        "frozen_layers": frozen_layers,
        "epochs": epochs,
        "per_device_batch_size": per_device_batch_size,
        "gradient_accumulation_steps": gradient_accumulation_steps,
        "learning_rate_encoder": learning_rate_encoder,
        "learning_rate_head": learning_rate_head,
        "loss_function": loss_function,
        "early_stopping_patience": early_stopping_patience,
        "best_checkpoint_step": best_checkpoint_step,
        "best_checkpoint_epoch": best_checkpoint_epoch,
    }


def destino_permitido(caminho: Path) -> None:
    absoluto = Path(os.path.abspath(caminho))
    if absoluto.name != "experiment_report.json":
        raise RelatorioInvalido("O arquivo final se chama experiment_report.json.")
    partes = set(absoluto.parts)
    if "docs" in partes or "dados_experimentos" in partes:
        raise RelatorioInvalido(f"Este caminho não recebe o relatório: {absoluto}.")
    texto = str(absoluto)
    if texto == "/datasets" or texto.startswith("/datasets/"):
        raise RelatorioInvalido(f"Este caminho não recebe o relatório: {absoluto}.")
    if texto == "/volume/sdb2" or texto.startswith("/volume/sdb2/"):
        raise RelatorioInvalido(f"Este caminho não recebe o relatório: {absoluto}.")


def gravar_atomico(caminho: Path, payload: dict) -> None:
    caminho.parent.mkdir(parents=True, exist_ok=True)
    temporario = caminho.with_name(caminho.name + ".tmp")
    texto = json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    with temporario.open("w", encoding="utf-8") as handle:
        handle.write(texto)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporario, caminho)


def _chaves(objeto, esperadas: set[str], caminho: str, erros: list[str]) -> bool:
    return _chaves_opcionais(objeto, esperadas, set(), caminho, erros)


def _chaves_opcionais(objeto, obrigatorias: set[str], opcionais: set[str], caminho: str, erros: list[str]) -> bool:
    if not isinstance(objeto, dict):
        erros.append(f"{caminho}: objeto esperado.")
        return False
    presentes = set(objeto)
    faltam = obrigatorias - presentes
    sobram = presentes - obrigatorias - opcionais
    for chave in sorted(faltam):
        erros.append(f"{caminho}.{chave}: ausente.")
    for chave in sorted(sobram):
        erros.append(f"{caminho}.{chave}: chave fora do schema.")
    return not faltam and not sobram


def _numero(valor, caminho: str, erros: list[str], *, inteiro: bool = False, nulo: bool = False, minimo=None, maximo=None) -> None:
    if valor is None:
        if not nulo:
            erros.append(f"{caminho}: null indevido.")
        return
    if isinstance(valor, bool) or not isinstance(valor, (int, float)):
        erros.append(f"{caminho}: número esperado.")
        return
    if inteiro and not isinstance(valor, int):
        erros.append(f"{caminho}: inteiro esperado.")
        return
    if isinstance(valor, float) and not math.isfinite(valor):
        erros.append(f"{caminho}: NaN ou infinito.")
        return
    if minimo is not None and valor < minimo:
        erros.append(f"{caminho}: abaixo de {minimo}.")
    if maximo is not None and valor > maximo:
        erros.append(f"{caminho}: acima de {maximo}.")


def _texto(valor, caminho: str, erros: list[str], *, nulo: bool = False, vazio: bool = False) -> None:
    if valor is None:
        if not nulo:
            erros.append(f"{caminho}: null indevido.")
        return
    if not isinstance(valor, str):
        erros.append(f"{caminho}: texto esperado.")
        return
    if not vazio and valor == "":
        erros.append(f"{caminho}: texto vazio.")


def _bool(valor, caminho: str, erros: list[str]) -> None:
    if not isinstance(valor, bool):
        erros.append(f"{caminho}: booleano esperado.")


def _iso(valor, caminho: str, erros: list[str]) -> datetime | None:
    if not isinstance(valor, str):
        erros.append(f"{caminho}: timestamp ISO-8601 esperado.")
        return None
    try:
        return datetime.fromisoformat(valor)
    except ValueError:
        erros.append(f"{caminho}: timestamp ISO-8601 inválido.")
        return None


def _taxa(valor, caminho: str, erros: list[str], *, nulo: bool = False) -> None:
    _numero(valor, caminho, erros, nulo=nulo, minimo=0.0, maximo=1.0)


def _so_na_sequencia(valor, caminho: str, erros: list[str], *, sequencia: bool, taxa: bool = True, minimo=None, maximo=None) -> None:
    """Fora da avaliação de span o campo fica null. Zero não substitui a medida."""

    if not sequencia:
        if valor is not None:
            erros.append(f"{caminho}: null quando não há avaliação de span.")
        return
    if taxa:
        _taxa(valor, caminho, erros)
        return
    _numero(valor, caminho, erros, minimo=minimo, maximo=maximo)


def _validar_cpt(etapa: dict, erros: list[str]) -> None:
    esperadas = {
        "enabled",
        "base_model",
        "objective",
        "mask_probability",
        "corpus_size_docs",
        "epochs",
        "effective_batch_size",
        "learning_rate",
        "lr_scheduler",
        "warmup_steps",
        "weight_decay",
    }
    if not _chaves(etapa, esperadas, "training_pipeline_config.stage_1_cpt", erros):
        return
    _bool(etapa["enabled"], "training_pipeline_config.stage_1_cpt.enabled", erros)
    _texto(etapa["objective"], "training_pipeline_config.stage_1_cpt.objective", erros)
    if isinstance(etapa["objective"], str) and etapa["objective"] not in OBJETIVOS:
        erros.append("training_pipeline_config.stage_1_cpt.objective: use MLM, WWM ou CLM.")
    if not etapa["enabled"]:
        _texto(etapa["base_model"], "training_pipeline_config.stage_1_cpt.base_model", erros, vazio=True)
        for chave in (
            "mask_probability",
            "corpus_size_docs",
            "epochs",
            "effective_batch_size",
            "learning_rate",
            "lr_scheduler",
            "warmup_steps",
            "weight_decay",
        ):
            if etapa[chave] is not None:
                erros.append(f"training_pipeline_config.stage_1_cpt.{chave}: null com a etapa desligada.")
        return
    _texto(etapa["base_model"], "training_pipeline_config.stage_1_cpt.base_model", erros)
    _numero(etapa["epochs"], "training_pipeline_config.stage_1_cpt.epochs", erros, minimo=0.0)
    _numero(etapa["effective_batch_size"], "training_pipeline_config.stage_1_cpt.effective_batch_size", erros, inteiro=True, minimo=1)
    _numero(etapa["learning_rate"], "training_pipeline_config.stage_1_cpt.learning_rate", erros, minimo=0.0)
    _texto(etapa["lr_scheduler"], "training_pipeline_config.stage_1_cpt.lr_scheduler", erros)
    _numero(etapa["warmup_steps"], "training_pipeline_config.stage_1_cpt.warmup_steps", erros, inteiro=True, minimo=0)
    _numero(etapa["weight_decay"], "training_pipeline_config.stage_1_cpt.weight_decay", erros, minimo=0.0)
    _numero(etapa["corpus_size_docs"], "training_pipeline_config.stage_1_cpt.corpus_size_docs", erros, inteiro=True, minimo=1)
    if etapa["objective"] == "CLM":
        if etapa["mask_probability"] is not None:
            erros.append("training_pipeline_config.stage_1_cpt.mask_probability: null em CLM.")
    else:
        _numero(
            etapa["mask_probability"],
            "training_pipeline_config.stage_1_cpt.mask_probability",
            erros,
            nulo=True,
            minimo=0.0,
            maximo=1.0,
        )


def _validar_peft(peft: dict, erros: list[str], *, exigido: bool) -> None:
    esperadas = {"enabled", "method", "r", "alpha", "target_modules"}
    if not _chaves(peft, esperadas, "training_pipeline_config.stage_2_finetuning.peft_config", erros):
        return
    _bool(peft["enabled"], "training_pipeline_config.stage_2_finetuning.peft_config.enabled", erros)
    modulos = peft["target_modules"]
    if not isinstance(modulos, list) or any(not isinstance(item, str) or not item for item in modulos):
        erros.append("training_pipeline_config.stage_2_finetuning.peft_config.target_modules: lista de textos.")
        return
    if not peft["enabled"]:
        if peft["method"] is not None or peft["r"] is not None or peft["alpha"] is not None or modulos:
            erros.append("training_pipeline_config.stage_2_finetuning.peft_config: desligado pede method, r e alpha null e alvos vazios.")
        return
    if not exigido:
        erros.append("training_pipeline_config.stage_2_finetuning.peft_config: PEFT ligado sem a etapa de ajuste.")
        return
    if peft["method"] not in METODOS_PEFT:
        erros.append("training_pipeline_config.stage_2_finetuning.peft_config.method: LoRA ou QLoRA.")
    _numero(peft["r"], "training_pipeline_config.stage_2_finetuning.peft_config.r", erros, inteiro=True, minimo=1)
    _numero(peft["alpha"], "training_pipeline_config.stage_2_finetuning.peft_config.alpha", erros, inteiro=True, minimo=1)
    if not modulos:
        erros.append("training_pipeline_config.stage_2_finetuning.peft_config.target_modules: vazio com PEFT ligado.")


def _validar_fino(etapa: dict, erros: list[str]) -> bool:
    """Devolve True quando o ajuste fino desta rodada aconteceu."""

    esperadas = {
        "task",
        "head_architecture",
        "frozen_layers",
        "epochs",
        "per_device_batch_size",
        "gradient_accumulation_steps",
        "learning_rate_encoder",
        "learning_rate_head",
        "loss_function",
        "early_stopping_patience",
        "best_checkpoint_step",
        "best_checkpoint_epoch",
    }
    base = "training_pipeline_config.stage_2_finetuning"
    if not _chaves_opcionais(etapa, esperadas, {"peft_config"}, base, erros):
        return False
    _texto(etapa["task"], f"{base}.task", erros)
    _texto(etapa["head_architecture"], f"{base}.head_architecture", erros)
    if isinstance(etapa["task"], str) and etapa["task"] not in TAREFAS:
        erros.append(f"{base}.task: use {', '.join(TAREFAS)}.")
    if isinstance(etapa["head_architecture"], str) and etapa["head_architecture"] not in CABECAS:
        erros.append(f"{base}.head_architecture: use {', '.join(CABECAS)}.")
    rodou = etapa["epochs"] is not None
    if not rodou:
        for chave in (
            "frozen_layers",
            "per_device_batch_size",
            "gradient_accumulation_steps",
            "learning_rate_encoder",
            "learning_rate_head",
            "loss_function",
            "early_stopping_patience",
            "best_checkpoint_step",
            "best_checkpoint_epoch",
        ):
            if etapa[chave] is not None:
                erros.append(f"{base}.{chave}: null quando epochs é null.")
        if isinstance(etapa.get("peft_config"), dict):
            _validar_peft(etapa["peft_config"], erros, exigido=False)
        return False
    _numero(etapa["epochs"], f"{base}.epochs", erros, minimo=0.0)
    _numero(etapa["frozen_layers"], f"{base}.frozen_layers", erros, inteiro=True, minimo=0)
    _numero(etapa["per_device_batch_size"], f"{base}.per_device_batch_size", erros, inteiro=True, minimo=1)
    _numero(etapa["gradient_accumulation_steps"], f"{base}.gradient_accumulation_steps", erros, inteiro=True, minimo=1)
    _numero(etapa["learning_rate_encoder"], f"{base}.learning_rate_encoder", erros, minimo=0.0)
    _numero(etapa["learning_rate_head"], f"{base}.learning_rate_head", erros, nulo=True, minimo=0.0)
    _texto(etapa["loss_function"], f"{base}.loss_function", erros)
    if isinstance(etapa["loss_function"], str) and etapa["loss_function"] not in PERDAS:
        erros.append(f"{base}.loss_function: use {', '.join(PERDAS)}.")
    _numero(etapa["early_stopping_patience"], f"{base}.early_stopping_patience", erros, inteiro=True, minimo=0)
    _numero(etapa["best_checkpoint_step"], f"{base}.best_checkpoint_step", erros, inteiro=True, minimo=0)
    _numero(etapa["best_checkpoint_epoch"], f"{base}.best_checkpoint_epoch", erros, minimo=0.0)
    if isinstance(etapa.get("peft_config"), dict):
        _validar_peft(etapa["peft_config"], erros, exigido=True)
    return True


def _validar_dataset(bloco: dict, erros: list[str]) -> None:
    base = "dataset_and_preprocessing_profile"
    esperadas = {"dataset_name", "dataset_version_hash", "tagging_scheme", "tokenizer", "treatment_strategy", "splits"}
    if not _chaves(bloco, esperadas, base, erros):
        return
    _texto(bloco["dataset_name"], f"{base}.dataset_name", erros)
    _texto(bloco["dataset_version_hash"], f"{base}.dataset_version_hash", erros, nulo=True)
    if isinstance(bloco["dataset_version_hash"], str) and not bloco["dataset_version_hash"].startswith("md5:"):
        erros.append(f"{base}.dataset_version_hash: prefixo md5:.")
    if bloco.get("tagging_scheme") not in {"BIO", "BIOES", "COMPLETION_ONLY"}:
        erros.append(f"{base}.tagging_scheme: BIO, BIOES ou COMPLETION_ONLY.")
    tokenizer = bloco.get("tokenizer")
    if isinstance(tokenizer, dict):
        identidade = set(tokenizer) & {"path", "name_or_path"}
        if identidade not in ({"path"}, {"name_or_path"}):
            erros.append(f"{base}.tokenizer: informe path ou name_or_path.")
        else:
            _texto(tokenizer[next(iter(identidade))], f"{base}.tokenizer.{next(iter(identidade))}", erros)
    medidas = {"vocab_size", "max_seq_length", "sliding_window_stride", "subword_fertility_avg"}
    _chaves_opcionais(tokenizer, medidas, {"path", "name_or_path"}, f"{base}.tokenizer", erros)
    if isinstance(tokenizer, dict) and medidas <= set(tokenizer):
        _numero(tokenizer["vocab_size"], f"{base}.tokenizer.vocab_size", erros, inteiro=True, minimo=1)
        _numero(tokenizer["max_seq_length"], f"{base}.tokenizer.max_seq_length", erros, inteiro=True, minimo=1)
        _numero(tokenizer["sliding_window_stride"], f"{base}.tokenizer.sliding_window_stride", erros, inteiro=True, nulo=True, minimo=0)
        _numero(tokenizer["subword_fertility_avg"], f"{base}.tokenizer.subword_fertility_avg", erros, nulo=True, minimo=0.0)
        if isinstance(tokenizer.get("subword_fertility_avg"), (int, float)) and not isinstance(tokenizer.get("subword_fertility_avg"), bool):
            if tokenizer["subword_fertility_avg"] <= 0:
                erros.append(f"{base}.tokenizer.subword_fertility_avg: a média precisa ser positiva.")
    tratamento = bloco.get("treatment_strategy")
    if _chaves(tratamento, {"sampling_method", "bucketing", "deduplication"}, f"{base}.treatment_strategy", erros):
        for chave in ("sampling_method", "bucketing", "deduplication"):
            _texto(tratamento[chave], f"{base}.treatment_strategy.{chave}", erros)
    splits = bloco.get("splits")
    if _chaves(splits, {"train", "validation", "test"}, f"{base}.splits", erros):
        for nome in ("train", "validation", "test"):
            item = splits[nome]
            if _chaves(item, {"documents", "tokens", "entities"}, f"{base}.splits.{nome}", erros):
                for campo in ("documents", "tokens", "entities"):
                    _numero(item[campo], f"{base}.splits.{nome}.{campo}", erros, inteiro=True, nulo=True, minimo=0)


def _validar_hardware(bloco: dict, erros: list[str]) -> None:
    base = "hardware_and_environment_profile"
    esperadas = {"hostname", "os", "python_version", "frameworks", "cpu", "ram", "gpu"}
    if not _chaves(bloco, esperadas, base, erros):
        return
    for chave in ("hostname", "os", "python_version"):
        _texto(bloco[chave], f"{base}.{chave}", erros)
    frameworks = bloco.get("frameworks")
    if _chaves(frameworks, {"pytorch", "transformers", "cuda", "cudnn"}, f"{base}.frameworks", erros):
        for chave in ("pytorch", "transformers", "cuda", "cudnn"):
            _texto(frameworks[chave], f"{base}.frameworks.{chave}", erros)
    cpu = bloco.get("cpu")
    if _chaves(cpu, {"model", "physical_cores", "logical_threads"}, f"{base}.cpu", erros):
        _texto(cpu["model"], f"{base}.cpu.model", erros)
        _numero(cpu["physical_cores"], f"{base}.cpu.physical_cores", erros, inteiro=True, minimo=1)
        _numero(cpu["logical_threads"], f"{base}.cpu.logical_threads", erros, inteiro=True, minimo=1)
    ram = bloco.get("ram")
    if _chaves(ram, {"total_gb", "speed_mts"}, f"{base}.ram", erros):
        _numero(ram["total_gb"], f"{base}.ram.total_gb", erros, minimo=0.0)
        _numero(ram["speed_mts"], f"{base}.ram.speed_mts", erros, inteiro=True, nulo=True, minimo=1)
    gpu = bloco.get("gpu")
    if _chaves(
        gpu,
        {"device_name", "vram_total_mb", "compute_capability", "gpu_count", "precision_mode", "attention_backend"},
        f"{base}.gpu",
        erros,
    ):
        _texto(gpu["device_name"], f"{base}.gpu.device_name", erros)
        _numero(gpu["vram_total_mb"], f"{base}.gpu.vram_total_mb", erros, minimo=0.0)
        _texto(gpu["compute_capability"], f"{base}.gpu.compute_capability", erros)
        _numero(gpu["gpu_count"], f"{base}.gpu.gpu_count", erros, inteiro=True, minimo=0)
        if gpu.get("precision_mode") not in {"fp32", "fp16", "bf16"}:
            erros.append(f"{base}.gpu.precision_mode: fp32, fp16 ou bf16.")
        if gpu.get("attention_backend") not in {"eager", "sdpa", "flash_attention_2"}:
            erros.append(f"{base}.gpu.attention_backend: eager, sdpa ou flash_attention_2.")


def _validar_eficiencia(bloco: dict, erros: list[str], *, treino_rodou: bool) -> None:
    base = "computational_profiling"
    if not _chaves(bloco, {"training_efficiency", "inference_benchmark_test_set"}, base, erros):
        return
    treino = bloco["training_efficiency"]
    campos = {
        "peak_vram_allocated_mb",
        "peak_vram_reserved_mb",
        "avg_tokens_per_second",
        "avg_samples_per_second",
        "total_tflops_estimated",
        "energy_consumption_kwh_est",
    }
    if _chaves(treino, campos, f"{base}.training_efficiency", erros):
        for chave in ("peak_vram_allocated_mb", "peak_vram_reserved_mb"):
            _numero(treino[chave], f"{base}.training_efficiency.{chave}", erros, nulo=True, minimo=0.0)
        for chave in ("avg_tokens_per_second", "avg_samples_per_second"):
            if not treino_rodou:
                if treino[chave] is not None:
                    erros.append(f"{base}.training_efficiency.{chave}: null quando o treino não rodou.")
            else:
                _numero(treino[chave], f"{base}.training_efficiency.{chave}", erros, nulo=True, minimo=0.0)
        for chave in ("total_tflops_estimated", "energy_consumption_kwh_est"):
            if not treino_rodou and treino[chave] is not None:
                erros.append(f"{base}.training_efficiency.{chave}: null quando o treino não rodou.")
                continue
            _numero(treino[chave], f"{base}.training_efficiency.{chave}", erros, nulo=True, minimo=0.0)
    inferencia = bloco["inference_benchmark_test_set"]
    campos = {
        "batch_size_eval",
        "latency_p50_ms",
        "latency_p95_ms",
        "latency_p99_ms",
        "throughput_docs_per_sec",
        "model_disk_size_mb",
        "trainable_parameters",
    }
    if not _chaves_opcionais(inferencia, campos, {"total_parameters"}, f"{base}.inference_benchmark_test_set", erros):
        return
    if inferencia.get("batch_size_eval") != 1:
        erros.append(f"{base}.inference_benchmark_test_set.batch_size_eval: o protocolo fixa 1.")
    medidas_latencia = ("latency_p50_ms", "latency_p95_ms", "latency_p99_ms", "throughput_docs_per_sec")
    latencia_presente = [inferencia.get(chave) is not None for chave in medidas_latencia]
    if any(latencia_presente) and not all(latencia_presente):
        erros.append(f"{base}.inference_benchmark_test_set: latência e vazão vêm juntas, ou todas null se a bateria não rodou.")
    for chave in medidas_latencia:
        _numero(inferencia[chave], f"{base}.inference_benchmark_test_set.{chave}", erros, nulo=True, minimo=0.0)
    _numero(inferencia["model_disk_size_mb"], f"{base}.inference_benchmark_test_set.model_disk_size_mb", erros, minimo=0.0)
    if "total_parameters" in inferencia:
        _numero(inferencia["total_parameters"], f"{base}.inference_benchmark_test_set.total_parameters", erros, inteiro=True, nulo=True, minimo=0)
    _numero(inferencia["trainable_parameters"], f"{base}.inference_benchmark_test_set.trainable_parameters", erros, inteiro=True, minimo=0)
    if (
        isinstance(inferencia.get("total_parameters"), int)
        and isinstance(inferencia.get("trainable_parameters"), int)
        and inferencia["trainable_parameters"] > inferencia["total_parameters"]
    ):
        erros.append(f"{base}.inference_benchmark_test_set.trainable_parameters: maior que o total.")
    latencias = [inferencia.get("latency_p50_ms"), inferencia.get("latency_p95_ms"), inferencia.get("latency_p99_ms")]
    if all(isinstance(valor, (int, float)) and not isinstance(valor, bool) for valor in latencias):
        if not (latencias[0] <= latencias[1] <= latencias[2]):
            erros.append(f"{base}.inference_benchmark_test_set: p50 ≤ p95 ≤ p99.")


def _validar_historia(historia: list, erros: list[str], *, treino_rodou: bool) -> None:
    if not isinstance(historia, list):
        erros.append("training_dynamics_history: lista esperada.")
        return
    if not treino_rodou:
        if historia:
            erros.append("training_dynamics_history: o treino não rodou, a história fica vazia.")
        return
    if not historia:
        erros.append("training_dynamics_history: a rodada precisa de ao menos um ponto de avaliação.")
        return
    for indice, ponto in enumerate(historia):
        caminho = f"training_dynamics_history[{indice}]"
        if not _chaves(ponto, CHAVES_HISTORIA, caminho, erros):
            continue
        _numero(ponto["epoch"], f"{caminho}.epoch", erros, minimo=0.0)
        _numero(ponto["step"], f"{caminho}.step", erros, inteiro=True, minimo=0)
        _numero(ponto["train_loss"], f"{caminho}.train_loss", erros)
        _numero(ponto["val_loss"], f"{caminho}.val_loss", erros)
        _numero(ponto["cpt_perplexity"], f"{caminho}.cpt_perplexity", erros, nulo=True, minimo=0.0)
        _taxa(ponto["val_macro_f1"], f"{caminho}.val_macro_f1", erros, nulo=True)
        _taxa(ponto["val_micro_f1"], f"{caminho}.val_micro_f1", erros, nulo=True)
        _numero(ponto["learning_rate"], f"{caminho}.learning_rate", erros, minimo=0.0)


def _validar_curvas(bloco: dict, erros: list[str], *, sequencia: bool) -> None:
    base = "evaluation_metrics_test_set.curve_coordinates_downsampled"
    if not _chaves_opcionais(bloco, {"roc_curve_macro", "pr_curve_macro"}, {"interpolation_points"}, base, erros):
        return
    pontos = bloco.get("interpolation_points")
    if "interpolation_points" in bloco:
        _numero(pontos, f"{base}.interpolation_points", erros, inteiro=True, minimo=2)
    for nome, par in (("roc_curve_macro", ("fpr", "tpr")), ("pr_curve_macro", ("recall", "precision"))):
        curva = bloco.get(nome)
        if not _chaves(curva, set(par), f"{base}.{nome}", erros):
            continue
        eixos = []
        for eixo in par:
            valores = curva[eixo]
            if not isinstance(valores, list):
                erros.append(f"{base}.{nome}.{eixo}: lista esperada.")
                continue
            if not sequencia:
                if valores:
                    erros.append(f"{base}.{nome}.{eixo}: vazio quando não há avaliação de span.")
                continue
            if len(valores) < 2:
                erros.append(f"{base}.{nome}.{eixo}: ao menos dois pontos, com extremos 0 e 1.")
                continue
            for valor in valores:
                _taxa(valor, f"{base}.{nome}.{eixo}", erros)
            eixos.append(valores)
        if not sequencia or len(eixos) != 2:
            continue
        if len(eixos[0]) != len(eixos[1]):
            erros.append(f"{base}.{nome}: os dois eixos têm o mesmo comprimento.")
            continue
        if isinstance(pontos, int) and not isinstance(pontos, bool) and len(eixos[0]) != pontos:
            erros.append(f"{base}.{nome}: interpolation_points não bate com a curva.")
        if all(isinstance(valor, (int, float)) and not isinstance(valor, bool) for valor in eixos[0]):
            if eixos[0][0] != 0.0 or eixos[0][-1] != 1.0:
                erros.append(f"{base}.{nome}.{par[0]}: começa em 0 e termina em 1.")


def _validar_matriz(bloco: dict, erros: list[str], *, sequencia: bool) -> None:
    base = "evaluation_metrics_test_set.confusion_matrix"
    if not _chaves(bloco, {"labels", "normalized_by_true_row", "raw_counts"}, base, erros):
        return
    rotulos = bloco["labels"]
    if not isinstance(rotulos, list) or any(not isinstance(item, str) for item in rotulos):
        erros.append(f"{base}.labels: lista de textos.")
        return
    if sequencia and not rotulos:
        erros.append(f"{base}.labels: vazia numa avaliação de span.")
    if not sequencia and rotulos:
        erros.append(f"{base}.labels: vazia quando não há avaliação de span.")
    n = len(rotulos)
    for nome in ("normalized_by_true_row", "raw_counts"):
        linhas = bloco[nome]
        if not isinstance(linhas, list) or len(linhas) != n:
            erros.append(f"{base}.{nome}: uma linha por rótulo.")
            continue
        for i, linha in enumerate(linhas):
            if not isinstance(linha, list) or len(linha) != n:
                erros.append(f"{base}.{nome}[{i}]: a matriz é quadrada.")
                continue
            for valor in linha:
                if nome == "raw_counts":
                    _numero(valor, f"{base}.{nome}", erros, inteiro=True, minimo=0)
                else:
                    _taxa(valor, f"{base}.{nome}", erros)


def _validar_avaliacao(bloco: dict, erros: list[str], *, finetune: bool, tarefa: str | None) -> None:
    base = "evaluation_metrics_test_set"
    esperadas = {
        "cpt_intrinsic_metrics",
        "global_sequence_metrics_strict_seqeval",
        "global_sequence_metrics_relaxed_partial",
        "calibration_and_ranking",
        "per_class_metrics",
        "confusion_matrix",
        "curve_coordinates_downsampled",
        "error_analysis_diagnostics",
    }
    if not _chaves(bloco, esperadas, base, erros):
        return
    estritas = bloco["global_sequence_metrics_strict_seqeval"]
    if not _chaves(estritas, CHAVES_ESTRITAS, f"{base}.global_sequence_metrics_strict_seqeval", erros):
        return
    sequencia = estritas["micro_f1"] is not None
    if finetune and tarefa in TAREFAS_SPAN and not sequencia:
        erros.append(f"{base}: ajuste de span sem F1 de teste.")
    # Inferência da cabeça congelada: epochs null, tarefa de span e F1 medido.
    # F1 com tarefa de linguagem, ou com o ajuste fino ausente fora de span, continua recusado.
    if sequencia and (tarefa == "causal_sft" or (not finetune and tarefa not in TAREFAS_SPAN)):
        erros.append(f"{base}: F1 de span sem etapa de rotulagem.")
    for chave in CHAVES_ESTRITAS:
        _so_na_sequencia(estritas[chave], f"{base}.global_sequence_metrics_strict_seqeval.{chave}", erros, sequencia=sequencia)
    parcial = bloco["global_sequence_metrics_relaxed_partial"]
    if _chaves(
        parcial,
        {"partial_match_f1", "type_match_ignoring_boundaries_f1"},
        f"{base}.global_sequence_metrics_relaxed_partial",
        erros,
    ):
        for chave in ("partial_match_f1", "type_match_ignoring_boundaries_f1"):
            _so_na_sequencia(
                parcial[chave],
                f"{base}.global_sequence_metrics_relaxed_partial.{chave}",
                erros,
                sequencia=sequencia,
            )
    calibracao = bloco["calibration_and_ranking"]
    if _chaves(
        calibracao,
        {"roc_auc_macro_ovr", "pr_auc_macro", "expected_calibration_error_ece", "brier_score"},
        f"{base}.calibration_and_ranking",
        erros,
    ):
        for chave in ("roc_auc_macro_ovr", "pr_auc_macro", "expected_calibration_error_ece"):
            _so_na_sequencia(calibracao[chave], f"{base}.calibration_and_ranking.{chave}", erros, sequencia=sequencia)
        _so_na_sequencia(
            calibracao["brier_score"],
            f"{base}.calibration_and_ranking.brier_score",
            erros,
            sequencia=sequencia,
            taxa=False,
            minimo=0.0,
        )
    intrinseco = bloco["cpt_intrinsic_metrics"]
    esquema_cpt = None
    if isinstance(intrinseco, dict):
        chaves_cpt = set(intrinseco)
        for perda, acuracia in ESQUEMAS_CPT:
            if chaves_cpt == {perda, "perplexity", acuracia}:
                esquema_cpt = (perda, acuracia)
                break
    if esquema_cpt is None:
        erros.append(
            f"{base}.cpt_intrinsic_metrics: use perplexity com mlm_or_clm_eval_loss e token_top1_accuracy, "
            "ou mlm_eval_loss e mlm_top1_accuracy, ou clm_eval_loss e clm_top1_accuracy."
        )
    else:
        perda, acuracia = esquema_cpt
        _numero(intrinseco[perda], f"{base}.cpt_intrinsic_metrics.{perda}", erros, nulo=True)
        _numero(intrinseco["perplexity"], f"{base}.cpt_intrinsic_metrics.perplexity", erros, nulo=True, minimo=0.0)
        _taxa(intrinseco[acuracia], f"{base}.cpt_intrinsic_metrics.{acuracia}", erros, nulo=True)
        if not sequencia and all(valor is None for valor in intrinseco.values()):
            erros.append(f"{base}.cpt_intrinsic_metrics: a rodada sem span precisa de perda, perplexidade ou acurácia.")
    classes = bloco["per_class_metrics"]
    if not isinstance(classes, dict):
        erros.append(f"{base}.per_class_metrics: objeto esperado.")
    elif not sequencia and classes:
        erros.append(f"{base}.per_class_metrics: vazio quando não há avaliação de span.")
    elif sequencia:
        for nome, item in classes.items():
            if not isinstance(nome, str) or not nome or nome == "O":
                erros.append(f"{base}.per_class_metrics: tipo de entidade inválido {nome!r}.")
                continue
            if not _chaves(item, CHAVES_CLASSE, f"{base}.per_class_metrics.{nome}", erros):
                continue
            _numero(item["support"], f"{base}.per_class_metrics.{nome}.support", erros, inteiro=True, minimo=0)
            for chave in ("precision", "recall", "f1", "pr_auc", "boundary_error_rate"):
                _taxa(item[chave], f"{base}.per_class_metrics.{nome}.{chave}", erros)
    _validar_matriz(bloco["confusion_matrix"], erros, sequencia=sequencia)
    _validar_curvas(bloco["curve_coordinates_downsampled"], erros, sequencia=sequencia)
    diagnostico = bloco["error_analysis_diagnostics"]
    if not _chaves(
        diagnostico,
        {"invalid_bioes_transitions_count", "oov_unk_token_rate_test", "errors_by_sequence_length_bucket"},
        f"{base}.error_analysis_diagnostics",
        erros,
    ):
        return
    if sequencia:
        _numero(
            diagnostico["invalid_bioes_transitions_count"],
            f"{base}.error_analysis_diagnostics.invalid_bioes_transitions_count",
            erros,
            inteiro=True,
            minimo=0,
        )
        _taxa(
            diagnostico["oov_unk_token_rate_test"],
            f"{base}.error_analysis_diagnostics.oov_unk_token_rate_test",
            erros,
        )
    else:
        if diagnostico["invalid_bioes_transitions_count"] is not None:
            erros.append(f"{base}.error_analysis_diagnostics.invalid_bioes_transitions_count: null sem avaliação de span.")
        if diagnostico["oov_unk_token_rate_test"] is not None:
            erros.append(f"{base}.error_analysis_diagnostics.oov_unk_token_rate_test: null sem avaliação de span.")
    faixas = diagnostico["errors_by_sequence_length_bucket"]
    if _chaves(faixas, set(FAIXAS), f"{base}.error_analysis_diagnostics.errors_by_sequence_length_bucket", erros):
        for chave in FAIXAS:
            _taxa(faixas[chave], f"{base}.error_analysis_diagnostics.errors_by_sequence_length_bucket.{chave}", erros, nulo=True)
            if not sequencia and faixas[chave] is not None:
                erros.append(
                    f"{base}.error_analysis_diagnostics.errors_by_sequence_length_bucket.{chave}: null sem avaliação de span."
                )


def validar_relatorio(dados: dict) -> None:
    """Recusa o relatório inteiro se algum campo obrigatório falta, é NaN ou é null indevido."""

    erros: list[str] = []
    if not _chaves(dados, CHAVES_RAIZ, "experiment_report", erros):
        raise RelatorioInvalido(erros)
    meta = dados["experiment_metadata"]
    if _chaves(meta, CHAVES_META, "experiment_metadata", erros):
        if not isinstance(meta["experiment_id"], str) or not _identificador(meta["experiment_id"]):
            erros.append("experiment_metadata.experiment_id: identificador vazio ou com caractere fora de letra, número, _ e -.")
        if not isinstance(meta["experiment_group"], str) or not _identificador(meta["experiment_group"]):
            erros.append("experiment_metadata.experiment_group: identificador vazio ou com caractere fora de letra, número, _ e -.")
        inicio = _iso(meta["timestamp_start"], "experiment_metadata.timestamp_start", erros)
        fim = _iso(meta["timestamp_end"], "experiment_metadata.timestamp_end", erros)
        if inicio is not None and fim is not None and fim < inicio:
            erros.append("experiment_metadata.timestamp_end: anterior ao início.")
        _numero(meta["total_wall_time_seconds"], "experiment_metadata.total_wall_time_seconds", erros, minimo=0.0)
        _numero(meta["random_seed"], "experiment_metadata.random_seed", erros, inteiro=True, minimo=0)
        _bool(meta["deterministic_cudnn"], "experiment_metadata.deterministic_cudnn", erros)
        commit = meta["git_commit_hash"]
        if not isinstance(commit, str) or not 7 <= len(commit) <= 40 or any(c not in "0123456789abcdef" for c in commit):
            erros.append("experiment_metadata.git_commit_hash: SHA-1 hexadecimal, de 7 a 40 dígitos. O gravador usa os 40.")
        _texto(meta["notes"], "experiment_metadata.notes", erros)
    _validar_hardware(dados["hardware_and_environment_profile"], erros)
    _validar_dataset(dados["dataset_and_preprocessing_profile"], erros)
    pipeline = dados["training_pipeline_config"]
    finetune = False
    tarefa = None
    if _chaves(pipeline, {"stage_1_cpt", "stage_2_finetuning"}, "training_pipeline_config", erros):
        _validar_cpt(pipeline["stage_1_cpt"], erros)
        finetune = _validar_fino(pipeline["stage_2_finetuning"], erros)
        tarefa = pipeline["stage_2_finetuning"].get("task") if isinstance(pipeline["stage_2_finetuning"], dict) else None
    cpt = pipeline.get("stage_1_cpt") if isinstance(pipeline, dict) else None
    cpt_ligado = isinstance(cpt, dict) and cpt.get("enabled") is True
    treino_rodou = bool(cpt_ligado or finetune)
    _validar_eficiencia(dados["computational_profiling"], erros, treino_rodou=treino_rodou)
    _validar_historia(dados["training_dynamics_history"], erros, treino_rodou=treino_rodou)
    _validar_avaliacao(dados["evaluation_metrics_test_set"], erros, finetune=finetune, tarefa=tarefa)
    if erros:
        raise RelatorioInvalido(erros)


class ManifestoExperimento:
    """Ciclo de uma rodada: abre o ambiente, recebe as medidas, grava o JSON."""

    def __init__(
        self,
        *,
        experiment_id: str,
        experiment_group: str,
        random_seed: int,
        notes: str,
        hardware: dict,
        git_commit_hash: str,
        deterministic_cudnn: bool,
        timestamp_start: datetime | None = None,
    ):
        self.experiment_id = experiment_id
        self.experiment_group = experiment_group
        self.random_seed = random_seed
        self.notes = notes
        self.hardware = hardware
        self.git_commit_hash = git_commit_hash
        self.deterministic_cudnn = deterministic_cudnn
        self.inicio = timestamp_start or datetime.now(timezone.utc)
        self.dataset = None
        self.stage_1 = None
        self.stage_2 = None
        self.historia: list[dict] = []
        self.eficiencia = None
        self.inferencia = None
        self.avaliacao = None

    @classmethod
    def abrir(
        cls,
        *,
        experiment_id: str,
        experiment_group: str,
        random_seed: int,
        notes: str,
        precision_mode: str,
        attention_backend: str,
        deterministic_cudnn: bool = True,
        fixar: bool = True,
        hardware: dict | None = None,
        git_commit_hash: str | None = None,
        raiz_git: Path | None = None,
    ) -> "ManifestoExperimento":
        """Tira o retrato do host e da semente antes do primeiro passo de treino."""

        if fixar:
            fixar_semente(random_seed, deterministic_cudnn=deterministic_cudnn)
        return cls(
            experiment_id=experiment_id,
            experiment_group=experiment_group,
            random_seed=random_seed,
            notes=notes,
            hardware=hardware or perfil_hardware(precision_mode=precision_mode, attention_backend=attention_backend),
            git_commit_hash=git_commit_hash or hash_commit(raiz_git),
            deterministic_cudnn=deterministic_cudnn,
        )

    def definir_dataset(self, perfil: dict) -> None:
        self.dataset = perfil

    def definir_treino(self, stage_1: dict, stage_2: dict) -> None:
        self.stage_1 = stage_1
        self.stage_2 = stage_2

    def registrar_passo(
        self,
        *,
        epoch: float,
        step: int,
        train_loss: float,
        val_loss: float,
        learning_rate: float,
        cpt_perplexity: float | None = None,
        val_macro_f1: float | None = None,
        val_micro_f1: float | None = None,
    ) -> None:
        self.historia.append(
            {
                "epoch": epoch,
                "step": step,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "cpt_perplexity": cpt_perplexity,
                "val_macro_f1": val_macro_f1,
                "val_micro_f1": val_micro_f1,
                "learning_rate": learning_rate,
            }
        )

    def registrar_eficiencia(
        self,
        *,
        peak_vram_allocated_mb: float,
        peak_vram_reserved_mb: float,
        avg_tokens_per_second: float | None,
        avg_samples_per_second: float | None,
        total_tflops_estimated: float | None = None,
        energy_consumption_kwh_est: float | None = None,
    ) -> None:
        self.eficiencia = {
            "peak_vram_allocated_mb": peak_vram_allocated_mb,
            "peak_vram_reserved_mb": peak_vram_reserved_mb,
            "avg_tokens_per_second": avg_tokens_per_second,
            "avg_samples_per_second": avg_samples_per_second,
            "total_tflops_estimated": total_tflops_estimated,
            "energy_consumption_kwh_est": energy_consumption_kwh_est,
        }

    def registrar_inferencia(
        self,
        medicao: dict,
        *,
        model_disk_size_mb: float,
        total_parameters: int,
        trainable_parameters: int,
    ) -> None:
        self.inferencia = {
            "batch_size_eval": 1,
            "latency_p50_ms": medicao["latency_p50_ms"],
            "latency_p95_ms": medicao["latency_p95_ms"],
            "latency_p99_ms": medicao["latency_p99_ms"],
            "throughput_docs_per_sec": medicao["throughput_docs_per_sec"],
            "model_disk_size_mb": model_disk_size_mb,
            "total_parameters": total_parameters,
            "trainable_parameters": trainable_parameters,
        }

    def registrar_avaliacao(self, bloco: dict) -> None:
        self.avaliacao = bloco

    def completar_cpt(
        self,
        *,
        mlm_or_clm_eval_loss: float | None = None,
        perplexity: float | None = None,
        token_top1_accuracy: float | None = None,
    ) -> None:
        if self.avaliacao is None:
            raise RelatorioInvalido("completar_cpt pede a avaliação já registrada.")
        self.avaliacao["cpt_intrinsic_metrics"] = {
            "mlm_or_clm_eval_loss": mlm_or_clm_eval_loss,
            "perplexity": perplexity,
            "token_top1_accuracy": token_top1_accuracy,
        }

    def construir(self, *, fim: datetime | None = None) -> dict:
        if self.dataset is None or self.stage_1 is None or self.stage_2 is None:
            raise RelatorioInvalido("Faltam dataset ou configuração das etapas.")
        if self.eficiencia is None or self.inferencia is None or self.avaliacao is None:
            raise RelatorioInvalido("Faltam eficiência, inferência ou avaliação de teste.")
        termino = fim or datetime.now(timezone.utc)
        if termino.tzinfo is None or self.inicio.tzinfo is None:
            raise RelatorioInvalido("Os timestamps precisam de fuso horário.")
        return {
            "experiment_metadata": {
                "experiment_id": self.experiment_id,
                "experiment_group": self.experiment_group,
                "timestamp_start": self.inicio.isoformat(),
                "timestamp_end": termino.isoformat(),
                "total_wall_time_seconds": (termino - self.inicio).total_seconds(),
                "random_seed": self.random_seed,
                "deterministic_cudnn": self.deterministic_cudnn,
                "git_commit_hash": self.git_commit_hash,
                "notes": self.notes,
            },
            "hardware_and_environment_profile": self.hardware,
            "dataset_and_preprocessing_profile": self.dataset,
            "training_pipeline_config": {
                "stage_1_cpt": self.stage_1,
                "stage_2_finetuning": self.stage_2,
            },
            "computational_profiling": {
                "training_efficiency": self.eficiencia,
                "inference_benchmark_test_set": self.inferencia,
            },
            "training_dynamics_history": self.historia,
            "evaluation_metrics_test_set": self.avaliacao,
        }

    def persistir(self, destino: Path, *, fim: datetime | None = None) -> Path:
        destino = Path(destino)
        destino_permitido(destino)
        payload = self.construir(fim=fim)
        validar_relatorio(payload)
        gravar_atomico(destino, payload)
        return destino


def callback_trainer(manifesto: ManifestoExperimento):
    """Observador do `Trainer`. Só grava o ponto quando já há perda de treino e de validação."""

    try:
        from transformers import TrainerCallback
    except ImportError as erro:
        raise RelatorioInvalido("transformers ausente. Chame registrar_passo no laço de treino.") from erro

    class Observador(TrainerCallback):
        def __init__(self):
            self.perda_treino = None
            self.taxa = None

        def on_log(self, args, state, control, logs=None, **kwargs):
            if not logs:
                return
            if "loss" in logs and "eval_loss" not in logs:
                self.perda_treino = float(logs["loss"])
            if "learning_rate" in logs:
                self.taxa = float(logs["learning_rate"])

        def on_evaluate(self, args, state, control, metrics=None, **kwargs):
            if not metrics or "eval_loss" not in metrics:
                return
            if self.perda_treino is None or self.taxa is None:
                return
            manifesto.registrar_passo(
                epoch=float(state.epoch or 0.0),
                step=int(state.global_step),
                train_loss=self.perda_treino,
                val_loss=float(metrics["eval_loss"]),
                learning_rate=self.taxa,
                cpt_perplexity=metrics.get("perplexity"),
                val_macro_f1=metrics.get("eval_macro_f1", metrics.get("eval_f1_macro")),
                val_micro_f1=metrics.get("eval_micro_f1", metrics.get("eval_f1_micro")),
            )

    return Observador()
