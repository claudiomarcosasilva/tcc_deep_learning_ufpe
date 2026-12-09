"""Retrato do host, da semente e do commit antes do laço de treino."""

from __future__ import annotations

import os
import platform
import random
import socket
import subprocess
from pathlib import Path

from .erros import RelatorioInvalido


PRECISOES = ("fp32", "fp16", "bf16")
ATENCOES = ("eager", "sdpa", "flash_attention_2")


def fixar_semente(semente: int, *, deterministic_cudnn: bool = True) -> None:
    """Fixa os geradores que o processo já importou e registra o modo do cuDNN.

    Não liga `use_deterministic_algorithms`: esse interruptor muda o treino
    e quebra kernels sem versão determinística. O manifesto guarda o pedido
    de cuDNN determinístico, que é o que o relatório consegue cumprir.
    """

    random.seed(semente)
    os.environ["PYTHONHASHSEED"] = str(semente)
    try:
        import numpy

        numpy.random.seed(semente)
    except ImportError:
        pass
    try:
        import torch
    except ImportError:
        return
    torch.manual_seed(semente)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(semente)
    torch.backends.cudnn.deterministic = deterministic_cudnn
    torch.backends.cudnn.benchmark = not deterministic_cudnn


def hash_commit(raiz: Path | None = None) -> str:
    """Devolve o HEAD completo. Sem repositório, o relatório não nasce."""

    origem = raiz or Path(os.environ.get("TCC_REPO") or Path(__file__).resolve().parents[3])
    try:
        saida = subprocess.check_output(
            ["git", "-C", str(origem), "rev-parse", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
    except (subprocess.CalledProcessError, FileNotFoundError) as erro:
        raise RelatorioInvalido(f"git_commit_hash indisponível em {origem}.") from erro
    if len(saida) != 40 or any(caractere not in "0123456789abcdef" for caractere in saida):
        raise RelatorioInvalido(f"git_commit_hash ilegível: {saida!r}.")
    return saida


def _versao_modulo(nome: str) -> str:
    try:
        import importlib

        modulo = importlib.import_module(nome)
    except ImportError:
        return "ausente"
    return str(getattr(modulo, "__version__", "ausente"))


def _cpu() -> tuple[str, int, int]:
    modelo = "desconhecido"
    fisicos: set[tuple[str, str]] = set()
    logicos = 0
    bloco: dict[str, str] = {}

    def fechar() -> None:
        nonlocal modelo, logicos
        if "processor" not in bloco:
            return
        logicos += 1
        if bloco.get("model name"):
            modelo = bloco["model name"]
        fisicos.add((bloco.get("physical id", "0"), bloco.get("core id", bloco["processor"])))

    try:
        linhas = Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines()
    except OSError:
        nucleos = os.cpu_count() or 1
        return modelo, nucleos, nucleos
    for linha in linhas:
        if not linha.strip():
            fechar()
            bloco = {}
            continue
        if ":" not in linha:
            continue
        chave, valor = linha.split(":", 1)
        bloco[chave.strip()] = valor.strip()
    fechar()
    if logicos == 0:
        logicos = os.cpu_count() or 1
    return modelo, len(fisicos) or logicos, logicos


def _ram_gb() -> float:
    try:
        linhas = Path("/proc/meminfo").read_text(encoding="utf-8").splitlines()
    except OSError as erro:
        raise RelatorioInvalido("Não foi possível ler a RAM em /proc/meminfo.") from erro
    for linha in linhas:
        if linha.startswith("MemTotal:"):
            return float(linha.split()[1]) / (1024.0 ** 2)
    raise RelatorioInvalido("MemTotal ausente em /proc/meminfo.")


def _gpu() -> dict:
    vazio = {
        "device_name": "cpu",
        "vram_total_mb": 0.0,
        "compute_capability": "indisponivel",
        "gpu_count": 0,
    }
    try:
        import torch
    except ImportError:
        return vazio
    if not torch.cuda.is_available():
        return vazio
    propriedades = torch.cuda.get_device_properties(0)
    return {
        "device_name": torch.cuda.get_device_name(0),
        "vram_total_mb": float(propriedades.total_memory) / (1024.0 ** 2),
        "compute_capability": f"{propriedades.major}.{propriedades.minor}",
        "gpu_count": int(torch.cuda.device_count()),
    }


def _frameworks() -> dict:
    pytorch = _versao_modulo("torch")
    cuda = "ausente"
    cudnn = "ausente"
    try:
        import torch

        cuda = str(torch.version.cuda or "ausente")
        versao = torch.backends.cudnn.version()
        cudnn = "ausente" if versao is None else str(versao)
    except ImportError:
        pass
    return {
        "pytorch": pytorch,
        "transformers": _versao_modulo("transformers"),
        "cuda": cuda,
        "cudnn": cudnn,
    }


def perfil_hardware(*, precision_mode: str, attention_backend: str) -> dict:
    """Mede o host. A velocidade do pente de RAM fica null: o dmidecode exige root."""

    if precision_mode not in PRECISOES:
        raise RelatorioInvalido(f"precision_mode deve ser um de {PRECISOES}.")
    if attention_backend not in ATENCOES:
        raise RelatorioInvalido(f"attention_backend deve ser um de {ATENCOES}.")
    modelo, fisicos, logicos = _cpu()
    gpu = _gpu()
    gpu["precision_mode"] = precision_mode
    gpu["attention_backend"] = attention_backend
    return {
        "hostname": socket.gethostname(),
        "os": platform.platform(),
        "python_version": platform.python_version(),
        "frameworks": _frameworks(),
        "cpu": {
            "model": modelo,
            "physical_cores": fisicos,
            "logical_threads": logicos,
        },
        "ram": {
            "total_gb": _ram_gb(),
            "speed_mts": None,
        },
        "gpu": gpu,
    }


def ler_pico_vram_mb() -> tuple[float, float]:
    """Pico de `max_memory_allocated` e `max_memory_reserved`, em MiB.

    Sem CUDA o pico medido é 0. Não é um preenchimento: o processo não alocou
    memória de GPU.
    """

    try:
        import torch
    except ImportError:
        return 0.0, 0.0
    if not torch.cuda.is_available():
        return 0.0, 0.0
    return (
        float(torch.cuda.max_memory_allocated()) / (1024.0 ** 2),
        float(torch.cuda.max_memory_reserved()) / (1024.0 ** 2),
    )
