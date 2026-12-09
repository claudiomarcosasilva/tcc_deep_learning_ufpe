#!/usr/bin/env python3
"""Rotulador assíncrono de alta concorrência para templates de `secoes.corpo` via API Runcrate.

Consome diretamente `resumo_experimentos/classificacao/template_<N>/(base|agressivo)/templates_input.json`
e gera `{md5: label}` com:
  - Pool HTTP keep-alive via `asyncio` + `aiohttp`;
  - Aquecimento prévio do prefix cache do system prompt antes de abrir o paralelismo;
  - Controle adaptativo de concorrência AIMD para evitar enxurradas de `HTTP 429`;
  - WAL append-only (`labels_stream.jsonl`) + checkpoints atômicos (`templates_labels.json` / `.csv`);
  - Reaproveitamento de rótulos entre massas (`--reaproveitar-labels`) e filtro por frequência (`--min-docs`);
  - Teto de orçamento (`--budget-usd`), shutdown limpo (`SIGINT`/`SIGTERM`) e `--dry-run`.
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
            from _comum.hosts import adiado as _adiado, deposito as _deposito
            return _deposito, _adiado
    raise SystemExit("Defina a variável TCC_DEPOSITO.")


def deposito(*partes):
    return _ligar_tcc()[0](*partes)


def adiado(fabrica):
    return _ligar_tcc()[1](fabrica)


import argparse
import asyncio
import json
import os
import random
import re
import signal
import sys
import time
import unicodedata
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

import aiohttp

_AQUI = Path(__file__).resolve().parent
_BASE_COMUM = _AQUI.parent.parent / "base_comum"
if str(_BASE_COMUM) not in sys.path:
    sys.path.insert(1, str(_BASE_COMUM))

try:
    from protocolo import REPO  # noqa: E402
except Exception:
    REPO = Path(os.environ.get("TCC_REPO") or Path(__file__).resolve().parents[3])

DEFAULT_CLASSIFICACAO_DIR = adiado(lambda: deposito('m5_classificacao', 'preparacao'))
DEFAULT_BASE_URL = "https://api.runcrate.ai/v1"
#DEFAULT_MODEL = "deepseek-ai/DeepSeek-V4-Flash-0731"
#DEFAULT_MODEL = "deepseek-ai/DeepSeek-V4.1-Flash"
DEFAULT_MODEL = "deepseek-ai/DeepSeek-V4.1-Flash-1017"
DEFAULT_PROMPT_FILE = _AQUI / "PROMPT_LABEL_CORPO.txt"
DEFAULT_MAX_TOKENS = 20
DEFAULT_CONCURRENCY = 16
DEFAULT_MIN_CONCURRENCY = 2
DEFAULT_TIMEOUT = 120
DEFAULT_MAX_INPUT_CHARS = 4000
DEFAULT_CHECKPOINT_EVERY = 500
DEFAULT_CHECKPOINT_SECONDS = 30.0
DEFAULT_LOG_EVERY = 50
DEFAULT_MAX_RETRIES = 8

# Taxas de referência do DeepSeek-V4-Flash na Runcrate (usadas apenas no --dry-run)
_TAXA_PROMPT_NAO_CACHEADO_USD = 0.063 / 1_000_000.0
_TAXA_PROMPT_CACHEADO_USD = 0.01575 / 1_000_000.0
_TAXA_COMPLETION_USD = 0.189 / 1_000_000.0

ADV_REPEAT_RE = re.compile(
    r"(?:(?:Advogados?|ADVOGADO)\s+do\(a\)[^\n,]*,?\s*){3,}",
    re.IGNORECASE,
)
RE_UNDERLINE_RUN = re.compile(r"_{6,}")
RE_DASH_RUN = re.compile(r"-{8,}")
RE_ESPACOS_HORIZ = re.compile(r"[ \t]+")
RE_QUEBRAS_EXCESSIVAS = re.compile(r"\n{3,}")
NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")

PLACEHOLDERS_PROIBIDOS: frozenset[str] = frozenset(
    {
        "data",
        "prazo",
        "valor",
        "ref_doc",
        "num_processo",
        "cpf",
        "cnpj",
        "oab",
        "cep",
        "cod_prev",
        "nome_proprio",
        "local_data",
        "hora",
        "percentual",
        "num",
        "url",
        "email",
        "telefone",
        "texto_omitido",
        "advogados_parte",
        "mencoes_repetidas_omitidas",
    }
)


# ---------------------------------------------------------------------------
# Resolução de caminhos, segurança e I/O atômico
# ---------------------------------------------------------------------------

def normalizar_nome_massa(massa: str) -> str:
    return massa if massa.startswith("template_") else f"template_{massa}"


def resolver_caminhos(args: argparse.Namespace) -> tuple[Path, Path, Path, Path | None, Path, Path, Path]:
    """Resolve entrada e arquivos de saída mantendo compatibilidade com overrides explícitos."""
    if args.input:
        input_path = Path(args.input)
    else:
        pasta_massa = normalizar_nome_massa(args.massa)
        input_path = Path(args.classificacao_dir) / pasta_massa / args.versao / "templates_input.json"

    if args.output:
        labels_json = Path(args.output)
        output_dir = Path(args.output_dir) if args.output_dir else labels_json.parent
    else:
        output_dir = Path(args.output_dir) if args.output_dir else (input_path.parent / "rotulos")
        labels_json = output_dir / "templates_labels.json"

    stem = labels_json.stem
    csv_path = None if args.no_csv else (Path(args.csv) if args.csv else labels_json.with_suffix(".csv"))
    stream_name = "labels_stream.jsonl" if stem == "templates_labels" else f"{stem}_stream.jsonl"
    metrics_name = "label_metrics.jsonl" if stem == "templates_labels" else f"{stem}_metrics.jsonl"
    log_name = "label_run.log" if stem == "templates_labels" else f"{stem}_run.log"

    stream_file = output_dir / stream_name
    metrics_file = Path(args.metrics_file) if args.metrics_file else (output_dir / metrics_name)
    log_file = Path(args.log_file) if args.log_file else (output_dir / log_name)
    return input_path, output_dir, labels_json, csv_path, stream_file, metrics_file, log_file


def validar_destino_seguro(output_dir: Path, labels_json: Path) -> None:
    for caminho in (output_dir, labels_json):
        resolvido = str(caminho.resolve())
        for proibido in ("dados_experimentos", "/datasets", "/volume/sdb2"):
            if proibido in resolvido:
                raise SystemExit(
                    f"Destino proibido ({caminho}). "
                    f"Grave em {DEFAULT_CLASSIFICACAO_DIR} ou em /tmp."
                )


def atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, path)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


def atomic_write_csv(path: Path, payload: dict[str, str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with tmp.open("w", encoding="utf-8") as fh:
            fh.write("md5,label\n")
            for key, label in payload.items():
                safe = label.replace('"', '""')
                fh.write(f'{key},"{safe}"\n')
        os.replace(tmp, path)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


# ---------------------------------------------------------------------------
# Carga de prompt, templates, WAL, filtros e reaproveitamento
# ---------------------------------------------------------------------------

def load_prompt(path: Path) -> str:
    if not path.is_file():
        raise SystemExit(f"Arquivo de prompt inexistente: {path}")
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        raise SystemExit(f"Prompt vazio: {path}")
    return text


def load_templates(path: Path) -> dict[str, str]:
    if not path.is_file():
        raise SystemExit(f"Arquivo de entrada inexistente: {path}")
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise SystemExit(f"JSON de entrada inválido ({path}): {exc}") from exc
    if not isinstance(raw, dict):
        raise SystemExit(f"O arquivo de entrada deve ser {{md5: texto}}: {path}")
    templates: dict[str, str] = {}
    for key, value in raw.items():
        if isinstance(key, str) and key:
            templates[key] = "" if value is None else str(value)
    if not templates:
        raise SystemExit(f"Nenhum template encontrado em {path}")
    return templates


def load_labels_from_file(path: Path) -> dict[str, str]:
    """Lê rótulos de um JSON `{md5: label}` ou JSONL `{\"md5\": ..., \"label\": ...}`."""
    if not path.is_file() or path.stat().st_size == 0:
        return {}
    labels: dict[str, str] = {}
    if path.suffix.lower() == ".jsonl":
        with path.open("r", encoding="utf-8") as fh:
            for ln in fh:
                s = ln.strip()
                if not s:
                    continue
                try:
                    obj = json.loads(s)
                except json.JSONDecodeError:
                    continue
                if isinstance(obj, dict):
                    k = obj.get("md5")
                    v = obj.get("label")
                    if isinstance(k, str) and isinstance(v, str) and v.strip():
                        labels[k] = v.strip()
        return labels

    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {}
    if isinstance(raw, dict):
        for k, v in raw.items():
            if isinstance(k, str) and isinstance(v, str) and v.strip():
                labels[k] = v.strip()
    return labels


def load_existing_with_wal(labels_json: Path, stream_file: Path) -> dict[str, str]:
    """Carrega snapshot JSON e aplica por cima o WAL `labels_stream.jsonl`."""
    labels = load_labels_from_file(labels_json)
    if stream_file.is_file() and stream_file.stat().st_size > 0:
        wal = load_labels_from_file(stream_file)
        if wal:
            labels.update(wal)
    return labels


def load_min_docs_allowlist(input_path: Path, min_docs: int) -> set[str] | None:
    if min_docs <= 1:
        return None
    catalogo_path = input_path.parent / "catalogo_templates.jsonl"
    if not catalogo_path.is_file():
        raise SystemExit(
            f"--min-docs {min_docs} exige catalogo_templates.jsonl ao lado de {input_path}"
        )
    elegiveis: set[str] = set()
    with catalogo_path.open("r", encoding="utf-8") as fh:
        for ln in fh:
            s = ln.strip()
            if not s:
                continue
            reg = json.loads(s)
            if int(reg.get("total_docs_massa") or 0) >= min_docs:
                md5 = reg.get("md5")
                if isinstance(md5, str) and md5:
                    elegiveis.add(md5)
    return elegiveis


def load_failed_keys(metrics_file: Path) -> set[str]:
    if not metrics_file.is_file():
        return set()
    failed: set[str] = set()
    succeeded: set[str] = set()
    with metrics_file.open("r", encoding="utf-8") as fh:
        for ln in fh:
            s = ln.strip()
            if not s:
                continue
            try:
                rec = json.loads(s)
            except json.JSONDecodeError:
                continue
            md5 = rec.get("md5")
            if not isinstance(md5, str):
                continue
            if rec.get("ok"):
                succeeded.add(md5)
                failed.discard(md5)
            else:
                if md5 not in succeeded:
                    failed.add(md5)
    return failed


# ---------------------------------------------------------------------------
# Preparação de texto do corpo e validação estrita de rótulo
# ---------------------------------------------------------------------------

def strip_accents(text: str) -> str:
    nfkd = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in nfkd if not unicodedata.combining(ch))


def normalize_label(text: str, *, truncate: bool = False) -> str | None:
    if not text:
        return None
    text = text.strip().strip("`\"'“”‘’")
    text = text.splitlines()[0].strip()
    text = re.sub(r"^\s*(r[oó]tulo|label|classe)\s*[:\-]\s*", "", text, flags=re.IGNORECASE)
    text = strip_accents(text).lower()
    text = text.replace("-", "_")
    text = NON_ALNUM_RE.sub("_", text)
    parts = [p for p in text.split("_") if p]
    if not parts:
        return None
    if any(len(p) > 30 for p in parts):
        return None
    if len(parts) > 4:
        if not truncate:
            return None
        parts = parts[:4]
    joined = "_".join(parts)
    if joined in PLACEHOLDERS_PROIBIDOS or all(p in PLACEHOLDERS_PROIBIDOS for p in parts):
        return None
    return joined


def _cortar_cabeca_cauda_limpo(texto: str, max_chars: int) -> str:
    if max_chars <= 0 or len(texto) <= max_chars:
        return texto
    half = max_chars // 2
    cabeca = texto[:half]
    if " " in cabeca[int(half * 0.7) :]:
        cabeca = cabeca.rsplit(" ", 1)[0]
    cauda = texto[-half:]
    if " " in cauda[: int(half * 0.3)]:
        cauda = cauda.split(" ", 1)[1]
    return cabeca.rstrip() + "\n[...texto_omitido...]\n" + cauda.lstrip()


def prepare_document(text: str, max_chars: int) -> str:
    cleaned = ADV_REPEAT_RE.sub(
        " Advogado do(a) PARTE: <ADVOGADOS_PARTE> [mencoes_repetidas_omitidas] ",
        text or "",
    )
    cleaned = RE_UNDERLINE_RUN.sub("___", cleaned)
    cleaned = RE_DASH_RUN.sub("---", cleaned)
    cleaned = RE_ESPACOS_HORIZ.sub(" ", cleaned)
    cleaned = RE_QUEBRAS_EXCESSIVAS.sub("\n\n", cleaned).strip()
    return _cortar_cabeca_cauda_limpo(cleaned, max_chars)


def extract_text(payload: dict[str, Any]) -> str:
    choice = (payload.get("choices") or [{}])[0]
    message = choice.get("message") or {}
    content = message.get("content")
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict) and item.get("type") in {"text", "output_text"}:
                parts.append(item.get("text") or "")
            elif isinstance(item, str):
                parts.append(item)
        content = "\n".join(parts)
    if not content:
        content = choice.get("text") or message.get("output_text") or ""
    return str(content).strip()


def usage_fields(payload: dict[str, Any]) -> dict[str, Any]:
    usage = payload.get("usage") or {}
    details = usage.get("completion_tokens_details") or {}
    prompt_details = usage.get("prompt_tokens_details") or {}
    return {
        "prompt_tokens": usage.get("prompt_tokens"),
        "completion_tokens": usage.get("completion_tokens"),
        "reasoning_tokens": details.get("reasoning_tokens"),
        "cached_tokens": prompt_details.get("cached_tokens"),
        "cost_usd": usage.get("cost"),
        "total_tokens": usage.get("total_tokens"),
        "usage": usage,
    }


# ---------------------------------------------------------------------------
# Controle adaptativo AIMD + Chamada HTTP assíncrona (aiohttp)
# ---------------------------------------------------------------------------

class ApiError(Exception):
    def __init__(self, status: int, body: str, elapsed: float, retry_after: float | None = None):
        self.status = status
        self.body = body
        self.elapsed = elapsed
        self.retry_after = retry_after
        super().__init__(f"HTTP {status}: {body[:500]}")


class AdaptiveConcurrencyController:
    """Controlador AIMD (Additive Increase / Multiplicative Decrease) para HTTP 429."""

    def __init__(self, initial: int, minimum: int, maximum: int) -> None:
        self.minimum = max(1, min(minimum, maximum))
        self.maximum = max(self.minimum, maximum)
        self.current_limit = max(self.minimum, min(initial, self.maximum))
        self.in_flight = 0
        self.success_streak = 0
        self.cooldown_until = 0.0
        self._cond = asyncio.Condition()

    async def acquire(self) -> None:
        while True:
            async with self._cond:
                now = time.monotonic()
                wait_cd = self.cooldown_until - now
                if wait_cd <= 0 and self.in_flight < self.current_limit:
                    self.in_flight += 1
                    return
                if wait_cd <= 0:
                    await self._cond.wait()
                    continue
            await asyncio.sleep(min(wait_cd, 1.0))

    async def release(self) -> None:
        async with self._cond:
            if self.in_flight > 0:
                self.in_flight -= 1
            self._cond.notify_all()

    async def on_success(self) -> None:
        async with self._cond:
            self.success_streak += 1
            if self.success_streak >= 25 and self.current_limit < self.maximum:
                self.current_limit += 1
                self.success_streak = 0
                self._cond.notify_all()

    async def on_throttle(self, delay: float) -> int:
        async with self._cond:
            self.success_streak = 0
            reduzido = max(self.minimum, int(self.current_limit * 0.7))
            if reduzido == self.current_limit and self.current_limit > self.minimum:
                reduzido = self.current_limit - 1
            self.current_limit = reduzido
            novo_cd = time.monotonic() + min(30.0, max(0.2, delay))
            if novo_cd > self.cooldown_until:
                self.cooldown_until = novo_cd
            self._cond.notify_all()
            return self.current_limit


def _is_retryable(err: ApiError) -> bool:
    return err.status == 0 or err.status in {408, 409, 425, 429, 500, 502, 503, 504}


def _backoff_with_jitter(err: ApiError, attempt: int) -> float:
    base = min(45.0, (1.8 ** attempt))
    jitter = random.uniform(0.5, 1.2)
    wait_s = base * jitter
    if err.retry_after is not None:
        wait_s = max(wait_s, min(45.0, err.retry_after))
    return wait_s


def _parse_retry_after(headers: Any) -> float | None:
    raw = headers.get("Retry-After")
    if not raw:
        return None
    try:
        return float(raw)
    except ValueError:
        return None


async def call_api_async(
    *,
    session: aiohttp.ClientSession,
    url: str,
    api_key: str,
    model: str,
    system_prompt: str,
    document: str,
    max_tokens: int,
    reasoning_effort: str,
) -> dict[str, Any]:
    body = {
        "model": model,
        "temperature": 0,
        "max_tokens": max_tokens,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": document},
        ],
        "reasoning_effort": reasoning_effort,
    }
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}",
        "Accept": "application/json",
    }
    started = time.perf_counter()
    try:
        async with session.post(url, json=body, headers=headers) as resp:
            raw_bytes = await resp.read()
            elapsed = time.perf_counter() - started
            if resp.status >= 400:
                err_txt = raw_bytes.decode("utf-8", errors="replace")
                raise ApiError(
                    resp.status,
                    err_txt,
                    elapsed,
                    retry_after=_parse_retry_after(resp.headers),
                )
            try:
                payload = json.loads(raw_bytes.decode("utf-8"))
            except json.JSONDecodeError as exc:
                raise ApiError(
                    resp.status,
                    raw_bytes.decode("utf-8", errors="replace")[:2000],
                    elapsed,
                ) from exc
            return {"status": resp.status, "elapsed": elapsed, "payload": payload}
    except ApiError:
        raise
    except (aiohttp.ClientError, asyncio.TimeoutError) as exc:
        elapsed = time.perf_counter() - started
        raise ApiError(0, str(exc) or type(exc).__name__, elapsed) from exc


async def label_one_async(
    *,
    md5: str,
    template: str,
    session: aiohttp.ClientSession,
    controller: AdaptiveConcurrencyController,
    url: str,
    api_key: str,
    model: str,
    system_prompt: str,
    max_tokens: int,
    reasoning_effort: str,
    max_input_chars: int,
    max_retries: int,
) -> dict[str, Any]:
    document = prepare_document(template, max_input_chars)
    last_error: ApiError | None = None
    raw_label = ""
    label: str | None = None
    attempts = 0
    elapsed_total = 0.0
    last_payload: dict[str, Any] = {}
    invalid_retry_used = False
    rate_limit_hits = 0

    current_doc = document
    for attempt in range(1, max_retries + 1):
        attempts = attempt
        await controller.acquire()
        try:
            result = await call_api_async(
                session=session,
                url=url,
                api_key=api_key,
                model=model,
                system_prompt=system_prompt,
                document=current_doc,
                max_tokens=max_tokens,
                reasoning_effort=reasoning_effort,
            )
            await controller.on_success()
            elapsed_total += result["elapsed"]
            last_payload = result["payload"]
            raw_label = extract_text(result["payload"])
            label = normalize_label(raw_label, truncate=invalid_retry_used)
            if label:
                break
            if not invalid_retry_used:
                invalid_retry_used = True
                current_doc = (
                    document
                    + "\n\n[Instrução extra] A resposta anterior foi inválida. "
                    "Responda somente com o rótulo em snake_case: 2 a 4 palavras "
                    "minúsculas em português, sem acento, sem placeholders. Nada além do rótulo."
                )
                continue
            last_error = ApiError(
                result["status"],
                f"rotulo invalido: {(raw_label or '<vazio>')[:200]}",
                result["elapsed"],
            )
            break
        except ApiError as err:
            last_error = err
            elapsed_total += err.elapsed
            if err.status in {429, 503}:
                rate_limit_hits += 1
                wait_s = _backoff_with_jitter(err, attempt)
                await controller.on_throttle(min(wait_s * 0.5, 5.0))
            else:
                wait_s = _backoff_with_jitter(err, attempt)
            if attempt < max_retries and _is_retryable(err):
                await asyncio.sleep(wait_s)
                continue
            break
        except Exception as exc:  # noqa: BLE001
            last_error = ApiError(0, str(exc), 0.0)
            if attempt < max_retries:
                await asyncio.sleep(_backoff_with_jitter(last_error, attempt))
                continue
            break
        finally:
            await controller.release()

    record: dict[str, Any] = {
        "md5": md5,
        "ok": bool(label),
        "label": label,
        "raw": raw_label[:200] if raw_label else None,
        "attempts": attempts,
        "invalid_retry": invalid_retry_used,
        "rate_limit_hits": rate_limit_hits,
        "latency_s": round(elapsed_total, 3),
        "chars_in": len(template),
        "chars_sent": len(document),
        "error": None
        if label
        else (None if last_error is None else f"HTTP {last_error.status}: {last_error.body[:800]}"),
    }
    record.update(usage_fields(last_payload))
    return record


# ---------------------------------------------------------------------------
# Execução principal, dry-run, WAL e telemetria
# ---------------------------------------------------------------------------

def estimar_dry_run(
    templates: dict[str, str],
    pending_keys: list[str],
    prompt_text: str,
    max_input_chars: int,
) -> dict[str, Any]:
    chars_envio = [len(prepare_document(templates[k], max_input_chars)) for k in pending_keys]
    n = len(pending_keys)
    tokens_novos = sum(c / 4.0 for c in chars_envio)
    tokens_sys_est = max(256, len(prompt_text) // 4)
    tokens_cacheados = n * tokens_sys_est
    tokens_saida = n * 6
    custo_est = (
        tokens_novos * _TAXA_PROMPT_NAO_CACHEADO_USD
        + tokens_cacheados * _TAXA_PROMPT_CACHEADO_USD
        + tokens_saida * _TAXA_COMPLETION_USD
    )
    return {
        "pendentes": n,
        "avg_chars_sent": round(sum(chars_envio) / max(1, n), 1),
        "max_chars_sent": max(chars_envio, default=0),
        "tokens_prompt_novos_est": int(round(tokens_novos)),
        "tokens_prompt_cacheados_est": tokens_cacheados,
        "custo_estimado_usd": round(custo_est, 4),
    }


async def executar_lote_async(
    *,
    args: argparse.Namespace,
    api_key: str,
    system_prompt: str,
    templates: dict[str, str],
    labels: dict[str, str],
    pending_keys: list[str],
    skipped_existing: int,
    reused_count: int,
    labels_json: Path,
    csv_path: Path | None,
    stream_file: Path,
    metrics_file: Path,
    log_file: Path,
) -> int:
    output_dir = labels_json.parent
    output_dir.mkdir(parents=True, exist_ok=True)
    log_file.parent.mkdir(parents=True, exist_ok=True)
    metrics_file.parent.mkdir(parents=True, exist_ok=True)
    stream_file.parent.mkdir(parents=True, exist_ok=True)

    url = args.base_url.rstrip("/") + "/chat/completions"
    t0 = time.monotonic()
    last_ckpt_time = t0
    last_log_time = t0

    ok = 0
    fail = 0
    rate_limit_errors = 0
    rate_limit_retries_total = 0
    invalid_retries = 0
    dirty = 0
    total_cost_usd = 0.0
    total_prompt_tokens = 0
    total_cached_tokens = 0
    total_completion_tokens = 0
    stopped_reason: str | None = None

    stop_event = asyncio.Event()
    loop = asyncio.get_running_loop()

    def _on_signal(sig_name: str) -> None:
        nonlocal stopped_reason
        if not stop_event.is_set():
            stopped_reason = f"sinal_{sig_name}"
            stop_event.set()

    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, _on_signal, sig.name)
        except NotImplementedError:
            pass

    log_fh = log_file.open("a", encoding="utf-8")
    stream_fh = stream_file.open("a", encoding="utf-8")
    metrics_fh = metrics_file.open("a", encoding="utf-8")

    def emit_log(msg: str) -> None:
        line = f"{datetime.now().astimezone().isoformat(timespec='seconds')} {msg}"
        print(line, flush=True)
        log_fh.write(line + "\n")
        log_fh.flush()

    def checkpoint(force: bool = False) -> None:
        nonlocal dirty, last_ckpt_time
        if not force and dirty <= 0:
            return
        stream_fh.flush()
        metrics_fh.flush()
        snapshot = dict(labels)
        atomic_write_json(labels_json, snapshot)
        if csv_path is not None:
            atomic_write_csv(csv_path, snapshot)
        dirty = 0
        last_ckpt_time = time.monotonic()

    emit_log(
        f"inicio model={args.model} total_input={len(templates)} pendentes={len(pending_keys)} "
        f"pulados_existentes={skipped_existing} reaproveitados={reused_count} "
        f"concurrency={args.concurrency} min_concurrency={args.min_concurrency} "
        f"max_input_chars={args.max_input_chars} output={labels_json}"
    )

    controller = AdaptiveConcurrencyController(
        initial=args.concurrency,
        minimum=args.min_concurrency,
        maximum=args.concurrency,
    )
    timeout_cfg = aiohttp.ClientTimeout(total=args.timeout, connect=20)
    connector = aiohttp.TCPConnector(
        limit=max(8, args.concurrency + 8),
        ttl_dns_cache=300,
        keepalive_timeout=60,
        enable_cleanup_closed=True,
    )

    def processar_record(record: dict[str, Any]) -> None:
        nonlocal ok, fail, rate_limit_errors, rate_limit_retries_total, invalid_retries, dirty
        nonlocal total_cost_usd, total_prompt_tokens, total_cached_tokens, total_completion_tokens
        nonlocal last_log_time, stopped_reason

        rate_limit_retries_total += int(record.get("rate_limit_hits") or 0)
        if record.get("invalid_retry"):
            invalid_retries += 1

        pt = int(record.get("prompt_tokens") or 0)
        ct = int(record.get("completion_tokens") or 0)
        ch = int(record.get("cached_tokens") or 0)
        custo = float(record.get("cost_usd") or 0.0)
        total_prompt_tokens += pt
        total_cached_tokens += ch
        total_completion_tokens += ct
        total_cost_usd += custo

        if record["ok"] and record["label"]:
            ok += 1
            labels[record["md5"]] = record["label"]
            dirty += 1
            stream_fh.write(
                json.dumps({"md5": record["md5"], "label": record["label"]}, ensure_ascii=False)
                + "\n"
            )
        else:
            fail += 1
            err_msg = record.get("error") or ""
            if "HTTP 429" in err_msg:
                rate_limit_errors += 1
            emit_log(f"ERRO {record['md5']}: {err_msg}")

        metrics_fh.write(json.dumps(record, ensure_ascii=False) + "\n")

        if args.budget_usd is not None and total_cost_usd >= args.budget_usd and not stop_event.is_set():
            stopped_reason = f"budget_usd_atingido ({total_cost_usd:.4f} >= {args.budget_usd:.4f})"
            stop_event.set()

        done = ok + fail
        now = time.monotonic()
        if (
            done % max(1, args.log_every) == 0
            or (now - last_log_time) >= 15.0
            or done == len(pending_keys)
        ):
            elapsed = max(0.001, now - t0)
            rps = done / elapsed
            restantes = max(0, len(pending_keys) - done)
            eta_s = restantes / rps if rps > 0 else 0.0
            cache_pct = (total_cached_tokens / max(1, total_prompt_tokens)) * 100.0
            emit_log(
                f"progresso {done}/{len(pending_keys)} ok={ok} falhas={fail} "
                f"conc={controller.current_limit} rps={rps:.2f} eta={eta_s/60:.1f}m "
                f"cache={cache_pct:.1f}% custo=${total_cost_usd:.4f} "
                f"rotulo={record.get('label') or '-'}"
            )
            last_log_time = now

        if dirty >= max(1, args.checkpoint_every) or (now - last_ckpt_time) >= args.checkpoint_seconds:
            checkpoint(force=False)

    try:
        if pending_keys:
            async with aiohttp.ClientSession(timeout=timeout_cfg, connector=connector) as session:
                restante_keys = list(pending_keys)
                if not args.no_warmup and restante_keys and not stop_event.is_set():
                    first_md5 = restante_keys.pop(0)
                    first_rec = await label_one_async(
                        md5=first_md5,
                        template=templates[first_md5],
                        session=session,
                        controller=controller,
                        url=url,
                        api_key=api_key,
                        model=args.model,
                        system_prompt=system_prompt,
                        max_tokens=args.max_tokens,
                        reasoning_effort=args.reasoning_effort,
                        max_input_chars=args.max_input_chars,
                        max_retries=args.max_retries,
                    )
                    processar_record(first_rec)

                if restante_keys and not stop_event.is_set():
                    it = iter(restante_keys)

                    async def worker() -> None:
                        while not stop_event.is_set():
                            try:
                                md5 = next(it)
                            except StopIteration:
                                return
                            rec = await label_one_async(
                                md5=md5,
                                template=templates[md5],
                                session=session,
                                controller=controller,
                                url=url,
                                api_key=api_key,
                                model=args.model,
                                system_prompt=system_prompt,
                                max_tokens=args.max_tokens,
                                reasoning_effort=args.reasoning_effort,
                                max_input_chars=args.max_input_chars,
                                max_retries=args.max_retries,
                            )
                            processar_record(rec)

                    n_workers = max(1, min(args.concurrency, len(restante_keys)))
                    await asyncio.gather(*(worker() for _ in range(n_workers)))

        checkpoint(force=True)
    finally:
        for sig in (signal.SIGINT, signal.SIGTERM):
            try:
                loop.remove_signal_handler(sig)
            except Exception:
                pass
        stream_fh.flush()
        metrics_fh.flush()

        duracao_s = round(time.monotonic() - t0, 2)
        dist_labels = Counter(labels.values())
        resumo = {
            "finalizado_em": datetime.now().astimezone().isoformat(timespec="seconds"),
            "input": str(args._resolved_input),
            "output_json": str(labels_json),
            "model": args.model,
            "stopped_reason": stopped_reason,
            "total_templates_elegiveis": len(templates),
            "pendentes_planejados": len(pending_keys),
            "pulados_existentes": skipped_existing,
            "reaproveitados": reused_count,
            "ok": ok,
            "falhas": fail,
            "rate_limit_erros_finais": rate_limit_errors,
            "rate_limit_retries_total": rate_limit_retries_total,
            "rotulos_invalidos_retentados": invalid_retries,
            "total_labels_acumulados": len(labels),
            "labels_unicos": len(dist_labels),
            "template_invalido_qtd": dist_labels.get("template_invalido", 0),
            "prompt_tokens": total_prompt_tokens,
            "cached_tokens": total_cached_tokens,
            "completion_tokens": total_completion_tokens,
            "custo_usd": round(total_cost_usd, 6),
            "duracao_segundos": duracao_s,
            "top_50_labels": dist_labels.most_common(50),
        }
        atomic_write_json(output_dir / "resumo_execucao.json", resumo)
        emit_log(
            f"fim ok={ok} falhas={fail} pulados={skipped_existing} reaproveitados={reused_count} "
            f"rate_limit_finais={rate_limit_errors} custo=${total_cost_usd:.4f} "
            f"duracao={duracao_s}s stopped={stopped_reason or 'completo'} saida={labels_json}"
        )
        log_fh.close()
        stream_fh.close()
        metrics_fh.close()

    return 0 if fail == 0 else 1


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Rotulador assíncrono (asyncio + aiohttp + AIMD) para templates de secoes.corpo "
            "gerados por prepara_template_classificador.py."
        )
    )
    parser.add_argument("--classificacao-dir", type=Path, default=DEFAULT_CLASSIFICACAO_DIR)
    parser.add_argument("--massa", default="250000", help="Ex.: 250000, 200000 ou template_250000.")
    parser.add_argument("--versao", choices=("agressivo", "base"), default="agressivo")
    parser.add_argument("--input", default=None, help="Override explícito do JSON {md5: texto}.")
    parser.add_argument("--output-dir", default=None, help="Diretório de saída (padrão: <input>/../rotulos).")
    parser.add_argument("--output", default=None, help="Override explícito do JSON {md5: label}.")
    parser.add_argument("--csv", default=None, help="Override do CSV md5,label.")
    parser.add_argument("--no-csv", action="store_true")
    parser.add_argument("--metrics-file", default=None)
    parser.add_argument("--log-file", default=None)
    parser.add_argument("--prompt-file", type=Path, default=DEFAULT_PROMPT_FILE)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL)
    parser.add_argument("--concurrency", type=int, default=DEFAULT_CONCURRENCY)
    parser.add_argument("--min-concurrency", type=int, default=DEFAULT_MIN_CONCURRENCY)
    parser.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS)
    parser.add_argument("--timeout", type=int, default=DEFAULT_TIMEOUT)
    parser.add_argument("--max-input-chars", type=int, default=DEFAULT_MAX_INPUT_CHARS)
    parser.add_argument("--max-retries", type=int, default=DEFAULT_MAX_RETRIES)
    parser.add_argument("--checkpoint-every", type=int, default=DEFAULT_CHECKPOINT_EVERY)
    parser.add_argument("--checkpoint-seconds", type=float, default=DEFAULT_CHECKPOINT_SECONDS)
    parser.add_argument("--log-every", type=int, default=DEFAULT_LOG_EVERY)
    parser.add_argument("--reasoning-effort", default="none")
    parser.add_argument("--min-docs", type=int, default=1, help="Filtra templates com total_docs_massa >= N.")
    parser.add_argument("--limit", type=int, default=None, help="Máximo de pendentes a enviar à API.")
    parser.add_argument(
        "--reaproveitar-labels",
        nargs="*",
        default=[],
        help="Arquivos templates_labels.json/.jsonl anteriores para copiar MD5 coincidentes.",
    )
    parser.add_argument("--only-failed", action="store_true", help="Reprocessa apenas MD5 que falharam antes.")
    parser.add_argument("--budget-usd", type=float, default=None, help="Teto de gasto USD na execução.")
    parser.add_argument("--no-warmup", action="store_true", help="Desliga o aquecimento do prefix cache.")
    parser.add_argument("--dry-run", action="store_true", help="Simula filtros e estimativa sem chamar a API.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    input_path, output_dir, labels_json, csv_path, stream_file, metrics_file, log_file = resolver_caminhos(args)
    args._resolved_input = input_path
    validar_destino_seguro(output_dir, labels_json)

    system_prompt = load_prompt(args.prompt_file)
    templates_todos = load_templates(input_path)
    allowlist = load_min_docs_allowlist(input_path, args.min_docs)
    templates = (
        {k: v for k, v in templates_todos.items() if k in allowlist}
        if allowlist is not None
        else templates_todos
    )
    if not templates:
        raise SystemExit("Nenhum template elegível após aplicar --min-docs.")

    existing = load_existing_with_wal(labels_json, stream_file)
    skipped_existing = sum(1 for k in templates if k in existing)

    reused_labels: dict[str, str] = {}
    for ref_path_str in args.reaproveitar_labels:
        ref_map = load_labels_from_file(Path(ref_path_str))
        for k, v in ref_map.items():
            if k in templates and k not in existing and k not in reused_labels:
                reused_labels[k] = v

    labels = dict(existing)
    labels.update(reused_labels)

    pending_keys = [k for k in templates if k not in labels]
    if args.only_failed:
        failed_set = load_failed_keys(metrics_file)
        pending_keys = [k for k in pending_keys if k in failed_set]

    if args.limit is not None:
        if args.limit < 0:
            raise SystemExit("--limit deve ser >= 0")
        pending_keys = pending_keys[: args.limit]

    if args.dry_run:
        est = estimar_dry_run(templates, pending_keys, system_prompt, args.max_input_chars)
        resumo_dry = {
            "dry_run": True,
            "input": str(input_path),
            "output_json": str(labels_json),
            "prompt_file": str(args.prompt_file),
            "total_input": len(templates_todos),
            "elegiveis_min_docs": len(templates),
            "pulados_existentes": skipped_existing,
            "reaproveitados": len(reused_labels),
            **est,
        }
        print(json.dumps(resumo_dry, indent=2, ensure_ascii=False))
        return 0

    api_key = os.environ.get("RUNCRATE_API_KEY", "").strip()
    if not api_key:
        print("Defina a variável de ambiente RUNCRATE_API_KEY.", file=sys.stderr)
        return 2

    if reused_labels:
        stream_file.parent.mkdir(parents=True, exist_ok=True)
        with stream_file.open("a", encoding="utf-8") as sfh:
            for k, v in reused_labels.items():
                sfh.write(json.dumps({"md5": k, "label": v}, ensure_ascii=False) + "\n")
        atomic_write_json(labels_json, labels)
        if csv_path is not None:
            atomic_write_csv(csv_path, labels)

    return asyncio.run(
        executar_lote_async(
            args=args,
            api_key=api_key,
            system_prompt=system_prompt,
            templates=templates,
            labels=labels,
            pending_keys=pending_keys,
            skipped_existing=skipped_existing,
            reused_count=len(reused_labels),
            labels_json=labels_json,
            csv_path=csv_path,
            stream_file=stream_file,
            metrics_file=metrics_file,
            log_file=log_file,
        )
    )


if __name__ == "__main__":
    raise SystemExit(main())
