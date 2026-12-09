#!/usr/bin/env python3
"""Reclassificador em lista fechada para a cauda longa (`taxonomia_v1/cauda_longa_pendente.json`).

Reutiliza o motor assíncrono (`asyncio` + `aiohttp` + AIMD + WAL) de `criar_label_corpo.py`,
mantendo a lista fechada das 57 classes canônicas + fallbacks no system prompt (cacheável),
enviando `{rotulo_atual} + {texto_do_template}` no user prompt, validando a resposta
estritamente contra a lista fechada e consolidando o arquivo final sem alterar os originais.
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
            from _comum.hosts import acervo as _acervo, adiado as _adiado, deposito as _deposito
            return _acervo, _deposito, _adiado
    raise SystemExit("Defina a variável TCC_ACERVO.")


def acervo(*partes):
    return _ligar_tcc()[0](*partes)


def deposito(*partes):
    return _ligar_tcc()[1](*partes)


def adiado(fabrica):
    return _ligar_tcc()[2](fabrica)


import argparse
import asyncio
import json
import os
import re
import signal
import sys
import time
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

import aiohttp

_AQUI = Path(__file__).resolve().parent
if str(_AQUI) not in sys.path:
    sys.path.insert(0, str(_AQUI))

from criar_label_corpo import (  # noqa: E402
    DEFAULT_BASE_URL,
    DEFAULT_CHECKPOINT_EVERY,
    DEFAULT_CHECKPOINT_SECONDS,
    DEFAULT_CONCURRENCY,
    DEFAULT_LOG_EVERY,
    DEFAULT_MAX_INPUT_CHARS,
    DEFAULT_MAX_RETRIES,
    DEFAULT_MIN_CONCURRENCY,
    DEFAULT_MODEL,
    DEFAULT_TIMEOUT,
    NON_ALNUM_RE,
    REPO,
    AdaptiveConcurrencyController,
    ApiError,
    _backoff_with_jitter,
    _is_retryable,
    atomic_write_csv,
    atomic_write_json,
    call_api_async,
    extract_text,
    load_existing_with_wal,
    load_failed_keys,
    load_prompt,
    load_templates,
    prepare_document,
    strip_accents,
    usage_fields,
    validar_destino_seguro,
)

DEFAULT_TAXONOMIA_DIR = (
    adiado(lambda: deposito('m5_classificacao', 'preparacao', 'template_250000', 'agressivo', 'taxonomia_v1'))
)
DEFAULT_PROMPT_CAUDA = _AQUI / "PROMPT_CAUDA_LONGA.txt"
DEFAULT_FALLBACKS = (
    "despacho_outros,"
    "decisao_outros,"
    "intimacao_outros,"
    "certidao_outros,"
    "sentenca_outros,"
    "acordao_outros,"
    "outros,"
    "template_invalido"
)

_TAXA_PROMPT_NAO_CACHEADO_USD = 0.063 / 1_000_000.0
_TAXA_PROMPT_CACHEADO_USD = 0.01575 / 1_000_000.0
_TAXA_COMPLETION_USD = 0.189 / 1_000_000.0


# ---------------------------------------------------------------------------
# Taxonomia fechada, validação e construção de prompts
# ---------------------------------------------------------------------------

def carregar_classes_canonicas(caminho: Path) -> list[str]:
    if not caminho.is_file():
        raise SystemExit(f"Arquivo de classes canônicas não encontrado: {caminho}")
    raw = json.loads(caminho.read_text(encoding="utf-8"))
    if isinstance(raw, list):
        classes: list[str] = []
        for item in raw:
            if isinstance(item, dict) and item.get("etiqueta_canonica"):
                classes.append(str(item["etiqueta_canonica"]).strip())
            elif isinstance(item, str) and item.strip():
                classes.append(item.strip())
        if classes:
            return classes
    if isinstance(raw, dict):
        return [str(k).strip() for k in raw.keys() if str(k).strip()]
    raise SystemExit(f"Formato inválido em {caminho}")


def carregar_json_str_dict(caminho: Path | None, obrigatorio: bool = False) -> dict[str, str]:
    if caminho is None or not caminho.is_file():
        if obrigatorio:
            raise SystemExit(f"Arquivo obrigatório não encontrado: {caminho}")
        return {}
    raw = json.loads(caminho.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        return {}
    return {
        str(k).strip(): str(v).strip()
        for k, v in raw.items()
        if isinstance(k, str) and isinstance(v, str) and str(k).strip() and str(v).strip()
    }


def normalizar_snake_case(raw: str) -> str:
    if not raw:
        return ""
    txt = raw.strip().strip("`\"'“”‘’")
    txt = txt.splitlines()[0].strip()
    txt = re.sub(r"^\s*(r[oó]tulo|label|classe)\s*[:\-]\s*", "", txt, flags=re.IGNORECASE)
    txt = strip_accents(txt).lower().replace("-", "_")
    txt = NON_ALNUM_RE.sub("_", txt)
    parts = [p for p in txt.split("_") if p]
    return "_".join(parts)


def validar_rotulo_fechado(
    raw: str,
    allowed_labels: set[str],
    aliases_cabeca: dict[str, str],
) -> tuple[str | None, bool]:
    """Valida a resposta contra a lista fechada (resolvendo aliases homologados).

    Retorna `(label_canonico | None, usou_alias)`.
    """
    norm = normalizar_snake_case(raw)
    if not norm:
        return None, False
    if norm in allowed_labels:
        return norm, False
    alias_dest = aliases_cabeca.get(norm)
    if alias_dest and alias_dest in allowed_labels:
        return alias_dest, True
    return None, False


def montar_system_prompt(
    prompt_template: str,
    classes_principais: list[str],
    fallbacks: list[str],
) -> str:
    linhas_cls = ["### 57 classes principais:"]
    linhas_cls.extend(f"- {c}" for c in classes_principais)
    linhas_cls.append("")
    linhas_cls.append("### Fallbacks permitidos (use somente se nenhuma das 57 se aplicar):")
    linhas_cls.extend(f"- {fb}" for fb in fallbacks if fb not in classes_principais)
    bloco_lista = "\n".join(linhas_cls)

    if "{LISTA_CLASSES_PERMITIDAS}" in prompt_template:
        return prompt_template.replace("{LISTA_CLASSES_PERMITIDAS}", bloco_lista)
    return f"{prompt_template}\n\nLISTA FECHADA PERMITIDA:\n{bloco_lista}"


def montar_user_prompt(rotulo_atual: str, documento_preparado: str) -> str:
    rot = rotulo_atual.strip() if rotulo_atual else "desconhecido"
    return f"Classificacao inicial sugerida: {rot}\n\nDocumento:\n{documento_preparado}"


# ---------------------------------------------------------------------------
# Chamada unitária assíncrona com retry estrito em lista fechada
# ---------------------------------------------------------------------------

async def reclassificar_one_async(
    *,
    md5: str,
    template: str,
    rotulo_anterior: str,
    session: aiohttp.ClientSession,
    controller: AdaptiveConcurrencyController,
    url: str,
    api_key: str,
    model: str,
    system_prompt: str,
    allowed_labels: set[str],
    aliases_cabeca: dict[str, str],
    max_tokens: int,
    reasoning_effort: str,
    max_input_chars: int,
    max_retries: int,
) -> dict[str, Any]:
    doc_prep = prepare_document(template, max_input_chars)
    base_user_msg = montar_user_prompt(rotulo_anterior, doc_prep)

    last_error: ApiError | None = None
    raw_label = ""
    label: str | None = None
    usou_alias = False
    attempts = 0
    elapsed_total = 0.0
    last_payload: dict[str, Any] = {}
    invalid_retry_used = False
    rate_limit_hits = 0

    current_msg = base_user_msg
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
                document=current_msg,
                max_tokens=max_tokens,
                reasoning_effort=reasoning_effort,
            )
            await controller.on_success()
            elapsed_total += result["elapsed"]
            last_payload = result["payload"]
            raw_label = extract_text(result["payload"])
            label, usou_alias = validar_rotulo_fechado(raw_label, allowed_labels, aliases_cabeca)
            if label:
                break
            if not invalid_retry_used:
                invalid_retry_used = True
                current_msg = (
                    base_user_msg
                    + f"\n\n[Instrucao extra] A resposta anterior ('{(raw_label or '<vazio>')[:60]}') "
                    "NAO pertence a LISTA FECHADA PERMITIDA. Responda APENAS com o nome exato "
                    "de UMA classe da lista (sem aspas e sem explicacao)."
                )
                continue
            last_error = ApiError(
                result["status"],
                f"fora da lista fechada: {(raw_label or '<vazio>')[:200]}",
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
        "rotulo_anterior": rotulo_anterior,
        "label": label,
        "alias_resolvido": usou_alias,
        "mudou": bool(label and label != rotulo_anterior),
        "raw": raw_label[:200] if raw_label else None,
        "attempts": attempts,
        "invalid_retry": invalid_retry_used,
        "rate_limit_hits": rate_limit_hits,
        "latency_s": round(elapsed_total, 3),
        "chars_in": len(template),
        "chars_sent": len(doc_prep),
        "error": None
        if label
        else (None if last_error is None else f"HTTP {last_error.status}: {last_error.body[:800]}"),
    }
    record.update(usage_fields(last_payload))
    return record


# ---------------------------------------------------------------------------
# Consolidação final não-destrutiva + Dry-run + Loop assíncrono
# ---------------------------------------------------------------------------

def consolidar_labels_finais(
    *,
    labels_base_path: Path,
    cauda_reclassificada: dict[str, str],
    consolidado_out: Path,
    gerar_csv: bool,
) -> dict[str, Any]:
    if not labels_base_path.is_file():
        raise SystemExit(f"Base de rótulos não encontrada para consolidação: {labels_base_path}")
    base = json.loads(labels_base_path.read_text(encoding="utf-8"))
    consolidado = dict(base)
    sobrescritos = 0
    for md5, novo_lbl in cauda_reclassificada.items():
        if md5 in consolidado:
            sobrescritos += 1
        consolidado[md5] = novo_lbl

    atomic_write_json(consolidado_out, consolidado)
    csv_out = consolidado_out.with_suffix(".csv") if gerar_csv else None
    if csv_out is not None:
        atomic_write_csv(csv_out, consolidado)

    return {
        "consolidado_json": str(consolidado_out),
        "consolidado_csv": str(csv_out) if csv_out else None,
        "total_chaves_base": len(base),
        "total_chaves_consolidado": len(consolidado),
        "md5s_atualizados_da_cauda": sobrescritos,
    }


def estimar_dry_run_cauda(
    templates: dict[str, str],
    rotulos_atuais: dict[str, str],
    pending_keys: list[str],
    system_prompt: str,
    max_input_chars: int,
    classes_principais: list[str],
    fallbacks: list[str],
) -> dict[str, Any]:
    chars_envio = [
        len(montar_user_prompt(rotulos_atuais.get(k, ""), prepare_document(templates[k], max_input_chars)))
        for k in pending_keys
    ]
    n = len(pending_keys)
    tokens_novos = sum(c / 4.0 for c in chars_envio)
    tokens_sys_est = max(512, len(system_prompt) // 4)
    tokens_cacheados = n * tokens_sys_est
    tokens_saida = n * 6
    custo_est = (
        tokens_novos * _TAXA_PROMPT_NAO_CACHEADO_USD
        + tokens_cacheados * _TAXA_PROMPT_CACHEADO_USD
        + tokens_saida * _TAXA_COMPLETION_USD
    )
    return {
        "pendentes": n,
        "classes_principais": len(classes_principais),
        "fallbacks": len([f for f in fallbacks if f not in classes_principais]),
        "classes_permitidas_total": len(set(classes_principais) | set(fallbacks)),
        "system_prompt_chars": len(system_prompt),
        "system_prompt_tokens_est": tokens_sys_est,
        "avg_user_chars_sent": round(sum(chars_envio) / max(1, n), 1),
        "tokens_prompt_novos_est": int(round(tokens_novos)),
        "tokens_prompt_cacheados_est": tokens_cacheados,
        "custo_estimado_usd": round(custo_est, 4),
    }


async def executar_reclassificacao_async(
    *,
    args: argparse.Namespace,
    api_key: str,
    system_prompt: str,
    templates: dict[str, str],
    rotulos_atuais: dict[str, str],
    labels_cauda: dict[str, str],
    pending_keys: list[str],
    skipped_existing: int,
    classes_principais: list[str],
    fallbacks: list[str],
    allowed_labels: set[str],
    aliases_cabeca: dict[str, str],
    output_dir: Path,
    labels_json: Path,
    csv_path: Path | None,
    stream_file: Path,
    metrics_file: Path,
    log_file: Path,
    labels_base_path: Path,
    consolidado_out: Path | None,
) -> int:
    output_dir.mkdir(parents=True, exist_ok=True)
    url = args.base_url.rstrip("/") + "/chat/completions"

    t0 = time.monotonic()
    last_ckpt_time = t0
    last_log_time = t0
    ok = 0
    fail = 0
    rate_limit_errors = 0
    rate_limit_retries_total = 0
    invalid_retries = 0
    aliases_resolvidos = 0
    mudaram = 0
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
        snapshot = dict(labels_cauda)
        atomic_write_json(labels_json, snapshot)
        if csv_path is not None:
            atomic_write_csv(csv_path, snapshot)
        dirty = 0
        last_ckpt_time = time.monotonic()

    emit_log(
        f"inicio reclassificacao model={args.model} total_cauda={len(templates)} "
        f"pendentes={len(pending_keys)} pulados={skipped_existing} "
        f"classes_permitidas={len(allowed_labels)} concurrency={args.concurrency} "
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
        nonlocal ok, fail, rate_limit_errors, rate_limit_retries_total, invalid_retries
        nonlocal aliases_resolvidos, mudaram, dirty, total_cost_usd
        nonlocal total_prompt_tokens, total_cached_tokens, total_completion_tokens
        nonlocal last_log_time, stopped_reason

        rate_limit_retries_total += int(record.get("rate_limit_hits") or 0)
        if record.get("invalid_retry"):
            invalid_retries += 1
        if record.get("alias_resolvido"):
            aliases_resolvidos += 1
        if record.get("mudou"):
            mudaram += 1

        pt = int(record.get("prompt_tokens") or 0)
        ct = int(record.get("completion_tokens") or 0)
        ch = int(record.get("cached_tokens") or 0)
        total_prompt_tokens += pt
        total_cached_tokens += ch
        total_completion_tokens += ct
        total_cost_usd += float(record.get("cost_usd") or 0.0)

        if record["ok"] and record["label"]:
            ok += 1
            labels_cauda[record["md5"]] = record["label"]
            dirty += 1
            stream_fh.write(
                json.dumps({"md5": record["md5"], "label": record["label"]}, ensure_ascii=False)
                + "\n"
            )
            # Flush imediato no WAL evita perda mesmo em queda brusca
            stream_fh.flush()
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
                f"{record.get('rotulo_anterior')}->{record.get('label') or '-'}"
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
                    first_rec = await reclassificar_one_async(
                        md5=first_md5,
                        template=templates[first_md5],
                        rotulo_anterior=rotulos_atuais.get(first_md5, ""),
                        session=session,
                        controller=controller,
                        url=url,
                        api_key=api_key,
                        model=args.model,
                        system_prompt=system_prompt,
                        allowed_labels=allowed_labels,
                        aliases_cabeca=aliases_cabeca,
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
                            rec = await reclassificar_one_async(
                                md5=md5,
                                template=templates[md5],
                                rotulo_anterior=rotulos_atuais.get(md5, ""),
                                session=session,
                                controller=controller,
                                url=url,
                                api_key=api_key,
                                model=args.model,
                                system_prompt=system_prompt,
                                allowed_labels=allowed_labels,
                                aliases_cabeca=aliases_cabeca,
                                max_tokens=args.max_tokens,
                                reasoning_effort=args.reasoning_effort,
                                max_input_chars=args.max_input_chars,
                                max_retries=args.max_retries,
                            )
                            processar_record(rec)

                    n_workers = max(1, min(args.concurrency, len(restante_keys)))
                    await asyncio.gather(*(worker() for _ in range(n_workers)))

        checkpoint(force=True)

        info_consolidado = None
        if consolidado_out is not None:
            info_consolidado = consolidar_labels_finais(
                labels_base_path=labels_base_path,
                cauda_reclassificada=labels_cauda,
                consolidado_out=consolidado_out,
                gerar_csv=not args.no_csv,
            )
    finally:
        for sig in (signal.SIGINT, signal.SIGTERM):
            try:
                loop.remove_signal_handler(sig)
            except Exception:
                pass
        stream_fh.flush()
        metrics_fh.flush()

        duracao_s = round(time.monotonic() - t0, 2)
        dist = Counter(labels_cauda.values())
        principais_set = set(classes_principais)
        fallbacks_outros_set = set(fallbacks) - {"template_invalido"} - principais_set

        qtd_principais = sum(v for k, v in dist.items() if k in principais_set)
        qtd_fallbacks_outros = sum(v for k, v in dist.items() if k in fallbacks_outros_set)
        qtd_invalidos = dist.get("template_invalido", 0)
        tot_acum = max(1, len(labels_cauda))

        resumo = {
            "finalizado_em": datetime.now().astimezone().isoformat(timespec="seconds"),
            "input": str(args._resolved_input),
            "output_json": str(labels_json),
            "model": args.model,
            "stopped_reason": stopped_reason,
            "total_templates_cauda": len(templates),
            "pendentes_planejados": len(pending_keys),
            "pulados_existentes": skipped_existing,
            "ok": ok,
            "falhas": fail,
            "rate_limit_erros_finais": rate_limit_errors,
            "rate_limit_retries_total": rate_limit_retries_total,
            "rotulos_invalidos_retentados": invalid_retries,
            "aliases_resolvidos_automaticamente": aliases_resolvidos,
            "mudaram_em_relacao_ao_inicial": mudaram,
            "total_reclassificados_acumulados": len(labels_cauda),
            "absorvidos_nas_57_principais": qtd_principais,
            "pct_absorvidos_57_principais": round((qtd_principais / tot_acum) * 100.0, 2),
            "enquadrados_em_fallbacks_outros": qtd_fallbacks_outros,
            "pct_fallbacks_outros": round((qtd_fallbacks_outros / tot_acum) * 100.0, 2),
            "template_invalido": qtd_invalidos,
            "pct_template_invalido": round((qtd_invalidos / tot_acum) * 100.0, 2),
            "prompt_tokens": total_prompt_tokens,
            "cached_tokens": total_cached_tokens,
            "completion_tokens": total_completion_tokens,
            "custo_usd": round(total_cost_usd, 6),
            "duracao_segundos": duracao_s,
            "consolidado": info_consolidado if "info_consolidado" in locals() else None,
            "top_50_destinos": dist.most_common(50),
        }
        atomic_write_json(output_dir / "resumo_reclassificacao.json", resumo)
        emit_log(
            f"fim ok={ok} falhas={fail} pulados={skipped_existing} "
            f"absorvidos_57={qtd_principais}/{len(labels_cauda)} "
            f"custo=${total_cost_usd:.4f} duracao={duracao_s}s saida={labels_json}"
        )
        log_fh.close()
        stream_fh.close()
        metrics_fh.close()

    return 0 if fail == 0 else 1


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Reclassifica a cauda longa em lista fechada (57 classes homologadas + fallbacks) "
            "via API Runcrate usando rotulo inicial + texto do template."
        )
    )
    parser.add_argument("--taxonomia-dir", type=Path, default=DEFAULT_TAXONOMIA_DIR)
    parser.add_argument("--input", type=Path, default=None, help="Override para cauda_longa_pendente.json")
    parser.add_argument("--rotulos-atuais", type=Path, default=None, help="Override para cauda_longa_rotulos_atuais.json")
    parser.add_argument("--classes-json", type=Path, default=None, help="Override para classes_canonicas_57.json")
    parser.add_argument("--aliases-cabeca", type=Path, default=None, help="Override para aliases_cabeca_homologados.json")
    parser.add_argument("--labels-base", type=Path, default=None, help="Override para templates_labels_cabeca_aplicada.json")
    parser.add_argument("--output-dir", type=Path, default=None, help="Padrão: <taxonomia-dir>/reclassificacao_cauda")
    parser.add_argument("--consolidado-out", type=Path, default=None)
    parser.add_argument("--sem-consolidado", action="store_true")
    parser.add_argument("--no-csv", action="store_true")
    parser.add_argument("--prompt-file", type=Path, default=DEFAULT_PROMPT_CAUDA)
    parser.add_argument(
        "--fallbacks",
        default=DEFAULT_FALLBACKS,
        help="Lista separada por vírgula dos fallbacks permitidos além das 57 classes.",
    )
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL)
    parser.add_argument("--concurrency", type=int, default=DEFAULT_CONCURRENCY)
    parser.add_argument("--min-concurrency", type=int, default=DEFAULT_MIN_CONCURRENCY)
    parser.add_argument("--max-tokens", type=int, default=25)
    parser.add_argument("--timeout", type=int, default=DEFAULT_TIMEOUT)
    parser.add_argument("--max-input-chars", type=int, default=DEFAULT_MAX_INPUT_CHARS)
    parser.add_argument("--max-retries", type=int, default=DEFAULT_MAX_RETRIES)
    parser.add_argument("--checkpoint-every", type=int, default=DEFAULT_CHECKPOINT_EVERY)
    parser.add_argument("--checkpoint-seconds", type=float, default=DEFAULT_CHECKPOINT_SECONDS)
    parser.add_argument("--log-every", type=int, default=DEFAULT_LOG_EVERY)
    parser.add_argument("--reasoning-effort", default="none")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--only-failed", action="store_true")
    parser.add_argument("--budget-usd", type=float, default=None)
    parser.add_argument("--no-warmup", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    tax_dir = Path(args.taxonomia_dir)
    input_path = args.input or (tax_dir / "cauda_longa_pendente.json")
    rotulos_atuais_path = args.rotulos_atuais or (tax_dir / "cauda_longa_rotulos_atuais.json")
    classes_path = args.classes_json or (tax_dir / "classes_canonicas_57.json")
    aliases_path = args.aliases_cabeca or (tax_dir / "aliases_cabeca_homologados.json")
    labels_base_path = args.labels_base or (tax_dir / "templates_labels_cabeca_aplicada.json")

    output_dir = args.output_dir or (tax_dir / "reclassificacao_cauda")
    labels_json = output_dir / "cauda_reclassificada.json"
    csv_path = None if args.no_csv else (output_dir / "cauda_reclassificada.csv")
    stream_file = output_dir / "cauda_stream.jsonl"
    metrics_file = output_dir / "cauda_metrics.jsonl"
    log_file = output_dir / "cauda_run.log"
    consolidado_out = (
        None
        if args.sem_consolidado
        else (args.consolidado_out or (output_dir / "templates_labels_final_consolidado.json"))
    )

    args._resolved_input = input_path
    validar_destino_seguro(output_dir, labels_json)
    if consolidado_out is not None:
        validar_destino_seguro(consolidado_out.parent, consolidado_out)

    classes_principais = carregar_classes_canonicas(classes_path)
    fallbacks = [normalizar_snake_case(x) for x in args.fallbacks.split(",") if normalizar_snake_case(x)]
    allowed_labels = set(classes_principais) | set(fallbacks)
    aliases_cabeca = carregar_json_str_dict(aliases_path, obrigatorio=False)
    prompt_tpl = load_prompt(args.prompt_file)
    system_prompt = montar_system_prompt(prompt_tpl, classes_principais, fallbacks)

    templates = load_templates(input_path)
    rotulos_atuais = carregar_json_str_dict(rotulos_atuais_path, obrigatorio=False)
    existing = load_existing_with_wal(labels_json, stream_file)
    skipped_existing = sum(1 for k in templates if k in existing)

    pending_keys = [k for k in templates if k not in existing]
    if args.only_failed:
        failed_set = load_failed_keys(metrics_file)
        pending_keys = [k for k in pending_keys if k in failed_set]
    if args.limit is not None:
        if args.limit < 0:
            raise SystemExit("--limit deve ser >= 0")
        pending_keys = pending_keys[: args.limit]

    if args.dry_run:
        est = estimar_dry_run_cauda(
            templates=templates,
            rotulos_atuais=rotulos_atuais,
            pending_keys=pending_keys,
            system_prompt=system_prompt,
            max_input_chars=args.max_input_chars,
            classes_principais=classes_principais,
            fallbacks=fallbacks,
        )
        print(
            json.dumps(
                {
                    "dry_run": True,
                    "input": str(input_path),
                    "output_json": str(labels_json),
                    "consolidado_out": str(consolidado_out) if consolidado_out else None,
                    "total_cauda": len(templates),
                    "pulados_existentes": skipped_existing,
                    **est,
                },
                indent=2,
                ensure_ascii=False,
            )
        )
        return 0

    api_key = os.environ.get("RUNCRATE_API_KEY", "").strip()
    if not api_key:
        print("Defina a variável de ambiente RUNCRATE_API_KEY.", file=sys.stderr)
        return 2

    return asyncio.run(
        executar_reclassificacao_async(
            args=args,
            api_key=api_key,
            system_prompt=system_prompt,
            templates=templates,
            rotulos_atuais=rotulos_atuais,
            labels_cauda=dict(existing),
            pending_keys=pending_keys,
            skipped_existing=skipped_existing,
            classes_principais=classes_principais,
            fallbacks=fallbacks,
            allowed_labels=allowed_labels,
            aliases_cabeca=aliases_cabeca,
            output_dir=output_dir,
            labels_json=labels_json,
            csv_path=csv_path,
            stream_file=stream_file,
            metrics_file=metrics_file,
            log_file=log_file,
            labels_base_path=labels_base_path,
            consolidado_out=consolidado_out,
        )
    )


if __name__ == "__main__":
    raise SystemExit(main())
