#!/usr/bin/env python3
"""Inferencia unificada e teste de paridade do S5-nano resumidor (HF BF16, vLLM FP8 e llama.cpp GGUF).

Preserva exatamente o contrato do treinamento RES-03:
  - Entrada: `secoes.corpo` + `[TIPO: <tipo_legivel>]`
  - Truncamento Head + Tail (35% inicio / 65% final)
  - `enable_thinking=False`, `do_sample=False` (`temperature=0.0`)
  - Padrao `max_new_tokens=280` para zerar cortes abruptos em sentencas densas.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

_PASTA_ATUAL = Path(__file__).resolve().parent
if str(_PASTA_ATUAL) not in sys.path:
    sys.path.insert(0, str(_PASTA_ATUAL))

from telemetria_resumo import (  # noqa: E402
    amostra_estratificada,
    avaliar_predicoes,
    calcular_rouge_par,
    carregar_modelo_s5_bf16,
    carregar_tokenizer_s5,
    escrever_jsonl,
    gravar_json_atomico,
    ler_jsonl,
    ler_vram_mb,
    limpar_saida_s5,
    montar_mensagens_s5,
    mover_linguagem_s5,
    normalizar_tipo_legivel,
    preparar_prompt_ids_s5,
    resumir_latencias_ms,
    truncar_head_tail_texto,
    truncar_head_tail_tokens,
)


def _carregar_registros_entrada(args: argparse.Namespace) -> list[dict[str, Any]]:
    if args.arquivo_json is not None:
        if not args.arquivo_json.is_file():
            raise SystemExit(f"Arquivo JSON nao encontrado: {args.arquivo_json}")
        bruto = json.loads(args.arquivo_json.read_text(encoding="utf-8", errors="replace"))
        secoes = bruto.get("secoes") if isinstance(bruto, dict) else {}
        corpo = (secoes.get("corpo") or "") if isinstance(secoes, dict) else ""
        if not corpo.strip():
            raise SystemExit(f"Campo `secoes.corpo` vazio ou ausente em: {args.arquivo_json}")
        tipo_doc = str(bruto.get("tipo_documento") or args.tipo or "")
        tipo_leg = normalizar_tipo_legivel(tipo_doc, nome_arquivo=args.arquivo_json.name)
        return [
            {
                "id": str(bruto.get("id") or args.arquivo_json.stem),
                "cnj20": str(bruto.get("cnj20") or ""),
                "tipo_documento": tipo_doc,
                "tipo_legivel": tipo_leg,
                "corpo": corpo.strip(),
            }
        ]

    if args.arquivo_txt is not None:
        if not args.arquivo_txt.is_file():
            raise SystemExit(f"Arquivo TXT nao encontrado: {args.arquivo_txt}")
        corpo = args.arquivo_txt.read_text(encoding="utf-8", errors="replace").strip()
        tipo_doc = str(args.tipo or "")
        tipo_leg = normalizar_tipo_legivel(tipo_doc, nome_arquivo=args.arquivo_txt.name)
        return [
            {
                "id": args.arquivo_txt.stem,
                "cnj20": "",
                "tipo_documento": tipo_doc,
                "tipo_legivel": tipo_leg,
                "corpo": corpo,
            }
        ]

    if args.jsonl is not None:
        if not args.jsonl.is_file():
            raise SystemExit(f"Arquivo JSONL nao encontrado: {args.jsonl}")
        itens = ler_jsonl(args.jsonl)
        if args.limite > 0:
            itens = amostra_estratificada(itens, args.limite, seed=args.seed)
        return itens

    raise SystemExit("Informe uma entrada: --arquivo-json, --arquivo-txt ou --jsonl.")


def _preparar_mensagens_openai(
    reg: dict[str, Any],
    max_input_tokens: int,
    proporcao_head: float,
    incluir_tipo: bool,
    tokenizer: Any | None = None,
) -> tuple[list[dict[str, str]], bool]:
    tipo_leg = reg.get("tipo_legivel") or normalizar_tipo_legivel(
        reg.get("tipo_documento"), nome_arquivo=reg.get("id")
    )
    corpo = str(reg.get("corpo") or "").strip()
    if tokenizer is not None:
        ids = tokenizer(corpo, add_special_tokens=False)["input_ids"]
        sep_ids = tokenizer("\n[...]\n", add_special_tokens=False)["input_ids"]
        orc = max(64, int(max_input_tokens) - 180)
        trunc_ids, trunc = truncar_head_tail_tokens(
            ids, orc, proporcao_head=proporcao_head, sep_ids=sep_ids
        )
        corpo_final = tokenizer.decode(trunc_ids, skip_special_tokens=True).strip() if trunc else corpo
    else:
        orc_chars = max(400, int((int(max_input_tokens) - 180) * 3.5))
        trunc = len(corpo) > orc_chars
        corpo_final = truncar_head_tail_texto(corpo, orc_chars, proporcao_head=proporcao_head)

    msgs = montar_mensagens_s5(corpo_final, tipo_legivel=tipo_leg, incluir_tipo=incluir_tipo)
    return msgs, trunc


def _rodar_dry_run(registros: list[dict[str, Any]], args: argparse.Namespace) -> None:
    tok = carregar_tokenizer_s5(str(args.tokenizer)) if args.tokenizer else None
    amostra = registros[:3]
    saida = []
    for reg in amostra:
        msgs, trunc = _preparar_mensagens_openai(
            reg,
            max_input_tokens=args.max_input_tokens,
            proporcao_head=args.proporcao_head,
            incluir_tipo=args.incluir_tipo_cabecalho,
            tokenizer=tok,
        )
        saida.append(
            {
                "id": reg.get("id"),
                "tipo_legivel": reg.get("tipo_legivel"),
                "len_corpo_chars": len(str(reg.get("corpo") or "")),
                "truncado_head_tail": trunc,
                "mensagens": msgs,
            }
        )
    print(json.dumps({"dry_run": True, "n_exemplos": len(saida), "exemplos": saida}, ensure_ascii=False, indent=2))


def _rodar_hf(registros: list[dict[str, Any]], args: argparse.Namespace) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    import torch

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tok_origem = str(args.adaptador) if args.adaptador else str(args.modelo)
    try:
        tokenizer = carregar_tokenizer_s5(tok_origem)
    except Exception:
        tokenizer = carregar_tokenizer_s5(str(args.modelo))
    tokenizer.padding_side = "left"

    modelo, rotulo_classe = carregar_modelo_s5_bf16(
        str(args.modelo),
        flash=True,
        use_kernels=args.usar_hub_kernels,
    )
    if args.adaptador is not None:
        from peft import PeftModel

        mover_linguagem_s5(modelo, device)
        modelo = PeftModel.from_pretrained(modelo, str(args.adaptador))
    visao_params = mover_linguagem_s5(modelo, device)
    modelo.eval()

    prompts: list[list[int]] = []
    n_trunc = 0
    for reg in registros:
        tipo_leg = reg.get("tipo_legivel") or normalizar_tipo_legivel(
            reg.get("tipo_documento"), nome_arquivo=reg.get("id")
        )
        p_ids, trunc = preparar_prompt_ids_s5(
            tokenizer=tokenizer,
            corpo=str(reg.get("corpo") or ""),
            tipo_legivel=tipo_leg,
            incluir_tipo=args.incluir_tipo_cabecalho,
            max_input_tokens=args.max_input_tokens,
            proporcao_head=args.proporcao_head,
        )
        prompts.append(p_ids)
        if trunc:
            n_trunc += 1

    pad_id = int(tokenizer.pad_token_id)
    eos_id = int(tokenizer.eos_token_id)
    bs = max(1, int(args.batch))
    saidas: list[dict[str, Any]] = []
    latencias: list[float] = []
    total_tokens = 0
    t_ini = time.perf_counter()

    with torch.inference_mode():
        for i in range(0, len(registros), bs):
            lote_r = registros[i : i + bs]
            lote_p = prompts[i : i + bs]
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
                max_new_tokens=int(args.max_new_tokens),
                do_sample=False,
                pad_token_id=pad_id,
                eos_token_id=eos_id,
                use_cache=True,
            )
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            por_doc = ((time.perf_counter() - t0) * 1000.0) / max(len(lote_r), 1)

            novos = out[:, maior:]
            for j, reg in enumerate(lote_r):
                toks = novos[j].tolist()
                if eos_id in toks:
                    toks = toks[: toks.index(eos_id)]
                else:
                    toks = [t for t in toks if t != pad_id]
                total_tokens += len(toks)
                pred = tokenizer.decode(toks, skip_special_tokens=True).strip()
                latencias.append(por_doc)
                item = {
                    "id": reg.get("id", str(i + j)),
                    "cnj20": reg.get("cnj20", ""),
                    "tipo_documento": reg.get("tipo_documento", ""),
                    "tipo_legivel": reg.get("tipo_legivel", ""),
                    "corpo": reg.get("corpo", ""),
                    "predicao": pred,
                }
                if "resumo" in reg:
                    item["resumo"] = reg["resumo"]
                saidas.append(item)

    dur = max(time.perf_counter() - t_ini, 1e-6)
    desempenho = {
        "backend": "hf",
        "classe_modelo": rotulo_classe,
        "params_visao_cpu": visao_params,
        "docs_truncados_head_tail": n_trunc,
        "duracao_total_s": round(dur, 3),
        "tokens_gerados_total": total_tokens,
        "tokens_por_s": round(total_tokens / dur, 2),
        "docs_por_s": round(len(saidas) / dur, 2),
        "latencia": resumir_latencias_ms(latencias),
        "vram": ler_vram_mb(),
    }
    return saidas, desempenho


def _chamar_openai_chat(
    url: str,
    api_key: str,
    modelo: str,
    mensagens: list[dict[str, str]],
    max_new_tokens: int,
    timeout_s: int,
) -> tuple[str, int]:
    payload: dict[str, Any] = {
        "model": modelo,
        "messages": mensagens,
        "temperature": 0.0,
        "max_tokens": int(max_new_tokens),
        "chat_template_kwargs": {"enable_thinking": False},
    }
    dados = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=dados,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            bruto = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        corpo_err = exc.read().decode("utf-8", errors="replace")
        # Fallback caso o servidor (ex.: llama-server antigo) rejeite chat_template_kwargs
        if exc.code in (400, 422) and "chat_template_kwargs" in payload:
            payload.pop("chat_template_kwargs", None)
            req2 = urllib.request.Request(
                url,
                data=json.dumps(payload).encode("utf-8"),
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {api_key}",
                },
                method="POST",
            )
            with urllib.request.urlopen(req2, timeout=timeout_s) as resp2:
                bruto = json.loads(resp2.read().decode("utf-8"))
        else:
            raise SystemExit(f"Erro HTTP {exc.code} em {url}: {corpo_err}") from exc

    escolha = (bruto.get("choices") or [{}])[0]
    msg = escolha.get("message") or {}
    texto = limpar_saida_s5(str(msg.get("content") or ""))
    usage = bruto.get("usage") or {}
    comp_toks = int(usage.get("completion_tokens") or len(texto.split()))
    return texto, comp_toks


def _rodar_openai(registros: list[dict[str, Any]], args: argparse.Namespace) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    tok = carregar_tokenizer_s5(str(args.tokenizer)) if args.tokenizer else None
    url = args.base_url.rstrip("/")
    if not url.endswith("/chat/completions"):
        url = url + "/chat/completions"

    saidas: list[dict[str, Any]] = []
    latencias: list[float] = []
    n_trunc = 0
    total_tokens = 0
    t_ini = time.perf_counter()

    for idx, reg in enumerate(registros):
        msgs, trunc = _preparar_mensagens_openai(
            reg,
            max_input_tokens=args.max_input_tokens,
            proporcao_head=args.proporcao_head,
            incluir_tipo=args.incluir_tipo_cabecalho,
            tokenizer=tok,
        )
        if trunc:
            n_trunc += 1
        t0 = time.perf_counter()
        pred, n_toks = _chamar_openai_chat(
            url=url,
            api_key=args.api_key,
            modelo=str(args.modelo),
            mensagens=msgs,
            max_new_tokens=args.max_new_tokens,
            timeout_s=args.timeout_s,
        )
        latencias.append((time.perf_counter() - t0) * 1000.0)
        total_tokens += n_toks
        item = {
            "id": reg.get("id", str(idx)),
            "cnj20": reg.get("cnj20", ""),
            "tipo_documento": reg.get("tipo_documento", ""),
            "tipo_legivel": reg.get("tipo_legivel", ""),
            "corpo": reg.get("corpo", ""),
            "predicao": pred,
        }
        if "resumo" in reg:
            item["resumo"] = reg["resumo"]
        saidas.append(item)

    dur = max(time.perf_counter() - t_ini, 1e-6)
    desempenho = {
        "backend": "openai",
        "base_url": url,
        "docs_truncados_head_tail": n_trunc,
        "duracao_total_s": round(dur, 3),
        "tokens_gerados_total": total_tokens,
        "tokens_por_s": round(total_tokens / dur, 2),
        "docs_por_s": round(len(saidas) / dur, 2),
        "latencia": resumir_latencias_ms(latencias),
    }
    return saidas, desempenho


def _comparar_paridade(saidas: list[dict[str, Any]], ref_pred_path: Path) -> dict[str, Any]:
    if not ref_pred_path.is_file():
        raise SystemExit(f"Arquivo --comparar-predicoes nao encontrado: {ref_pred_path}")
    ref_map = {r["id"]: r for r in ler_jsonl(ref_pred_path)}
    pares = [(x, ref_map[x["id"]]) for x in saidas if x["id"] in ref_map]
    if not pares:
        return {"n_comuns": 0}
    exatos = sum(1 for a, b in pares if a["predicao"].strip() == str(b.get("predicao") or "").strip())
    rouges = [calcular_rouge_par(a["predicao"], str(b.get("predicao") or "")) for a, b in pares]
    return {
        "n_comuns": len(pares),
        "match_exato_vs_referencia": round(exatos / len(pares), 4),
        "rouge1_vs_referencia": round(sum(r["rouge1"] for r in rouges) / len(rouges), 4),
        "rougeL_vs_referencia": round(sum(r["rougeL"] for r in rouges) / len(rouges), 4),
    }


def construir_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Inferencia e teste de paridade do S5-nano resumidor")
    p.add_argument("--backend", default="hf", choices=["hf", "openai"])
    p.add_argument("--modelo", default="maritaca-ai/S5-nano", help="Caminho do modelo fundido/base ou nome no servidor OpenAI")
    p.add_argument("--adaptador", type=Path, default=None, help="Opcional para --backend hf quando --modelo for a base")
    p.add_argument("--base-url", default="http://127.0.0.1:8000/v1", help="URL OpenAI-compativel (vLLM ou llama-server)")
    p.add_argument("--api-key", default="EMPTY")
    p.add_argument("--tokenizer", type=Path, default=None, help="Opcional para truncamento exato em tokens no backend openai")
    p.add_argument("--timeout-s", type=int, default=120)

    p.add_argument("--arquivo-json", type=Path, default=None)
    p.add_argument("--arquivo-txt", type=Path, default=None)
    p.add_argument("--tipo", default=None, help="Tipo opcional quando usar --arquivo-txt")
    p.add_argument("--jsonl", type=Path, default=None)
    p.add_argument("--saida-jsonl", type=Path, default=None)
    p.add_argument("--limite", type=int, default=0)

    p.add_argument("--max-input-tokens", type=int, default=4096)
    p.add_argument("--max-new-tokens", type=int, default=280)
    p.add_argument("--proporcao-head", type=float, default=0.35)
    p.add_argument("--batch", type=int, default=4)

    p.add_argument("--incluir-tipo-cabecalho", dest="incluir_tipo_cabecalho", action="store_true")
    p.add_argument("--sem-tipo-cabecalho", dest="incluir_tipo_cabecalho", action="store_false")
    p.set_defaults(incluir_tipo_cabecalho=True)

    p.add_argument("--usar-hub-kernels", dest="usar_hub_kernels", action="store_true")
    p.add_argument("--sem-hub-kernels", dest="usar_hub_kernels", action="store_false")
    p.set_defaults(usar_hub_kernels=False)

    p.add_argument("--comparar-predicoes", type=Path, default=None)
    p.add_argument("--dry-run-prompt", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    return p


def main() -> None:
    args = construir_parser().parse_args()
    registros = _carregar_registros_entrada(args)

    if args.dry_run_prompt:
        _rodar_dry_run(registros, args)
        return

    if args.backend == "hf":
        saidas, desempenho = _rodar_hf(registros, args)
    else:
        saidas, desempenho = _rodar_openai(registros, args)

    resumo_out: dict[str, Any] = {
        "n_processados": len(saidas),
        "desempenho": desempenho,
    }

    if all("resumo" in x and str(x["resumo"]).strip() for x in saidas):
        resumo_out["metricas"] = avaliar_predicoes(saidas)

    if args.comparar_predicoes is not None:
        resumo_out["paridade"] = _comparar_paridade(saidas, args.comparar_predicoes)

    if args.saida_jsonl is not None:
        compacto = [
            {k: x[k] for k in ("id", "cnj20", "tipo_documento", "tipo_legivel", "predicao") if k in x}
            | ({"resumo": x["resumo"]} if "resumo" in x else {})
            for x in saidas
        ]
        escrever_jsonl(args.saida_jsonl, compacto)
        gravar_json_atomico(args.saida_jsonl.with_suffix(".metricas.json"), resumo_out)
        resumo_out["saida_jsonl"] = str(args.saida_jsonl)

    if len(saidas) == 1:
        resumo_out["resultado"] = {
            "id": saidas[0]["id"],
            "tipo_legivel": saidas[0].get("tipo_legivel"),
            "resumo_gerado": saidas[0]["predicao"],
        }

    print(json.dumps(resumo_out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
