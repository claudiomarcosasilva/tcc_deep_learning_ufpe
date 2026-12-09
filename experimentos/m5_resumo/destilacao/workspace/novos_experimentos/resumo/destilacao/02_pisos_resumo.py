#!/usr/bin/env python3
"""RES-01 e RES-02: Pisos de referencia para sumarizacao (Extrativo Head+Tail e S5-nano Zero-shot).

Portavel para `/workspace/destilacao/` em GPU alugada (ex.: L40 48 GB).
Usa exatamente a mesma `telemetria_resumo.py` e o mesmo `test.jsonl` dos modelos treinados.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

_PASTA_ATUAL = Path(__file__).resolve().parent
if str(_PASTA_ATUAL) not in sys.path:
    sys.path.insert(0, str(_PASTA_ATUAL))

from telemetria_resumo import (  # noqa: E402
    amostra_estratificada,
    avaliar_predicoes,
    carregar_modelo_s5_bf16,
    carregar_tokenizer_s5,
    coletar_perfil_ambiente,
    dividir_frases_pt,
    escrever_jsonl,
    gravar_json_atomico,
    ler_jsonl,
    ler_vram_mb,
    mover_linguagem_s5,
    normalizar_tipo_legivel,
    preparar_prompt_ids_s5,
    resumir_latencias_ms,
)


def gerar_extrativo_head_tail(
    corpo: str,
    palavras_alvo: int = 55,
    proporcao_head: float = 0.35,
) -> str:
    """Seleciona frases do inicio + final de `secoes.corpo` ate atingir `palavras_alvo`."""
    frases = dividir_frases_pt(corpo)
    if not frases:
        palavras = (corpo or "").split()
        return " ".join(palavras[:palavras_alvo]).strip()
    if len(frases) == 1:
        palavras = frases[0].split()
        if len(palavras) <= palavras_alvo:
            return frases[0]
        return " ".join(palavras[:palavras_alvo]).strip()

    orc_head = max(10, int(round(palavras_alvo * proporcao_head)))
    orc_tail = max(10, palavras_alvo - orc_head)

    head_frases: list[str] = []
    cnt_h = 0
    idx_h = 0
    while idx_h < len(frases) and (cnt_h == 0 or cnt_h < orc_head):
        f = frases[idx_h]
        head_frases.append(f)
        cnt_h += len(f.split())
        idx_h += 1

    tail_frases: list[str] = []
    cnt_t = 0
    idx_t = len(frases) - 1
    while idx_t >= idx_h and (cnt_t == 0 or cnt_t < orc_tail):
        f = frases[idx_t]
        tail_frases.append(f)
        cnt_t += len(f.split())
        idx_t -= 1
    tail_frases.reverse()

    combinado = head_frases + tail_frases
    return " ".join(combinado).strip()


def rodar_extrativo(
    registros: list[dict[str, Any]],
    palavras_alvo: int,
    proporcao_head: float,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    latencias: list[float] = []
    saidas: list[dict[str, Any]] = []
    t_ini = time.perf_counter()
    for reg in registros:
        t0 = time.perf_counter()
        pred = gerar_extrativo_head_tail(
            str(reg.get("corpo") or ""),
            palavras_alvo=palavras_alvo,
            proporcao_head=proporcao_head,
        )
        latencias.append((time.perf_counter() - t0) * 1000.0)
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
    desempenho = {
        "duracao_total_s": round(dur, 3),
        "docs_por_s": round(len(saidas) / dur, 2),
        "latencia": resumir_latencias_ms(latencias),
        "vram": ler_vram_mb(),
    }
    return saidas, desempenho


def rodar_s5_zeroshot(
    registros: list[dict[str, Any]],
    modelo_nome: str,
    max_input_tokens: int,
    max_new_tokens: int,
    proporcao_head: float,
    batch_eval: int,
    incluir_tipo: bool,
    use_kernels: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    import torch

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tokenizer = carregar_tokenizer_s5(modelo_nome)
    tokenizer.padding_side = "left"
    modelo, rotulo_classe = carregar_modelo_s5_bf16(
        modelo_nome,
        flash=True,
        use_kernels=use_kernels,
    )
    visao_params = mover_linguagem_s5(modelo, device)
    modelo.eval()

    # Prepara prompts com truncamento Head+Tail exatamente igual ao treino
    prompts_ids: list[list[int]] = []
    n_truncados = 0
    for reg in registros:
        tipo_leg = reg.get("tipo_legivel") or normalizar_tipo_legivel(
            reg.get("tipo_documento"), nome_arquivo=reg.get("id")
        )
        ids, trunc = preparar_prompt_ids_s5(
            tokenizer=tokenizer,
            corpo=str(reg.get("corpo") or ""),
            tipo_legivel=tipo_leg,
            incluir_tipo=incluir_tipo,
            max_input_tokens=max_input_tokens,
            proporcao_head=proporcao_head,
        )
        prompts_ids.append(ids)
        if trunc:
            n_truncados += 1

    saidas: list[dict[str, Any]] = []
    latencias_ms: list[float] = []
    total_tokens_gerados = 0
    pad_id = int(tokenizer.pad_token_id)

    t_ini = time.perf_counter()
    with torch.inference_mode():
        for i in range(0, len(registros), max(1, batch_eval)):
            lote_regs = registros[i : i + max(1, batch_eval)]
            lote_ids = prompts_ids[i : i + max(1, batch_eval)]
            maior = max(len(x) for x in lote_ids)
            input_ids = []
            attn_mask = []
            for seq in lote_ids:
                falta = maior - len(seq)
                input_ids.append([pad_id] * falta + seq)
                attn_mask.append([0] * falta + [1] * len(seq))

            t_inp = torch.tensor(input_ids, dtype=torch.long, device=device)
            t_msk = torch.tensor(attn_mask, dtype=torch.long, device=device)

            t0 = time.perf_counter()
            gerado = modelo.generate(
                input_ids=t_inp,
                attention_mask=t_msk,
                max_new_tokens=int(max_new_tokens),
                do_sample=False,
                pad_token_id=pad_id,
                eos_token_id=tokenizer.eos_token_id,
                use_cache=True,
            )
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            dt_ms = (time.perf_counter() - t0) * 1000.0
            por_doc_ms = dt_ms / max(len(lote_regs), 1)

            novos = gerado[:, maior:]
            for j, reg in enumerate(lote_regs):
                toks_out = novos[j].tolist()
                # Conta tokens ate EOS
                if tokenizer.eos_token_id in toks_out:
                    pos_eos = toks_out.index(tokenizer.eos_token_id)
                    toks_uteis = toks_out[:pos_eos]
                else:
                    toks_uteis = [t for t in toks_out if t != pad_id]
                total_tokens_gerados += len(toks_uteis)
                texto_pred = tokenizer.decode(toks_uteis, skip_special_tokens=True).strip()
                latencias_ms.append(por_doc_ms)
                saidas.append(
                    {
                        "id": reg["id"],
                        "cnj20": reg.get("cnj20", ""),
                        "tipo_documento": reg.get("tipo_documento", ""),
                        "tipo_legivel": reg.get("tipo_legivel", ""),
                        "corpo": reg.get("corpo", ""),
                        "resumo": reg.get("resumo", ""),
                        "predicao": texto_pred,
                    }
                )

    dur = max(time.perf_counter() - t_ini, 1e-6)
    desempenho = {
        "classe_modelo": rotulo_classe,
        "params_visao_cpu": visao_params,
        "docs_truncados_head_tail": n_truncados,
        "duracao_total_s": round(dur, 3),
        "tokens_gerados_total": total_tokens_gerados,
        "tokens_por_s": round(total_tokens_gerados / dur, 2),
        "docs_por_s": round(len(saidas) / dur, 2),
        "latencia": resumir_latencias_ms(latencias_ms),
        "vram": ler_vram_mb(),
    }
    return saidas, desempenho


def construir_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="RES-01 e RES-02: Pisos de referencia de sumarizacao")
    p.add_argument("--modo", required=True, choices=["extrativo", "s5_zeroshot"])
    p.add_argument("--test", type=Path, required=True, help="Caminho do test.jsonl")
    p.add_argument("--saida", type=Path, required=True, help="Diretorio de saida")
    p.add_argument("--modelo", default="maritaca-ai/S5-nano")
    p.add_argument("--palavras-alvo", type=int, default=55)
    p.add_argument("--proporcao-head", type=float, default=0.35)
    p.add_argument("--max-input-tokens", type=int, default=4096)
    p.add_argument("--max-new-tokens", type=int, default=160)
    p.add_argument("--batch-eval", type=int, default=8)
    p.add_argument("--limite", type=int, default=0, help="0 = avalia todo o test.jsonl")

    p.add_argument("--incluir-tipo-cabecalho", dest="incluir_tipo_cabecalho", action="store_true")
    p.add_argument("--sem-tipo-cabecalho", dest="incluir_tipo_cabecalho", action="store_false")
    p.set_defaults(incluir_tipo_cabecalho=True)

    p.add_argument("--usar-hub-kernels", dest="usar_hub_kernels", action="store_true")
    p.add_argument("--sem-hub-kernels", dest="usar_hub_kernels", action="store_false")
    p.set_defaults(usar_hub_kernels=False)

    p.add_argument("--calcular-bertscore", action="store_true")
    p.add_argument("--modelo-cosseno", default=None)
    p.add_argument("--seed", type=int, default=42)
    return p


def main() -> None:
    args = construir_parser().parse_args()
    if not args.test.is_file():
        raise SystemExit(f"Arquivo --test nao encontrado: {args.test}")

    registros = ler_jsonl(args.test)
    if args.limite > 0:
        registros = amostra_estratificada(registros, args.limite, seed=args.seed)

    if args.modo == "extrativo":
        saidas, desempenho = rodar_extrativo(
            registros,
            palavras_alvo=args.palavras_alvo,
            proporcao_head=args.proporcao_head,
        )
        ponto_id = "RES-01"
    else:
        saidas, desempenho = rodar_s5_zeroshot(
            registros,
            modelo_nome=args.modelo,
            max_input_tokens=args.max_input_tokens,
            max_new_tokens=args.max_new_tokens,
            proporcao_head=args.proporcao_head,
            batch_eval=args.batch_eval,
            incluir_tipo=args.incluir_tipo_cabecalho,
            use_kernels=args.usar_hub_kernels,
        )
        ponto_id = "RES-02"

    metricas = avaliar_predicoes(
        saidas,
        calcular_bertscore=args.calcular_bertscore,
        modelo_cosseno=args.modelo_cosseno,
    )

    args.saida.mkdir(parents=True, exist_ok=True)
    # Grava predicoes sem duplicar `corpo` gigante para economizar disco, mantendo `id` e `resumo`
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

    relatorio = {
        "ponto": ponto_id,
        "modo": args.modo,
        "modelo": args.modelo if args.modo == "s5_zeroshot" else "extrativo_head_tail",
        "parametros": {
            "test": str(args.test),
            "n_avaliados": len(saidas),
            "limite": int(args.limite),
            "proporcao_head": float(args.proporcao_head),
            "palavras_alvo": int(args.palavras_alvo),
            "max_input_tokens": int(args.max_input_tokens),
            "max_new_tokens": int(args.max_new_tokens),
            "incluir_tipo_cabecalho": bool(args.incluir_tipo_cabecalho),
            "seed": int(args.seed),
        },
        "metricas": metricas,
        "desempenho": desempenho,
        "ambiente": coletar_perfil_ambiente(),
    }
    gravar_json_atomico(args.saida / "metricas.json", relatorio)
    print(json.dumps(relatorio, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
