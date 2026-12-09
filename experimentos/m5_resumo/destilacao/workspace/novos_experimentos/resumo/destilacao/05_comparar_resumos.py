#!/usr/bin/env python3
"""RES-05: Consolidacao comparativa, bootstrap pareado e amostra cega para o TCC.

Alinha todos os modelos pelo mesmo subconjunto comum de `id`s em `--test`,
recomputa metricas via `telemetria_resumo.py`, executa bootstrap pareado (IC 95%
e p-valor bicaudal contra o primeiro sistema / baseline) e exporta uma amostra
cega estratificada (`Sistema_A`, `Sistema_B`, ...) para avaliacao humana no TCC.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from pathlib import Path
from typing import Any

import numpy as np

_PASTA_ATUAL = Path(__file__).resolve().parent
if str(_PASTA_ATUAL) not in sys.path:
    sys.path.insert(0, str(_PASTA_ATUAL))

from telemetria_resumo import (  # noqa: E402
    amostra_estratificada,
    avaliar_por_documento,
    avaliar_predicoes,
    escrever_jsonl,
    gravar_json_atomico,
    ler_jsonl,
)


def _resolver_predicoes(caminho: Path) -> Path:
    if caminho.is_file():
        return caminho
    cand = caminho / "predicoes.jsonl"
    if cand.is_file():
        return cand
    raise SystemExit(f"Arquivo predicoes.jsonl nao encontrado em: {caminho}")


def _bootstrap_pareado(
    vals_a: np.ndarray,
    vals_b: np.ndarray,
    n_boot: int,
    seed: int,
) -> dict[str, float]:
    """Calcula diferenca media (B - A), IC 95% e p-valor bicaudal por bootstrap pareado."""
    rng = np.random.default_rng(seed)
    n = len(vals_a)
    if n == 0:
        return {"diff_media": 0.0, "ic95_inf": 0.0, "ic95_sup": 0.0, "p_valor": 1.0}
    diff_obs = float(np.mean(vals_b - vals_a))
    diffs = np.empty(n_boot, dtype=np.float64)
    delta = vals_b - vals_a
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        diffs[i] = float(np.mean(delta[idx]))
    ic_inf = float(np.percentile(diffs, 2.5))
    ic_sup = float(np.percentile(diffs, 97.5))
    p_le_0 = float(np.mean(diffs <= 0.0))
    p_ge_0 = float(np.mean(diffs >= 0.0))
    p_val = min(1.0, 2.0 * min(p_le_0, p_ge_0))
    return {
        "diff_media": round(diff_obs, 4),
        "ic95_inf": round(ic_inf, 4),
        "ic95_sup": round(ic_sup, 4),
        "p_valor": round(p_val, 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="RES-05: Comparativo consolidado e bootstrap pareado")
    parser.add_argument("--test", type=Path, required=True, help="test.jsonl de referencia (com `corpo`)")
    parser.add_argument(
        "--entradas",
        nargs="+",
        required=True,
        help="Pares nome=pasta_ou_jsonl, ex.: extrativo=/.../res_01 s5_lora=/.../res_03",
    )
    parser.add_argument("--saida", type=Path, required=True)
    parser.add_argument("--bootstrap-n", type=int, default=1000)
    parser.add_argument("--amostra-cega", type=int, default=100)
    parser.add_argument("--calcular-bertscore", action="store_true")
    parser.add_argument("--modelo-cosseno", default=None)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if not args.test.is_file():
        raise SystemExit(f"Arquivo --test nao encontrado: {args.test}")

    test_refs = {r["id"]: r for r in ler_jsonl(args.test)}
    sistemas: list[tuple[str, dict[str, dict[str, Any]], dict[str, Any]]] = []

    for item in args.entradas:
        if "=" not in item:
            raise SystemExit(f"Formato invalido em --entradas ({item!r}). Use nome=caminho.")
        nome, caminho_str = item.split("=", 1)
        pasta = Path(caminho_str)
        pred_path = _resolver_predicoes(pasta)
        preds = {r["id"]: r for r in ler_jsonl(pred_path)}
        meta_path = pasta / "metricas.json" if pasta.is_dir() else pasta.parent / "metricas.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}
        sistemas.append((nome, preds, meta))

    # Intersecao exata de IDs entre test e todos os sistemas
    ids_comuns = set(test_refs.keys())
    for _, preds, _ in sistemas:
        ids_comuns &= set(preds.keys())
    ids_ordenados = sorted(ids_comuns)
    if not ids_ordenados:
        raise SystemExit("Nenhum ID em comum entre --test e os arquivos de predicoes informados.")

    metricas_por_sistema: dict[str, Any] = {}
    docs_por_sistema: dict[str, list[dict[str, Any]]] = {}

    for nome, preds, meta in sistemas:
        alinhados = []
        for doc_id in ids_ordenados:
            ref_doc = test_refs[doc_id]
            pred_doc = preds[doc_id]
            alinhados.append(
                {
                    "id": doc_id,
                    "cnj20": ref_doc.get("cnj20", ""),
                    "tipo_documento": ref_doc.get("tipo_documento", ""),
                    "tipo_legivel": ref_doc.get("tipo_legivel", ""),
                    "corpo": ref_doc.get("corpo", ""),
                    "resumo": ref_doc.get("resumo", ""),
                    "predicao": pred_doc.get("predicao", ""),
                }
            )
        met = avaliar_predicoes(
            alinhados,
            calcular_bertscore=args.calcular_bertscore,
            modelo_cosseno=args.modelo_cosseno,
        )
        met["desempenho_registrado"] = meta.get("desempenho", {})
        metricas_por_sistema[nome] = met
        docs_por_sistema[nome] = avaliar_por_documento(alinhados)

    # Bootstrap pareado contra o primeiro sistema (referencia/piso)
    nome_base = sistemas[0][0]
    base_docs = docs_por_sistema[nome_base]
    bootstrap_res: dict[str, Any] = {}
    for nome, _, _ in sistemas[1:]:
        cand_docs = docs_por_sistema[nome]
        boot_sis: dict[str, Any] = {}
        for met_chave in ("rougeL", "rouge1", "cosseno_tfidf", "ancoragem_precisao"):
            a = np.asarray([d[met_chave] for d in base_docs], dtype=np.float64)
            b = np.asarray([d[met_chave] for d in cand_docs], dtype=np.float64)
            boot_sis[met_chave] = _bootstrap_pareado(a, b, n_boot=args.bootstrap_n, seed=args.seed)

        # Dispositivo apenas onde ha referencia
        pares_disp = [
            (a["dispositivo_acerto"], b["dispositivo_acerto"])
            for a, b in zip(base_docs, cand_docs)
            if a["dispositivo_acerto"] is not None and b["dispositivo_acerto"] is not None
        ]
        if pares_disp:
            da = np.asarray([x[0] for x in pares_disp], dtype=np.float64)
            db = np.asarray([x[1] for x in pares_disp], dtype=np.float64)
            boot_sis["dispositivo_acuracia"] = _bootstrap_pareado(da, db, n_boot=args.bootstrap_n, seed=args.seed)
        bootstrap_res[f"{nome}_vs_{nome_base}"] = boot_sis

    args.saida.mkdir(parents=True, exist_ok=True)

    # Tabela Markdown comparativa
    linhas_md = [
        f"# Comparativo Consolidado de Sumarizacao (N = {len(ids_ordenados)} docs comuns)\n",
        "| Modelo | ROUGE-1 | ROUGE-2 | ROUGE-L | Cosseno TF-IDF | Ancoragem Num. | Alucinacao Num. | Dispositivo Acc | Paragrafo Unico |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for nome, _, _ in sistemas:
        m = metricas_por_sistema[nome]
        linhas_md.append(
            f"| `{nome}` | {m['rouge1']:.4f} | {m['rouge2']:.4f} | {m['rougeL']:.4f} | "
            f"{m['cosseno_tfidf']:.4f} | {m['ancoragem_precisao_com_nums']:.4f} | "
            f"{m['taxa_alucinacao_numerica']:.4f} | {m['dispositivo_acuracia']:.4f} | "
            f"{m['taxa_paragrafo_unico']:.4f} |"
        )
    if bootstrap_res:
        linhas_md.append(f"\n## Bootstrap Pareado (N_boot = {args.bootstrap_n}, referencia `{nome_base}`)\n")
        for comp, d_met in bootstrap_res.items():
            rl = d_met["rougeL"]
            anc = d_met["ancoragem_precisao"]
            linhas_md.append(
                f"- **{comp}**: ΔROUGE-L = `{rl['diff_media']:+.4f}` "
                f"(IC95% `[{rl['ic95_inf']:+.4f}, {rl['ic95_sup']:+.4f}]`, p=`{rl['p_valor']:.4f}`) | "
                f"ΔAncoragem = `{anc['diff_media']:+.4f}` (p=`{anc['p_valor']:.4f}`)"
            )
    (args.saida / "tabela_comparativa.md").write_text("\n".join(linhas_md) + "\n", encoding="utf-8")

    # Amostra cega anonimizada para avaliacao humana
    rng_cega = random.Random(args.seed)
    pool_cega = [test_refs[doc_id] for doc_id in ids_ordenados]
    selecionados = amostra_estratificada(pool_cega, min(int(args.amostra_cega), len(pool_cega)), seed=args.seed)
    nomes_sistemas = [s[0] for s in sistemas]
    letras = [f"Sistema_{chr(65 + i)}" for i in range(len(nomes_sistemas))]

    registros_cegos: list[dict[str, Any]] = []
    chave_cega: list[dict[str, Any]] = []
    for ref_doc in selecionados:
        doc_id = ref_doc["id"]
        ordem = list(range(len(nomes_sistemas)))
        rng_cega.shuffle(ordem)
        mapa_doc = {}
        resumos_cegos = {}
        for pos, idx_sis in enumerate(ordem):
            rotulo_anon = letras[pos]
            nome_real = nomes_sistemas[idx_sis]
            mapa_doc[rotulo_anon] = nome_real
            resumos_cegos[rotulo_anon] = sistemas[idx_sis][1][doc_id].get("predicao", "")
        registros_cegos.append(
            {
                "id": doc_id,
                "tipo_legivel": ref_doc.get("tipo_legivel", ""),
                "corpo": ref_doc.get("corpo", ""),
                "referencia_teacher": ref_doc.get("resumo", ""),
                **resumos_cegos,
            }
        )
        chave_cega.append({"id": doc_id, "mapa": mapa_doc})

    escrever_jsonl(args.saida / "amostra_cega.jsonl", registros_cegos)
    gravar_json_atomico(args.saida / "chave_cega.json", chave_cega)
    if registros_cegos:
        campos = list(registros_cegos[0].keys())
        with (args.saida / "amostra_cega.csv").open("w", encoding="utf-8", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=campos)
            w.writeheader()
            w.writerows(registros_cegos)

    consolidado = {
        "ponto": "RES-05",
        "n_docs_comuns": len(ids_ordenados),
        "sistemas": metricas_por_sistema,
        "bootstrap_pareado": bootstrap_res,
        "amostra_cega_n": len(registros_cegos),
    }
    gravar_json_atomico(args.saida / "comparativo.json", consolidado)
    print(json.dumps(consolidado, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
