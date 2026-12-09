#!/usr/bin/env python3
"""Smoke test + benchmark de VRAM e ETA para TAPT BERT na RTX 5060 (8/16 GB).

Testa perfis em subprocessos isolados (mantendo lote efetivo = 64 e
`gradient_checkpointing` ligado) até achar uma configuração que caiba com
folga na GPU, medindo VRAM de pico, throughput e ETA para 1 e 2 épocas.

Não grava modelo final (`--sem-salvar-modelo`) e limpa checkpoints temporários.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_AQUI = Path(__file__).resolve().parent
_CANDIDATOS_NUCLEO = (_AQUI, _AQUI.parent.parent / "base_comum" / "dapt_bert")
for _cand in _CANDIDATOS_NUCLEO:
    if (_cand / "nucleo.py").is_file() and str(_cand) not in sys.path:
        sys.path.insert(0, str(_cand))
        break

from nucleo import validar_pasta_dataset  # noqa: E402


@dataclass(frozen=True)
class PerfilSmoke:
    nome: str
    batch: int
    accum: int
    optim: str
    descricao: str


PERFIS_PADRAO: tuple[PerfilSmoke, ...] = (
    PerfilSmoke("b8_a8_adamw", 8, 8, "adamw_torch_fused", "RTX 5060 Ti 16 GB (rápido)"),
    PerfilSmoke("b4_a16_adamw", 4, 16, "adamw_torch_fused", "Equilibrado 12–16 GB"),
    PerfilSmoke("b2_a32_adamw", 2, 32, "adamw_torch_fused", "Conservador 8–12 GB"),
    PerfilSmoke("b1_a64_adamw", 1, 64, "adamw_torch_fused", "Mínimo VRAM com AdamW"),
    PerfilSmoke("b2_a32_adafactor", 2, 32, "adafactor", "Economia máxima (~8 GB, Adafactor)"),
)

_RE_OOM = re.compile(
    r"(OutOfMemoryError|CUDA out of memory|CUBLAS_STATUS_ALLOC_FAILED|CUDA error: out of memory)",
    re.IGNORECASE,
)


def _defaults_caminhos() -> tuple[Path, Path, Path]:
    raiz_ws = _AQUI.parent
    if (raiz_ws / "modelo_base").is_dir() and (raiz_ws / "dataset").is_dir():
        return (
            raiz_ws / "modelo_base",
            raiz_ws / "dataset",
            raiz_ws / "saida" / "smoke_5060",
        )
    import sys
    for pai in Path(__file__).resolve().parents:
        host = pai / "scripts_experimentos" / "_comum" / "hosts.py"
        if host.is_file():
            raiz = str(pai / "scripts_experimentos")
            if raiz not in sys.path:
                sys.path.insert(0, raiz)
            from _comum.hosts import deposito
            return (
                deposito("m3_dapt", "dapt_bert", "modelo_stj"),
                deposito("m4_tapt", "tapt_classificacao"),
                deposito("m4_tapt", "tapt_classificacao", "saida", "smoke_5060"),
            )
    raise SystemExit("Defina a variável TCC_DEPOSITO.")


def _gravar_json(caminho: Path, payload: Any) -> None:
    caminho.parent.mkdir(parents=True, exist_ok=True)
    tmp = caminho.with_name(f".{caminho.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, caminho)


def _gravar_texto(caminho: Path, texto: str) -> None:
    caminho.parent.mkdir(parents=True, exist_ok=True)
    tmp = caminho.with_name(f".{caminho.name}.{os.getpid()}.tmp")
    tmp.write_text(texto, encoding="utf-8")
    os.replace(tmp, caminho)


def _selecionar_perfis(filtro: str | None) -> list[PerfilSmoke]:
    if not filtro:
        return list(PERFIS_PADRAO)
    desejados = [x.strip() for x in filtro.split(",") if x.strip()]
    mapa = {p.nome: p for p in PERFIS_PADRAO}
    faltantes = [x for x in desejados if x not in mapa]
    if faltantes:
        raise SystemExit(
            f"Perfis desconhecidos: {faltantes}. Opções válidas: {list(mapa.keys())}"
        )
    return [mapa[x] for x in desejados]


def _comando_perfil(
    *,
    treinar_py: Path,
    modelo: Path,
    tokenizador: Path,
    dataset: Path,
    cache_ckpt: Path,
    saida_run: Path,
    perfil: PerfilSmoke,
    limite_janelas: int,
    avaliar_inicio: int,
    workers: int,
    executar: bool,
) -> list[str]:
    cmd = [
        sys.executable,
        str(treinar_py),
        "--tokenizador",
        str(tokenizador),
        "--modelo",
        str(modelo),
        "--dataset",
        str(dataset),
        "--cache-checkpoint",
        str(cache_ckpt),
        "--saida",
        str(saida_run),
        "--epocas",
        "2",
        "--batch",
        str(perfil.batch),
        "--accum",
        str(perfil.accum),
        "--lr",
        "1e-5",
        "--optim",
        perfil.optim,
        "--workers",
        str(workers),
        "--limite-janelas",
        str(limite_janelas),
        "--avaliar-inicio",
        str(avaliar_inicio),
        "--logging-steps",
        "1",
        "--save-steps",
        "500",
        "--sem-salvar-modelo",
    ]
    cmd.append("--executar" if executar else "--conferir")
    return cmd


def _formatar_tabela_md(resultados: list[dict[str, Any]]) -> str:
    linhas = [
        "| Perfil | Batch×Accum | Optim | Status | Pico VRAM (GiB) | Margem Livre (GiB) | Tok/s | ETA 2 ép (min) |",
        "| --- | :---: | --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for r in resultados:
        vram = f"{r['pico_vram_gib']:.2f}" if r.get("pico_vram_gib") is not None else "—"
        marg = f"{r['margem_vram_gib']:.2f}" if r.get("margem_vram_gib") is not None else "—"
        tps = f"{r['tokens_uteis_por_segundo']:,.0f}" if r.get("tokens_uteis_por_segundo") else "—"
        eta2 = f"{r['eta_2_epocas_min']:.1f}" if r.get("eta_2_epocas_min") is not None else "—"
        linhas.append(
            f"| `{r['perfil']}` | {r['batch']}×{r['accum']} | `{r['optim']}` | "
            f"{r['status']} | {vram} | {marg} | {tps} | {eta2} |"
        )
    return "\n".join(linhas)


def _decidir_recomendacao(resultados: list[dict[str, Any]]) -> dict[str, Any]:
    aprovados_folga = [
        r
        for r in resultados
        if r.get("ok")
        and (r.get("margem_vram_gib") is None or r["margem_vram_gib"] >= 1.0)
    ]
    aprovados_qualquer = [r for r in resultados if r.get("ok")]

    if aprovados_folga:
        cand = aprovados_folga[0]
        eta2 = cand.get("eta_2_epocas_min")
        if eta2 is not None and eta2 <= 180.0:
            return {
                "veredito": "RODAR_NA_5060",
                "perfil_recomendado": cand["perfil"],
                "batch": cand["batch"],
                "accum": cand["accum"],
                "optim": cand["optim"],
                "eta_2_epocas_min": eta2,
                "motivo": (
                    f"Perfil `{cand['perfil']}` coube com margem livre de "
                    f"{cand.get('margem_vram_gib', 0):.2f} GiB e ETA estimado de "
                    f"{eta2:.1f} min para 2 épocas (<= 180 min)."
                ),
            }
        return {
            "veredito": "USAR_L40",
            "perfil_recomendado": cand["perfil"],
            "batch": cand["batch"],
            "accum": cand["accum"],
            "optim": cand["optim"],
            "eta_2_epocas_min": eta2,
            "motivo": (
                f"Coube na 5060 (`{cand['perfil']}`), mas o ETA para 2 épocas "
                f"ficou em {eta2} min (> 180 min). Recomenda-se subir o workspace para a L40 (~15–25 min)."
            ),
        }

    if aprovados_qualquer:
        cand = aprovados_qualquer[0]
        return {
            "veredito": "USAR_L40",
            "perfil_recomendado": cand["perfil"],
            "batch": cand["batch"],
            "accum": cand["accum"],
            "optim": cand["optim"],
            "eta_2_epocas_min": cand.get("eta_2_epocas_min"),
            "motivo": (
                f"Passou apertado na 5060 (margem livre {cand.get('margem_vram_gib', 0):.2f} GiB < 1.0 GiB). "
                "Há risco de OOM durante uma época completa; recomenda-se rodar na L40."
            ),
        }

    return {
        "veredito": "USAR_L40",
        "perfil_recomendado": None,
        "motivo": "Todos os perfis testados falharam ou sofreram OOM na GPU local. Suba o workspace para a L40.",
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Smoke test automatizado de VRAM e ETA do TAPT BERT na RTX 5060."
    )
    parser.add_argument("--modelo", type=Path, default=None, help="Pasta do modelo base (padrão: $TCC_DEPOSITO/m3_dapt/dapt_bert/modelo_stj).")
    parser.add_argument("--tokenizador", type=Path, default=None)
    parser.add_argument("--dataset", type=Path, default=None, help="Pasta do dataset/buckets TAPT (padrão: $TCC_DEPOSITO/m4_tapt/tapt_classificacao).")
    parser.add_argument("--saida-relatorio", type=Path, default=None, help="Pasta de saída do relatório (padrão: $TCC_DEPOSITO/m4_tapt/tapt_classificacao/saida/smoke_5060).")
    parser.add_argument("--limite-janelas", type=int, default=128)
    parser.add_argument("--avaliar-inicio", type=int, default=2)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--testar-todos", action="store_true")
    parser.add_argument("--perfis", default=None, help="Nomes separados por vírgula.")
    parser.add_argument("--conferir", action="store_true", help="Valida caminhos e plano sem GPU.")
    args = parser.parse_args()
    if args.modelo is None or args.dataset is None or args.saida_relatorio is None:
        def_mod, def_ds, def_out = _defaults_caminhos()
        if args.modelo is None:
            args.modelo = def_mod
        if args.dataset is None:
            args.dataset = def_ds
        if args.saida_relatorio is None:
            args.saida_relatorio = def_out
    return args


def main() -> int:
    args = parse_args()
    tokenizador = args.tokenizador or args.modelo
    treinar_py = _AQUI / "treinar_tapt_bert.py"
    if not treinar_py.is_file():
        raise SystemExit(f"treinar_tapt_bert.py não encontrado em {_AQUI}")
    if not args.modelo.is_dir():
        raise SystemExit(f"Pasta do modelo não encontrada: {args.modelo}")
    manifesto = validar_pasta_dataset(args.dataset)
    perfis = _selecionar_perfis(args.perfis)

    tokens_epoca = sum(int(b.get("tokens_uteis_totais", 0) or 0) for b in manifesto.get("buckets_treino") or [])
    janelas_treino = sum(int(b.get("n_janelas", 0) or 0) for b in manifesto.get("buckets_treino") or [])

    if args.conferir:
        plano = {
            "modo": "conferir_smoke_5060",
            "treinar_py": str(treinar_py),
            "modelo": str(args.modelo),
            "tokenizador": str(tokenizador),
            "dataset": str(args.dataset),
            "saida_relatorio": str(args.saida_relatorio),
            "janelas_treino_totais": janelas_treino,
            "tokens_uteis_treino_epoca": tokens_epoca,
            "limite_janelas_smoke": args.limite_janelas,
            "avaliar_inicio": args.avaliar_inicio,
            "workers": args.workers,
            "testar_todos": bool(args.testar_todos),
            "perfis": [
                {
                    "nome": p.nome,
                    "batch": p.batch,
                    "accum": p.accum,
                    "lote_efetivo": p.batch * p.accum,
                    "optim": p.optim,
                    "descricao": p.descricao,
                }
                for p in perfis
            ],
        }
        print(json.dumps(plano, ensure_ascii=False, indent=2))
        return 0

    args.saida_relatorio.mkdir(parents=True, exist_ok=True)
    resultados: list[dict[str, Any]] = []
    env = dict(os.environ)
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    env["TOKENIZERS_PARALLELISM"] = "false"

    for perfil in perfis:
        print(
            f"\n[smoke] Testando perfil '{perfil.nome}': batch={perfil.batch}, "
            f"accum={perfil.accum}, optim={perfil.optim} ({perfil.descricao})...",
            flush=True,
        )
        tmp_dir = Path(tempfile.mkdtemp(prefix=f"smoke_{perfil.nome}_"))
        ckpt_dir = tmp_dir / "ckpt"
        saida_dir = tmp_dir / "saida"
        cmd = _comando_perfil(
            treinar_py=treinar_py,
            modelo=args.modelo,
            tokenizador=tokenizador,
            dataset=args.dataset,
            cache_ckpt=ckpt_dir,
            saida_run=saida_dir,
            perfil=perfil,
            limite_janelas=args.limite_janelas,
            avaliar_inicio=args.avaliar_inicio,
            workers=args.workers,
            executar=True,
        )
        t0 = time.perf_counter()
        proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
        duracao = round(time.perf_counter() - t0, 2)
        saida_combinada = (proc.stdout or "") + "\n" + (proc.stderr or "")
        eh_oom = bool(_RE_OOM.search(saida_combinada))

        item: dict[str, Any] = {
            "perfil": perfil.nome,
            "batch": perfil.batch,
            "accum": perfil.accum,
            "optim": perfil.optim,
            "descricao": perfil.descricao,
            "duracao_wall_s": duracao,
            "returncode": proc.returncode,
            "oom": eh_oom,
            "ok": False,
            "status": "OOM" if eh_oom else f"ERRO({proc.returncode})",
        }

        rel_path = saida_dir / "relatorio_treino.json"
        if proc.returncode == 0 and rel_path.is_file():
            rel = json.loads(rel_path.read_text(encoding="utf-8"))
            vram_pico = rel.get("pico_vram_gib")
            vram_total = rel.get("gpu_vram_total_gib")
            margem = (
                round(float(vram_total) - float(vram_pico), 3)
                if (vram_total is not None and vram_pico is not None)
                else None
            )
            pct_vram = (
                round(100.0 * float(vram_pico) / float(vram_total), 1)
                if (vram_total and vram_pico is not None)
                else None
            )
            eta = rel.get("eta_estimado_minutos") or {}
            item.update(
                {
                    "ok": True,
                    "status": "OK" if (margem is None or margem >= 1.0) else "APERTADO",
                    "gpu_nome": rel.get("gpu_nome"),
                    "gpu_vram_total_gib": vram_total,
                    "pico_vram_gib": round(float(vram_pico), 3) if vram_pico is not None else None,
                    "margem_vram_gib": margem,
                    "pct_vram": pct_vram,
                    "tokens_uteis_por_segundo": round(float(rel.get("tokens_uteis_por_segundo") or 0.0), 1),
                    "segundos_por_passo": rel.get("segundos_por_passo"),
                    "eta_1_epoca_min": eta.get("1_epoca"),
                    "eta_2_epocas_min": eta.get("2_epocas"),
                    "perplexidade_inicial": rel.get("perplexidade_inicial"),
                }
            )
            print(
                f"[smoke] -> {item['status']} | pico_vram={item['pico_vram_gib']} GiB | "
                f"margem={margem} GiB | tok/s={item['tokens_uteis_por_segundo']} | "
                f"ETA_2ep={item['eta_2_epocas_min']} min",
                flush=True,
            )
        else:
            cauda_log = "\n".join(saida_combinada.strip().splitlines()[-15:])
            item["erro_resumo"] = cauda_log
            print(f"[smoke] -> {item['status']} em {duracao}s", flush=True)

        shutil.rmtree(tmp_dir, ignore_errors=True)
        resultados.append(item)

        if not args.testar_todos and item["ok"] and (
            item.get("margem_vram_gib") is None or item["margem_vram_gib"] >= 1.0
        ):
            print("[smoke] Perfil aprovado com folga (>= 1,0 GiB livre). Encerrando bateria.", flush=True)
            break

    rec = _decidir_recomendacao(resultados)
    relatorio_final = {
        "gerado_em": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "modelo": str(args.modelo),
        "dataset": str(args.dataset),
        "limite_janelas": args.limite_janelas,
        "janelas_treino_totais": janelas_treino,
        "tokens_uteis_treino_epoca": tokens_epoca,
        "resultados": resultados,
        "recomendacao": rec,
    }
    _gravar_json(args.saida_relatorio / "smoke_5060_relatorio.json", relatorio_final)

    tabela = _formatar_tabela_md(resultados)
    md = "\n".join(
        [
            "# Smoke Test TAPT BERT — RTX 5060",
            "",
            f"- Janelas por época: `{janelas_treino:,}` (`{tokens_epoca:,}` tokens úteis/época)",
            f"- Amostra do smoke: `{args.limite_janelas}` janelas (`{args.avaliar_inicio}` lotes de val)",
            "",
            tabela,
            "",
            f"## Recomendação: `{rec['veredito']}`",
            "",
            rec["motivo"],
            "",
        ]
    )
    _gravar_texto(args.saida_relatorio / "smoke_5060_relatorio.md", md)

    print("\n" + tabela)
    print(f"\nRecomendação: {rec['veredito']} — {rec['motivo']}")
    if rec.get("veredito") == "RODAR_NA_5060":
        print(
            "\nComando sugerido para treino completo na RTX 5060:\n"
            f"  BATCH={rec['batch']} ACCUM={rec['accum']} OPTIM={rec['optim']} "
            f"bash {(_AQUI.parent / 'scripts' / 'rodar_tapt_5060.sh')}"
        )
    print(f"\nRelatórios salvos em: {args.saida_relatorio}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
