#!/usr/bin/env python3
"""
Ataque/reparse do residual MATCH_PARCIAL com schema list em data-polo.

Espelha testa_revalida_batimento_ataque.py, mas:
  - entrada: batimento_label/ (stems list residual, nunca revalidados na corrida dict)
  - HTML: batimento_label_complemento/
  - saída: batimento_label_revalidado_ataque_list/  (não sobrescreve pastas anteriores)

Default: processa FFT + FTT + TFT (cluster recuperável). TTF/FTF/TFF ficam de fora
(advogado ausente no texto / lixo) — use --todos-list para incluir.

Uso:
  python testa_revalida_batimento_ataque_list.py
  python testa_revalida_batimento_ataque_list.py --limite 50
  python testa_revalida_batimento_ataque_list.py --todos-list
  python testa_revalida_batimento_ataque_list.py --somente-fft-ftt
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter
from pathlib import Path

from valida_parser_documento.checa_label import parse_pje_generic
from valida_parser_documento.checa_match import (
    classificar_match,
    data_polo_tem_schema_dict,
    validar_parser_com_label,
)

BASE = Path("/")
DIR_BATIMENTO = BASE / "batimento_label"
DIR_COMPLEMENTO = BASE / "batimento_label_complemento"
DIR_CONTRA = BASE / "batimento_label_contra"
DIR_REVALIDADO = BASE / "batimento_label_revalidado"
DIR_ATAQUE = BASE / "batimento_label_revalidado_ataque"
DIR_SAIDA = BASE / "batimento_label_revalidado_ataque_list"
ARQ_RESUMO = DIR_SAIDA / "_resumo_ataque_list.json"
ARQ_STEMS_LIST = (
    BASE / "corpus_processado" / "relatorios" / "diagnostico_match_parcial_list_stems.txt"
)

# Cluster A (recuperável via reparse): FFT + FTT + TFT
FILTRO_DEFAULT = {
    (False, False, True),  # FFT
    (False, True, True),   # FTT
    (True, False, True),   # TFT (barato; baixa taxa mas n=806)
}
FILTRO_FFT_FTT = {
    (False, False, True),
    (False, True, True),
}


def _detalhes_tuple(detalhes: dict) -> tuple[bool, bool, bool]:
    return (
        bool(detalhes.get("match_polo_ativo", False)),
        bool(detalhes.get("match_polo_passivo", False)),
        bool(detalhes.get("match_advogado", False)),
    )


def _roles(node):
    if isinstance(node, dict):
        t = node.get("tipo")
        return [t] if t else []
    if isinstance(node, list):
        return [x.get("tipo") for x in node if isinstance(x, dict) and x.get("tipo")]
    return []


def _carregar_html(stem: str) -> str | None:
    for cand in (
        DIR_COMPLEMENTO / f"{stem}.txt",
        DIR_COMPLEMENTO / f"{stem}.html",
    ):
        if cand.is_file():
            return cand.read_text(encoding="utf-8", errors="replace")
    return None


def _metadata_fallback_contra(stem: str) -> dict | None:
    for cand in (DIR_CONTRA / f"{stem}.txt", DIR_CONTRA / f"{stem}.json"):
        if not cand.is_file():
            continue
        try:
            dados = json.loads(cand.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        meta = dados.get("metadata")
        return meta if isinstance(meta, dict) else None
    return None


def _stems_match_total_previos() -> set[str]:
    """Stems já promovidos a MATCH_TOTAL nas pastas revalidadas (excluir)."""
    out: set[str] = set()
    for d in (DIR_REVALIDADO, DIR_ATAQUE):
        if not d.is_dir():
            continue
        with os.scandir(d) as it:
            for entry in it:
                if not entry.name.endswith(".json") or entry.name.startswith("_"):
                    continue
                try:
                    j = json.loads(Path(entry.path).read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError):
                    continue
                st = j.get("status_auditoria") or classificar_match(j.get("detalhes") or {})
                if st == "MATCH_TOTAL":
                    out.add(entry.name[:-5])
    return out


def _carregar_stems_list() -> list[str]:
    if ARQ_STEMS_LIST.is_file():
        stems = [ln.strip() for ln in ARQ_STEMS_LIST.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if stems:
            return stems
    # fallback: varrer batimento e filtrar não-dict
    promovidos = _stems_match_total_previos()
    stems = []
    with os.scandir(DIR_BATIMENTO) as it:
        for entry in it:
            if not entry.name.endswith(".json") or entry.name.startswith("_"):
                continue
            stem = entry.name[:-5]
            if stem in promovidos:
                continue
            try:
                bat = json.loads(Path(entry.path).read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            label = bat.get("dados_validacao_pseudo_label") or {}
            if data_polo_tem_schema_dict(label):
                continue
            stems.append(stem)
    return stems


def atacar_list(
    limite: int | None = None,
    dir_saida: Path = DIR_SAIDA,
    filtro_detalhes: set[tuple[bool, bool, bool]] | None = FILTRO_DEFAULT,
    todos_list: bool = False,
) -> dict:
    os.makedirs(dir_saida, exist_ok=True)

    stats: Counter = Counter()
    por_status: Counter = Counter()
    por_transicao: Counter = Counter()
    det_antes: Counter = Counter()
    det_depois: Counter = Counter()
    det_restantes: Counter = Counter()
    roles_restantes_a: Counter = Counter()
    roles_restantes_p: Counter = Counter()
    fora_filtro: Counter = Counter()
    erros: list[str] = []

    stems = _carregar_stems_list()
    stats["stems_list_universo"] = len(stems)

    for stem in stems:
        path_bat = DIR_BATIMENTO / f"{stem}.json"
        if not path_bat.is_file():
            stats["erro_sem_batimento"] += 1
            erros.append(f"{stem}: sem batimento_label")
            continue
        try:
            bat = json.loads(path_bat.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            stats["erro_leitura"] += 1
            erros.append(f"{stem}: {exc}")
            continue

        label = bat.get("dados_validacao_pseudo_label") or {}
        if data_polo_tem_schema_dict(label):
            stats["ignorados_schema_dict"] += 1
            continue

        detalhes_antes = bat.get("detalhes") or {}
        tup_antes = _detalhes_tuple(detalhes_antes)

        if not todos_list and filtro_detalhes is not None and tup_antes not in filtro_detalhes:
            fora_filtro[str(tup_antes)] += 1
            stats["ignorados_fora_filtro"] += 1
            continue

        det_antes[str(tup_antes)] += 1
        dp = label.get("data-polo") or {}
        status_antes = classificar_match(detalhes_antes)

        html = _carregar_html(stem)
        fonte = "complemento_reparse"
        if html is not None:
            processo = stem.split("ID")[0]
            try:
                parsed = parse_pje_generic(html, processo, f"{stem}.txt")
                meta = parsed.get("metadata") or {}
            except Exception as exc:  # noqa: BLE001
                stats["erro_parse"] += 1
                erros.append(f"{stem}: parse: {exc}")
                meta = _metadata_fallback_contra(stem) or {}
                fonte = "fallback_apos_erro_parse"
        else:
            stats["sem_html_complemento"] += 1
            meta = _metadata_fallback_contra(stem) or {}
            fonte = "contra_fallback"

        resultado = validar_parser_com_label(meta, label)
        detalhes = resultado["detalhes"]
        tup_depois = _detalhes_tuple(detalhes)
        status = classificar_match(detalhes)

        acertos_antes = sum(tup_antes)
        acertos = sum(tup_depois)
        por_status[status] += 1
        por_transicao[f"{status_antes}->{status}"] += 1
        det_depois[str(tup_depois)] += 1

        if acertos > acertos_antes:
            stats["melhoraram"] += 1
        elif acertos < acertos_antes:
            stats["pioraram"] += 1
        else:
            stats["iguais"] += 1

        if status == "MATCH_TOTAL":
            stats["promovidos_match_total"] += 1
        elif status == "MATCH_PARCIAL":
            stats["permaneceram_parcial"] += 1
            for t in _roles(dp.get("polo_ativo")):
                if t:
                    roles_restantes_a[t] += 1
            for t in _roles(dp.get("polo_passivo")):
                if t:
                    roles_restantes_p[t] += 1
            det_restantes[str(tup_depois)] += 1
        else:
            stats["sem_match"] += 1

        doc = {
            "arquivo_origem": bat.get("arquivo_origem", f"{stem}.json"),
            "detalhes_antes": {
                "match_polo_ativo": tup_antes[0],
                "match_polo_passivo": tup_antes[1],
                "match_advogado": tup_antes[2],
            },
            "detalhes": detalhes,
            "status_auditoria_antes": status_antes,
            "status_auditoria": status,
            "schema_polo": "list",
            "fonte_metadata_parser": fonte,
            "valido": resultado["valido"],
            "dados_validacao_pseudo_label": label,
            "metadata_parser": meta,
            "corrida": "ataque_list",
        }
        (dir_saida / f"{stem}.json").write_text(
            json.dumps(doc, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        stats["processados"] += 1

        if limite is not None and stats["processados"] >= limite:
            break

        if stats["processados"] % 1000 == 0 and stats["processados"]:
            print(
                f"  … {stats['processados']} processados | "
                f"TOTAL={stats['promovidos_match_total']} "
                f"PARCIAL={stats['permaneceram_parcial']} "
                f"SEM={stats['sem_match']}",
                flush=True,
            )

    filtro_desc = "todos_list" if todos_list else sorted(str(t) for t in (filtro_detalhes or []))
    resumo = {
        "dir_batimento": str(DIR_BATIMENTO),
        "dir_complemento": str(DIR_COMPLEMENTO),
        "dir_contra": str(DIR_CONTRA),
        "dir_saida": str(dir_saida),
        "filtro": filtro_desc,
        "filtro_nota": (
            "Default = FFT+FTT+TFT (cluster recuperável via reparse). "
            "De fora: TTF (adv ausente no texto), FTF/TFF (lixo/incompleto)."
            if not todos_list
            else "Todos os stems list residual."
        ),
        "fora_filtro_por_detalhes": dict(fora_filtro),
        "n_fora_filtro": int(stats.get("ignorados_fora_filtro", 0)),
        "contadores": dict(stats),
        "status_depois": dict(por_status),
        "transicoes": dict(por_transicao),
        "detalhes_antes": dict(det_antes),
        "detalhes_depois": dict(det_depois),
        "residual_detalhes": dict(det_restantes),
        "residual_roles_ativo": roles_restantes_a.most_common(20),
        "residual_roles_passivo": roles_restantes_p.most_common(20),
        "erros_amostra": erros[:40],
        "n_erros": len(erros),
    }

    # placar global acumulado (26510)
    n_total_prev = 13849  # revalidado dict + ataque
    n_parcial_ataque_dict = 33
    promovidos_list = int(stats.get("promovidos_match_total", 0))
    processados = int(stats.get("processados", 0))
    ainda_parcial_nesta_corrida = processados - promovidos_list - int(stats.get("sem_match", 0))
    list_fora = int(stats.get("ignorados_fora_filtro", 0))
    resumo["placar_global_26510"] = {
        "batimento_original": 26510,
        "match_total_antes_desta_corrida": n_total_prev,
        "promovidos_nesta_corrida_list": promovidos_list,
        "match_total_acumulado_estimado": n_total_prev + promovidos_list,
        "ainda_parcial_estimado": (
            n_parcial_ataque_dict
            + ainda_parcial_nesta_corrida
            + list_fora
            + int(stats.get("sem_match", 0))
        ),
        "componentes_ainda_parcial": {
            "ataque_dict_residual_33": n_parcial_ataque_dict,
            "processados_list_ainda_parcial": ainda_parcial_nesta_corrida,
            "list_fora_filtro_nao_processados": list_fora,
            "sem_match_nesta_corrida": int(stats.get("sem_match", 0)),
        },
        "nota": (
            "TOTAL acumulado = 13849 (dict/ataque prévio) + promovidos desta corrida. "
            "Ainda parcial ≈ 33 estruturais + list fora do filtro + residual desta corrida."
        ),
    }

    arq = dir_saida / "_resumo_ataque_list.json"
    arq.write_text(json.dumps(resumo, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return resumo


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limite", type=int, default=None)
    parser.add_argument("--saida", type=Path, default=DIR_SAIDA)
    parser.add_argument(
        "--todos-list",
        action="store_true",
        help="Processa todos os 12628 list (inclui TTF/FTF/TFF)",
    )
    parser.add_argument(
        "--somente-fft-ftt",
        action="store_true",
        help="Só FFT+FTT (exclui TFT)",
    )
    args = parser.parse_args(argv)

    if args.todos_list:
        filtro = None
        todos = True
    elif args.somente_fft_ftt:
        filtro = FILTRO_FFT_FTT
        todos = False
    else:
        filtro = FILTRO_DEFAULT
        todos = False

    print("Ataque list: reparse complemento + rematch…", flush=True)
    print(f"  filtro={'todos' if todos else sorted(str(t) for t in filtro)}", flush=True)
    print(f"  saida={args.saida}", flush=True)

    resumo = atacar_list(
        limite=args.limite,
        dir_saida=args.saida,
        filtro_detalhes=filtro,
        todos_list=todos,
    )
    c = resumo["contadores"]
    print("=" * 56)
    print("ATAQUE residual MATCH_PARCIAL (schema list)")
    print("=" * 56)
    print(f"Universo list stems:        {c.get('stems_list_universo', 0)}")
    print(f"Fora do filtro:             {resumo.get('n_fora_filtro', 0)}  {resumo.get('fora_filtro_por_detalhes')}")
    print(f"Processados:                {c.get('processados', 0)}")
    print(f"Promovidos MATCH_TOTAL:     {c.get('promovidos_match_total', 0)}")
    print(f"Permaneceram PARCIAL:       {c.get('permaneceram_parcial', 0)}")
    print(f"SEM_MATCH:                  {c.get('sem_match', 0)}")
    print(f"Melhoraram / iguais / pior: {c.get('melhoraram', 0)} / {c.get('iguais', 0)} / {c.get('pioraram', 0)}")
    print(f"Erros parse:                {c.get('erro_parse', 0)}")
    print(f"Sem HTML complemento:       {c.get('sem_html_complemento', 0)}")
    print("Transições:", resumo["transicoes"])
    print("Detalhes antes:", resumo["detalhes_antes"])
    print("Detalhes depois:", resumo["detalhes_depois"])
    print("Residual detalhes:", resumo["residual_detalhes"])
    print("Placar global:", json.dumps(resumo["placar_global_26510"], ensure_ascii=False, indent=2))
    print("Resumo:", args.saida / "_resumo_ataque_list.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
