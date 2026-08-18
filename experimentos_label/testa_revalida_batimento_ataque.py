#!/usr/bin/env python3
"""
Ataca residual MATCH_PARCIAL de batimento_label_revalidado/:
  1) reparse HTML em batimento_label_complemento/ com regex ampliada
  2) rematch com checa_match (limpeza de partes + match bidirecional)
  3) grava em batimento_label_revalidado_ataque/

Uso:
  python testa_revalida_batimento_ataque.py
  python testa_revalida_batimento_ataque.py --limite 50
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
    validar_parser_com_label,
)

BASE = Path("/")
DIR_REVALIDADO = BASE / "batimento_label_revalidado"
DIR_COMPLEMENTO = BASE / "batimento_label_complemento"
DIR_CONTRA = BASE / "batimento_label_contra"
DIR_SAIDA = BASE / "batimento_label_revalidado_ataque"
ARQ_RESUMO = DIR_SAIDA / "_resumo_ataque.json"

EXEMPLOS = [
    "00014815120204036313007ID:_411042988_-_2025-08-04_18:11:23.224_-_Ato_Ordinatório_(Ato_Ordinatório)",
    "50142686320194036183003ID:_410894680_-_2025-08-03_15:13:19.684_-_Ato_Ordinatório_(Ato_Ordinatório)",
    "50045281920234036126014ID:_557637220_-_2025-08-14_19:24:25.727_-_Despacho_(Despacho)",
]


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


def atacar(limite: int | None = None, dir_saida: Path = DIR_SAIDA) -> dict:
    os.makedirs(dir_saida, exist_ok=True)

    stats = Counter()
    por_status = Counter()
    por_transicao = Counter()
    roles_restantes_a = Counter()
    roles_restantes_p = Counter()
    det_restantes = Counter()
    exemplos_out = {}
    erros: list[str] = []

    with os.scandir(DIR_REVALIDADO) as it:
        for entry in it:
            if not entry.name.endswith(".json") or entry.name.startswith("_"):
                continue
            try:
                ant = json.loads(Path(entry.path).read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                stats["erro_leitura"] += 1
                erros.append(f"{entry.name}: {exc}")
                continue

            if ant.get("status_auditoria") != "MATCH_PARCIAL":
                stats["ignorados_nao_parcial"] += 1
                continue

            stem = entry.name[:-5]
            label = ant.get("dados_validacao_pseudo_label") or {}
            dp = label.get("data-polo") or {}
            detalhes_antes = ant.get("detalhes") or {}
            status_antes = classificar_match(detalhes_antes)

            html = _carregar_html(stem)
            fonte = "complemento_reparse"
            if html is not None:
                processo = stem.split("ID")[0]
                try:
                    parsed = parse_pje_generic(html, processo, f"{stem}.txt")
                    meta = parsed.get("metadata") or {}
                except Exception as exc:  # noqa: BLE001 — registrar e seguir
                    stats["erro_parse"] += 1
                    erros.append(f"{entry.name}: parse: {exc}")
                    meta = _metadata_fallback_contra(stem) or ant.get("metadata_parser") or {}
                    fonte = "fallback_apos_erro_parse"
            else:
                stats["sem_html_complemento"] += 1
                meta = _metadata_fallback_contra(stem) or ant.get("metadata_parser") or {}
                fonte = "contra_ou_meta_anterior"

            resultado = validar_parser_com_label(meta, label)
            detalhes = resultado["detalhes"]
            status = classificar_match(detalhes)

            acertos_antes = sum(bool(detalhes_antes.get(k)) for k in (
                "match_polo_ativo", "match_polo_passivo", "match_advogado"
            ))
            acertos = sum(bool(detalhes.get(k)) for k in (
                "match_polo_ativo", "match_polo_passivo", "match_advogado"
            ))

            por_status[status] += 1
            por_transicao[f"{status_antes}->{status}"] += 1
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
                    roles_restantes_a[t] += 1
                for t in _roles(dp.get("polo_passivo")):
                    roles_restantes_p[t] += 1
                det_restantes[(
                    bool(detalhes.get("match_polo_ativo")),
                    bool(detalhes.get("match_polo_passivo")),
                    bool(detalhes.get("match_advogado")),
                )] += 1
            else:
                stats["sem_match"] += 1

            doc = {
                "arquivo_origem": ant.get("arquivo_origem", entry.name),
                "detalhes_antes_revalidado": detalhes_antes,
                "detalhes_antes": detalhes_antes,
                "detalhes": detalhes,
                "status_auditoria_antes": status_antes,
                "status_auditoria": status,
                "schema_polo": ant.get("schema_polo", "dict"),
                "fonte_metadata_parser": fonte,
                "valido": resultado["valido"],
                "dados_validacao_pseudo_label": label,
                "metadata_parser": meta,
                "metadata_parser_anterior": ant.get("metadata_parser"),
            }
            (dir_saida / entry.name).write_text(
                json.dumps(doc, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            stats["processados"] += 1

            if stem in EXEMPLOS:
                exemplos_out[stem] = {
                    "detalhes_antes": detalhes_antes,
                    "detalhes_depois": detalhes,
                    "status_antes": status_antes,
                    "status_depois": status,
                    "meta_antes": ant.get("metadata_parser"),
                    "meta_depois": {
                        k: meta.get(k) for k in ("polo_ativo", "polo_passivo", "advogado")
                    },
                    "roles": {
                        "ativo": _roles(dp.get("polo_ativo")),
                        "passivo": _roles(dp.get("polo_passivo")),
                    },
                }

            if limite is not None and stats["processados"] >= limite:
                break

    resumo = {
        "dir_entrada": str(DIR_REVALIDADO),
        "dir_complemento": str(DIR_COMPLEMENTO),
        "dir_saida": str(dir_saida),
        "filtro": "status_auditoria == MATCH_PARCIAL em batimento_label_revalidado",
        "contadores": dict(stats),
        "status_depois": dict(por_status),
        "transicoes": dict(por_transicao),
        "residual_detalhes": {str(k): v for k, v in det_restantes.items()},
        "residual_roles_ativo": roles_restantes_a.most_common(),
        "residual_roles_passivo": roles_restantes_p.most_common(),
        "exemplos": exemplos_out,
        "erros_amostra": erros[:40],
        "n_erros": len(erros),
    }
    ARQ_RESUMO.write_text(json.dumps(resumo, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return resumo


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limite", type=int, default=None)
    parser.add_argument("--saida", type=Path, default=DIR_SAIDA)
    args = parser.parse_args(argv)

    # smoke rápido nos 3 exemplos antes do full
    print("Smoke exemplos…")
    for stem in EXEMPLOS:
        html = _carregar_html(stem)
        path_ant = DIR_REVALIDADO / f"{stem}.json"
        if not path_ant.is_file() or html is None:
            print("  skip", stem[:50], "html", html is not None, "ant", path_ant.is_file())
            continue
        ant = json.loads(path_ant.read_text())
        meta = parse_pje_generic(html, stem.split("ID")[0], f"{stem}.txt")["metadata"]
        r = validar_parser_com_label(meta, ant["dados_validacao_pseudo_label"])
        print(
            " ",
            stem[:55],
            ant.get("detalhes"),
            "->",
            r["detalhes"],
            classificar_match(r["detalhes"]),
            "| meta",
            {k: meta.get(k) for k in ("polo_ativo", "polo_passivo")},
        )

    resumo = atacar(limite=args.limite, dir_saida=args.saida)
    c = resumo["contadores"]
    print("=" * 56)
    print("ATAQUE residual MATCH_PARCIAL (dict)")
    print("=" * 56)
    print(f"Processados:                {c.get('processados', 0)}")
    print(f"Promovidos MATCH_TOTAL:     {c.get('promovidos_match_total', 0)}")
    print(f"Permaneceram PARCIAL:       {c.get('permaneceram_parcial', 0)}")
    print(f"SEM_MATCH:                  {c.get('sem_match', 0)}")
    print(f"Melhoraram / iguais / pior: {c.get('melhoraram', 0)} / {c.get('iguais', 0)} / {c.get('pioraram', 0)}")
    print(f"Erros parse:                {c.get('erro_parse', 0)}")
    print(f"Sem HTML complemento:       {c.get('sem_html_complemento', 0)}")
    print("Transições:", resumo["transicoes"])
    print("Residual roles ativo:", resumo["residual_roles_ativo"][:12])
    print("Residual roles passivo:", resumo["residual_roles_passivo"][:12])
    print("Residual detalhes:", resumo["residual_detalhes"])
    print("Exemplos:", json.dumps(resumo["exemplos"], ensure_ascii=False, indent=2)[:2500])
    print("Resumo:", ARQ_RESUMO)
    return 0


if __name__ == "__main__":
    sys.exit(main())
