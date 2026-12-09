#!/usr/bin/env python3
"""
Revalida subset de batimento_label com schema dict em data-polo.polo_*.

Usa metadata já parseada em batimento_label_contra/ (não regenera descoberta/
pseudo_label/batimento_label). Escreve em batimento_label_revalidado/.

Uso:
  python testa_revalida_batimento_dict.py
  python testa_revalida_batimento_dict.py --limite 100
  python testa_revalida_batimento_dict.py --somente-fft   # só (F,F,T) original
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter
from pathlib import Path

from valida_parser_documento.checa_match import (
    classificar_match,
    data_polo_tem_schema_dict,
    validar_parser_com_label,
)

BASE = Path("/")
DIR_BATIMENTO = BASE / "batimento_label"
DIR_CONTRA = BASE / "batimento_label_contra"
DIR_SAIDA = BASE / "batimento_label_revalidado"
ARQ_RESUMO = DIR_SAIDA / "_resumo_revalidacao.json"


def _detalhes_tuple(detalhes: dict) -> tuple:
    return (
        bool(detalhes.get("match_polo_ativo", False)),
        bool(detalhes.get("match_polo_passivo", False)),
        bool(detalhes.get("match_advogado", False)),
    )


def _carregar_metadata_contra(stem: str) -> dict | None:
    """Metadata do parser em batimento_label_contra/{stem}.txt (JSON)."""
    caminho = DIR_CONTRA / f"{stem}.txt"
    if not caminho.is_file():
        # fallback: mesmo stem com .json
        caminho = DIR_CONTRA / f"{stem}.json"
    if not caminho.is_file():
        return None
    try:
        dados = json.loads(caminho.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    meta = dados.get("metadata")
    return meta if isinstance(meta, dict) else None


def revalidar(
    limite: int | None = None,
    somente_fft: bool = False,
    dir_saida: Path = DIR_SAIDA,
) -> dict:
    os.makedirs(dir_saida, exist_ok=True)

    stats = Counter()
    por_status_antes = Counter()
    por_status_depois = Counter()
    por_transicao = Counter()
    erros: list[str] = []
    exemplo_certidao = None

    stem_exemplo = (
        "00000016720234036334000ID:_415566514_-_2025-08-29_18:42:24.479_-_Certidão_(Certidão)"
    )

    with os.scandir(DIR_BATIMENTO) as it:
        for entry in it:
            if not entry.name.endswith(".json") or not entry.is_file():
                continue
            if entry.name.startswith("_"):
                continue

            stats["varridos"] += 1
            stem = entry.name[:-5]

            try:
                bat = json.loads(Path(entry.path).read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                stats["erro_leitura_batimento"] += 1
                erros.append(f"{entry.name}: leitura batimento: {exc}")
                continue

            label = bat.get("dados_validacao_pseudo_label") or {}
            if not data_polo_tem_schema_dict(label):
                stats["ignorados_nao_dict"] += 1
                continue

            detalhes_antes = bat.get("detalhes") or {}
            tup_antes = _detalhes_tuple(detalhes_antes)

            if somente_fft and tup_antes != (False, False, True):
                stats["ignorados_filtro_fft"] += 1
                continue

            meta = _carregar_metadata_contra(stem)
            if meta is None:
                stats["erro_sem_contra"] += 1
                erros.append(f"{entry.name}: sem metadata em contra")
                continue

            resultado = validar_parser_com_label(meta, label)
            detalhes_depois = resultado["detalhes"]
            tup_depois = _detalhes_tuple(detalhes_depois)

            status_antes = classificar_match(detalhes_antes)
            status_depois = classificar_match(detalhes_depois)
            por_status_antes[status_antes] += 1
            por_status_depois[status_depois] += 1
            por_transicao[f"{status_antes}->{status_depois}"] += 1

            acertos_antes = sum(tup_antes)
            acertos_depois = sum(tup_depois)
            if acertos_depois > acertos_antes:
                stats["melhoraram"] += 1
            elif acertos_depois < acertos_antes:
                stats["pioraram"] += 1
            else:
                stats["iguais"] += 1

            if status_depois == "MATCH_TOTAL":
                stats["promovidos_match_total"] += 1
            elif status_depois == "MATCH_PARCIAL":
                stats["permaneceram_parcial"] += 1
            else:
                stats["sem_match"] += 1

            if tup_antes == (False, False, True) and tup_depois[0] and tup_depois[1]:
                stats["fft_recuperou_polos"] += 1

            doc = {
                "arquivo_origem": bat.get("arquivo_origem", entry.name),
                "detalhes_antes": detalhes_antes,
                "detalhes": detalhes_depois,
                "status_auditoria_antes": bat.get("status_auditoria", status_antes),
                "status_auditoria": status_depois,
                "schema_polo": "dict",
                "fonte_metadata_parser": "batimento_label_contra",
                "valido": resultado["valido"],
                "dados_validacao_pseudo_label": label,
                "metadata_parser": meta,
            }

            saida = dir_saida / entry.name
            saida.write_text(
                json.dumps(doc, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            stats["processados"] += 1

            if stem == stem_exemplo:
                exemplo_certidao = {
                    "stem": stem,
                    "detalhes_antes": detalhes_antes,
                    "detalhes_depois": detalhes_depois,
                    "status_antes": status_antes,
                    "status_depois": status_depois,
                    "arquivo_saida": str(saida),
                }

            if limite is not None and stats["processados"] >= limite:
                break

    resumo = {
        "dir_batimento": str(DIR_BATIMENTO),
        "dir_contra": str(DIR_CONTRA),
        "dir_saida": str(dir_saida),
        "filtro": "data-polo.polo_* schema dict"
        + (" + detalhes (F,F,T)" if somente_fft else ""),
        "contadores": dict(stats),
        "status_antes": dict(por_status_antes),
        "status_depois": dict(por_status_depois),
        "transicoes": dict(por_transicao),
        "exemplo_certidao": exemplo_certidao,
        "erros_amostra": erros[:50],
        "n_erros": len(erros),
    }

    ARQ_RESUMO.write_text(
        json.dumps(resumo, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return resumo


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--limite",
        type=int,
        default=None,
        help="Processa no máximo N itens do subset dict (smoke test).",
    )
    parser.add_argument(
        "--somente-fft",
        action="store_true",
        help="Restringe a detalhes originais (F,F,T).",
    )
    parser.add_argument(
        "--saida",
        type=Path,
        default=DIR_SAIDA,
        help="Pasta de saída (default: batimento_label_revalidado).",
    )
    args = parser.parse_args(argv)

    resumo = revalidar(
        limite=args.limite,
        somente_fft=args.somente_fft,
        dir_saida=args.saida,
    )

    c = resumo["contadores"]
    print("=" * 56)
    print("REVALIDAÇÃO batimento (schema dict)")
    print("=" * 56)
    print(f"Varridos batimento_label:     {c.get('varridos', 0)}")
    print(f"Ignorados (não dict):         {c.get('ignorados_nao_dict', 0)}")
    print(f"Processados (escritos):       {c.get('processados', 0)}")
    print(f"Promovidos MATCH_TOTAL:       {c.get('promovidos_match_total', 0)}")
    print(f"Permaneceram MATCH_PARCIAL:   {c.get('permaneceram_parcial', 0)}")
    print(f"SEM_MATCH:                    {c.get('sem_match', 0)}")
    print(f"Melhoraram (#acertos):        {c.get('melhoraram', 0)}")
    print(f"Iguais:                       {c.get('iguais', 0)}")
    print(f"Pioraram:                     {c.get('pioraram', 0)}")
    print(f"(F,F,T) recuperou polos:      {c.get('fft_recuperou_polos', 0)}")
    print(f"Erros sem contra:             {c.get('erro_sem_contra', 0)}")
    print(f"Saída: {resumo['dir_saida']}")
    print(f"Resumo: {ARQ_RESUMO}")
    print("Transições:", resumo["transicoes"])
    ex = resumo.get("exemplo_certidao")
    if ex:
        print("Exemplo Certidão:", ex)
    else:
        print("Exemplo Certidão: não encontrado no subset filtrado desta execução")
    return 0


if __name__ == "__main__":
    sys.exit(main())
