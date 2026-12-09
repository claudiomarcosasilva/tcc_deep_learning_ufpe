#!/usr/bin/env python3
"""Audita rótulos gerados pela API e propaga labels para documentos para treino (STJ IRIS).

Lê:
  - `templates_labels.json` (e/ou `labels_stream.jsonl`) gerado por `criar_label_corpo.py`
  - `mapa_documento_para_md5.jsonl` gerado por `prepara_template_classificador.py`
  - `catalogo_templates.jsonl` (opcional, para estatísticas por template)

Emite em `<saida-dir>/`:
  - `documentos_rotulados.jsonl`: pronto para split sem vazamento por `md5` e `processo_id`
  - `auditoria_rotulos.json`: cobertura, distribuição de classes, classes raras e
    matriz `tipo_documento_pje -> top 5 labels LLM`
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
import json
import os
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_AQUI = Path(__file__).resolve().parent
_BASE_COMUM = _AQUI.parent.parent / "base_comum"
if str(_BASE_COMUM) not in sys.path:
    sys.path.insert(1, str(_BASE_COMUM))

try:
    from protocolo import REPO  # noqa: E402
except Exception:
    REPO = Path(os.environ.get("TCC_REPO") or Path(__file__).resolve().parents[3])

DEFAULT_CLASSIFICACAO_DIR = adiado(lambda: deposito('m5_classificacao', 'preparacao'))
_RE_PROCESSO_ID = re.compile(r"^(\d{20})")


def normalizar_nome_massa(massa: str) -> str:
    return massa if massa.startswith("template_") else f"template_{massa}"


def atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, path)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


def extrair_processo_id(nome_do_arquivo: str) -> str:
    m = _RE_PROCESSO_ID.match(nome_do_arquivo)
    if m:
        return m.group(1)
    return nome_do_arquivo.split("ID:", 1)[0][:20]


def carregar_labels(labels_path: Path) -> dict[str, str]:
    if not labels_path.is_file():
        raise SystemExit(f"Arquivo de rótulos não encontrado: {labels_path}")
    labels: dict[str, str] = {}
    if labels_path.suffix.lower() == ".jsonl":
        with labels_path.open("r", encoding="utf-8") as fh:
            for ln in fh:
                s = ln.strip()
                if not s:
                    continue
                obj = json.loads(s)
                k, v = obj.get("md5"), obj.get("label")
                if isinstance(k, str) and isinstance(v, str) and v.strip():
                    labels[k] = v.strip()
    else:
        raw = json.loads(labels_path.read_text(encoding="utf-8"))
        for k, v in raw.items():
            if isinstance(k, str) and isinstance(v, str) and v.strip():
                labels[k] = v.strip()

    stream_irmao = labels_path.with_name("labels_stream.jsonl")
    if stream_irmao.is_file() and stream_irmao != labels_path:
        with stream_irmao.open("r", encoding="utf-8") as fh:
            for ln in fh:
                s = ln.strip()
                if not s:
                    continue
                try:
                    obj = json.loads(s)
                except json.JSONDecodeError:
                    continue
                k, v = obj.get("md5"), obj.get("label")
                if isinstance(k, str) and isinstance(v, str) and v.strip():
                    labels[k] = v.strip()
    return labels


def carregar_aliases(aliases_path: Path | None) -> dict[str, str]:
    if aliases_path is None:
        return {}
    if not aliases_path.is_file():
        raise SystemExit(f"Arquivo de aliases não encontrado: {aliases_path}")
    raw = json.loads(aliases_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise SystemExit("--aliases-json deve ser um objeto {label_antigo: label_canonico}.")
    return {str(k).strip(): str(v).strip() for k, v in raw.items() if str(v).strip()}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Audita e propaga rótulos de templates para documentos do corpus."
    )
    parser.add_argument("--classificacao-dir", type=Path, default=DEFAULT_CLASSIFICACAO_DIR)
    parser.add_argument("--massa", default="250000")
    parser.add_argument("--versao", choices=("agressivo", "base"), default="agressivo")
    parser.add_argument("--labels", type=Path, default=None)
    parser.add_argument("--mapa-docs", type=Path, default=None)
    parser.add_argument("--catalogo", type=Path, default=None)
    parser.add_argument("--saida-dir", type=Path, default=None)
    parser.add_argument("--aliases-json", type=Path, default=None)
    parser.add_argument("--min-docs-classe", type=int, default=20)
    parser.add_argument(
        "--agrupar-raras-como",
        default=None,
        help="Se informado (ex: 'outros'), substitui labels com < --min-docs-classe por este nome.",
    )
    parser.add_argument(
        "--incluir-invalidos",
        action="store_true",
        help="Por padrão exclui 'template_invalido' de documentos_rotulados.jsonl; esta flag mantém.",
    )
    parser.add_argument("--limit-docs", type=int, default=0, help="Opcional: limita docs lidos.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    base_versao = args.classificacao_dir / normalizar_nome_massa(args.massa) / args.versao

    labels_path = args.labels or (base_versao / "rotulos" / "templates_labels.json")
    mapa_path = args.mapa_docs or (base_versao / "mapa_documento_para_md5.jsonl")
    catalogo_path = args.catalogo or (base_versao / "catalogo_templates.jsonl")
    saida_dir = args.saida_dir or (base_versao / "rotulos")

    for proibido in ("dados_experimentos", "/datasets", "/volume/sdb2"):
        if proibido in str(saida_dir.resolve()):
            raise SystemExit(f"Destino proibido: {saida_dir}")

    if not mapa_path.is_file():
        raise SystemExit(f"Mapa de documentos não encontrado: {mapa_path}")

    labels_raw = carregar_labels(labels_path)
    aliases = carregar_aliases(args.aliases_json)
    labels_norm = {md5: aliases.get(lbl, lbl) for md5, lbl in labels_raw.items()}

    # Passo 1: ler mapa_documento_para_md5 e contar frequência de labels em documentos
    docs_registros: list[dict[str, Any]] = []
    docs_total = 0
    docs_sem_md5 = 0
    docs_sem_label = 0
    contagem_label_docs: Counter[str] = Counter()
    contagem_label_tpls: Counter[str] = Counter()
    matriz_tipo_pje: dict[str, Counter[str]] = defaultdict(Counter)
    md5s_vistos_nos_docs: set[str] = set()

    with mapa_path.open("r", encoding="utf-8") as fh:
        for ln in fh:
            s = ln.strip()
            if not s:
                continue
            docs_total += 1
            reg = json.loads(s)
            md5 = reg.get("md5")
            if not md5:
                docs_sem_md5 += 1
            else:
                lbl = labels_norm.get(md5)
                if lbl is None:
                    docs_sem_label += 1
                else:
                    md5s_vistos_nos_docs.add(md5)
                    contagem_label_docs[lbl] += 1
                    tipo_pje = str(reg.get("tipo_documento") or "__sem_classe")
                    matriz_tipo_pje[tipo_pje][lbl] += 1
                    docs_registros.append(
                        {
                            "nome_do_arquivo": reg["nome_do_arquivo"],
                            "processo_id": extrair_processo_id(reg["nome_do_arquivo"]),
                            "tipo_documento_pje": tipo_pje,
                            "md5": md5,
                            "label": lbl,
                            "label_bruto": labels_raw.get(md5, lbl),
                        }
                    )
            if args.limit_docs > 0 and docs_total >= args.limit_docs:
                break

    for md5, lbl in labels_norm.items():
        contagem_label_tpls[lbl] += 1

    classes_raras = {
        lbl: cnt
        for lbl, cnt in contagem_label_docs.items()
        if lbl != "template_invalido" and cnt < args.min_docs_classe
    }

    excluir_invalidos = not args.incluir_invalidos
    saida_dir.mkdir(parents=True, exist_ok=True)
    out_jsonl = saida_dir / "documentos_rotulados.jsonl"
    tmp_jsonl = out_jsonl.with_name(f".{out_jsonl.name}.{os.getpid()}.tmp")

    docs_gravados = 0
    docs_invalidos = 0
    docs_elegiveis_treino = 0
    contagem_final_docs: Counter[str] = Counter()

    try:
        with tmp_jsonl.open("w", encoding="utf-8") as out_fh:
            for item in docs_registros:
                lbl_atual = item["label"]
                eh_invalido = lbl_atual == "template_invalido"
                if eh_invalido:
                    docs_invalidos += 1
                    if excluir_invalidos:
                        continue
                elif args.agrupar_raras_como and lbl_atual in classes_raras:
                    lbl_atual = args.agrupar_raras_como

                eh_elegivel = (not eh_invalido) and (
                    contagem_label_docs[item["label"]] >= args.min_docs_classe
                    or bool(args.agrupar_raras_como)
                )
                if eh_elegivel:
                    docs_elegiveis_treino += 1

                saida_item = {
                    "nome_do_arquivo": item["nome_do_arquivo"],
                    "processo_id": item["processo_id"],
                    "tipo_documento_pje": item["tipo_documento_pje"],
                    "md5": item["md5"],
                    "label": lbl_atual,
                    "label_bruto": item["label_bruto"],
                    "elegivel_treino": eh_elegivel,
                }
                out_fh.write(json.dumps(saida_item, ensure_ascii=False) + "\n")
                docs_gravados += 1
                contagem_final_docs[lbl_atual] += 1
        os.replace(tmp_jsonl, out_jsonl)
    except Exception:
        tmp_jsonl.unlink(missing_ok=True)
        raise

    total_tpls_catalogo = 0
    if catalogo_path.is_file():
        with catalogo_path.open("r", encoding="utf-8") as cfh:
            total_tpls_catalogo = sum(1 for ln in cfh if ln.strip())

    matriz_resumida = {
        tipo_pje: {
            "total_docs_rotulados": sum(cnt.values()),
            "top_5_labels": cnt.most_common(5),
        }
        for tipo_pje, cnt in sorted(
            matriz_tipo_pje.items(), key=lambda kv: -sum(kv[1].values())
        )[:40]
    }

    docs_rotulados_brutos = len(docs_registros)
    auditoria = {
        "criado_em": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "labels_origem": str(labels_path),
        "mapa_docs_origem": str(mapa_path),
        "aliases_aplicados": len(aliases),
        "excluir_invalidos": excluir_invalidos,
        "min_docs_classe": args.min_docs_classe,
        "agrupar_raras_como": args.agrupar_raras_como,
        "cobertura_templates": {
            "templates_rotulados": len(labels_norm),
            "templates_catalogo": total_tpls_catalogo or None,
            "templates_presentes_nos_docs_lidos": len(md5s_vistos_nos_docs),
            "cobertura_catalogo_pct": round(
                (len(labels_norm) / total_tpls_catalogo) * 100.0, 2
            )
            if total_tpls_catalogo
            else None,
        },
        "cobertura_documentos": {
            "docs_lidos": docs_total,
            "docs_sem_md5": docs_sem_md5,
            "docs_sem_label": docs_sem_label,
            "docs_com_label": docs_rotulados_brutos,
            "cobertura_docs_pct": round((docs_rotulados_brutos / max(1, docs_total)) * 100.0, 2),
            "docs_template_invalido": docs_invalidos,
            "docs_gravados_jsonl": docs_gravados,
            "docs_elegiveis_treino": docs_elegiveis_treino,
        },
        "taxonomia": {
            "labels_unicos_brutos": len(set(labels_raw.values())),
            "labels_unicos_pos_alias": len(contagem_label_docs),
            "labels_unicos_finais": len(contagem_final_docs),
            "templates_invalidos": contagem_label_tpls.get("template_invalido", 0),
            "classes_abaixo_min_docs": len(classes_raras),
            "top_100_labels_por_docs": contagem_final_docs.most_common(100),
            "top_100_labels_por_templates": contagem_label_tpls.most_common(100),
        },
        "matriz_tipo_pje_para_top5_labels": matriz_resumida,
    }
    atomic_write_json(saida_dir / "auditoria_rotulos.json", auditoria)
    print(
        f"[auditoria] docs_lidos={docs_total:,} | com_label={docs_rotulados_brutos:,} "
        f"({auditoria['cobertura_documentos']['cobertura_docs_pct']}%) | "
        f"elegiveis_treino={docs_elegiveis_treino:,} | labels_finais={len(contagem_final_docs)} -> {out_jsonl}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
