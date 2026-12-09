#!/usr/bin/env python3
"""Gera splits estratificados por `processo_id` (treino/val/teste, zero leakage).

Consome `documentos_rotulados.jsonl` e `classes_canonicas_57.json` (taxonomia_v1),
particiona todos os documentos válidos garantindo que nenhum `processo_id` apareça em
mais de um split, e grava:
  - Listas de `processo_id` (`processos_treino.txt`, `processos_val.txt`,
    `processos_teste.txt`, `processos_val_teste.txt`) para exclusão no TAPT MLM;
  - Mapeamentos `label2id_60.json` e `label2id_57.json`;
  - Arquivos `treino_{60,57}.jsonl`, `val_{60,57}.jsonl`, `teste_{60,57}.jsonl`;
  - Relatório `resumo_splits.json` com contagens, checagem de leakage e taxa de
    templates (`md5`) inéditos em validação e teste.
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
import math
import os
import random
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_WS_ROOT = Path(os.environ.get("TCC_REPO") or Path(__file__).resolve().parents[2])
DEFAULT_BASE_TAXONOMIA = (
    adiado(lambda: deposito('m5_classificacao', 'preparacao', 'template_250000', 'agressivo', 'taxonomia_v1'))
)
DEFAULT_DOCS_ROTULADOS = (
    DEFAULT_BASE_TAXONOMIA / "reclassificacao_cauda" / "documentos_rotulados.jsonl"
)
DEFAULT_CLASSES_57 = DEFAULT_BASE_TAXONOMIA / "classes_canonicas_57.json"
DEFAULT_SAIDA_DIR = DEFAULT_BASE_TAXONOMIA / "splits"

BUCKETS_OUTROS_60: tuple[str, ...] = (
    "despacho_outros",
    "certidao_outros",
    "decisao_outros",
)
SPLITS: tuple[str, ...] = ("treino", "val", "teste")
CAMINHOS_PROIBIDOS: tuple[str, ...] = ("dados_experimentos", "/datasets", "/volume/sdb2")


def validar_destino_seguro(saida_dir: Path) -> None:
    resolvido = str(saida_dir.resolve())
    for proibido in CAMINHOS_PROIBIDOS:
        if proibido in resolvido:
            raise SystemExit(f"Destino proibido para gravação: {saida_dir}")


def gravar_texto_atomico(caminho: Path, linhas: list[str]) -> None:
    caminho.parent.mkdir(parents=True, exist_ok=True)
    tmp = caminho.with_name(f".{caminho.name}.{os.getpid()}.tmp")
    try:
        with tmp.open("w", encoding="utf-8") as fh:
            for linha in linhas:
                fh.write(f"{linha}\n")
        os.replace(tmp, caminho)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


def gravar_json_atomico(caminho: Path, payload: Any) -> None:
    caminho.parent.mkdir(parents=True, exist_ok=True)
    tmp = caminho.with_name(f".{caminho.name}.{os.getpid()}.tmp")
    try:
        tmp.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        os.replace(tmp, caminho)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


def carregar_classes_57(caminho: Path) -> list[str]:
    if not caminho.is_file():
        raise SystemExit(f"Arquivo de 57 classes não encontrado: {caminho}")
    bruto = json.loads(caminho.read_text(encoding="utf-8"))
    if isinstance(bruto, dict) and "classes" in bruto:
        itens = bruto["classes"]
    elif isinstance(bruto, list):
        itens = bruto
    else:
        raise SystemExit(f"Formato inesperado em {caminho}")

    classes: list[str] = []
    for item in itens:
        if isinstance(item, dict):
            cls = str(item.get("etiqueta_canonica") or "").strip()
        else:
            cls = str(item).strip()
        if cls:
            classes.append(cls)
    unicas = sorted(set(classes))
    if len(unicas) != 57:
        raise SystemExit(f"Esperadas 57 classes canônicas, encontradas {len(unicas)} em {caminho}")
    return unicas


def construir_mapeamento_labels(classes: list[str]) -> dict[str, Any]:
    ordenadas = sorted(set(classes))
    label2id = {lbl: idx for idx, lbl in enumerate(ordenadas)}
    id2label = {str(idx): lbl for idx, lbl in enumerate(ordenadas)}
    return {
        "num_labels": len(ordenadas),
        "label2id": label2id,
        "id2label": id2label,
    }


def alocar_processos_estratificado(
    docs_por_proc: dict[str, list[dict[str, Any]]],
    classes_60_set: set[str],
    ratios: dict[str, float],
    seed: int,
) -> dict[str, str]:
    total_docs_cls: Counter[str] = Counter()
    total_docs_all = 0
    proc_cnt_60: dict[str, Counter[str]] = {}

    for pid, docs in docs_por_proc.items():
        total_docs_all += len(docs)
        cnt = Counter(d["label"] for d in docs if d["label"] in classes_60_set)
        proc_cnt_60[pid] = cnt
        total_docs_cls.update(cnt)

    pids = sorted(docs_por_proc.keys())
    rng = random.Random(seed)
    rng.shuffle(pids)

    sentinela = total_docs_all + 1

    def chave_ordenacao(pid: str) -> tuple[int, int]:
        cnt = proc_cnt_60[pid]
        min_freq = min((total_docs_cls[c] for c in cnt), default=sentinela)
        return (min_freq, -len(docs_por_proc[pid]))

    pids.sort(key=chave_ordenacao)

    target_total = {s: ratios[s] * total_docs_all for s in SPLITS}
    target_doc = {
        s: {c: ratios[s] * total_docs_cls[c] for c in classes_60_set}
        for s in SPLITS
    }
    cur_total = {s: 0 for s in SPLITS}
    cur_doc = {s: Counter() for s in SPLITS}
    split_por_proc: dict[str, str] = {}

    for pid in pids:
        cnt = proc_cnt_60[pid]
        n_docs_proc = len(docs_por_proc[pid])
        melhor_split = SPLITS[0]
        melhor_score = -math.inf

        for s in SPLITS:
            deficit_total = (target_total[s] - cur_total[s]) / max(1.0, target_total[s])
            if cnt:
                deficit_classes = sum(
                    (
                        q
                        * (target_doc[s][c] - cur_doc[s][c])
                        / max(1.0, target_doc[s][c])
                    )
                    / math.sqrt(max(1, total_docs_cls[c]))
                    for c, q in cnt.items()
                )
                score = deficit_classes + 0.15 * deficit_total
            else:
                score = deficit_total

            if score > melhor_score:
                melhor_score = score
                melhor_split = s

        split_por_proc[pid] = melhor_split
        cur_total[melhor_split] += n_docs_proc
        if cnt:
            cur_doc[melhor_split].update(cnt)

    return split_por_proc


def calcular_estatisticas_classes(
    classes: list[str],
    contagens_split: dict[str, Counter[str]],
) -> dict[str, Any]:
    por_split: dict[str, dict[str, Any]] = {}
    for s in SPLITS:
        vals = sorted(contagens_split[s][c] for c in classes)
        n = len(vals)
        mediana = vals[n // 2] if n % 2 == 1 else (vals[n // 2 - 1] + vals[n // 2]) / 2.0
        por_split[s] = {
            "total_docs": sum(vals),
            "classes_com_docs": sum(1 for v in vals if v > 0),
            "min": vals[0],
            "mediana": mediana,
            "max": vals[-1],
        }
    return por_split


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Gera splits estratificados por processo_id (80/10/10, zero leakage)."
    )
    parser.add_argument("--docs-rotulados", type=Path, default=DEFAULT_DOCS_ROTULADOS)
    parser.add_argument("--classes-57", type=Path, default=DEFAULT_CLASSES_57)
    parser.add_argument("--saida-dir", type=Path, default=DEFAULT_SAIDA_DIR)
    parser.add_argument("--ratio-val", type=float, default=0.10)
    parser.add_argument("--ratio-teste", type=float, default=0.10)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    validar_destino_seguro(args.saida_dir)

    if not args.docs_rotulados.is_file():
        raise SystemExit(f"Arquivo não encontrado: {args.docs_rotulados}")
    if args.ratio_val <= 0.0 or args.ratio_teste <= 0.0 or (args.ratio_val + args.ratio_teste) >= 1.0:
        raise SystemExit("Ratios inválidos: ratio_val > 0, ratio_teste > 0 e soma < 1.0.")

    ratios = {
        "treino": 1.0 - args.ratio_val - args.ratio_teste,
        "val": args.ratio_val,
        "teste": args.ratio_teste,
    }

    classes_57 = carregar_classes_57(args.classes_57)
    classes_60 = sorted(set(classes_57) | set(BUCKETS_OUTROS_60))
    classes_57_set = set(classes_57)
    classes_60_set = set(classes_60)

    docs_por_proc: dict[str, list[dict[str, Any]]] = defaultdict(list)
    docs_ignorados_invalidos = 0
    docs_lidos = 0

    with args.docs_rotulados.open("r", encoding="utf-8") as fh:
        for ln in fh:
            s = ln.strip()
            if not s:
                continue
            reg = json.loads(s)
            docs_lidos += 1
            lbl = str(reg.get("label") or "").strip()
            if not lbl or lbl == "template_invalido":
                docs_ignorados_invalidos += 1
                continue
            pid = str(reg.get("processo_id") or "").strip()
            if not pid:
                raise SystemExit(f"Registro sem processo_id em {args.docs_rotulados}: {reg}")
            docs_por_proc[pid].append(reg)

    split_por_proc = alocar_processos_estratificado(
        docs_por_proc=docs_por_proc,
        classes_60_set=classes_60_set,
        ratios=ratios,
        seed=args.seed,
    )

    procs_por_split: dict[str, set[str]] = {s: set() for s in SPLITS}
    for pid, s in split_por_proc.items():
        procs_por_split[s].add(pid)

    assert not (procs_por_split["treino"] & procs_por_split["val"]), "Vazamento treino/val!"
    assert not (procs_por_split["treino"] & procs_por_split["teste"]), "Vazamento treino/teste!"
    assert not (procs_por_split["val"] & procs_por_split["teste"]), "Vazamento val/teste!"

    contagens_split: dict[str, Counter[str]] = {s: Counter() for s in SPLITS}
    docs_totais_split: Counter[str] = Counter()
    md5s_por_split: dict[str, set[str]] = {s: set() for s in SPLITS}

    for pid, docs in docs_por_proc.items():
        s = split_por_proc[pid]
        docs_totais_split[s] += len(docs)
        for d in docs:
            contagens_split[s][d["label"]] += 1
            if d.get("md5"):
                md5s_por_split[s].add(d["md5"])

    for c in classes_60:
        for s in SPLITS:
            assert contagens_split[s][c] >= 1, f"Classe {c} ficou com 0 docs no split {s}!"

    args.saida_dir.mkdir(parents=True, exist_ok=True)

    # Gravar listas de processos
    gravar_texto_atomico(args.saida_dir / "processos_treino.txt", sorted(procs_por_split["treino"]))
    gravar_texto_atomico(args.saida_dir / "processos_val.txt", sorted(procs_por_split["val"]))
    gravar_texto_atomico(args.saida_dir / "processos_teste.txt", sorted(procs_por_split["teste"]))
    gravar_texto_atomico(
        args.saida_dir / "processos_val_teste.txt",
        sorted(procs_por_split["val"] | procs_por_split["teste"]),
    )

    # Gravar label2id_60.json e label2id_57.json
    map_60 = construir_mapeamento_labels(classes_60)
    map_57 = construir_mapeamento_labels(classes_57)
    gravar_json_atomico(args.saida_dir / "label2id_60.json", map_60)
    gravar_json_atomico(args.saida_dir / "label2id_57.json", map_57)

    # Gravar JSONLs para 60 e 57 classes atomicamente em uma única passada por split
    l2id_60 = map_60["label2id"]
    l2id_57 = map_57["label2id"]
    pid_proc = os.getpid()

    handles: dict[tuple[str, int], tuple[Path, Path, Any]] = {}
    contagem_gravados: dict[tuple[str, int], int] = Counter()
    try:
        for s in SPLITS:
            for k in (60, 57):
                dest = args.saida_dir / f"{s}_{k}.jsonl"
                tmp = dest.with_name(f".{dest.name}.{pid_proc}.tmp")
                handles[(s, k)] = (dest, tmp, tmp.open("w", encoding="utf-8"))

        for pid in sorted(docs_por_proc.keys()):
            s = split_por_proc[pid]
            for d in docs_por_proc[pid]:
                lbl = d["label"]
                base_reg = {
                    "nome_do_arquivo": d["nome_do_arquivo"],
                    "processo_id": d["processo_id"],
                    "tipo_documento_pje": d["tipo_documento_pje"],
                    "md5": d["md5"],
                    "label": lbl,
                }
                if lbl in classes_60_set:
                    reg60 = {**base_reg, "label_id": l2id_60[lbl], "split": s}
                    handles[(s, 60)][2].write(json.dumps(reg60, ensure_ascii=False) + "\n")
                    contagem_gravados[(s, 60)] += 1
                if lbl in classes_57_set:
                    reg57 = {**base_reg, "label_id": l2id_57[lbl], "split": s}
                    handles[(s, 57)][2].write(json.dumps(reg57, ensure_ascii=False) + "\n")
                    contagem_gravados[(s, 57)] += 1

        for dest, tmp, fh in handles.values():
            fh.close()
            os.replace(tmp, dest)
    except Exception:
        for _dest, tmp, fh in handles.values():
            try:
                fh.close()
            except Exception:
                pass
            tmp.unlink(missing_ok=True)
        raise

    # Calcular taxa de MD5 inédito em val e teste (ausente no treino)
    md5_treino = md5s_por_split["treino"]
    inedito_stats: dict[str, dict[str, Any]] = {}
    for s in ("val", "teste"):
        tot_60 = 0
        novos_60 = 0
        tot_57 = 0
        novos_57 = 0
        for pid in procs_por_split[s]:
            for d in docs_por_proc[pid]:
                lbl = d["label"]
                eh_novo = d.get("md5") not in md5_treino
                if lbl in classes_60_set:
                    tot_60 += 1
                    if eh_novo:
                        novos_60 += 1
                if lbl in classes_57_set:
                    tot_57 += 1
                    if eh_novo:
                        novos_57 += 1
        inedito_stats[s] = {
            "docs_60_total": tot_60,
            "docs_60_md5_inedito": novos_60,
            "pct_60_md5_inedito": round(100.0 * novos_60 / max(1, tot_60), 2),
            "docs_57_total": tot_57,
            "docs_57_md5_inedito": novos_57,
            "pct_57_md5_inedito": round(100.0 * novos_57 / max(1, tot_57), 2),
        }

    tabela_classes = []
    for c in classes_60:
        tr = contagens_split["treino"][c]
        va = contagens_split["val"][c]
        te = contagens_split["teste"][c]
        tot_c = tr + va + te
        tabela_classes.append(
            {
                "classe": c,
                "grupo_57": c in classes_57_set,
                "total": tot_c,
                "treino": tr,
                "val": va,
                "teste": te,
                "pct_val": round(100.0 * va / max(1, tot_c), 2),
                "pct_teste": round(100.0 * te / max(1, tot_c), 2),
            }
        )

    resumo = {
        "criado_em": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "seed": args.seed,
        "ratios_alvo": ratios,
        "docs_rotulados_origem": str(args.docs_rotulados),
        "classes_57_origem": str(args.classes_57),
        "docs_lidos": docs_lidos,
        "docs_ignorados_invalidos": docs_ignorados_invalidos,
        "docs_validos_totais": sum(docs_totais_split.values()),
        "processos_totais": sum(len(v) for v in procs_por_split.values()),
        "zero_leakage_processo_ok": (
            len(procs_por_split["treino"] & procs_por_split["val"]) == 0
            and len(procs_por_split["treino"] & procs_por_split["teste"]) == 0
            and len(procs_por_split["val"] & procs_por_split["teste"]) == 0
        ),
        "processos_por_split": {s: len(procs_por_split[s]) for s in SPLITS},
        "docs_validos_por_split": {s: docs_totais_split[s] for s in SPLITS},
        "docs_gravados_por_visao": {
            "60_classes": {s: contagem_gravados[(s, 60)] for s in SPLITS},
            "57_classes": {s: contagem_gravados[(s, 57)] for s in SPLITS},
        },
        "taxa_md5_inedito_vs_treino": inedito_stats,
        "estatisticas_60_classes": calcular_estatisticas_classes(classes_60, contagens_split),
        "estatisticas_57_classes": calcular_estatisticas_classes(classes_57, contagens_split),
        "tabela_por_classe": tabela_classes,
    }
    gravar_json_atomico(args.saida_dir / "resumo_splits.json", resumo)

    print(
        f"[split] processos: treino={len(procs_por_split['treino']):,} | "
        f"val={len(procs_por_split['val']):,} | teste={len(procs_por_split['teste']):,} | "
        f"val+teste={len(procs_por_split['val'] | procs_por_split['teste']):,}"
    )
    print(
        f"[split] visao 60 classes: treino={contagem_gravados[('treino', 60)]:,} | "
        f"val={contagem_gravados[('val', 60)]:,} | teste={contagem_gravados[('teste', 60)]:,}"
    )
    print(
        f"[split] visao 57 classes: treino={contagem_gravados[('treino', 57)]:,} | "
        f"val={contagem_gravados[('val', 57)]:,} | teste={contagem_gravados[('teste', 57)]:,}"
    )
    print(f"[split] zero_leakage_processo_ok={resumo['zero_leakage_processo_ok']} -> {args.saida_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
