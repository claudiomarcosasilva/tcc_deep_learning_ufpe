"""Indexação streaming de filenames (plano ou subpastas por tipo)."""

from __future__ import annotations

import json
import os
import random
import re
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, Iterator, List, Optional, Sequence, Set, Tuple

# filename: última ocorrência ..._(Tipo).txt (evita _( aninhado no nome da peça)
TIPO_FILE_RE = re.compile(r"_\(([^()/\\]+)\)\.txt$", re.IGNORECASE)
# pasta: ..._(Tipo) com paren de fechamento
TIPO_DIR_RE = re.compile(r"_\(([^()/\\]+)\)$")
# pasta truncada sem ')': ..._(Tipo
TIPO_DIR_TRUNC_RE = re.compile(r"_\(([^()/\\]+)$")

PROJETO_ROOT = Path(__file__).resolve().parents[1]
AMOSTRAS_DEFAULT = PROJETO_ROOT / "amostra_dataset"


def _tipo_ok(tipo: str) -> bool:
    tipo = (tipo or "").strip()
    if not tipo or tipo == "desconhecido":
        return False
    if "(" in tipo or ")" in tipo or "/" in tipo:
        return False
    return True


def inferir_tipo(name: str) -> str:
    """Infer tipo a partir do basename `..._(Tipo).txt` (última ocorrência)."""
    base = Path(name).name
    matches = TIPO_FILE_RE.findall(base)
    if not matches:
        return "desconhecido"
    tipo = matches[-1].strip()
    return tipo if _tipo_ok(tipo) else "desconhecido"


def inferir_tipo_pasta(dirname: str) -> str:
    """Infer tipo a partir do nome da subpasta `..._(Tipo)`."""
    base = Path(dirname).name
    m = TIPO_DIR_RE.search(base) or TIPO_DIR_TRUNC_RE.search(base)
    if not m:
        return "desconhecido"
    tipo = (m.group(1) or "").strip()
    return tipo if _tipo_ok(tipo) else "desconhecido"


def inferir_tipo_path(path: Path | str) -> str:
    """Prefer filename; fallback para pasta pai (layout amostra_dataset)."""
    path = Path(path)
    tipo = inferir_tipo(path.name)
    if tipo != "desconhecido":
        return tipo
    return inferir_tipo_pasta(path.parent.name)


def detectar_layout(raiz: Path) -> str:
    """
    Detecta layout da pasta:
    - subpastas: há subdirs e quase nenhum .txt na raiz (ex. amostra_dataset)
    - plano: .txt direto na raiz (ex. documentos_processos)
    """
    raiz = Path(raiz)
    n_txt = 0
    n_dir = 0
    with os.scandir(raiz) as it:
        for entry in it:
            if entry.is_dir(follow_symlinks=False):
                n_dir += 1
            elif entry.is_file(follow_symlinks=False) and entry.name.lower().endswith(".txt"):
                n_txt += 1
            if n_dir > 5 and n_txt == 0:
                return "subpastas"
            if n_txt > 20:
                return "plano"
    if n_dir > 0 and n_txt == 0:
        return "subpastas"
    return "plano"


def iterar_filenames(raiz: Path, *, recursivo: bool = False) -> Iterator[Path]:
    """Yield de arquivos `.txt` sob raiz sem carregar conteúdo."""
    raiz = Path(raiz)
    if not raiz.is_dir():
        raise NotADirectoryError(f"--raiz não é diretório: {raiz}")

    if not recursivo:
        with os.scandir(raiz) as it:
            for entry in it:
                if entry.is_file(follow_symlinks=False) and entry.name.lower().endswith(
                    ".txt"
                ):
                    yield Path(entry.path)
        return

    for dirpath, _dirnames, filenames in os.walk(raiz):
        for name in filenames:
            if name.lower().endswith(".txt"):
                yield Path(dirpath) / name


def indexar_por_tipo(
    raiz: Path,
    tipos: Optional[Sequence[str]] = None,
    *,
    recursivo: bool = False,
    layout: str = "auto",
) -> Dict[str, List[Path]]:
    """Agrupa paths por tipo (só nomes / pastas; sem abrir HTML)."""
    raiz = Path(raiz)
    if layout == "auto":
        layout = detectar_layout(raiz)
    if layout == "subpastas":
        recursivo = True

    allow: Optional[Set[str]] = set(tipos) if tipos else None
    index: Dict[str, List[Path]] = defaultdict(list)
    for path in iterar_filenames(raiz, recursivo=recursivo):
        tipo = inferir_tipo_path(path)
        if allow is not None and tipo not in allow:
            continue
        index[tipo].append(path)
    return dict(index)


def listar_tipos(raiz: Path, *, layout: str = "auto") -> List[Tuple[str, int]]:
    """Lista (tipo, contagem) ordenada por volume."""
    index = indexar_por_tipo(raiz, layout=layout)
    return sorted(((t, len(ps)) for t, ps in index.items()), key=lambda x: (-x[1], x[0]))


def amostrar_por_tipo(
    index: Dict[str, Sequence[Path]],
    n_por_tipo: int,
    seed: int = 42,
    tipos: Optional[Sequence[str]] = None,
) -> List[Path]:
    """Amostra estratificada por tipo."""
    rng = random.Random(seed)
    keys = list(tipos) if tipos else sorted(index.keys())
    out: List[Path] = []
    for tipo in keys:
        paths = list(index.get(tipo, []))
        if not paths:
            continue
        if len(paths) <= n_por_tipo:
            out.extend(paths)
        else:
            out.extend(rng.sample(paths, n_por_tipo))
    return out


def contar_tipos(index: Dict[str, Sequence[Path]]) -> Dict[str, int]:
    return {
        k: len(v)
        for k, v in sorted(index.items(), key=lambda kv: (-len(kv[1]), kv[0]))
    }


def carregar_paths_checkpoint(checkpoint: Path) -> Set[str]:
    """Lê paths já processados de um JSONL de fingerprints."""
    done: Set[str] = set()
    if not checkpoint.is_file():
        return done

    with checkpoint.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            p = obj.get("path")
            if p:
                done.add(p)
    return done


def filtrar_pendentes(paths: Iterable[Path], done: Set[str]) -> List[Path]:
    return [p for p in paths if str(p) not in done]
