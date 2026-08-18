"""Schema e modelo de dados CorpusItem unificando metadados, HTML, labels e batimento."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from configurador.paths import (
    DIR_AMOSTRAS,
    DIR_BATIMENTO,
    DIR_BATIMENTO_COMPLEMENTO,
    DIR_DOCUMENTOS,
    DIR_METADADOS,
    DIR_PSEUDO_LABEL,
)
from parsers.html_limpeza import extrair_secoes_basicas, extrair_texto_limpo_html


@dataclass
class EntidadeNER:
    """Entidade nomeada extraída do documento."""
    texto: str
    rotulo: str  # POLO_ATIVO, POLO_PASSIVO, ADVOGADO, JUIZ, ORGAO_JULGADOR
    start_char: Optional[int] = None
    end_char: Optional[int] = None


def localizar_arquivo_documento(nome_ou_id: str) -> Optional[Path]:
    """Busca o arquivo de documento em DIR_DOCUMENTOS, DIR_AMOSTRAS ou DIR_BATIMENTO_COMPLEMENTO."""
    nome_limpo = nome_ou_id.replace(".json", "")
    if not nome_limpo.endswith(".txt") and not nome_limpo.endswith(".html"):
        nome_txt = f"{nome_limpo}.txt"
        nome_html = f"{nome_limpo}.html"
    else:
        nome_txt = nome_limpo
        nome_html = nome_limpo

    # 1. Tenta documentos_processos
    for cand in (DIR_DOCUMENTOS / nome_txt, DIR_DOCUMENTOS / nome_html):
        if cand.is_file():
            return cand

    # 2. Tenta batimento_label_complemento
    for cand in (DIR_BATIMENTO_COMPLEMENTO / nome_txt, DIR_BATIMENTO_COMPLEMENTO / nome_html):
        if cand.is_file():
            return cand

    # 3. Tenta busca recursiva em amostra_dataset (por subpastas de tipo)
    if DIR_AMOSTRAS.is_dir():
        cands = list(DIR_AMOSTRAS.rglob(nome_txt))
        if not cands:
            cands = list(DIR_AMOSTRAS.rglob(nome_html))
        if cands:
            return cands[0]

    return None


@dataclass
class CorpusItem:
    """Item canônico unificado do corpus judicial do PJe."""
    id_documento: str
    numero_processo: str
    tipo_documento: str
    path_html: Optional[str] = None
    texto_limpo: str = ""
    metadados_processo: Dict[str, Any] = field(default_factory=dict)
    pseudo_labels: Dict[str, Any] = field(default_factory=dict)
    entidades_spans: List[Dict[str, Any]] = field(default_factory=list)
    status_batimento: Optional[str] = None
    detalhes_batimento: Dict[str, Any] = field(default_factory=dict)
    secoes: Dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> CorpusItem:
        return cls(**data)

    @classmethod
    def carregar_do_disco(
        cls,
        id_documento: str,
        extrair_texto: bool = True,
        inferir_secoes: bool = True,
    ) -> Optional[CorpusItem]:
        """Carrega e realiza o join automático dos arquivos em disco para um documento."""
        path_doc = localizar_arquivo_documento(id_documento)
        if not path_doc or not path_doc.is_file():
            return None

        html_bruto = path_doc.read_text(encoding="utf-8", errors="replace")
        numero_processo = id_documento.split("ID")[0] if "ID" in id_documento else id_documento[:20]

        # Inferência do tipo
        tipo = "desconhecido"
        if "_(" in id_documento and id_documento.endswith(")"):
            tipo = id_documento.split("_(")[-1].rstrip(")")
        elif "_-_" in path_doc.stem:
            tipo = path_doc.stem.split("_-_")[-1].strip()

        # Metadados
        meta_dict: Dict[str, Any] = {}
        path_meta = DIR_METADADOS / f"{numero_processo}.json"
        if path_meta.is_file():
            try:
                meta_dict = json.loads(path_meta.read_text(encoding="utf-8"))
            except Exception:
                pass

        # Pseudo-labels
        pseudo_dict: Dict[str, Any] = {}
        path_pseudo = DIR_PSEUDO_LABEL / f"{path_doc.stem}.json"
        if not path_pseudo.is_file():
            path_pseudo = DIR_PSEUDO_LABEL / f"{path_doc.name}.json"
        if path_pseudo.is_file():
            try:
                pseudo_dict = json.loads(path_pseudo.read_text(encoding="utf-8"))
            except Exception:
                pass

        # Batimento
        status_batimento = None
        detalhes_batimento: Dict[str, Any] = {}
        path_batimento = DIR_BATIMENTO / f"{path_doc.stem}.json"
        if not path_batimento.is_file():
            path_batimento = DIR_BATIMENTO / f"{path_doc.name}.json"
        if path_batimento.is_file():
            try:
                bat_dados = json.loads(path_batimento.read_text(encoding="utf-8"))
                status_batimento = bat_dados.get("status")
                detalhes_batimento = bat_dados.get("detalhes", {})
            except Exception:
                pass

        # Extração de texto e seções
        texto_limpo = ""
        secoes: Dict[str, str] = {}
        if extrair_texto:
            texto_limpo = extrair_texto_limpo_html(html_bruto)
            if inferir_secoes and texto_limpo:
                secoes = extrair_secoes_basicas(texto_limpo)

        return cls(
            id_documento=path_doc.stem,
            numero_processo=numero_processo,
            tipo_documento=tipo,
            path_html=str(path_doc),
            texto_limpo=texto_limpo,
            metadados_processo=meta_dict,
            pseudo_labels=pseudo_dict,
            status_batimento=status_batimento,
            detalhes_batimento=detalhes_batimento,
            secoes=secoes,
        )
