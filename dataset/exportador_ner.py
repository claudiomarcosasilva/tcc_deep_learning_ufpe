"""Exportador de dados de NER para formatos de treino (BIO, CoNLL e JSONL/HuggingFace)."""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from dataset.corpus_item import CorpusItem

logger = logging.getLogger("dataset.exportador_ner")

RE_TOKEN = re.compile(r"\w+|[^\w\s]", re.UNICODE)
RE_ADVOGADO = re.compile(r"ADVOGADO\s+do\(a\)\s+[^:]+:\s*([^\n\r-]+)", re.IGNORECASE)


def extrair_nomes_do_data_polo(pseudo_labels: Dict[str, Any]) -> Dict[str, List[str]]:
    """Normaliza as entidades a partir do dicionário data-polo decodificado."""
    entidades: Dict[str, List[str]] = {
        "POLO_ATIVO": [],
        "POLO_PASSIVO": [],
        "ADVOGADO": [],
        "TERCEIRO": [],
    }

    data_polo = pseudo_labels.get("data-polo")
    if not isinstance(data_polo, dict):
        return entidades

    # Polo Ativo
    pa = data_polo.get("polo_ativo", [])
    if isinstance(pa, list):
        for item in pa:
            if isinstance(item, dict):
                for p in item.get("partes", []):
                    if isinstance(p, str) and len(p.strip()) > 2:
                        entidades["POLO_ATIVO"].append(p.strip())
            elif isinstance(item, str) and len(item.strip()) > 2:
                entidades["POLO_ATIVO"].append(item.strip())

    # Polo Passivo
    pp = data_polo.get("polo_passivo", [])
    if isinstance(pp, list):
        for item in pp:
            if isinstance(item, dict):
                for p in item.get("partes", []):
                    if isinstance(p, str) and len(p.strip()) > 2:
                        entidades["POLO_PASSIVO"].append(p.strip())
            elif isinstance(item, str) and len(item.strip()) > 2:
                entidades["POLO_PASSIVO"].append(item.strip())

    # Representantes / Advogados
    for chave in ("representante_polo_ativo", "representante_polo_passivo"):
        rep_texto = data_polo.get(chave, "")
        if isinstance(rep_texto, str) and rep_texto:
            matches = RE_ADVOGADO.findall(rep_texto)
            for m in matches:
                nome_adv = m.strip()
                if len(nome_adv) > 2:
                    entidades["ADVOGADO"].append(nome_adv)

    # Terceiros
    terc = data_polo.get("terceiro_interessado", "")
    if isinstance(terc, str) and terc.strip():
        for linha in terc.split("\n"):
            if ":" in linha:
                nome_terc = linha.split(":")[-1].strip()
                if len(nome_terc) > 2:
                    entidades["TERCEIRO"].append(nome_terc)

    return entidades


def alinhar_spans_no_texto(texto: str, pseudo_labels: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Localiza as ocorrências de nomes/partes extraídas dentro do texto limpo do documento."""
    spans: List[Dict[str, Any]] = []
    if not texto or not pseudo_labels:
        return spans

    entidades_dict = extrair_nomes_do_data_polo(pseudo_labels)

    for rotulo, nomes in entidades_dict.items():
        for nome in set(nomes):
            nome_limpo = nome.strip()
            if len(nome_limpo) < 3:
                continue

            padrao = re.compile(re.escape(nome_limpo), re.IGNORECASE)
            for match in padrao.finditer(texto):
                spans.append({
                    "start": match.start(),
                    "end": match.end(),
                    "label": rotulo,
                    "text": match.group(),
                })

    # Resolve sobreposições priorizando maior comprimento
    spans.sort(key=lambda s: (s["start"], -(s["end"] - s["start"])))
    spans_sem_conflito: List[Dict[str, Any]] = []
    ultimo_end = -1

    for s in spans:
        if s["start"] >= ultimo_end:
            spans_sem_conflito.append(s)
            ultimo_end = s["end"]

    return spans_sem_conflito


def converter_para_bio(texto: str, spans: List[Dict[str, Any]]) -> List[Tuple[str, str]]:
    """Converte texto e spans para lista de tuplas (token, bio_tag)."""
    tokens_com_pos: List[Tuple[str, int, int]] = []
    for match in RE_TOKEN.finditer(texto):
        tokens_com_pos.append((match.group(), match.start(), match.end()))

    resultado_bio: List[Tuple[str, str]] = []

    for tok_text, tok_start, tok_end in tokens_com_pos:
        tag = "O"
        for s in spans:
            if s["start"] <= tok_start and tok_end <= s["end"]:
                prefixo = "B-" if tok_start == s["start"] else "I-"
                tag = f"{prefixo}{s['label']}"
                break
        resultado_bio.append((tok_text, tag))

    return resultado_bio


def exportar_corpus_item_para_hf_json(item: CorpusItem) -> Optional[Dict[str, Any]]:
    """Converte um CorpusItem em um registro pronto para HuggingFace Datasets."""
    if not item.texto_limpo or not item.pseudo_labels:
        return None

    spans = alinhar_spans_no_texto(item.texto_limpo, item.pseudo_labels)
    if not spans:
        return None

    bio_tokens = converter_para_bio(item.texto_limpo, spans)
    tokens = [t[0] for t in bio_tokens]
    tags = [t[1] for t in bio_tokens]

    return {
        "id": item.id_documento,
        "processo": item.numero_processo,
        "tipo": item.tipo_documento,
        "tokens": tokens,
        "ner_tags": tags,
        "spans": spans,
        "status_batimento": item.status_batimento,
    }
