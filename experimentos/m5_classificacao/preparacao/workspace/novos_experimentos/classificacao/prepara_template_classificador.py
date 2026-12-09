#!/usr/bin/env python3
"""Prepara templates de `secoes.corpo` cruzados com massas DAPT para rotulagem LLM e treino.

Fluxo principal:
  1. Lê `profiling_corpus.jsonl` das massas informadas (ex.: `dapt_mlm_250000`, `dapt_mlm_200000`);
  2. Faz varredura streaming (única passagem, baixa RAM) em
     `deduplicacao/tfidf_corpo/mapa_completo_subcategorias.json`, cruzando os arquivos
     das massas com os templates oficiais de `secoes.corpo` (sem acessar `/datasets/`);
  3. Emite duas versões por massa em `<saida-base>/template_<N>/`:
     - `base/`: cruzamento fiel ao `06_deduplicacao_tfidf_template.py` (limiar 0.80) com MD5 canônico;
     - `agressivo/`: segunda camada de Template Masking jurídico agressivo + TF-IDF (1,2)
       + Leader Clustering em blocos para comprimir ainda mais os templates e o custo de API;
  4. Grava `templates_input.json` (`{md5: texto}`) pronto para `criar_label.py`,
     mapa reverso `mapa_documento_para_md5.jsonl`, `catalogo_templates.jsonl`,
     `manifesto.json` e `resumo_cruzamento.json`.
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
            from _comum.hosts import acervo as _acervo, adiado as _adiado, deposito as _deposito
            return _acervo, _deposito, _adiado
    raise SystemExit("Defina a variável TCC_ACERVO.")


def acervo(*partes):
    return _ligar_tcc()[0](*partes)


def deposito(*partes):
    return _ligar_tcc()[1](*partes)


def adiado(fabrica):
    return _ligar_tcc()[2](fabrica)


import argparse
import gc
import hashlib
import json
import os
import re
import string
import sys
import time
import unicodedata
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

_AQUI = Path(__file__).resolve().parent
_BASE_COMUM = _AQUI.parent / "base_comum"
if str(_BASE_COMUM) not in sys.path:
    sys.path.insert(1, str(_BASE_COMUM))

from protocolo import REPO  # noqa: E402

MAPA_CORPO_PADRAO = (
    adiado(lambda: deposito('m2_dataset', 'dataset_creator', 'deduplicacao', 'tfidf_corpo', 'mapa_completo_subcategorias.json'))
)
DIR_DATASET_CREATOR = adiado(lambda: deposito('m2_dataset', 'dataset_creator'))
SAIDA_BASE_PADRAO = adiado(lambda: deposito('m5_classificacao', 'preparacao'))

_CHARS_PARA_REMOVER = str.maketrans("", "", string.punctuation + string.whitespace)
_RE_ESPACOS_HORIZ = re.compile(r"[ \t]+")
_TOKEN_PATTERN_AGRESSIVO = r"(?u)<[a-z0-9_]+>|\b\w\w+\b"

# Taxas unitárias observadas no log real de inferência (DeepSeek-V4-Flash via Runcrate)
_TAXA_PROMPT_NAO_CACHEADO_USD = 0.063 / 1_000_000.0
_TAXA_PROMPT_CACHEADO_USD = 0.01575 / 1_000_000.0
_TAXA_COMPLETION_USD = 0.189 / 1_000_000.0
_TOKENS_PROMPT_CACHEADO_EST = 768
_TOKENS_COMPLETION_EST = 6
_LIMITE_CARACTERES_LONGO = 135_000
_LIMITE_CARACTERES_ENVIO_PADRAO = 12_000


# ---------------------------------------------------------------------------
# Normalização, MD5 canônico e I/O atômico
# ---------------------------------------------------------------------------

def _sem_acentos_e_quebras(texto: str) -> str:
    sem_acento = unicodedata.normalize("NFKD", texto).encode("ASCII", "ignore").decode("utf-8")
    return sem_acento.replace("\\n", " ").replace("\n", " ")


def tira_acentos_limpo(texto: str) -> str:
    """Remove acentos e quebras preservando espaços simples para envio ao LLM."""
    return _RE_ESPACOS_HORIZ.sub(" ", _sem_acentos_e_quebras(texto)).strip()


def normalizar_para_md5(texto: str) -> str:
    """Normalização determinística compatível com `criar_label.py` / script do usuário."""
    return _sem_acentos_e_quebras(texto).lower().translate(_CHARS_PARA_REMOVER)


def faz_md5(texto: str) -> str:
    """Gera o hash MD5 canônico usado como chave do template."""
    return hashlib.md5(normalizar_para_md5(texto).encode("utf-8")).hexdigest()


def recortar_cabeca_cauda(texto: str, max_chars: int) -> str:
    """Aplica o mesmo recorte cabeça+cauda de `criar_label.prepare_document`."""
    if max_chars <= 0 or len(texto) <= max_chars:
        return texto
    metade = max_chars // 2
    return texto[:metade].rstrip() + "\n[...texto_omitido...]\n" + texto[-metade:].lstrip()


def gravar_json_atomico(caminho: Path, payload: Any, indent: int | None = 2) -> None:
    caminho.parent.mkdir(parents=True, exist_ok=True)
    tmp = caminho.with_name(f".{caminho.name}.{os.getpid()}.tmp")
    try:
        with tmp.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=indent, ensure_ascii=False)
            handle.write("\n")
        os.replace(tmp, caminho)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


def gravar_jsonl_atomico(caminho: Path, registros: Sequence[dict[str, Any]]) -> int:
    caminho.parent.mkdir(parents=True, exist_ok=True)
    tmp = caminho.with_name(f".{caminho.name}.{os.getpid()}.tmp")
    total = 0
    try:
        with tmp.open("w", encoding="utf-8") as handle:
            for item in registros:
                handle.write(json.dumps(item, ensure_ascii=False) + "\n")
                total += 1
        os.replace(tmp, caminho)
        return total
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


def validar_caminhos(saida_base: Path, limit: int, confirmar: bool) -> None:
    """Aplica as travas de segurança de destino e confirmação do protocolo."""
    resolvido = str(saida_base.resolve())
    for proibido in ("dados_experimentos", "/datasets", "/volume/sdb2"):
        if proibido in resolvido:
            raise SystemExit(
                f"Destino proibido ({saida_base}). "
                f"Grave dentro de {SAIDA_BASE_PADRAO} ou em /tmp."
            )
    eh_tmp = resolvido == "/tmp" or resolvido.startswith("/tmp/")
    if limit == 0 and not eh_tmp and not confirmar:
        raise SystemExit(
            "Passe integral (limit=0) fora de /tmp exige --confirmar para gravar no depósito."
        )


# ---------------------------------------------------------------------------
# Template Masking Agressivo para `secoes.corpo`
# ---------------------------------------------------------------------------

_TERMOS_PROTEGIDOS_CAPS: tuple[str, ...] = (
    "INSTITUTO NACIONAL DO SEGURO SOCIAL",
    "UNIAO FEDERAL",
    "FAZENDA NACIONAL",
    "PODER JUDICIARIO",
    "JUSTICA FEDERAL",
    "JUIZADO ESPECIAL FEDERAL",
    "TRIBUNAL REGIONAL FEDERAL",
    "CONSELHO DA JUSTICA FEDERAL",
    "CODIGO DE PROCESSO CIVIL",
    "SUPERIOR TRIBUNAL DE JUSTICA",
    "SUPREMO TRIBUNAL FEDERAL",
    "MINISTERIO PUBLICO FEDERAL",
    "TURMA RECURSAL",
    "ATO ORDINATORIO",
    "SENTENCA TIPO",
    "TUTELA ANTECIPADA",
    "EMBARGOS DE DECLARACAO",
    "AGRAVO DE INSTRUMENTO",
    "MANDADO DE SEGURANCA",
    "RECURSO INOMINADO",
    "CUMPRIMENTO DE SENTENCA",
    "EXECUCAO FISCAL",
    "REMESSA NECESSARIA",
    "ACAO CIVIL PUBLICA",
    "ASSISTENCIA JUDICIARIA GRATUITA",
    "BENEFICIO DE PRESTACAO CONTINUADA",
    "AUXILIO POR INCAPACIDADE TEMPORARIA",
    "APOSENTADORIA POR INCAPACIDADE PERMANENTE",
    "APOSENTADORIA POR TEMPO DE CONTRIBUICAO",
    "APOSENTADORIA POR IDADE",
    "APOSENTADORIA ESPECIAL",
    "PENSAO POR MORTE",
    "SALARIO MATERNIDADE",
    "AUXILIO ACIDENTE",
    "AUXILIO RECLUSAO",
    "CAIXA ECONOMICA FEDERAL",
)


class TemplateMaskerAgressivo:
    """Normaliza variações superficiais de `secoes.corpo` preservando termos jurídicos."""

    _TITULOS_ESPACADOS: tuple[tuple[re.Pattern[str], str], ...] = tuple(
        (re.compile(rf"(?<![A-Za-zÀ-ÿ]){padrao}(?![A-Za-zÀ-ÿ])", re.IGNORECASE), repl)
        for padrao, repl in (
            (r"A\s+T\s+O\s+O\s+R\s+D\s+I\s+N\s+A\s+T\s+[ÓO]\s+R\s+I\s+O", "ATO ORDINATÓRIO"),
            (r"S\s+E\s+N\s+T\s+E\s+N\s+[ÇC]\s+A", "SENTENÇA"),
            (r"R\s+E\s+L\s+A\s+T\s+[ÓO]\s+R\s+I\s+O", "RELATÓRIO"),
            (r"D\s+E\s+S\s+P\s+A\s+C\s+H\s+O", "DESPACHO"),
            (r"D\s+E\s+C\s+I\s+S\s+[ÃA]\s+O", "DECISÃO"),
            (r"C\s+E\s+R\s+T\s+I\s+D\s+[ÃA]\s+O", "CERTIDÃO"),
            (r"A\s+C\s+[ÓO]\s+R\s+D\s+[ÃA]\s+O", "ACÓRDÃO"),
            (r"D\s+I\s+S\s+P\s+O\s+S\s+I\s+T\s+I\s+V\s+O", "DISPOSITIVO"),
            (r"E\s+M\s+E\s+N\s+T\s+A", "EMENTA"),
            (r"V\s+O\s+T\s+O", "VOTO"),
        )
    )

    _REGRAS_SIMPLES: tuple[tuple[re.Pattern[str], str], ...] = (
        (re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE), "<URL>"),
        (re.compile(r"\b[\w.\-]+@[\w.\-]+\.\w+\b"), "<EMAIL>"),
        (re.compile(r"\(\d{2}\)\s*\d{4,5}-?\d{4}"), "<TELEFONE>"),
        (re.compile(r"\b\d{1,2}\s*[h:]\s*\d{2}(?:\s*min)?\b", re.IGNORECASE), "<HORA>"),
        (re.compile(r"\b\d+(?:[.,]\d+)?\s*%"), "<PERCENTUAL>"),
        (
            re.compile(
                r"\b(?:NB|NIT|PIS|PASEP|DER|DIB|DCB|RMI|RPV|PRV|PRECAT[ÓO]RIO)"
                r"\s*[:nºo°.\-]?\s*[\d.\-/]+",
                re.IGNORECASE,
            ),
            "<COD_PREV>",
        ),
        (
            re.compile(
                r"\b[A-ZÀ-Ÿ][A-ZÀ-Ÿa-zà-ÿ\s]{2,35}/(?:SP|MS|DF|RJ|MG|PR|SC|RS)\s*,\s*<DATA>"
            ),
            "<LOCAL_DATA>",
        ),
    )

    _RE_CAPS_MULTI = re.compile(
        r"\b[A-ZÁÉÍÓÚÂÊÔÃÕÇ]{2,}(?:\s+(?:DE|DA|DO|DOS|DAS|E|[A-ZÁÉÍÓÚÂÊÔÃÕÇ]{2,})){2,}\b"
    )
    _RE_NUMERO_SOLTO = re.compile(r"\b\d[\d.\-/]*\b")
    _RE_PREFIXO_NORMATIVO = re.compile(
        r"(?:art(?:igo)?\.?|lei(?:\s+(?:complementar|federal))?|resolucao|portaria|"
        r"sumula|tema|inc(?:iso)?\.?|alinea|§+|decreto(?:-lei)?|enunciado|"
        r"instrucao\s+normativa|medida\s+provisoria|emenda\s+constitucional)"
        r"(?:\s+[a-z]{2,6})?\s*(?:n[o°.\s]*)?$"
    )
    _RE_PONTUACAO_SOLTA = re.compile(r"[^\w\s<>]")
    _RE_ESPACOS = re.compile(r"\s+")

    def _substituir_caps(self, match: re.Match[str]) -> str:
        trecho = match.group(0)
        norm = self._RE_ESPACOS.sub(" ", _sem_acentos_e_quebras(trecho)).upper().strip()
        if any(termo in norm for termo in _TERMOS_PROTEGIDOS_CAPS):
            return trecho
        return "<NOME_PROPRIO>"

    def _substituir_numero(self, texto: str, match: re.Match[str]) -> str:
        inicio = match.start()
        prefixo = texto[max(0, inicio - 40) : inicio]
        prefixo_norm = _sem_acentos_e_quebras(prefixo).lower()
        if self._RE_PREFIXO_NORMATIVO.search(prefixo_norm):
            return match.group(0)
        return "<NUM>"

    def mascarar_visual(self, texto: str) -> str:
        """Aplica normalização agressiva preservando placeholders e citações normativas."""
        s = texto
        for regex, repl in self._TITULOS_ESPACADOS:
            s = regex.sub(repl, s)
        for regex, repl in self._REGRAS_SIMPLES:
            s = regex.sub(repl, s)
        s = self._RE_CAPS_MULTI.sub(self._substituir_caps, s)
        s = self._RE_NUMERO_SOLTO.sub(lambda m: self._substituir_numero(s, m), s)
        return s

    def normalizar(self, texto: str) -> tuple[str, str]:
        """Retorna `(texto_para_tfidf, template_visual_agressivo)`."""
        visual = self.mascarar_visual(texto)
        vec = visual.lower()
        vec = self._RE_PONTUACAO_SOLTA.sub(" ", vec)
        vec = self._RE_ESPACOS.sub(" ", vec).strip()
        return vec, visual


# ---------------------------------------------------------------------------
# Carregamento de massas e streaming do mapa_completo_subcategorias.json
# ---------------------------------------------------------------------------

def resolver_massa(especificacao: str, dir_massas: Path) -> tuple[str, Path]:
    """Resolve uma massa (ex: '250000', 'dapt_mlm_250000' ou caminho) para `(rotulo_pasta, profiling_path)`."""
    candidato = Path(especificacao)
    if candidato.is_file():
        rotulo = candidato.parent.name
        sufixo = rotulo.replace("dapt_mlm_", "") if rotulo.startswith("dapt_mlm_") else rotulo
        return f"template_{sufixo}", candidato

    nome_dir = especificacao if especificacao.startswith("dapt_mlm_") else f"dapt_mlm_{especificacao}"
    profiling = dir_massas / nome_dir / "profiling_corpus.jsonl"
    if not profiling.is_file():
        raise FileNotFoundError(f"Profiling da massa não encontrado: {profiling}")
    sufixo = nome_dir.replace("dapt_mlm_", "")
    return f"template_{sufixo}", profiling


def carregar_massas(
    especificacoes: Sequence[str],
    dir_massas: Path,
    limit: int,
) -> tuple[dict[str, dict[str, Any]], dict[str, list[str]]]:
    """Lê os `profiling_corpus.jsonl` das massas e indexa `nome_do_arquivo -> massas`."""
    dados_massas: dict[str, dict[str, Any]] = {}
    doc_para_massas: dict[str, set[str]] = defaultdict(set)

    for espec in especificacoes:
        rotulo_saida, profiling_path = resolver_massa(espec, dir_massas)
        docs_lista: list[tuple[str, str]] = []
        tipos_por_doc: dict[str, str] = {}
        with profiling_path.open("r", encoding="utf-8") as handle:
            for linha in handle:
                bruto = linha.strip()
                if not bruto:
                    continue
                reg = json.loads(bruto)
                nome = str(reg.get("nome_do_arquivo") or "")
                tipo = str(reg.get("tipo_documento") or "__sem_classe")
                if not nome:
                    continue
                docs_lista.append((nome, tipo))
                tipos_por_doc[nome] = tipo
                doc_para_massas[nome].add(rotulo_saida)
                if limit > 0 and len(docs_lista) >= limit:
                    break

        dados_massas[rotulo_saida] = {
            "profiling_path": profiling_path,
            "docs_lista": docs_lista,
            "tipos_por_doc": tipos_por_doc,
        }
        print(
            f"[massa] {rotulo_saida}: {len(docs_lista):,} docs carregados de {profiling_path}"
        )

    indice_massas = {nome: sorted(massas) for nome, massas in doc_para_massas.items()}
    return dados_massas, indice_massas


def cruzar_mapa_corpo_streaming(
    mapa_corpo_path: Path,
    dados_massas: dict[str, dict[str, Any]],
    doc_para_massas: dict[str, list[str]],
) -> tuple[dict[str, dict[str, dict[str, Any]]], dict[str, dict[str, tuple[str, str, str]]], int]:
    """Varre `mapa_completo_subcategorias.json` em streaming e agrupa por MD5 base em cada massa."""
    t0 = time.time()
    if not mapa_corpo_path.is_file():
        raise FileNotFoundError(f"Mapa de templates do corpo não encontrado: {mapa_corpo_path}")

    clusters_por_massa: dict[str, dict[str, dict[str, Any]]] = {
        m: {} for m in dados_massas
    }
    doc_para_tpl_massa: dict[str, dict[str, tuple[str, str, str]]] = {
        m: {} for m in dados_massas
    }

    cur_cls = ""
    cur_tid = ""
    cur_rep = ""
    cur_tpl = ""
    in_arqs = False
    matched_cur: dict[str, list[str]] = defaultdict(list)
    total_templates_lidos = 0

    def _finalizar_cluster() -> None:
        if not matched_cur:
            return
        md5_base = faz_md5(cur_tpl)
        for massa, arquivos_hit in matched_cur.items():
            mapa_m = clusters_por_massa[massa]
            existente = mapa_m.get(md5_base)
            if existente is None:
                mapa_m[md5_base] = {
                    "md5": md5_base,
                    "texto_mascarado": cur_tpl,
                    "representante": cur_rep,
                    "classes": Counter({cur_cls: len(arquivos_hit)}),
                    "template_ids_base": [f"{cur_cls}/{cur_tid}"],
                    "arquivos": list(arquivos_hit),
                    "melhor_freq_origem": len(arquivos_hit),
                }
            else:
                existente["arquivos"].extend(arquivos_hit)
                existente["classes"][cur_cls] += len(arquivos_hit)
                existente["template_ids_base"].append(f"{cur_cls}/{cur_tid}")
                # Mantém o texto e representante do subcluster com maior presença na massa
                if len(arquivos_hit) > existente["melhor_freq_origem"]:
                    existente["melhor_freq_origem"] = len(arquivos_hit)
                    existente["texto_mascarado"] = cur_tpl
                    existente["representante"] = cur_rep

            mapa_doc_m = doc_para_tpl_massa[massa]
            for arq_nome in arquivos_hit:
                mapa_doc_m[arq_nome] = (md5_base, md5_base, f"{cur_cls}/{cur_tid}")

    with mapa_corpo_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.startswith('  "') and line.rstrip().endswith("{"):
                cur_cls = json.loads(line.strip().split('":', 1)[0] + '"')
            elif line.startswith('    "template_'):
                cur_tid = line.strip().split('"', 2)[1]
                cur_rep = ""
                cur_tpl = ""
                matched_cur.clear()
            elif line.startswith('      "representante": '):
                val = line[len('      "representante": ') :].rstrip().rstrip(",")
                cur_rep = json.loads(val)
            elif line.startswith('      "template_mascarado": '):
                val = line[len('      "template_mascarado": ') :].rstrip().rstrip(",")
                cur_tpl = json.loads(val)
                total_templates_lidos += 1
            elif line.startswith('      "arquivos": ['):
                in_arqs = True
            elif in_arqs:
                st = line.strip()
                if st.startswith("]"):
                    in_arqs = False
                    _finalizar_cluster()
                elif st.startswith('"'):
                    arq = json.loads(st.rstrip(","))
                    massas_hit = doc_para_massas.get(arq)
                    if massas_hit:
                        for m in massas_hit:
                            matched_cur[m].append(arq)

    print(
        f"[streaming] {total_templates_lidos:,} templates varridos em {time.time() - t0:.1f}s "
        f"de {mapa_corpo_path.name}"
    )
    return clusters_por_massa, doc_para_tpl_massa, total_templates_lidos


# ---------------------------------------------------------------------------
# Construção da versão agressiva (Template Masking + TF-IDF + Leader Clustering)
# ---------------------------------------------------------------------------

def _eleger_clusters_tfidf_grupo(
    registros: list[dict[str, Any]],
    limiar: float,
    tamanho_bloco: int,
) -> list[list[int]]:
    """Executa TF-IDF L2 (1,2) + Leader Clustering em blocos sobre uma lista pré-ordenada."""
    n = len(registros)
    if n <= 1:
        return [[0]] if n == 1 else []

    textos = [r["texto_vec"] for r in registros]
    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        analyzer="word",
        token_pattern=_TOKEN_PATTERN_AGRESSIVO,
        sublinear_tf=True,
        min_df=1,
        max_features=120_000,
        norm="l2",
        dtype=np.float32,
    )
    try:
        x_tfidf = vectorizer.fit_transform(textos)
    except ValueError:
        return [[i] for i in range(n)]

    atribuido = [False] * n
    clusters: list[list[int]] = []

    for start_idx in range(0, n, tamanho_bloco):
        end_idx = min(start_idx + tamanho_bloco, n)
        ativos = [idx for idx in range(start_idx, end_idx) if not atribuido[idx]]
        if not ativos:
            continue

        sim_bloco = x_tfidf[ativos].dot(x_tfidf[start_idx:].T).tocsr()
        for local_pos, global_i in enumerate(ativos):
            if atribuido[global_i]:
                continue
            atribuido[global_i] = True
            membros = [global_i]

            r_ini = sim_bloco.indptr[local_pos]
            r_fim = sim_bloco.indptr[local_pos + 1]
            cols = sim_bloco.indices[r_ini:r_fim]
            vals = sim_bloco.data[r_ini:r_fim]

            for rel_j, sim in zip(cols, vals):
                global_j = start_idx + int(rel_j)
                if global_j > global_i and not atribuido[global_j] and float(sim) >= limiar:
                    atribuido[global_j] = True
                    membros.append(global_j)
            clusters.append(membros)

    return clusters


def construir_versao_agressiva(
    clusters_base: dict[str, dict[str, Any]],
    limiar_agressivo: float,
    agrupamento: str,
    tamanho_bloco: int,
) -> tuple[dict[str, dict[str, Any]], dict[str, str]]:
    """Comprime os templates `base` via máscara agressiva + MD5 exato + TF-IDF (1,2)."""
    t0 = time.time()
    masker = TemplateMaskerAgressivo()

    # Passo 1: re-mascarar e colapsar colisões exatas pós-máscara agressiva
    pre_clusters: dict[str, dict[str, Any]] = {}
    md5_base_para_pre: dict[str, str] = {}

    for md5_base, item in clusters_base.items():
        texto_vec, visual_agr = masker.normalizar(item["texto_mascarado"])
        md5_pre = faz_md5(visual_agr)
        md5_base_para_pre[md5_base] = md5_pre

        freq_item = len(item["arquivos"])
        existente = pre_clusters.get(md5_pre)
        if existente is None:
            pre_clusters[md5_pre] = {
                "md5_pre": md5_pre,
                "texto_mascarado": visual_agr,
                "texto_vec": texto_vec,
                "representante": item["representante"],
                "classes": Counter(item["classes"]),
                "template_ids_base": list(item["template_ids_base"]),
                "md5s_base": [md5_base],
                "arquivos": list(item["arquivos"]),
                "melhor_freq": freq_item,
            }
        else:
            existente["arquivos"].extend(item["arquivos"])
            existente["classes"].update(item["classes"])
            existente["template_ids_base"].extend(item["template_ids_base"])
            existente["md5s_base"].append(md5_base)
            if freq_item > existente["melhor_freq"]:
                existente["melhor_freq"] = freq_item
                existente["texto_mascarado"] = visual_agr
                existente["texto_vec"] = texto_vec
                existente["representante"] = item["representante"]

    # Passo 2: particionar por classe principal (ou global) e clusterizar com TF-IDF
    grupos: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for reg in pre_clusters.values():
        classe_principal = reg["classes"].most_common(1)[0][0] if reg["classes"] else "__sem_classe"
        chave_grupo = "__global" if agrupamento == "global" else classe_principal
        grupos[chave_grupo].append(reg)

    clusters_finais: dict[str, dict[str, Any]] = {}
    md5_base_para_agr: dict[str, str] = {}

    for lista_grupo in grupos.values():
        # Ordena por frequência na massa e tamanho do texto para eleger líderes mais representativos
        lista_grupo.sort(
            key=lambda r: (-len(r["arquivos"]), -len(r["texto_mascarado"]), r["md5_pre"])
        )
        grupos_indices = _eleger_clusters_tfidf_grupo(
            registros=lista_grupo,
            limiar=limiar_agressivo,
            tamanho_bloco=tamanho_bloco,
        )

        for idxs in grupos_indices:
            lider = lista_grupo[idxs[0]]
            md5_agr = lider["md5_pre"]
            combinado_classes: Counter[str] = Counter()
            combinado_tids: list[str] = []
            combinado_md5_base: list[str] = []
            combinado_arquivos: list[str] = []

            for i in idxs:
                membro = lista_grupo[i]
                combinado_classes.update(membro["classes"])
                combinado_tids.extend(membro["template_ids_base"])
                combinado_md5_base.extend(membro["md5s_base"])
                combinado_arquivos.extend(membro["arquivos"])

            existente = clusters_finais.get(md5_agr)
            if existente is None:
                clusters_finais[md5_agr] = {
                    "md5": md5_agr,
                    "texto_mascarado": lider["texto_mascarado"],
                    "representante": lider["representante"],
                    "classes": combinado_classes,
                    "template_ids_base": combinado_tids,
                    "md5s_base_absorvidos": combinado_md5_base,
                    "arquivos": combinado_arquivos,
                }
            else:
                existente["classes"].update(combinado_classes)
                existente["template_ids_base"].extend(combinado_tids)
                existente["md5s_base_absorvidos"].extend(combinado_md5_base)
                existente["arquivos"].extend(combinado_arquivos)

            for mb in combinado_md5_base:
                md5_base_para_agr[mb] = md5_agr

    gc.collect()
    print(
        f"[agressivo] {len(clusters_base):,} base -> {len(pre_clusters):,} pos-mascara -> "
        f"{len(clusters_finais):,} pos-tfidf (limiar={limiar_agressivo}, {time.time() - t0:.1f}s)"
    )
    return clusters_finais, md5_base_para_agr


# ---------------------------------------------------------------------------
# Serialização, estatísticas e estimativa de custo Runcrate
# ---------------------------------------------------------------------------

def _percentis_comprimentos(comprimentos: list[int]) -> dict[str, Any]:
    if not comprimentos:
        return {
            "min": 0,
            "p50": 0,
            "p95": 0,
            "p99": 0,
            "max": 0,
            "qtd_acima_12000": 0,
            "qtd_acima_135000": 0,
        }
    ordenados = sorted(comprimentos)
    n = len(ordenados)
    return {
        "min": ordenados[0],
        "p50": ordenados[n // 2],
        "p95": ordenados[min(n - 1, int(n * 0.95))],
        "p99": ordenados[min(n - 1, int(n * 0.99))],
        "max": ordenados[-1],
        "qtd_acima_12000": sum(1 for c in ordenados if c > _LIMITE_CARACTERES_ENVIO_PADRAO),
        "qtd_acima_135000": sum(1 for c in ordenados if c >= _LIMITE_CARACTERES_LONGO),
    }


def _curva_cobertura_top_k(
    contagens_ordenadas: list[int], total_docs: int
) -> dict[str, dict[str, Any]]:
    curva: dict[str, dict[str, Any]] = {}
    if total_docs <= 0:
        return curva
    acumulado = 0
    prefixos: list[int] = []
    for c in contagens_ordenadas:
        acumulado += c
        prefixos.append(acumulado)

    for k in (1000, 5000, 10_000, 25_000, 50_000, 100_000):
        idx = min(k, len(prefixos)) - 1
        cobertos = prefixos[idx] if idx >= 0 else 0
        curva[f"top_{k}"] = {
            "templates_considerados": min(k, len(prefixos)),
            "docs_cobertos": cobertos,
            "cobertura_pct": round((cobertos / total_docs) * 100.0, 2),
        }
    return curva


def _estimar_runcrate(comprimentos: list[int]) -> dict[str, Any]:
    """Estima consumo e custo para `criar_label.py` com `--max-input-chars` 12000 e 4000."""
    n = len(comprimentos)
    if n == 0:
        return {}
    resultado: dict[str, Any] = {
        "nota": (
            "Estimativa baseada nas taxas observadas em label_metrics.jsonl "
            "(DeepSeek-V4-Flash via Runcrate, ~768 tokens cacheados do system prompt "
            "e ~4 chars/token para texto novo)."
        ),
        "cenarios": {},
    }
    for cap in (12_000, 4_000):
        tokens_novos = sum(min(c, cap) / 4.0 for c in comprimentos)
        tokens_cacheados = n * _TOKENS_PROMPT_CACHEADO_EST
        tokens_saida = n * _TOKENS_COMPLETION_EST
        custo_usd = (
            tokens_novos * _TAXA_PROMPT_NAO_CACHEADO_USD
            + tokens_cacheados * _TAXA_PROMPT_CACHEADO_USD
            + tokens_saida * _TAXA_COMPLETION_USD
        )
        resultado["cenarios"][f"max_input_chars_{cap}"] = {
            "chamadas_api": n,
            "tokens_prompt_novos_est": int(round(tokens_novos)),
            "tokens_prompt_cacheados_est": tokens_cacheados,
            "tokens_completion_est": tokens_saida,
            "custo_estimado_usd": round(custo_usd, 4),
        }
    return resultado


def emitir_versao(
    *,
    massa_rotulo: str,
    versao: str,
    dados_massa: dict[str, Any],
    clusters: dict[str, dict[str, Any]],
    doc_para_tpl_base: dict[str, tuple[str, str, str]],
    md5_base_para_alvo: dict[str, str] | None,
    saida_versao: Path,
    max_chars_envio: int,
    max_chars_filtro: int,
    parametros_extra: dict[str, Any],
) -> tuple[dict[str, Any], set[str]]:
    """Grava os 4 artefatos de uma versão (`base` ou `agressivo`) e devolve o manifesto."""
    saida_versao.mkdir(parents=True, exist_ok=True)
    docs_lista: list[tuple[str, str]] = dados_massa["docs_lista"]
    total_docs_massa = len(docs_lista)

    # Ordena templates pelo impacto na massa (maior frequência primeiro)
    itens_ordenados = sorted(
        clusters.values(),
        key=lambda c: (-len(c["arquivos"]), -len(c["texto_mascarado"]), c["md5"]),
    )

    templates_input: dict[str, str] = {}
    catalogo_registros: list[dict[str, Any]] = []
    filtrados_por_tamanho = 0
    comprimentos_brutos: list[int] = []
    comprimentos_envio: list[int] = []
    contagens_docs: list[int] = []

    for item in itens_ordenados:
        texto_limpo = tira_acentos_limpo(item["texto_mascarado"])
        if max_chars_filtro > 0 and len(texto_limpo) >= max_chars_filtro:
            filtrados_por_tamanho += 1
            continue

        md5 = item["md5"]
        texto_envio = recortar_cabeca_cauda(texto_limpo, max_chars_envio)
        templates_input[md5] = texto_envio

        classes_cnt: Counter[str] = item["classes"]
        classe_principal = classes_cnt.most_common(1)[0][0] if classes_cnt else "__sem_classe"
        qtd_docs = len(item["arquivos"])
        comprimentos_brutos.append(len(texto_limpo))
        comprimentos_envio.append(len(texto_envio))
        contagens_docs.append(qtd_docs)

        md5s_base = sorted(set(item.get("md5s_base_absorvidos") or [md5]))
        tids_base = sorted(set(item["template_ids_base"]))
        catalogo_registros.append(
            {
                "md5": md5,
                "total_docs_massa": qtd_docs,
                "classe_principal": classe_principal,
                "classes": dict(classes_cnt.most_common()),
                "template_ids_base": tids_base,
                "md5s_base_absorvidos": md5s_base,
                "representante": item["representante"],
                "chars": len(texto_limpo),
                "chars_envio": len(texto_envio),
                "maior_que_135k": len(texto_limpo) >= _LIMITE_CARACTERES_LONGO,
            }
        )

    mapa_docs_registros: list[dict[str, Any]] = []
    docs_cobertos = 0
    docs_sem_match = 0
    docs_filtrados = 0

    for nome_arq, tipo_doc in docs_lista:
        hit = doc_para_tpl_base.get(nome_arq)
        if hit is None:
            docs_sem_match += 1
            mapa_docs_registros.append(
                {
                    "nome_do_arquivo": nome_arq,
                    "tipo_documento": tipo_doc,
                    "md5": None,
                    "md5_base": None,
                    "template_id_base": None,
                }
            )
            continue

        md5_base, _, tid_base = hit
        md5_final = md5_base_para_alvo.get(md5_base, md5_base) if md5_base_para_alvo else md5_base
        if md5_final not in templates_input:
            docs_filtrados += 1
            md5_final_out: str | None = None
        else:
            docs_cobertos += 1
            md5_final_out = md5_final

        mapa_docs_registros.append(
            {
                "nome_do_arquivo": nome_arq,
                "tipo_documento": tipo_doc,
                "md5": md5_final_out,
                "md5_base": md5_base,
                "template_id_base": tid_base,
            }
        )

    gravar_json_atomico(saida_versao / "templates_input.json", templates_input, indent=2)
    gravar_jsonl_atomico(saida_versao / "catalogo_templates.jsonl", catalogo_registros)
    gravar_jsonl_atomico(saida_versao / "mapa_documento_para_md5.jsonl", mapa_docs_registros)

    n_templates = len(templates_input)
    taxa_compressao = (1.0 - (n_templates / max(1, docs_cobertos))) * 100.0
    manifesto = {
        "criado_em": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "massa": massa_rotulo,
        "versao": versao,
        "secao": "secoes.corpo",
        "profiling_origem": str(dados_massa["profiling_path"]),
        "docs_massa": total_docs_massa,
        "docs_cobertos": docs_cobertos,
        "docs_sem_match": docs_sem_match,
        "docs_filtrados_por_tamanho": docs_filtrados,
        "cobertura_pct": round((docs_cobertos / max(1, total_docs_massa)) * 100.0, 2),
        "templates_unicos": n_templates,
        "templates_filtrados_por_tamanho": filtrados_por_tamanho,
        "taxa_compressao_pct": round(taxa_compressao, 2),
        "chars_stats_bruto": _percentis_comprimentos(comprimentos_brutos),
        "chars_stats_envio": _percentis_comprimentos(comprimentos_envio),
        "cobertura_top_k": _curva_cobertura_top_k(contagens_docs, docs_cobertos),
        "estimativa_runcrate": _estimar_runcrate(comprimentos_envio),
        "parametros": {
            "max_chars_envio": max_chars_envio,
            "max_chars_filtro": max_chars_filtro,
            **parametros_extra,
        },
        "arquivos_gerados": {
            "templates_input_json": str(saida_versao / "templates_input.json"),
            "catalogo_templates_jsonl": str(saida_versao / "catalogo_templates.jsonl"),
            "mapa_documento_para_md5_jsonl": str(saida_versao / "mapa_documento_para_md5.jsonl"),
        },
    }
    gravar_json_atomico(saida_versao / "manifesto.json", manifesto, indent=2)
    print(
        f"[emitido] {massa_rotulo}/{versao}: docs_cobertos={docs_cobertos:,}/{total_docs_massa:,} "
        f"| templates={n_templates:,} | compressao={taxa_compressao:.2f}% -> {saida_versao}"
    )
    return manifesto, set(templates_input.keys())


# ---------------------------------------------------------------------------
# Orquestração e CLI
# ---------------------------------------------------------------------------

def construir_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Extrai templates de secoes.corpo cruzados com massas dapt_mlm_* "
            "para rotulagem LLM (versão base e versão agressiva) com chaves MD5."
        )
    )
    parser.add_argument("--mapa-corpo", type=Path, default=MAPA_CORPO_PADRAO)
    parser.add_argument("--dir-massas", type=Path, default=DIR_DATASET_CREATOR)
    parser.add_argument("--massas", nargs="+", default=["250000", "200000"])
    parser.add_argument("--saida-base", type=Path, default=SAIDA_BASE_PADRAO)
    parser.add_argument(
        "--modo",
        choices=("base", "agressivo", "ambos"),
        default="ambos",
        help="Versões a gerar por massa.",
    )
    parser.add_argument("--limiar-agressivo", type=float, default=0.60)
    parser.add_argument(
        "--agrupamento-agressivo",
        choices=("classe", "global"),
        default="classe",
        help="Escopo da re-clusterização TF-IDF no modo agressivo.",
    )
    parser.add_argument("--tamanho-bloco", type=int, default=2000)
    parser.add_argument(
        "--max-chars-envio",
        type=int,
        default=0,
        help="Se > 0, aplica recorte cabeça+cauda no texto gravado em templates_input.json.",
    )
    parser.add_argument(
        "--max-chars-filtro",
        type=int,
        default=0,
        help="Se > 0, exclui templates com comprimento bruto >= N caracteres.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Se > 0, lê apenas os primeiros N documentos de cada massa (sonda).",
    )
    parser.add_argument("--confirmar", action="store_true")
    return parser


def main() -> int:
    t0 = time.time()
    args = construir_parser().parse_args()
    validar_caminhos(args.saida_base, args.limit, args.confirmar)

    dados_massas, doc_para_massas = carregar_massas(
        especificacoes=args.massas,
        dir_massas=args.dir_massas,
        limit=args.limit,
    )
    clusters_por_massa, doc_para_tpl_massa, total_templates_mapa = cruzar_mapa_corpo_streaming(
        mapa_corpo_path=args.mapa_corpo,
        dados_massas=dados_massas,
        doc_para_massas=doc_para_massas,
    )

    resumo_massas: dict[str, dict[str, Any]] = {}
    chaves_por_versao: dict[str, dict[str, set[str]]] = defaultdict(dict)

    for massa_rotulo, dados_m in dados_massas.items():
        resumo_massas[massa_rotulo] = {}
        clusters_base = clusters_por_massa[massa_rotulo]
        doc_para_tpl_base = doc_para_tpl_massa[massa_rotulo]
        dir_massa_saida = args.saida_base / massa_rotulo

        if args.modo in ("base", "ambos"):
            man_base, keys_base = emitir_versao(
                massa_rotulo=massa_rotulo,
                versao="base",
                dados_massa=dados_m,
                clusters=clusters_base,
                doc_para_tpl_base=doc_para_tpl_base,
                md5_base_para_alvo=None,
                saida_versao=dir_massa_saida / "base",
                max_chars_envio=args.max_chars_envio,
                max_chars_filtro=args.max_chars_filtro,
                parametros_extra={"limiar_tfidf_origem": 0.80},
            )
            resumo_massas[massa_rotulo]["base"] = {
                "docs_massa": man_base["docs_massa"],
                "docs_cobertos": man_base["docs_cobertos"],
                "templates_unicos": man_base["templates_unicos"],
                "taxa_compressao_pct": man_base["taxa_compressao_pct"],
                "estimativa_runcrate": man_base["estimativa_runcrate"],
            }
            chaves_por_versao["base"][massa_rotulo] = keys_base

        if args.modo in ("agressivo", "ambos"):
            clusters_agr, md5_base_para_agr = construir_versao_agressiva(
                clusters_base=clusters_base,
                limiar_agressivo=args.limiar_agressivo,
                agrupamento=args.agrupamento_agressivo,
                tamanho_bloco=args.tamanho_bloco,
            )
            man_agr, keys_agr = emitir_versao(
                massa_rotulo=massa_rotulo,
                versao="agressivo",
                dados_massa=dados_m,
                clusters=clusters_agr,
                doc_para_tpl_base=doc_para_tpl_base,
                md5_base_para_alvo=md5_base_para_agr,
                saida_versao=dir_massa_saida / "agressivo",
                max_chars_envio=args.max_chars_envio,
                max_chars_filtro=args.max_chars_filtro,
                parametros_extra={
                    "limiar_agressivo": args.limiar_agressivo,
                    "agrupamento_agressivo": args.agrupamento_agressivo,
                    "tamanho_bloco": args.tamanho_bloco,
                    "ngram_range": [1, 2],
                },
            )
            resumo_massas[massa_rotulo]["agressivo"] = {
                "docs_massa": man_agr["docs_massa"],
                "docs_cobertos": man_agr["docs_cobertos"],
                "templates_unicos": man_agr["templates_unicos"],
                "taxa_compressao_pct": man_agr["taxa_compressao_pct"],
                "estimativa_runcrate": man_agr["estimativa_runcrate"],
            }
            chaves_por_versao["agressivo"][massa_rotulo] = keys_agr

    sobreposicao_md5: dict[str, Any] = {}
    rotulos_massa = list(dados_massas.keys())
    if len(rotulos_massa) >= 2:
        for versao, mapa_sets in chaves_por_versao.items():
            uniao = set().union(*mapa_sets.values())
            intersec = set.intersection(*mapa_sets.values())
            sobreposicao_md5[versao] = {
                "massas_comparadas": rotulos_massa,
                "uniao_templates_unicos": len(uniao),
                "intersecao_templates": len(intersec),
                "economia_chamadas_compartilhando_labels": sum(len(s) for s in mapa_sets.values())
                - len(uniao),
            }

    resumo = {
        "criado_em": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "mapa_corpo_origem": str(args.mapa_corpo),
        "total_templates_lidos_mapa_corpo": total_templates_mapa,
        "limit_por_massa": args.limit,
        "tempo_total_segundos": round(time.time() - t0, 2),
        "massas": resumo_massas,
        "sobreposicao_md5_entre_massas": sobreposicao_md5,
    }
    gravar_json_atomico(args.saida_base / "resumo_cruzamento.json", resumo, indent=2)
    print(f"[concluido] resumo gravado em {args.saida_base / 'resumo_cruzamento.json'} ({resumo['tempo_total_segundos']}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
