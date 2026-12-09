#!/usr/bin/env python3
"""Pipeline unificado de deduplicação jurídica: Template Masking (Drain-like) + TF-IDF.

Consolida em um único módulo auditável as competências antes dispersas em seis scripts:
  1. Auditoria morfológica prévia do profiling (PyArrow com fallback streaming em Python);
  2. Mineração automática de regras de Template Masking inspirada em Drain (He et al., 2017)
     para qualquer seção (`corpo`, `cabecalho`, `assinatura_rodape`), sem listar pastas de 1M;
  3. Clusterização intra-classe por TF-IDF L2 (n-grams 2–4) + Leader Clustering em blocos
     com Template Masking pré-compilado (seção `corpo` e seção `cabecalho`);
  4. Interpolação / permutação única `corpo x cabecalho`, emitindo o mapa consolidado,
     a lista plana de representantes únicos e um manifesto reproduzível.

Referências teóricas:
  - Lee et al. (ACL 2022): deduplicação reduz memorização verbatim e melhora perplexidade.
  - He et al. (IEEE ICWS 2017 — Drain): normalização de campos variáveis por Template Masking
    e agrupamento por comprimento de estrutura antes da extração de templates.
  - Needleman & Wunsch (1970) / Hirschberg (1975): justifica evitar alinhamento global O(N^2),
    restringindo a similaridade de cosseno esparsa a blocos dentro de cada classe documental.

Nota terminológica:
  Template Masking (normalização determinística de entidades na deduplicação) não se confunde
  com Dynamic Masking (mascaramento estocástico [MASK] por época no treino MLM — RoBERTa).

Diretório base padrão de saída (depósito NFS do experimento):
  $TCC_DEPOSITO/m2_dataset/dataset_creator/deduplicacao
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
import random
import re
import sys
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from decimal import Decimal, ROUND_HALF_UP
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer

_AQUI = Path(__file__).resolve().parent
_BASE_COMUM = _AQUI.parent
if str(_BASE_COMUM) not in sys.path:
    sys.path.insert(1, str(_BASE_COMUM))

from protocolo import REPO, em_demiurgo  # noqa: E402

DEPOSITO_EXPERIMENTO = adiado(lambda: deposito('m2_dataset', 'dataset_creator'))
_CORPUS_DAPT_RAIZ = adiado(lambda: deposito('m3_dapt', 'adaptacao', 'corpus_dapt'))
def perfil_dir_padrao() -> Path:
    cheio = _CORPUS_DAPT_RAIZ / "corpus_1042000"
    if (cheio / "profiling_corpus.jsonl").is_file():
        return cheio
    return _CORPUS_DAPT_RAIZ


PERFIL_DIR_PADRAO = adiado(perfil_dir_padrao)
PROFILING_PADRAO = adiado(lambda: perfil_dir_padrao() / "profiling_corpus.jsonl")
PROFILING_MINI_PADRAO = adiado(lambda: perfil_dir_padrao() / "profiling_corpus_mini.jsonl")
ORIGEM_ACERVO_PADRAO = adiado(lambda: acervo('segmentados', 'json'))
ORIGEM_MINI_PADRAO = REPO / "dados_experimentos_mini" / "segmentados" / "json"

LIMITE_SONDA = 20_000
SECOES_VALIDAS = ("corpo", "cabecalho", "assinatura_rodape")

# ---------------------------------------------------------------------------
# Catálogo determinístico de regras de Template Masking (inspirado em Drain)
# ---------------------------------------------------------------------------

REGRAS_BASE_COMUNS: tuple[tuple[str, str], ...] = (
    # Número de processo CNJ (ex: 0001234-56.2023.4.03.6100)
    (r"\b\d{7}-\d{2}\.\d{4}\.\d\.\d{2}\.\d{4}\b", "<NUM_PROCESSO>"),
    # CPF e CNPJ
    (r"\b\d{3}\.\d{3}\.\d{3}-\d{2}\b", "<CPF>"),
    (r"\b\d{2}\.\d{3}\.\d{3}/\d{4}-\d{2}\b", "<CNPJ>"),
    # OAB (ex: OAB/SP 123.456)
    (r"\bOAB/[A-Z]{2}\s*[\d\.]+\b", "<OAB>"),
    # IDs, folhas, eventos e movimentações
    (r"\b(?:id|fls|evento|mov)\.?\s*\d+(?:\s*(?:a|e|-)\s*\d+)?\b", "<REF_DOC>"),
    # Prazos em dias
    (r"\b\d+\s*(?:\([a-zA-ZÀ-ÿ\s]+\))?\s*dias(?:\s+(?:úteis|corridos))?\b", "<PRAZO>"),
    # Valores monetários
    (r"R\$\s*[\d\.,]+", "<VALOR>"),
    # Datas por extenso e numéricas
    (r"\b\d{1,2}\s+de\s+[a-zA-ZçÇ]+\s+de\s+\d{4}\b", "<DATA>"),
    (r"\b\d{1,2}/\d{1,2}/\d{2,4}\b", "<DATA>"),
    # CEP
    (r"\b\d{5}-\d{3}\b", "<CEP>"),
)

REGRAS_CABECALHO_PJE: tuple[tuple[str, str], ...] = (
    # Campos chave-valor estruturados do PJe/TRF3
    (r"(RELATOR\s*:\s*)([^\n]+)", r"\1<RELATOR>"),
    (r"(RECORRENTE\s*:\s*)([^\n]+)", r"\1<RECORRENTE>"),
    (r"(RECORRIDO\s*:\s*)([^\n]+)", r"\1<RECORRIDO>"),
    (r"(AUTOR\s*:\s*)([^\n]+)", r"\1<AUTOR>"),
    (r"(R[ÉE]U\s*:\s*)([^\n]+)", r"\1<REU>"),
    (r"(PROCURADOR\s*:\s*)([^\n]+)", r"\1<PROCURADOR>"),
    (r"(APELANTE\s*:\s*)([^\n]+)", r"\1<APELANTE>"),
    (r"(APELADO\s*:\s*)([^\n]+)", r"\1<APELADO>"),
    (r"(IMPETRANTE\s*:\s*)([^\n]+)", r"\1<IMPETRANTE>"),
    (r"(IMPETRADO\s*:\s*)([^\n]+)", r"\1<IMPETRADO>"),
    (r"(EXEQUENTE\s*:\s*)([^\n]+)", r"\1<EXEQUENTE>"),
    (r"(EXECUTADO\s*:\s*)([^\n]+)", r"\1<EXECUTADO>"),
    (r"(SUCEDIDO\s*:\s*)([^\n]+)", r"\1<SUCEDIDO>"),
    (r"(SUCESSOR\s*:\s*)([^\n]+)", r"\1<SUCESSOR>"),
    (r"(TERCEIRO\s+INTERESSADO\s*:\s*)([^\n]+)", r"\1<TERCEIRO_INTERESSADO>"),
    (r"(REPRESENTANTE\s*:\s*)([^\n]+)", r"\1<REPRESENTANTE>"),
    (r"(FISCAL\s+DA\s+LEI\s*:\s*)([^\n]+)", r"\1<FISCAL_DA_LEI>"),
    (r"(PARTE\s+AUTORA\s*:\s*)([^\n]+)", r"\1<PARTE_AUTORA>"),
    (r"(P[óo]lo\s+Ativo(?:\s+IMPETRANTE)?\s*:\s*)([^\n]+)", r"\1<POLO_ATIVO>"),
    (r"(P[óo]lo\s+Passivo(?:\s+IMPETRADO)?\s*:\s*)([^\n]+)", r"\1<POLO_PASSIVO>"),
    (r"(Data\s+da\s+Distribui[çc][ãa]o\s*:\s*)([^\n]+)", r"\1<DATA_DISTRIBUICAO>"),
    (r"(Telefone\s*:\s*)([^\n]+)", r"\1<TELEFONE>"),
    # Advogados das partes
    (r"(Advogados?\s+do\(a\)\s+[A-ZÀ-Ÿ\s]+\s*:\s*)([^\n]+)", r"\1<ADVOGADOS_PARTE>"),
    # Contextos geográficos/institucionais (suporta acento e mojibake comum no PJe)
    (r"(Subse[çc][ãa]o\s+Judici(?:á|Ã¡)ria\s+de\s+)([^\n]+)", r"\1<SUBSECAO_JUDICIARIA>"),
    (r"(Juizados?\s+Especiais?\s+Federais?\s+(?:d[aeo]\s+)?)([^\n]+)", r"\1<JEF_LOCAL>"),
    (r"(Turma\s+Recursal\s+d[aeo]\s+)([^\n]+)", r"\1<TURMA_RECURSAL>"),
    (r"(<NUM_PROCESSO>\s*/\s*)(.+?)(\s+Vara\s+Gabinete)", r"\1<NUM_VARA>\3"),
)

_RE_PONTUACAO_SOLTA = re.compile(r"[^\w\s<>]")
_RE_ESPACOS = re.compile(r"\s+")
# Preserva placeholders <...> como tokens atômicos no TF-IDF (sem perder os delimitadores).
_TOKEN_PATTERN_TFIDF = r"(?u)<[a-z0-9_]+>|\b\w\w+\b"


@dataclass(frozen=True)
class RegraCompilada:
    padrao_str: str
    substituicao: str
    regex: re.Pattern[str]


class TemplateMasker:
    """Normalizador pré-compilado de Template Masking por seção documental."""

    def __init__(
        self,
        perfil: str = "corpo",
        regras_extras: Sequence[tuple[str, str]] | None = None,
    ) -> None:
        brutas: list[tuple[str, str]] = list(REGRAS_BASE_COMUNS)
        if perfil == "cabecalho":
            brutas.extend(REGRAS_CABECALHO_PJE)
        if regras_extras:
            brutas.extend(regras_extras)

        compiladas: list[RegraCompilada] = []
        vistos: set[tuple[str, str]] = set()
        for padrao, repl in brutas:
            chave = (padrao, repl)
            if chave in vistos:
                continue
            vistos.add(chave)
            compiladas.append(
                RegraCompilada(
                    padrao_str=padrao,
                    substituicao=repl,
                    regex=re.compile(padrao, flags=re.IGNORECASE),
                )
            )
        self.perfil = perfil
        self.regras: tuple[RegraCompilada, ...] = tuple(compiladas)

    def mascarar_visual(self, texto: str) -> str:
        resultado = texto
        for regra in self.regras:
            resultado = regra.regex.sub(regra.substituicao, resultado)
        return resultado

    def normalizar(self, texto: str) -> tuple[str, str]:
        """Retorna (texto_para_vetorizacao_tfidf, template_visual)."""
        template_visual = self.mascarar_visual(texto)
        texto_vetor = template_visual.lower()
        texto_vetor = _RE_PONTUACAO_SOLTA.sub(" ", texto_vetor)
        texto_vetor = _RE_ESPACOS.sub(" ", texto_vetor).strip()
        return texto_vetor, template_visual


# ---------------------------------------------------------------------------
# Utilitários de I/O atômico, segurança de ambiente e extração de seções
# ---------------------------------------------------------------------------

def gravar_json_atomico(caminho: Path, payload: Any, indent: int | None = 2) -> None:
    caminho.parent.mkdir(parents=True, exist_ok=True)
    tmp = caminho.with_name(f".{caminho.name}.{os.getpid()}.tmp")
    try:
        with tmp.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=indent, ensure_ascii=False)
            handle.write("\n")
        os.replace(tmp, caminho)
    except Exception:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
        raise


def gravar_linhas_atomico(caminho: Path, linhas: Iterable[str]) -> int:
    caminho.parent.mkdir(parents=True, exist_ok=True)
    tmp = caminho.with_name(f".{caminho.name}.{os.getpid()}.tmp")
    total = 0
    try:
        with tmp.open("w", encoding="utf-8") as handle:
            for item in linhas:
                handle.write(f"{item}\n")
                total += 1
        os.replace(tmp, caminho)
        return total
    except Exception:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
        raise


def sha256_arquivo(caminho: Path, chunk_bytes: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with caminho.open("rb") as handle:
        while bloco := handle.read(chunk_bytes):
            h.update(bloco)
    return h.hexdigest()


def validar_ambiente_e_caminhos(
    profiling: Path | None,
    origem_jsons: Path | None,
    saida_base: Path,
    limit: int,
    confirmar: bool,
) -> bool:
    """Aplica as travas de segurança do protocolo (Demiurgo vs. Neuron e depósito NFS).

    Retorna True se a execução está em modo sonda (recorte pequeno / mini).
    """
    texto_saida = str(saida_base.resolve())
    for proibido in ("dados_experimentos", "/datasets", "/volume/sdb2"):
        if proibido in texto_saida:
            raise SystemExit(
                f"Destino proibido ({saida_base}). "
                f"Grave dentro de {DEPOSITO_EXPERIMENTO} ou de uma pasta temporária de teste."
            )

    eh_mini_perfil = profiling is not None and "mini" in profiling.name.lower()
    eh_mini_origem = origem_jsons is not None and (
        "dados_experimentos_mini" in str(origem_jsons) or str(origem_jsons).startswith("/tmp")
    )
    eh_sonda = eh_mini_perfil or eh_mini_origem or (0 < limit <= LIMITE_SONDA)

    if em_demiurgo():
        if profiling is not None and profiling.name == "profiling_corpus.jsonl" and (
            limit == 0 or limit > LIMITE_SONDA
        ):
            raise SystemExit(
                "No Demiurgo-dev use profiling_corpus_mini.jsonl ou --limit <= 20000. "
                "O passe integral sobre 1.041.566 documentos fica no servidor Neuron (192.168.15.15)."
            )
        if origem_jsons is not None and not eh_mini_origem and (limit == 0 or limit > LIMITE_SONDA):
            if "dados_experimentos" in str(origem_jsons) or str(origem_jsons).startswith("/datasets"):
                raise SystemExit(
                    "No Demiurgo-dev o acesso ao acervo completo é limitado a --limit <= 20000. "
                    "Execute o passe integral no servidor Neuron (192.168.15.15)."
                )

    if not eh_sonda and not confirmar:
        raise SystemExit(
            "Passe integral (> 20.000 documentos) exige --confirmar para evitar gravação acidental no depósito."
        )

    return eh_sonda


def extrair_secao_documento(dados: dict[str, Any], secao: str) -> str:
    secoes = dados.get("secoes")
    if isinstance(secoes, dict):
        valor = secoes.get(secao)
        if isinstance(valor, str):
            return valor.strip()
    texto_dict = dados.get("texto")
    if isinstance(texto_dict, dict):
        valor = texto_dict.get(secao)
        if isinstance(valor, str):
            return valor.strip()
    direto = dados.get(secao)
    if isinstance(direto, str):
        return direto.strip()
    if secao == "corpo" and isinstance(dados.get("text"), str):
        return dados["text"].strip()
    return ""


def carregar_regras_extras_json(caminho: Path | None) -> list[tuple[str, str]]:
    if caminho is None:
        return []
    bruto = json.loads(caminho.read_text(encoding="utf-8"))
    itens = bruto.get("regras", bruto) if isinstance(bruto, dict) else bruto
    regras: list[tuple[str, str]] = []
    for item in itens:
        if isinstance(item, dict) and "padrao" in item and "substituicao" in item:
            regras.append((str(item["padrao"]), str(item["substituicao"])))
        elif isinstance(item, (list, tuple)) and len(item) == 2:
            regras.append((str(item[0]), str(item[1])))
    return regras


def iterar_profiling(
    caminho_profiling: Path,
    limit: int = 0,
) -> Iterable[dict[str, Any]]:
    lidos = 0
    with caminho_profiling.open("r", encoding="utf-8") as handle:
        for linha in handle:
            linha_str = linha.strip()
            if not linha_str:
                continue
            yield json.loads(linha_str)
            lidos += 1
            if limit > 0 and lidos >= limit:
                break


def _arredondar_half_up(valor: float, casas: int) -> float:
    quant = Decimal("1") if casas <= 0 else Decimal(f"1e-{casas}")
    return float(Decimal(str(valor)).quantize(quant, rounding=ROUND_HALF_UP))


# ---------------------------------------------------------------------------
# Competência 1: Auditoria morfológica prévia (substitui relatorio_deduplicacao.py)
# ---------------------------------------------------------------------------

def auditar_duplicacoes_morfologicas(
    caminho_profiling: Path,
    diretorio_saida: Path,
    arredondar_decimais: int = 1,
    max_exemplos_por_cluster: int = 5,
    tamanho_bloco_mb: int = 64,
    limit: int = 0,
) -> dict[str, Any]:
    """Audita clusters morfológicos (tipo, round(palavras_gt3), round(unicas_gt3)).

    Usa PyArrow C++ quando instalado e sem --limit; cai automaticamente para
    streaming em Python puro caso contrário (ex.: ambiente Demiurgo sem PyArrow).
    """
    t0 = time.time()
    diretorio_saida.mkdir(parents=True, exist_ok=True)
    if not caminho_profiling.exists():
        raise FileNotFoundError(f"Profiling não encontrado: {caminho_profiling}")

    motor = "python_streaming"
    agrupado: dict[str, dict[tuple[float, float], list[Any]]] = defaultdict(dict)
    totais_por_tipo: Counter[str] = Counter()
    total_linhas = 0

    usar_pyarrow = False
    if limit == 0:
        try:
            import pyarrow as pa
            import pyarrow.compute as pc
            import pyarrow.json as paj

            usar_pyarrow = True
        except ImportError:
            usar_pyarrow = False

    if usar_pyarrow:
        motor = "pyarrow"
        schema_leitura = pa.schema(
            [
                ("tipo_documento", pa.string()),
                ("palavras_gt3", pa.float64()),
                ("unicas_gt3", pa.float64()),
                ("temperatura_documento", pa.float64()),
                ("nome_do_arquivo", pa.string()),
            ]
        )
        tabela = paj.read_json(
            caminho_profiling,
            read_options=paj.ReadOptions(
                use_threads=True, block_size=tamanho_bloco_mb * 1024 * 1024
            ),
            parse_options=paj.ParseOptions(explicit_schema=schema_leitura),
        )
        total_linhas = tabela.num_rows
        tabela = tabela.append_column(
            "p_round",
            pc.round(tabela["palavras_gt3"], ndigits=arredondar_decimais, round_mode="half_up"),
        )
        tabela = tabela.append_column(
            "u_round",
            pc.round(tabela["unicas_gt3"], ndigits=arredondar_decimais, round_mode="half_up"),
        )
        tipos_unicos = sorted(
            t for t in pc.unique(tabela["tipo_documento"]).to_pylist() if t is not None
        )
        resumo_global = _emitir_relatorios_pyarrow(
            tabela=tabela,
            tipos_unicos=tipos_unicos,
            caminho_profiling=caminho_profiling,
            diretorio_saida=diretorio_saida,
            max_exemplos_por_cluster=max_exemplos_por_cluster,
            motor=motor,
            t0=t0,
        )
        return resumo_global

    # Fallback streaming em Python puro (O(N), baixa RAM, funciona sem pyarrow)
    for reg in iterar_profiling(caminho_profiling, limit=limit):
        total_linhas += 1
        tipo = reg.get("tipo_documento")
        nome = reg.get("nome_do_arquivo")
        p_val = reg.get("palavras_gt3")
        u_val = reg.get("unicas_gt3")
        if tipo is None or nome is None or p_val is None or u_val is None:
            continue
        tipo_s = str(tipo)
        totais_por_tipo[tipo_s] += 1
        chave = (
            _arredondar_half_up(float(p_val), arredondar_decimais),
            _arredondar_half_up(float(u_val), arredondar_decimais),
        )
        temp = reg.get("temperatura_documento")
        bucket = agrupado[tipo_s].get(chave)
        if bucket is None:
            # [count, soma_temp, n_temp, exemplos]
            agrupado[tipo_s][chave] = [
                1,
                float(temp) if temp is not None else 0.0,
                1 if temp is not None else 0,
                [str(nome)],
            ]
        else:
            bucket[0] += 1
            if temp is not None:
                bucket[1] += float(temp)
                bucket[2] += 1
            if len(bucket[3]) < max_exemplos_por_cluster:
                bucket[3].append(str(nome))

    tipos_unicos = sorted(totais_por_tipo.keys())
    resumo_global: dict[str, Any] = {
        "arquivo_analisado": str(caminho_profiling),
        "motor": motor,
        "arredondar_decimais": arredondar_decimais,
        "total_documentos_corpus": total_linhas,
        "total_tipos": len(tipos_unicos),
        "total_excesso_eliminavel_morfologico": 0,
        "taxa_redundancia_global_morfologica": "0.00%",
        "classes": {},
    }

    excesso_global = 0
    for tipo in tipos_unicos:
        total_docs_tipo = totais_por_tipo[tipo]
        buckets_tipo = agrupado[tipo]
        clusters_duplicados = []
        total_redundantes = 0
        templates_dup = 0

        for (p_val, u_val), (count, soma_t, n_t, exemplos) in buckets_tipo.items():
            if count > 1:
                templates_dup += 1
                total_redundantes += count - 1
                temp_media = round(soma_t / n_t, 4) if n_t > 0 else None
                clusters_duplicados.append(
                    {
                        "template_chave": {
                            "palavras_gt3_aproximado": p_val,
                            "unicas_gt3_aproximado": u_val,
                        },
                        "total_ocorrencias": count,
                        "excesso_eliminavel": count - 1,
                        "temperatura_media": temp_media,
                        "exemplos_arquivos": exemplos,
                    }
                )

        clusters_duplicados.sort(key=lambda x: x["total_ocorrencias"], reverse=True)
        excesso_global += total_redundantes
        taxa = (total_redundantes / max(1, total_docs_tipo)) * 100.0

        nome_arq = _sanitizar_nome_arquivo(tipo) + ".json"
        gravar_json_atomico(
            diretorio_saida / nome_arq,
            {
                "tipo_documento": tipo,
                "total_documentos_na_classe": total_docs_tipo,
                "total_templates_unicos": len(buckets_tipo),
                "templates_com_multiplas_ocorrencias": templates_dup,
                "documentos_redundantes_eliminaveis": total_redundantes,
                "taxa_redundancia_potencial": f"{taxa:.2f}%",
                "top_clusters_duplicados": clusters_duplicados,
            },
        )
        resumo_global["classes"][tipo] = {
            "total_docs": total_docs_tipo,
            "templates_unicos": len(buckets_tipo),
            "excesso_eliminavel": total_redundantes,
            "taxa_redundancia": f"{taxa:.2f}%",
            "relatorio_individual": nome_arq,
        }

    resumo_global["total_excesso_eliminavel_morfologico"] = excesso_global
    resumo_global["taxa_redundancia_global_morfologica"] = (
        f"{(excesso_global / max(1, total_linhas)) * 100.0:.2f}%"
    )
    resumo_global["tempo_segundos"] = round(time.time() - t0, 2)
    gravar_json_atomico(diretorio_saida / "_SUMARIO_GERAL_DUPLICACOES.json", resumo_global)
    print(
        f"[auditoria:{motor}] docs={total_linhas:,} | classes={len(tipos_unicos)} | "
        f"excesso_morfologico={excesso_global:,} ({resumo_global['taxa_redundancia_global_morfologica']}) "
        f"em {resumo_global['tempo_segundos']}s"
    )
    return resumo_global


def _emitir_relatorios_pyarrow(
    tabela: Any,
    tipos_unicos: list[str],
    caminho_profiling: Path,
    diretorio_saida: Path,
    max_exemplos_por_cluster: int,
    motor: str,
    t0: float,
) -> dict[str, Any]:
    import pyarrow.compute as pc

    total_linhas = tabela.num_rows
    resumo_global: dict[str, Any] = {
        "arquivo_analisado": str(caminho_profiling),
        "motor": motor,
        "total_documentos_corpus": total_linhas,
        "total_tipos": len(tipos_unicos),
        "total_excesso_eliminavel_morfologico": 0,
        "taxa_redundancia_global_morfologica": "0.00%",
        "classes": {},
    }
    excesso_global = 0
    for tipo in tipos_unicos:
        tabela_tipo = tabela.filter(pc.equal(tabela["tipo_documento"], tipo))
        total_docs_tipo = tabela_tipo.num_rows
        if total_docs_tipo == 0:
            continue
        agrupamento = tabela_tipo.group_by(["p_round", "u_round"]).aggregate(
            [
                ("nome_do_arquivo", "count"),
                ("nome_do_arquivo", "list"),
                ("temperatura_documento", "mean"),
            ]
        )
        p_vals = agrupamento["p_round"].to_pylist()
        u_vals = agrupamento["u_round"].to_pylist()
        contagens = agrupamento["nome_do_arquivo_count"].to_pylist()
        arquivos_listas = agrupamento["nome_do_arquivo_list"].to_pylist()
        temp_medias = agrupamento["temperatura_documento_mean"].to_pylist()

        clusters_duplicados = []
        total_redundantes = 0
        templates_dup = 0
        for p_val, u_val, count, arqs, temp_m in zip(
            p_vals, u_vals, contagens, arquivos_listas, temp_medias
        ):
            if count > 1:
                templates_dup += 1
                total_redundantes += count - 1
                clusters_duplicados.append(
                    {
                        "template_chave": {
                            "palavras_gt3_aproximado": p_val,
                            "unicas_gt3_aproximado": u_val,
                        },
                        "total_ocorrencias": count,
                        "excesso_eliminavel": count - 1,
                        "temperatura_media": round(float(temp_m), 4) if temp_m is not None else None,
                        "exemplos_arquivos": arqs[:max_exemplos_por_cluster],
                    }
                )
        clusters_duplicados.sort(key=lambda x: x["total_ocorrencias"], reverse=True)
        excesso_global += total_redundantes
        taxa = (total_redundantes / max(1, total_docs_tipo)) * 100.0
        nome_arq = _sanitizar_nome_arquivo(tipo) + ".json"
        gravar_json_atomico(
            diretorio_saida / nome_arq,
            {
                "tipo_documento": tipo,
                "total_documentos_na_classe": total_docs_tipo,
                "total_templates_unicos": len(contagens),
                "templates_com_multiplas_ocorrencias": templates_dup,
                "documentos_redundantes_eliminaveis": total_redundantes,
                "taxa_redundancia_potencial": f"{taxa:.2f}%",
                "top_clusters_duplicados": clusters_duplicados,
            },
        )
        resumo_global["classes"][tipo] = {
            "total_docs": total_docs_tipo,
            "templates_unicos": len(contagens),
            "excesso_eliminavel": total_redundantes,
            "taxa_redundancia": f"{taxa:.2f}%",
            "relatorio_individual": nome_arq,
        }

    resumo_global["total_excesso_eliminavel_morfologico"] = excesso_global
    resumo_global["taxa_redundancia_global_morfologica"] = (
        f"{(excesso_global / max(1, total_linhas)) * 100.0:.2f}%"
    )
    resumo_global["tempo_segundos"] = round(time.time() - t0, 2)
    gravar_json_atomico(diretorio_saida / "_SUMARIO_GERAL_DUPLICACOES.json", resumo_global)
    print(
        f"[auditoria:{motor}] docs={total_linhas:,} | classes={len(tipos_unicos)} | "
        f"excesso_morfologico={excesso_global:,} ({resumo_global['taxa_redundancia_global_morfologica']}) "
        f"em {resumo_global['tempo_segundos']}s"
    )
    return resumo_global


def _sanitizar_nome_arquivo(texto: str) -> str:
    return "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in str(texto))


# ---------------------------------------------------------------------------
# Competência 2: Mineração Drain-like de regras (substitui minerador_regras_*.py)
# ---------------------------------------------------------------------------

def alinhar_par_linhas_drain(linhas_a: list[str], linhas_b: list[str]) -> list[tuple[str, str]]:
    """Alinha dois blocos de linhas (heurística Drain) e extrai rótulos/contextos variáveis."""
    descobertas: list[tuple[str, str]] = []
    matcher = SequenceMatcher(None, linhas_a, linhas_b)

    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "replace" and (i2 - i1) == (j2 - j1):
            for la, lb in zip(linhas_a[i1:i2], linhas_b[j1:j2]):
                # Caso 1: Linha "Rótulo: Valor"
                if ":" in la and ":" in lb:
                    rot_a, val_a = la.split(":", 1)
                    rot_b, val_b = lb.split(":", 1)
                    if rot_a.strip().lower() == rot_b.strip().lower() and val_a.strip() != val_b.strip():
                        rotulo_limpo = rot_a.strip()
                        if 2 <= len(rotulo_limpo) <= 60:
                            descobertas.append(("ROTULO", rotulo_limpo))
                        continue

                # Caso 2: Alinhamento token a token na mesma linha
                toks_a = la.split()
                toks_b = lb.split()
                if len(toks_a) == len(toks_b) and len(toks_a) >= 2:
                    sm_tok = SequenceMatcher(None, toks_a, toks_b)
                    for t_tag, ti1, ti2, _tj1, _tj2 in sm_tok.get_opcodes():
                        if t_tag == "replace" and ti1 > 0:
                            prefixo = " ".join(toks_a[max(0, ti1 - 2) : ti1])
                            sufixo = " ".join(toks_a[ti2 : min(len(toks_a), ti2 + 2)])
                            descobertas.append(("CONTEXTO", f"{prefixo}|||{sufixo}"))
    return descobertas


def amostrar_nomes_do_profiling(
    caminho_profiling: Path,
    amostra_maxima: int,
    seed: int,
    limit: int = 0,
) -> list[str]:
    """Reservoir sampling sobre profiling_corpus.jsonl — evita listar pastas com 1M JSONs."""
    rng = random.Random(seed)
    reservatorio: list[str] = []
    vistos = 0
    for reg in iterar_profiling(caminho_profiling, limit=limit):
        nome = reg.get("nome_do_arquivo")
        if not nome:
            continue
        vistos += 1
        if amostra_maxima <= 0 or len(reservatorio) < amostra_maxima:
            reservatorio.append(str(nome))
        else:
            j = rng.randint(0, vistos - 1)
            if j < amostra_maxima:
                reservatorio[j] = str(nome)
    return reservatorio


def minerar_regras_drain(
    caminho_profiling: Path,
    pasta_jsons: Path,
    caminho_saida_json: Path,
    secao: str = "cabecalho",
    amostra_maxima: int = 3000,
    frequencia_minima: int = 5,
    max_pares_por_bucket: int = 500,
    max_contextos: int = 20,
    min_chars: int = 15,
    seed: int = 42,
    limit: int = 0,
) -> dict[str, Any]:
    """Descobre regras de Template Masking (rótulos e contextos) via alinhamento Drain-like."""
    t0 = time.time()
    rng = random.Random(seed)
    masker_base = TemplateMasker(perfil="corpo")  # pré-mascara padrões determinísticos comuns

    nomes = amostrar_nomes_do_profiling(
        caminho_profiling=caminho_profiling,
        amostra_maxima=amostra_maxima,
        seed=seed,
        limit=limit,
    )

    blocos_linhas: list[list[str]] = []
    faltantes = 0
    for nome in nomes:
        arq = pasta_jsons / nome
        try:
            with arq.open("r", encoding="utf-8") as handle:
                dados = json.load(handle)
        except Exception:
            faltantes += 1
            continue
        txt = extrair_secao_documento(dados, secao)
        if len(txt) < min_chars:
            continue
        txt_pre = masker_base.mascarar_visual(txt)
        linhas = [ln.strip() for ln in txt_pre.splitlines() if ln.strip()]
        if linhas:
            blocos_linhas.append(linhas)

    # Heurística central do Drain: particiona primeiro pelo número de linhas
    por_num_linhas: dict[int, list[list[str]]] = defaultdict(list)
    for linhas in blocos_linhas:
        por_num_linhas[len(linhas)].append(linhas)

    contador_rotulos: Counter[str] = Counter()
    contador_contextos: Counter[str] = Counter()

    for n_linhas in sorted(por_num_linhas.keys()):
        grupo = por_num_linhas[n_linhas]
        if len(grupo) < 2:
            continue
        rng.shuffle(grupo)
        limite_pares = min(len(grupo) - 1, max_pares_por_bucket)
        for i in range(limite_pares):
            for tipo, padrao in alinhar_par_linhas_drain(grupo[i], grupo[i + 1]):
                if tipo == "ROTULO":
                    contador_rotulos[padrao] += 1
                else:
                    contador_contextos[padrao] += 1

    regras_descobertas: list[dict[str, Any]] = []
    rotulos_vistos: set[str] = set()

    for rotulo, freq in contador_rotulos.most_common():
        if freq < frequencia_minima:
            continue
        chave_norm = re.sub(r"[^a-zA-Z0-9]", "_", rotulo.upper()).strip("_")
        chave_norm = re.sub(r"_+", "_", chave_norm)
        if not chave_norm or chave_norm in rotulos_vistos:
            continue
        rotulos_vistos.add(chave_norm)
        pat = rf"({re.escape(rotulo)}\s*:\s*)([^\n]+)"
        repl = rf"\1<{chave_norm}>"
        regras_descobertas.append(
            {"origem": "rotulo", "rotulo": rotulo, "freq": freq, "padrao": pat, "substituicao": repl}
        )

    for ctx, freq in contador_contextos.most_common(max_contextos):
        if freq < frequencia_minima:
            continue
        pref, suf = ctx.split("|||", 1)
        if len(pref) < 3 or "<" in pref:
            continue
        nome_tok = re.sub(r"[^a-zA-Z0-9]", "_", pref.upper()).strip("_")
        nome_tok = re.sub(r"_+", "_", nome_tok)
        if not nome_tok:
            continue
        if suf:
            pat = rf"({re.escape(pref)}\s+)(.+?)(\s+{re.escape(suf)})"
            repl = rf"\1<VAR_{nome_tok}>\3"
        else:
            pat = rf"({re.escape(pref)}\s+)([^\n]+)"
            repl = rf"\1<VAR_{nome_tok}>"
        regras_descobertas.append(
            {"origem": "contexto", "contexto": ctx, "freq": freq, "padrao": pat, "substituicao": repl}
        )

    payload = {
        "secao": secao,
        "profiling": str(caminho_profiling),
        "origem_jsons": str(pasta_jsons),
        "seed": seed,
        "amostra_solicitada": amostra_maxima,
        "arquivos_amostrados": len(nomes),
        "arquivos_faltantes": faltantes,
        "blocos_validos": len(blocos_linhas),
        "frequencia_minima": frequencia_minima,
        "total_regras_descobertas": len(regras_descobertas),
        "tempo_segundos": round(time.time() - t0, 2),
        "regras": regras_descobertas,
    }
    gravar_json_atomico(caminho_saida_json, payload)
    print(
        f"[minerar:{secao}] amostrados={len(nomes):,} | validos={len(blocos_linhas):,} | "
        f"regras={len(regras_descobertas)} em {payload['tempo_segundos']}s -> {caminho_saida_json}"
    )
    return payload


# ---------------------------------------------------------------------------
# Competência 3 e 4: Clusterização TF-IDF + Leader Clustering intra-classe
# (substitui quarta_deduplicacao_tfidf.py e quarta_deduplicacao_tfidf_cab.py)
# ---------------------------------------------------------------------------

def clusterizar_classe_tfidf(
    arquivos_caminhos: Sequence[Path],
    masker: TemplateMasker,
    secao: str = "corpo",
    limiar_similaridade: float = 0.80,
    tamanho_bloco: int = 2000,
    min_chars: int = 20,
    ngram_range: tuple[int, int] = (2, 4),
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """Clusterização semântica intra-classe via TF-IDF L2 + Leader Clustering em blocos."""
    metadados: list[dict[str, Any]] = []
    textos_vetor: list[str] = []
    faltantes = 0

    for arq in arquivos_caminhos:
        try:
            with arq.open("r", encoding="utf-8") as handle:
                dados = json.load(handle)
        except Exception:
            faltantes += 1
            continue

        txt_limpo = extrair_secao_documento(dados, secao)
        if len(txt_limpo) < min_chars:
            continue

        txt_vec, tpl_visual = masker.normalizar(txt_limpo)
        metadados.append(
            {
                "nome": arq.name,
                "len": len(txt_limpo),
                "template_visual": tpl_visual,
            }
        )
        textos_vetor.append(txt_vec)

    n_validos = len(metadados)
    if n_validos == 0:
        return {}, {
            "total_arquivos_lidos": len(arquivos_caminhos),
            "total_arquivos_faltantes": faltantes,
            "total_arquivos_validos": 0,
            "total_templates_unicos": 0,
            "arquivos_redundantes_eliminaveis": 0,
            "taxa_redundancia": "0.00%",
        }

    if n_validos == 1:
        m = metadados[0]
        return (
            {
                "template_00001": {
                    "representante": m["nome"],
                    "total_membros": 1,
                    "excesso_eliminavel": 0,
                    "template_mascarado": m["template_visual"],
                    "arquivos": [m["nome"]],
                }
            },
            {
                "total_arquivos_lidos": len(arquivos_caminhos),
                "total_arquivos_faltantes": faltantes,
                "total_arquivos_validos": 1,
                "total_templates_unicos": 1,
                "arquivos_redundantes_eliminaveis": 0,
                "taxa_redundancia": "0.00%",
            },
        )

    # Ordenação decrescente por comprimento (e desempate determinístico por nome):
    # garante que o documento mais completo seja eleito primeiro como líder.
    ordem_desc = sorted(
        range(n_validos),
        key=lambda i: (-metadados[i]["len"], metadados[i]["nome"]),
    )
    metadados = [metadados[i] for i in ordem_desc]
    textos_vetor = [textos_vetor[i] for i in ordem_desc]

    vectorizer = TfidfVectorizer(
        ngram_range=ngram_range,
        analyzer="word",
        token_pattern=_TOKEN_PATTERN_TFIDF,
        sublinear_tf=True,
        min_df=1,
        norm="l2",
        dtype=np.float32,
    )

    try:
        x_tfidf: csr_matrix | None = vectorizer.fit_transform(textos_vetor)
    except ValueError:
        x_tfidf = None

    del textos_vetor

    atribuido = [False] * n_validos
    clusters_indices: list[list[int]] = []

    if x_tfidf is not None:
        for start_idx in range(0, n_validos, tamanho_bloco):
            end_idx = min(start_idx + tamanho_bloco, n_validos)
            # Otimização determinística: multiplica apenas linhas ainda não atribuídas no bloco
            ativos_globais = [idx for idx in range(start_idx, end_idx) if not atribuido[idx]]
            if not ativos_globais:
                continue

            bloco = x_tfidf[ativos_globais]
            sim_bloco = bloco.dot(x_tfidf[start_idx:].T).tocsr()

            for local_pos, global_i in enumerate(ativos_globais):
                if atribuido[global_i]:
                    continue

                atribuido[global_i] = True
                membros = [global_i]

                row_start = sim_bloco.indptr[local_pos]
                row_end = sim_bloco.indptr[local_pos + 1]
                cols = sim_bloco.indices[row_start:row_end]
                vals = sim_bloco.data[row_start:row_end]

                for rel_j, sim in zip(cols, vals):
                    global_j = start_idx + int(rel_j)
                    if global_j > global_i and not atribuido[global_j] and float(sim) >= limiar_similaridade:
                        atribuido[global_j] = True
                        membros.append(global_j)

                clusters_indices.append(membros)
    else:
        clusters_indices = [[i] for i in range(n_validos)]

    del x_tfidf

    # Templates mais frequentes primeiro; desempate determinístico pelo líder
    clusters_indices.sort(key=lambda idxs: (-len(idxs), metadados[idxs[0]]["nome"]))

    subcategorias: dict[str, dict[str, Any]] = {}
    total_eliminaveis = 0

    for idx_tpl, indices in enumerate(clusters_indices, start=1):
        indices.sort(key=lambda i: (-metadados[i]["len"], metadados[i]["nome"]))
        rep_idx = indices[0]
        categoria_id = f"template_{idx_tpl:05d}"
        todos_arquivos = [metadados[i]["nome"] for i in indices]

        if len(indices) > 1:
            total_eliminaveis += len(indices) - 1

        subcategorias[categoria_id] = {
            "representante": metadados[rep_idx]["nome"],
            "total_membros": len(todos_arquivos),
            "excesso_eliminavel": len(todos_arquivos) - 1,
            "template_mascarado": metadados[rep_idx]["template_visual"],
            "arquivos": todos_arquivos,
        }

    metricas_classe = {
        "total_arquivos_lidos": len(arquivos_caminhos),
        "total_arquivos_faltantes": faltantes,
        "total_arquivos_validos": n_validos,
        "total_templates_unicos": len(subcategorias),
        "arquivos_redundantes_eliminaveis": total_eliminaveis,
        "taxa_redundancia": f"{(total_eliminaveis / max(1, n_validos)) * 100.0:.2f}%",
    }
    return subcategorias, metricas_classe


def executar_categorizacao_tfidf(
    caminho_profiling: Path,
    pasta_jsons: Path,
    diretorio_saida: Path,
    secao: str = "corpo",
    limiar_similaridade: float = 0.80,
    tamanho_bloco: int = 2000,
    min_chars: int = 20,
    regras_extras_path: Path | None = None,
    limit: int = 0,
) -> dict[str, Any]:
    """Executa Template Masking + TF-IDF + Leader Clustering em todas as classes do profiling."""
    t0 = time.time()
    diretorio_saida.mkdir(parents=True, exist_ok=True)
    regras_extras = carregar_regras_extras_json(regras_extras_path)
    masker = TemplateMasker(perfil=secao, regras_extras=regras_extras)

    arquivos_por_classe: dict[str, list[Path]] = defaultdict(list)
    total_linhas = 0
    for reg in iterar_profiling(caminho_profiling, limit=limit):
        total_linhas += 1
        tipo = str(reg.get("tipo_documento") or "__sem_classe")
        nome = reg.get("nome_do_arquivo")
        if nome:
            arquivos_por_classe[tipo].append(pasta_jsons / str(nome))

    mapa_geral: dict[str, dict[str, Any]] = {}
    detalhe_por_classe: dict[str, dict[str, Any]] = {}

    total_validos_global = 0
    total_faltantes_global = 0
    total_templates_global = 0
    total_eliminaveis_global = 0

    classes_ordenadas = sorted(
        arquivos_por_classe.items(), key=lambda x: (-len(x[1]), x[0])
    )
    total_classes = len(classes_ordenadas)
    print(
        f"[tfidf:{secao}] {total_linhas:,} docs em {total_classes} classes | "
        f"regras={len(masker.regras)} | limiar={limiar_similaridade} | bloco={tamanho_bloco}"
    )

    for idx, (classe, lista_arqs) in enumerate(classes_ordenadas, start=1):
        t0_cl = time.time()
        subcats, metrics = clusterizar_classe_tfidf(
            arquivos_caminhos=lista_arqs,
            masker=masker,
            secao=secao,
            limiar_similaridade=limiar_similaridade,
            tamanho_bloco=tamanho_bloco,
            min_chars=min_chars,
        )
        mapa_geral[classe] = subcats
        n_validos = metrics["total_arquivos_validos"]
        n_faltantes = metrics["total_arquivos_faltantes"]
        n_templates = metrics["total_templates_unicos"]
        n_duplicados = metrics["arquivos_redundantes_eliminaveis"]

        total_validos_global += n_validos
        total_faltantes_global += n_faltantes
        total_templates_global += n_templates
        total_eliminaveis_global += n_duplicados

        metrics["tempo_segundos"] = round(time.time() - t0_cl, 2)
        detalhe_por_classe[classe] = metrics

        if len(lista_arqs) >= 500 or idx == total_classes or idx <= 5:
            print(
                f"  [{idx:03d}/{total_classes:03d}] {classe} | "
                f"validos={n_validos:,} | templates={n_templates:,} | "
                f"clones={n_duplicados:,} ({metrics['taxa_redundancia']}) em {metrics['tempo_segundos']}s"
            )
        gc.collect()

    tempo_minutos = round((time.time() - t0) / 60.0, 2)
    taxa_compressao = (total_eliminaveis_global / max(1, total_validos_global)) * 100.0

    relatorio_global = {
        "secao": secao,
        "corpus_analisado": str(caminho_profiling),
        "origem_jsons": str(pasta_jsons),
        "regras_extras_arquivo": str(regras_extras_path) if regras_extras_path else None,
        "total_regras_template_masking": len(masker.regras),
        "limiar_similaridade": limiar_similaridade,
        "tamanho_bloco": tamanho_bloco,
        "min_chars": min_chars,
        "limit": limit,
        "total_documentos_mapeados": total_linhas,
        "total_documentos_faltantes": total_faltantes_global,
        "total_documentos_validos": total_validos_global,
        "total_classes_processadas": total_classes,
        "metricas_globais": {
            "total_templates_unicos_corpus": total_templates_global,
            "total_redundancias_eliminaveis": total_eliminaveis_global,
            "taxa_compressao_global": f"{taxa_compressao:.2f}%",
            "tempo_total_minutos": tempo_minutos,
        },
        "detalhe_por_classe": detalhe_por_classe,
    }

    arquivo_mapa = diretorio_saida / "mapa_completo_subcategorias.json"
    arquivo_relatorio = diretorio_saida / "relatorio_global_consolidado.json"
    gravar_json_atomico(arquivo_mapa, mapa_geral)
    gravar_json_atomico(arquivo_relatorio, relatorio_global)

    print(
        f"[tfidf:{secao}] concluido em {tempo_minutos:.2f} min | "
        f"templates={total_templates_global:,} | eliminaveis={total_eliminaveis_global:,} "
        f"({taxa_compressao:.2f}%) -> {diretorio_saida}"
    )
    return relatorio_global


# ---------------------------------------------------------------------------
# Competência 5: Interpolação Corpo x Cabeçalho (substitui interpolacao_deduplicacao.py)
# ---------------------------------------------------------------------------

def interpolar_corpo_cabecalho(
    caminho_mapa_corpo: Path,
    caminho_mapa_cabecalho: Path,
    diretorio_saida: Path,
    incluir_textos_mascarados: bool = True,
) -> dict[str, Any]:
    """Permutação única (tpl_corpo x tpl_cabecalho) por classe, retendo 1 exemplar por par."""
    t0 = time.time()
    diretorio_saida.mkdir(parents=True, exist_ok=True)

    with caminho_mapa_corpo.open("r", encoding="utf-8") as handle:
        mapa_corpo: dict[str, dict[str, Any]] = json.load(handle)
    with caminho_mapa_cabecalho.open("r", encoding="utf-8") as handle:
        mapa_cabecalho: dict[str, dict[str, Any]] = json.load(handle)

    resultado_interpolado: dict[str, dict[str, dict[str, Any]]] = {}
    arquivos_unicos: list[str] = []
    relatorio_classes: dict[str, dict[str, Any]] = {}

    total_combinacoes = 0
    total_arquivos_varridos = 0
    total_sem_cabecalho = 0
    classes_apenas_cabecalho = sorted(set(mapa_cabecalho.keys()) - set(mapa_corpo.keys()))

    for classe, templates_corpo in mapa_corpo.items():
        templates_cab = mapa_cabecalho.get(classe, {})

        arq_para_tpl_cab: dict[str, str] = {}
        for tpl_cab_id, dados_cab in templates_cab.items():
            for arq_nome in dados_cab.get("arquivos", []):
                arq_para_tpl_cab[arq_nome] = tpl_cab_id

        permuta: dict[str, dict[str, Any]] = defaultdict(dict)
        combinacoes_classe = 0
        sem_cab_classe = 0

        for tpl_corpo_id, dados_corpo in templates_corpo.items():
            for arq_nome in dados_corpo.get("arquivos", []):
                total_arquivos_varridos += 1
                tpl_cab_id = arq_para_tpl_cab.get(arq_nome, "__sem_cabecalho")
                if tpl_cab_id == "__sem_cabecalho":
                    sem_cab_classe += 1
                    total_sem_cabecalho += 1

                if tpl_cab_id in permuta[tpl_corpo_id]:
                    continue

                registro: dict[str, Any] = {
                    "arquivo_selecionado": arq_nome,
                    "chave_combinada": f"{tpl_corpo_id}:{tpl_cab_id}",
                }
                if incluir_textos_mascarados:
                    registro["template_corpo_mascarado"] = dados_corpo.get("template_mascarado", "")
                    registro["template_cabecalho_mascarado"] = (
                        templates_cab[tpl_cab_id].get("template_mascarado", "")
                        if tpl_cab_id in templates_cab
                        else None
                    )

                permuta[tpl_corpo_id][tpl_cab_id] = registro
                arquivos_unicos.append(arq_nome)
                combinacoes_classe += 1
                total_combinacoes += 1

        resultado_interpolado[classe] = dict(permuta)
        relatorio_classes[classe] = {
            "templates_corpo": len(templates_corpo),
            "templates_cabecalho": len(templates_cab),
            "permutacoes_unicas_geradas": combinacoes_classe,
            "ocorrencias_sem_cabecalho": sem_cab_classe,
        }

    taxa_retencao = (total_combinacoes / max(1, total_arquivos_varridos)) * 100.0
    saida_final = {
        "metadados": {
            "mapa_corpo": str(caminho_mapa_corpo),
            "mapa_cabecalho": str(caminho_mapa_cabecalho),
            "total_classes": len(resultado_interpolado),
            "classes_apenas_cabecalho_ignoradas": classes_apenas_cabecalho,
            "total_arquivos_varridos": total_arquivos_varridos,
            "total_ocorrencias_sem_cabecalho": total_sem_cabecalho,
            "total_permutacoes_unicas_geradas": total_combinacoes,
            "taxa_retencao_pos_interpolacao": f"{taxa_retencao:.2f}%",
            "tempo_execucao_segundos": round(time.time() - t0, 2),
            "detalhe_por_classe": relatorio_classes,
        },
        "permutacoes": resultado_interpolado,
    }

    caminho_permuta = diretorio_saida / "permuta_corpo_cabecalho.json"
    caminho_lista = diretorio_saida / "arquivos_unicos_permutados.txt"
    gravar_json_atomico(caminho_permuta, saida_final)
    gravar_linhas_atomico(caminho_lista, arquivos_unicos)

    print(
        f"[interpolar] varridos={total_arquivos_varridos:,} -> unicos={total_combinacoes:,} "
        f"({taxa_retencao:.2f}% retidos) em {saida_final['metadados']['tempo_execucao_segundos']}s -> {diretorio_saida}"
    )
    return saida_final


# ---------------------------------------------------------------------------
# Orquestração completa + CLI
# ---------------------------------------------------------------------------

def resolver_dir_trabalho(saida_base: Path, eh_sonda: bool, limit: int) -> Path:
    if eh_sonda:
        sufixo = f"sonda_deduplicacao_{limit}" if limit > 0 else "sonda_deduplicacao_mini"
        return saida_base / sufixo
    return saida_base / "deduplicacao"


def executar_pipeline_completo(args: argparse.Namespace) -> dict[str, Any]:
    t0 = time.time()
    eh_sonda = validar_ambiente_e_caminhos(
        profiling=args.profiling,
        origem_jsons=args.origem,
        saida_base=args.saida_base,
        limit=args.limit,
        confirmar=args.confirmar,
    )
    dir_trabalho = resolver_dir_trabalho(args.saida_base, eh_sonda, args.limit)
    dir_trabalho.mkdir(parents=True, exist_ok=True)

    manifesto: dict[str, Any] = {
        "criado_em": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "modo_sonda": eh_sonda,
        "seed": args.seed,
        "limit": args.limit,
        "profiling": str(args.profiling),
        "profiling_sha256": sha256_arquivo(args.profiling),
        "origem_jsons": str(args.origem),
        "diretorio_trabalho": str(dir_trabalho),
        "parametros": {
            "limiar_similaridade": args.limiar,
            "tamanho_bloco": args.tamanho_bloco,
            "min_chars": args.min_chars,
            "arredondar_decimais": args.arredondar_decimais,
            "minerar_regras": args.minerar_regras,
            "aplicar_regras_mineradas": args.aplicar_regras_mineradas,
            "amostra_mineracao": args.amostra_mineracao,
            "freq_minima_corpo": args.freq_minima_corpo,
            "freq_minima_cabecalho": args.freq_minima_cabecalho,
            "incluir_textos_mascarados": not args.sem_textos_mascarados,
        },
        "etapas": {},
    }

    # 1. Auditoria morfológica prévia
    if not args.pular_auditoria:
        dir_aud = dir_trabalho / "auditoria_morfologica"
        sumario_aud = dir_aud / "_SUMARIO_GERAL_DUPLICACOES.json"
        if args.retomar and sumario_aud.is_file():
            res_aud = json.loads(sumario_aud.read_text(encoding="utf-8"))
            print(f"[retomar] auditoria_morfologica reaproveitada de {sumario_aud}")
            reaproveitado_aud = True
        else:
            res_aud = auditar_duplicacoes_morfologicas(
                caminho_profiling=args.profiling,
                diretorio_saida=dir_aud,
                arredondar_decimais=args.arredondar_decimais,
                max_exemplos_por_cluster=args.max_exemplos,
                limit=args.limit,
            )
            reaproveitado_aud = False
        manifesto["etapas"]["auditoria_morfologica"] = {
            "diretorio": str(dir_aud),
            "reaproveitado": reaproveitado_aud,
            "motor": res_aud["motor"],
            "total_documentos_corpus": res_aud["total_documentos_corpus"],
            "total_excesso_eliminavel_morfologico": res_aud["total_excesso_eliminavel_morfologico"],
            "taxa_redundancia_global_morfologica": res_aud["taxa_redundancia_global_morfologica"],
        }

    # 2. Mineração de regras Drain-like (opcional; aplicação automática exige opt-in explícito)
    regras_corpo_path: Path | None = args.regras_extras_corpo
    regras_cab_path: Path | None = args.regras_extras_cabecalho
    if args.minerar_regras:
        dir_regras = dir_trabalho / "regras_mineradas"
        arq_reg_corpo = dir_regras / "regras_corpo.json"
        arq_reg_cab = dir_regras / "regras_cabecalho.json"
        res_min_corpo = minerar_regras_drain(
            caminho_profiling=args.profiling,
            pasta_jsons=args.origem,
            caminho_saida_json=arq_reg_corpo,
            secao="corpo",
            amostra_maxima=args.amostra_mineracao,
            frequencia_minima=args.freq_minima_corpo,
            seed=args.seed,
            limit=args.limit,
        )
        res_min_cab = minerar_regras_drain(
            caminho_profiling=args.profiling,
            pasta_jsons=args.origem,
            caminho_saida_json=arq_reg_cab,
            secao="cabecalho",
            amostra_maxima=args.amostra_mineracao,
            frequencia_minima=args.freq_minima_cabecalho,
            seed=args.seed,
            limit=args.limit,
        )
        manifesto["etapas"]["mineracao_regras"] = {
            "regras_corpo_json": str(arq_reg_corpo),
            "total_regras_corpo": res_min_corpo["total_regras_descobertas"],
            "regras_cabecalho_json": str(arq_reg_cab),
            "total_regras_cabecalho": res_min_cab["total_regras_descobertas"],
            "aplicadas_no_tfidf": args.aplicar_regras_mineradas,
        }
        if args.aplicar_regras_mineradas:
            regras_corpo_path = regras_corpo_path or arq_reg_corpo
            regras_cab_path = regras_cab_path or arq_reg_cab

    # 3. TF-IDF + Leader Clustering: corpo
    dir_corpo = dir_trabalho / "tfidf_corpo"
    mapa_corpo = dir_corpo / "mapa_completo_subcategorias.json"
    rel_corpo = dir_corpo / "relatorio_global_consolidado.json"
    if args.retomar and mapa_corpo.is_file() and rel_corpo.is_file():
        res_corpo = json.loads(rel_corpo.read_text(encoding="utf-8"))
        print(f"[retomar] tfidf_corpo reaproveitado de {dir_corpo}")
        reaproveitado_corpo = True
    else:
        res_corpo = executar_categorizacao_tfidf(
            caminho_profiling=args.profiling,
            pasta_jsons=args.origem,
            diretorio_saida=dir_corpo,
            secao="corpo",
            limiar_similaridade=args.limiar,
            tamanho_bloco=args.tamanho_bloco,
            min_chars=args.min_chars,
            regras_extras_path=regras_corpo_path,
            limit=args.limit,
        )
        reaproveitado_corpo = False
    manifesto["etapas"]["tfidf_corpo"] = {
        "diretorio": str(dir_corpo),
        "reaproveitado": reaproveitado_corpo,
        "total_documentos_validos": res_corpo["total_documentos_validos"],
        "metricas_globais": res_corpo["metricas_globais"],
    }

    # 4. TF-IDF + Leader Clustering: cabecalho
    dir_cab = dir_trabalho / "tfidf_cabecalho"
    mapa_cab = dir_cab / "mapa_completo_subcategorias.json"
    rel_cab = dir_cab / "relatorio_global_consolidado.json"
    if args.retomar and mapa_cab.is_file() and rel_cab.is_file():
        res_cab = json.loads(rel_cab.read_text(encoding="utf-8"))
        print(f"[retomar] tfidf_cabecalho reaproveitado de {dir_cab}")
        reaproveitado_cab = True
    else:
        res_cab = executar_categorizacao_tfidf(
            caminho_profiling=args.profiling,
            pasta_jsons=args.origem,
            diretorio_saida=dir_cab,
            secao="cabecalho",
            limiar_similaridade=args.limiar,
            tamanho_bloco=args.tamanho_bloco,
            min_chars=args.min_chars,
            regras_extras_path=regras_cab_path,
            limit=args.limit,
        )
        reaproveitado_cab = False
    manifesto["etapas"]["tfidf_cabecalho"] = {
        "diretorio": str(dir_cab),
        "reaproveitado": reaproveitado_cab,
        "total_documentos_validos": res_cab["total_documentos_validos"],
        "metricas_globais": res_cab["metricas_globais"],
    }

    # 5. Interpolação Corpo x Cabeçalho
    dir_interp = dir_trabalho / "interpolacao"
    res_interp = interpolar_corpo_cabecalho(
        caminho_mapa_corpo=dir_corpo / "mapa_completo_subcategorias.json",
        caminho_mapa_cabecalho=dir_cab / "mapa_completo_subcategorias.json",
        diretorio_saida=dir_interp,
        incluir_textos_mascarados=not args.sem_textos_mascarados,
    )
    meta_interp = res_interp["metadados"]
    manifesto["etapas"]["interpolacao"] = {
        "diretorio": str(dir_interp),
        "permuta_json": str(dir_interp / "permuta_corpo_cabecalho.json"),
        "arquivos_unicos_txt": str(dir_interp / "arquivos_unicos_permutados.txt"),
        "total_arquivos_varridos": meta_interp["total_arquivos_varridos"],
        "total_permutacoes_unicas_geradas": meta_interp["total_permutacoes_unicas_geradas"],
        "taxa_retencao_pos_interpolacao": meta_interp["taxa_retencao_pos_interpolacao"],
    }

    manifesto["tempo_total_segundos"] = round(time.time() - t0, 2)
    caminho_manifesto = dir_trabalho / "manifesto_deduplicacao.json"
    gravar_json_atomico(caminho_manifesto, manifesto)
    print(f"[pipeline] manifesto gravado em {caminho_manifesto} ({manifesto['tempo_total_segundos']}s)")
    return manifesto


def construir_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Pipeline unificado de deduplicação jurídica: auditoria morfológica, "
            "mineração Drain-like de Template Masking, TF-IDF + Leader Clustering e interpolação."
        )
    )
    sub = parser.add_subparsers(dest="comando", required=True)

    # Subcomando: auditar
    p_aud = sub.add_parser("auditar", help="Auditoria morfológica prévia sobre profiling_corpus.jsonl")
    p_aud.add_argument("--profiling", type=Path, default=PROFILING_MINI_PADRAO)
    p_aud.add_argument("--saida-base", type=Path, default=DEPOSITO_EXPERIMENTO)
    p_aud.add_argument("--arredondar-decimais", type=int, default=1)
    p_aud.add_argument("--max-exemplos", type=int, default=5)
    p_aud.add_argument("--limit", type=int, default=0)
    p_aud.add_argument("--confirmar", action="store_true")

    # Subcomando: minerar
    p_min = sub.add_parser("minerar", help="Mineração Drain-like de regras de Template Masking")
    p_min.add_argument("--profiling", type=Path, default=PROFILING_MINI_PADRAO)
    p_min.add_argument("--origem", type=Path, default=ORIGEM_MINI_PADRAO)
    p_min.add_argument("--saida-base", type=Path, default=DEPOSITO_EXPERIMENTO)
    p_min.add_argument("--secao", choices=SECOES_VALIDAS, default="cabecalho")
    p_min.add_argument("--amostra-maxima", type=int, default=3000)
    p_min.add_argument("--freq-minima", type=int, default=5)
    p_min.add_argument("--max-pares-por-bucket", type=int, default=500)
    p_min.add_argument("--seed", type=int, default=42)
    p_min.add_argument("--limit", type=int, default=0)
    p_min.add_argument("--confirmar", action="store_true")

    # Subcomando: clusterizar
    p_clu = sub.add_parser("clusterizar", help="TF-IDF L2 + Leader Clustering intra-classe")
    p_clu.add_argument("--profiling", type=Path, default=PROFILING_MINI_PADRAO)
    p_clu.add_argument("--origem", type=Path, default=ORIGEM_MINI_PADRAO)
    p_clu.add_argument("--saida-base", type=Path, default=DEPOSITO_EXPERIMENTO)
    p_clu.add_argument("--secao", choices=SECOES_VALIDAS, default="corpo")
    p_clu.add_argument("--limiar", type=float, default=0.80)
    p_clu.add_argument("--tamanho-bloco", type=int, default=2000)
    p_clu.add_argument("--min-chars", type=int, default=20)
    p_clu.add_argument("--regras-extras", type=Path, default=None)
    p_clu.add_argument("--limit", type=int, default=0)
    p_clu.add_argument("--confirmar", action="store_true")

    # Subcomando: interpolar
    p_int = sub.add_parser("interpolar", help="Permutação única corpo x cabecalho")
    p_int.add_argument("--mapa-corpo", type=Path, required=True)
    p_int.add_argument("--mapa-cabecalho", type=Path, required=True)
    p_int.add_argument("--saida-base", type=Path, default=DEPOSITO_EXPERIMENTO)
    p_int.add_argument("--sem-textos-mascarados", action="store_true")
    p_int.add_argument("--sonda", action="store_true")
    p_int.add_argument("--confirmar", action="store_true")

    # Subcomando: pipeline (end-to-end)
    p_all = sub.add_parser("pipeline", help="Executa todas as etapas ponta a ponta com manifesto")
    p_all.add_argument("--profiling", type=Path, default=PROFILING_MINI_PADRAO)
    p_all.add_argument("--origem", type=Path, default=ORIGEM_MINI_PADRAO)
    p_all.add_argument("--saida-base", type=Path, default=DEPOSITO_EXPERIMENTO)
    p_all.add_argument("--limiar", type=float, default=0.80)
    p_all.add_argument("--tamanho-bloco", type=int, default=2000)
    p_all.add_argument("--min-chars", type=int, default=20)
    p_all.add_argument("--arredondar-decimais", type=int, default=1)
    p_all.add_argument("--max-exemplos", type=int, default=5)
    p_all.add_argument("--pular-auditoria", action="store_true")
    p_all.add_argument("--minerar-regras", action="store_true")
    p_all.add_argument(
        "--aplicar-regras-mineradas",
        action="store_true",
        help="Injeta as regras recém-mineradas no TF-IDF (requer revisão prévia recomendada).",
    )
    p_all.add_argument("--amostra-mineracao", type=int, default=3000)
    p_all.add_argument("--freq-minima-corpo", type=int, default=50)
    p_all.add_argument("--freq-minima-cabecalho", type=int, default=5)
    p_all.add_argument("--regras-extras-corpo", type=Path, default=None)
    p_all.add_argument("--regras-extras-cabecalho", type=Path, default=None)
    p_all.add_argument("--sem-textos-mascarados", action="store_true")
    p_all.add_argument(
        "--retomar",
        action="store_true",
        help="Reaproveita etapas já concluídas (auditoria_morfologica, tfidf_corpo, tfidf_cabecalho).",
    )
    p_all.add_argument("--seed", type=int, default=42)
    p_all.add_argument("--limit", type=int, default=0)
    p_all.add_argument("--confirmar", action="store_true")

    return parser


def main() -> None:
    parser = construir_parser()
    args = parser.parse_args()

    if args.comando == "auditar":
        eh_sonda = validar_ambiente_e_caminhos(
            profiling=args.profiling,
            origem_jsons=None,
            saida_base=args.saida_base,
            limit=args.limit,
            confirmar=args.confirmar,
        )
        dir_trabalho = resolver_dir_trabalho(args.saida_base, eh_sonda, args.limit)
        auditar_duplicacoes_morfologicas(
            caminho_profiling=args.profiling,
            diretorio_saida=dir_trabalho / "auditoria_morfologica",
            arredondar_decimais=args.arredondar_decimais,
            max_exemplos_por_cluster=args.max_exemplos,
            limit=args.limit,
        )
        return

    if args.comando == "minerar":
        eh_sonda = validar_ambiente_e_caminhos(
            profiling=args.profiling,
            origem_jsons=args.origem,
            saida_base=args.saida_base,
            limit=args.limit,
            confirmar=args.confirmar,
        )
        dir_trabalho = resolver_dir_trabalho(args.saida_base, eh_sonda, args.limit)
        minerar_regras_drain(
            caminho_profiling=args.profiling,
            pasta_jsons=args.origem,
            caminho_saida_json=dir_trabalho / "regras_mineradas" / f"regras_{args.secao}.json",
            secao=args.secao,
            amostra_maxima=args.amostra_maxima,
            frequencia_minima=args.freq_minima,
            max_pares_por_bucket=args.max_pares_por_bucket,
            seed=args.seed,
            limit=args.limit,
        )
        return

    if args.comando == "clusterizar":
        eh_sonda = validar_ambiente_e_caminhos(
            profiling=args.profiling,
            origem_jsons=args.origem,
            saida_base=args.saida_base,
            limit=args.limit,
            confirmar=args.confirmar,
        )
        dir_trabalho = resolver_dir_trabalho(args.saida_base, eh_sonda, args.limit)
        executar_categorizacao_tfidf(
            caminho_profiling=args.profiling,
            pasta_jsons=args.origem,
            diretorio_saida=dir_trabalho / f"tfidf_{args.secao}",
            secao=args.secao,
            limiar_similaridade=args.limiar,
            tamanho_bloco=args.tamanho_bloco,
            min_chars=args.min_chars,
            regras_extras_path=args.regras_extras,
            limit=args.limit,
        )
        return

    if args.comando == "interpolar":
        eh_sonda = args.sonda
        if not eh_sonda and not args.confirmar:
            raise SystemExit("Passe --confirmar para gravar interpolação no depósito oficial (ou --sonda).")
        validar_ambiente_e_caminhos(
            profiling=None,
            origem_jsons=None,
            saida_base=args.saida_base,
            limit=1 if eh_sonda else 0,
            confirmar=args.confirmar or eh_sonda,
        )
        dir_trabalho = resolver_dir_trabalho(args.saida_base, eh_sonda, 0)
        interpolar_corpo_cabecalho(
            caminho_mapa_corpo=args.mapa_corpo,
            caminho_mapa_cabecalho=args.mapa_cabecalho,
            diretorio_saida=dir_trabalho / "interpolacao",
            incluir_textos_mascarados=not args.sem_textos_mascarados,
        )
        return

    if args.comando == "pipeline":
        executar_pipeline_completo(args)
        return


if __name__ == "__main__":
    main()
