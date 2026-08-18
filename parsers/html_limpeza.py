"""Módulo de limpeza de HTML e extração de texto de peças processuais do PJe.

Remove elementos decorativos, scripts, estilos, casca Ajax4jsf/RichFaces
e imagens embutidas em Base64, preservando a semântica do texto jurídico.
"""

from __future__ import annotations

import re
from typing import Dict, List, Optional, Tuple
from bs4 import BeautifulSoup, Comment, NavigableString, Tag

# Tags a remover completamente (conteúdo e tag)
TAGS_IGNORAR = {
    "script",
    "style",
    "noscript",
    "svg",
    "canvas",
    "object",
    "embed",
    "iframe",
    "head",
    "meta",
    "link",
}

# Regex para limpar espaços excessivos mantendo quebras de linha lógicas
RE_MULTI_ESPACO = re.compile(r"[ \t]+")
RE_MULTI_NEWLINE = re.compile(r"\n{3,}")


def extrair_texto_limpo_html(
    html_content: str,
    remover_base64_img: bool = True,
    preservar_paragrafos: bool = True,
) -> str:
    """Extrai texto limpo de um documento HTML judicial.

    Args:
        html_content: String contendo o HTML bruto do documento (.txt ou .html).
        remover_base64_img: Se True, remove tags <img> com data:image.
        preservar_paragrafos: Se True, garante quebras de linha entre parágrafos/blocos.

    Returns:
        String de texto limpo normalizado.
    """
    if not html_content or not html_content.strip():
        return ""

    soup = BeautifulSoup(html_content, "html.parser")

    # Remove comentários HTML
    for comment in soup.find_all(text=lambda t: isinstance(t, Comment)):
        comment.extract()

    # Remove tags indesejadas
    for tag in soup.find_all(list(TAGS_IGNORAR)):
        tag.decompose()

    # Trata imagens em Base64 se solicitado
    if remover_base64_img:
        for img in soup.find_all("img"):
            src = img.get("src", "")
            if src.startswith("data:image") or len(src) > 200:
                img.decompose()

    # Substitui quebras visuais explícitas por newlines
    for br in soup.find_all(["br", "hr"]):
        br.replace_with("\n")

    # Para blocos, adiciona quebras de linha antes e depois
    blocos = ["p", "div", "h1", "h2", "h3", "h4", "h5", "h6", "li", "tr", "table"]
    for bloco in soup.find_all(blocos):
        bloco.insert_before("\n")
        bloco.insert_after("\n")

    texto = soup.get_text()

    # Normalização de espaçamento
    linhas = []
    for linha in texto.split("\n"):
        linha_limpa = RE_MULTI_ESPACO.sub(" ", linha).strip()
        if linha_limpa:
            linhas.append(linha_limpa)

    resultado = "\n".join(linhas) if preservar_paragrafos else " ".join(linhas)
    return RE_MULTI_NEWLINE.sub("\n\n", resultado).strip()


def extrair_secoes_basicas(texto_limpo: str) -> Dict[str, str]:
    """Identifica seções preliminares típicas de peças judiciais (cabeçalho, relatório, fundamentação, dispositivo).

    Retorna um dicionário com as seções identificadas ou 'corpo_inteiro' caso não segmentável.
    """
    padroes_secao = [
        ("relatorio", re.compile(r"^\s*(?:I\s*[-–.]\s*)?RELAT[OÓ]RIO\b", re.IGNORECASE | re.MULTILINE)),
        ("fundamentacao", re.compile(r"^\s*(?:II\s*[-–.]\s*)?(?:FUNDAMENTA[CÇ][AÃ]O|MOTIVA[CÇ][AÃ]O|VOTO)\b", re.IGNORECASE | re.MULTILINE)),
        ("dispositivo", re.compile(r"^\s*(?:III\s*[-–.]\s*)?(?:DISPOSITIVO|CONCLUS[AÃ]O|DECIS[AÃ]O|POSTO ISSO|ANTE O EXPOSTO)\b", re.IGNORECASE | re.MULTILINE)),
    ]

    secoes: Dict[str, str] = {}
    posicoes: List[Tuple[str, int]] = []

    for nome, regex in padroes_secao:
        match = regex.search(texto_limpo)
        if match:
            posicoes.append((nome, match.start()))

    if not posicoes:
        return {"corpo_inteiro": texto_limpo}

    posicoes.sort(key=lambda x: x[1])

    # Cabeçalho: do início até a primeira seção identificada
    if posicoes[0][1] > 0:
        secoes["cabecalho"] = texto_limpo[: posicoes[0][1]].strip()

    for idx, (nome, start_pos) in enumerate(posicoes):
        end_pos = posicoes[idx + 1][1] if idx + 1 < len(posicoes) else len(texto_limpo)
        secoes[nome] = texto_limpo[start_pos:end_pos].strip()

    return secoes
