"""Parser consolidado de detalhes e metadados de processos do PJe."""

from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional
from bs4 import BeautifulSoup


def parse_detalhe_processo(html_content: str) -> Dict[str, Any]:
    """Extrai metadados completos da tela de detalhe de processo do PJe.

    Retorna:
        Dict com 'dados_do_processo', 'polo_ativo', 'polo_passivo',
        'movimentacoes_do_processo' e 'documentos_juntados_ao_processo'.
    """
    soup = BeautifulSoup(html_content, "html.parser")

    resultado: Dict[str, Any] = {
        "dados_do_processo": {},
        "polo_ativo": [],
        "polo_passivo": [],
        "movimentacoes_do_processo": {
            "total_paginas": 1,
            "total_resultados": 0,
            "itens": [],
        },
        "documentos_juntados_ao_processo": {
            "total_resultados": 0,
            "itens": [],
        },
    }

    # 1. DADOS DO PROCESSO
    divs_propriedades = soup.find_all("div", class_="propertyView")
    for prop in divs_propriedades:
        label_tag = prop.find("div", class_="name")
        value_tag = prop.find("div", class_="value")

        if label_tag and value_tag:
            label = label_tag.get_text(strip=True).replace(":", "")
            if not label:
                tags_b = value_tag.find_all("b")
                for b in tags_b:
                    chave_b = b.get_text(strip=True)
                    if b.next_sibling:
                        valor_b = b.next_sibling.get_text(strip=True)
                        resultado["dados_do_processo"][chave_b] = valor_b
                continue

            valor = value_tag.get_text(separator=" | ", strip=True)
            resultado["dados_do_processo"][label] = valor

    # Função auxiliar para extração de partes
    def extrair_partes(id_tabela: str) -> List[Dict[str, str]]:
        partes: List[Dict[str, str]] = []
        tbody = soup.find("tbody", id=id_tabela)
        if tbody:
            linhas = tbody.find_all(
                "tr", class_=lambda c: bool(c and "rich-table-row" in c)
            )
            for linha in linhas:
                colunas = linha.find_all("td")
                if len(colunas) >= 2:
                    texto_parte = colunas[0].get_text(separator=" ", strip=True)
                    situacao = colunas[1].get_text(strip=True)
                    partes.append(
                        {"participante": texto_parte, "situacao": situacao}
                    )
        return partes

    # 2 e 3. POLO ATIVO E PASSIVO
    resultado["polo_ativo"] = extrair_partes(
        "j_id149:processoPartesPoloAtivoResumidoList:tb"
    )
    resultado["polo_passivo"] = extrair_partes(
        "j_id149:processoPartesPoloPassivoResumidoList:tb"
    )

    # 4. MOVIMENTAÇÕES DO PROCESSO
    painel_movimentos = soup.find("div", id="j_id149:processoEventoPanel_body")
    if painel_movimentos:
        span_resultados = painel_movimentos.find(
            "span", string=re.compile(r"resultados encontrados")
        )
        if span_resultados:
            match = re.search(r"(\d+)", span_resultados.get_text())
            if match:
                resultado["movimentacoes_do_processo"]["total_resultados"] = (
                    int(match.group(1))
                )

        tag_max_page = painel_movimentos.find(
            "td", class_="rich-inslider-right-num"
        )
        if tag_max_page:
            try:
                resultado["movimentacoes_do_processo"]["total_paginas"] = int(
                    tag_max_page.get_text(strip=True)
                )
            except ValueError:
                pass

        tbody_movimentos = painel_movimentos.find(
            "tbody", id="j_id149:processoEvento:tb"
        )
        if tbody_movimentos:
            for linha in tbody_movimentos.find_all("tr"):
                colunas = linha.find_all("td")
                if len(colunas) >= 2:
                    texto_movimento = colunas[0].get_text(
                        separator=" ", strip=True
                    )
                    texto_documento = colunas[1].get_text(
                        separator=" ", strip=True
                    )
                    link_documento = None

                    a_tag = colunas[1].find("a")
                    if a_tag and "onclick" in a_tag.attrs:
                        match = re.search(
                            r"openPopUp\([^,]+,\s*'([^']+)'",
                            a_tag["onclick"],
                        )
                        if match:
                            link_documento = match.group(1)

                    resultado["movimentacoes_do_processo"]["itens"].append(
                        {
                            "movimento": texto_movimento,
                            "documento_vinculado": (
                                texto_documento if texto_documento else None
                            ),
                            "link_documento": link_documento,
                        }
                    )

    # 5. DOCUMENTOS JUNTADOS AO PROCESSO
    painel_documentos = soup.find(
        "div", id="j_id149:processoDocumentoGridTabPanel_body"
    )
    if painel_documentos:
        span_resultados_doc = painel_documentos.find(
            "span", string=re.compile(r"resultados encontrados")
        )
        if span_resultados_doc:
            match = re.search(r"(\d+)", span_resultados_doc.get_text())
            if match:
                resultado["documentos_juntados_ao_processo"][
                    "total_resultados"
                ] = int(match.group(1))

        tbody_documentos = painel_documentos.find(
            "tbody", id="j_id149:processoDocumentoGridTab:tb"
        )
        if tbody_documentos:
            for linha in tbody_documentos.find_all("tr"):
                colunas = linha.find_all("td")
                if len(colunas) >= 2:
                    texto_doc = colunas[0].get_text(separator=" ", strip=True)
                    texto_doc = texto_doc.replace(
                        "Visualizar documentos", ""
                    ).strip()

                    link_documento = None
                    a_tag = colunas[0].find("a")
                    if a_tag and "onclick" in a_tag.attrs:
                        match = re.search(
                            r"openPopUp\([^,]+,\s*'([^']+)'",
                            a_tag["onclick"],
                        )
                        if match:
                            link_documento = match.group(1).replace(
                                "&amp;", "&"
                            )

                    resultado["documentos_juntados_ao_processo"][
                        "itens"
                    ].append(
                        {
                            "detalhes": texto_doc,
                            "link_documento": link_documento,
                        }
                    )

    return resultado
