"""Worker parametrizável para coleta de processos e documentos no PJe.

Permite execução individual de fatias da massa de processos com suporte a proxies,
timeouts, delay configurável e detecção automática de caminhos.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import sys
import time
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urljoin

import requests
from requests import Session

from configurador.configura_path_pje import url_base, url_pesquisa
from configurador.paths import (
    DIR_DOCUMENTOS,
    DIR_METADADOS,
    DIR_PROCESSOS_VAZIOS,
    garantir_diretorios,
    obter_metadado_path,
    obter_processo_vazio_path,
)
from cargas.pje_sessao import criar_sessao_pje, is_valid_url
from parsers.parser_documentos import parse_detalhe_processo
from parsers.parser_pje import (
    PjeParser,
    aplicar_mascara_cnj,
    extrair_resultados_pesquisa,
    montar_payload_pesquisa,
)

logger = logging.getLogger("cargas.worker")


def valida_consulta_base(html_content: str) -> bool:
    """Valida se a página de pesquisa do PJe carregou os elementos essenciais."""
    if not html_content:
        return False

    regras = {
        "Header Tabela": re.compile(
            r'<div\s+id="fPP:processosTable:(?:j_id\d+)?header:sortDiv">[^Pp]*Processo[^<]*</div>',
            re.IGNORECASE | re.M,
        ),
        "Label Referencia": re.compile(
            r'<label\s+for="fPP:(?:j_id\d+:)?processoReferenciaInput">[^<]*<p>Processo refer[^n]+ncia[^<]*</p>',
            re.IGNORECASE | re.M,
        ),
        "Botao Pesquisa": re.compile(
            r'<input[^>]+id="fPP:searchProcessos"[^>]+onclick="[^"]*executarReCaptcha[^"]*"[^>]+value="Pesquisar"[^>]*>',
            re.IGNORECASE | re.M,
        ),
        "Aviso CNJ": re.compile(
            r'<div[^c]+class="alert alert-info"[^>]*>.+?Resolu[^ ]+[^C]+Conselho Nacional de Justi',
            re.DOTALL | re.IGNORECASE | re.M,
        ),
    }

    erros = [nome for nome, padrao in regras.items() if not padrao.search(html_content)]
    if erros:
        logger.warning("Falha na validação de busca. Faltam: %s", ", ".join(erros))
        return False
    return True


def valida_consulta_resp(html_content: str) -> bool:
    """Valida se a resposta da busca do PJe retornou a estrutura esperada."""
    if not html_content:
        return False

    regras = {
        "Header Tabela": re.compile(
            r'<div\s+id="fPP:processosTable:(?:j_id\d+)?header:sortDiv">[^Pp]*Processo[^<]*</div>',
            re.IGNORECASE | re.M,
        ),
        "Aviso CNJ": re.compile(
            r'<div[^c]+class="alert alert-info"[^>]*>.+?Resolu[^ ]+[^C]+Conselho Nacional de Justi',
            re.DOTALL | re.IGNORECASE | re.M,
        ),
        "Lista Processos": re.compile(
            r"<tr[^c]+?class=[^r]+rich-table-row rich-table-firstrow[^<]+<td",
            re.DOTALL | re.IGNORECASE | re.M,
        ),
    }

    erros = [nome for nome, padrao in regras.items() if not padrao.search(html_content)]
    if erros:
        logger.warning("Falha na resposta de busca. Faltam: %s", ", ".join(erros))
        return False
    return True


def verificar_sem_resultados(html_content: str) -> bool:
    """Verifica se a página HTML contém mensagem de processo inexistente."""
    if not html_content:
        return False
    regex_sem_resultado = (
        r'<dl[^>]+class="[^"]*rich-messages[^"]*"[^>]*>'
        r"[\s\S]*?Sua pesquisa não encontrou nenhum processo disponível\.[\s\S]*?</dl>"
    )
    return bool(re.search(regex_sem_resultado, html_content, re.IGNORECASE))


class ColetorPJe:
    """Cliente e coletor para páginas de pesquisa e documentos do PJe."""

    def __init__(self, proxy_url: Optional[str] = None, delay: float = 1.0):
        self.proxy_url = proxy_url
        self.delay = delay
        self.http: Optional[Session] = None
        self.parse_base: Optional[Any] = None
        self.expirado = True
        self.url_base = url_base
        self.url_pesquisa = url_pesquisa
        self.inicializar_sessao()

    def inicializar_sessao(self, forcar: bool = False) -> bool:
        if self.http is None or self.expirado or forcar:
            self.http = criar_sessao_pje(self.proxy_url)
            sucesso = self.prepara_pesquisa()
            if not sucesso:
                for tentativa in range(1, 4):
                    logger.info("Tentando reconectar sessão (tentativa %d/3)...", tentativa)
                    time.sleep(2)
                    self.http = criar_sessao_pje(self.proxy_url)
                    if self.prepara_pesquisa():
                        sucesso = True
                        break
            if not sucesso:
                raise RuntimeError("Falha ao inicializar sessão com o portal PJe.")
            self.expirado = False
        return True

    def prepara_pesquisa(self) -> bool:
        try:
            assert self.http is not None
            resp = self.http.get(self.url_pesquisa, timeout=25)
            html = resp.text if hasattr(resp, "text") else ""
            if valida_consulta_base(html):
                parser = PjeParser(html)
                self.parse_base = parser.analisar()
                self.expirado = False
                return True
        except Exception as exc:
            logger.warning("Erro em prepara_pesquisa: %s", exc)
        self.expirado = True
        return False

    def pesquisa_processo(self, numero_processo: str) -> Tuple[bool, List[Dict[str, Any]]]:
        self.inicializar_sessao()
        assert self.http is not None
        assert self.parse_base is not None

        procs = aplicar_mascara_cnj(numero_processo)
        payload = montar_payload_pesquisa(
            formulario_base=self.parse_base.form, numero_processo=procs
        )
        try:
            resp = self.http.post(self.url_pesquisa, data=payload, timeout=25)
            html = resp.text if hasattr(resp, "text") else ""
        except Exception as exc:
            logger.error("Erro ao pesquisar processo %s: %s", numero_processo, exc)
            return False, []

        if verificar_sem_resultados(html):
            return True, []
        if not valida_consulta_resp(html):
            return False, []

        processos = extrair_resultados_pesquisa(html, numero_processo)
        return True, processos

    def obter_detalhes_processo(self, url_detalhe: str) -> Tuple[bool, Dict[str, Any]]:
        assert self.http is not None
        for tentativa in range(4):
            try:
                resp = self.http.get(url_detalhe, timeout=25)
                if resp.status_code == 200 and hasattr(resp, "text"):
                    dados = parse_detalhe_processo(resp.text)
                    if len(dados.get("dados_do_processo", {})) > 0:
                        return True, dados
            except Exception as exc:
                logger.warning("Tentativa %d detalhe falhou: %s", tentativa, exc)
            time.sleep(2)
        return False, {}


def processo_ja_coletado(processo: str) -> bool:
    """Verifica se o processo já existe em metadados ou processos vazios."""
    return obter_metadado_path(processo).is_file() or obter_processo_vazio_path(processo).is_file()


def carregar_massa_padrao(massa_nome: str = "filtro") -> List[Tuple[str, str]]:
    """Carrega lista de processos da pasta massas/."""
    if massa_nome == "filtro":
        from massas.filtro import massa_filtro
        return [("trf3", proc) for proc in massa_filtro]
    elif massa_nome == "base_1":
        from massas.base_1 import massa
        return [("trf3", proc) for proc in massa]
    elif massa_nome == "base_2":
        from massas.base_2 import massa
        return [("trf3", proc) for proc in massa]
    else:
        from massas.filtro import massa_filtro
        return [("trf3", proc) for proc in massa_filtro]


def executar_worker_coleta(
    worker_id: int = 0,
    slice_inicio: int = 0,
    slice_fim: Optional[int] = 25000,
    proxy_url: Optional[str] = "socks5h://192.168.15.15:1090",
    massa_nome: str = "filtro",
    limite: Optional[int] = None,
    delay: float = 1.0,
) -> Dict[str, int]:
    """Executa o loop de coleta para uma fatia de processos."""
    garantir_diretorios(DIR_METADADOS, DIR_DOCUMENTOS, DIR_PROCESSOS_VAZIOS)

    todos = carregar_massa_padrao(massa_nome)
    todos.sort()

    slice_fim_real = slice_fim if slice_fim is not None else len(todos)
    fatia = todos[slice_inicio:slice_fim_real]

    pendentes = [item for item in fatia if not processo_ja_coletado(item[1])]
    if limite:
        pendentes = pendentes[:limite]

    logger.info(
        "Worker %d iniciado: fatia [%d:%d], total na fatia: %d, pendentes: %d, proxy: %s",
        worker_id,
        slice_inicio,
        slice_fim_real,
        len(fatia),
        len(pendentes),
        proxy_url,
    )

    stats = {"sucesso": 0, "vazio": 0, "falha": 0, "documentos_baixados": 0}
    if not pendentes:
        logger.info("Nenhum processo pendente para o Worker %d.", worker_id)
        return stats

    coletor = ColetorPJe(proxy_url=proxy_url, delay=delay)

    for trib, processo in pendentes:
        try:
            status, resultados = coletor.pesquisa_processo(processo)
            if status and resultados:
                for k_s, pars_s in enumerate(resultados):
                    link_relativo = pars_s.get("link_detalhe")
                    if not link_relativo:
                        continue
                    novo_link = urljoin(url_base, link_relativo)
                    ok_detalhe, dados_extraidos = coletor.obter_detalhes_processo(novo_link)
                    if ok_detalhe:
                        dados_extraidos["info"] = pars_s
                        docs_juntados = dados_extraidos.get(
                            "documentos_juntados_ao_processo", {}
                        ).get("itens", [])

                        for k, doc_base in enumerate(docs_juntados):
                            doc_url = doc_base.get("link_documento")
                            nome_doc = doc_base.get("detalhes", "documento")
                            if not doc_url or not is_valid_url(doc_url):
                                continue

                            time.sleep(delay)
                            try:
                                assert coletor.http is not None
                                resp_doc = coletor.http.get(doc_url, timeout=30)
                                if resp_doc.status_code == 200:
                                    nome_limpo = (
                                        nome_doc.replace(" ", "_")
                                        .replace("/", "_")
                                        .replace("\\", "_")
                                    )
                                    path_doc = (
                                        DIR_DOCUMENTOS
                                        / f"{processo}{str(k).zfill(3)}{nome_limpo}.txt"
                                    )
                                    path_doc.write_text(resp_doc.text, encoding="utf-8", errors="replace")
                                    doc_base["path_arquivo"] = str(path_doc)
                                    stats["documentos_baixados"] += 1
                            except Exception as exc:
                                logger.error("Erro baixando doc %s: %s", doc_url, exc)

                        sufixo = str(k_s).zfill(3) if k_s > 0 else ""
                        path_meta = DIR_METADADOS / f"{processo}{sufixo}.json"
                        with open(path_meta, "w", encoding="utf-8") as f:
                            json.dump(dados_extraidos, f, indent=4, ensure_ascii=False)
                        stats["sucesso"] += 1

            elif status:
                # Processo sem resultados / vazio
                path_vazio = DIR_PROCESSOS_VAZIOS / f"{processo}.json"
                with open(path_vazio, "w", encoding="utf-8") as f:
                    json.dump(
                        {
                            "processo": processo,
                            "tribunal": trib,
                            "timestamp": time.time(),
                            "status": "vazio",
                        },
                        f,
                        indent=4,
                    )
                stats["vazio"] += 1
            else:
                stats["falha"] += 1

        except Exception as exc:
            logger.error("Erro processando %s: %s", processo, exc)
            stats["falha"] += 1

        time.sleep(delay)

    logger.info("Worker %d finalizado. Stats: %s", worker_id, stats)
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Worker de Coleta PJe TRF3.")
    parser.add_argument("--worker-id", type=int, default=0, help="ID do worker")
    parser.add_argument("--slice-start", type=int, default=0, help="Índice inicial da massa")
    parser.add_argument("--slice-end", type=int, default=25000, help="Índice final da massa")
    parser.add_argument("--proxy", type=str, default="socks5h://192.168.15.15:1090", help="URL do proxy")
    parser.add_argument("--massa", type=str, default="filtro", help="Nome da massa (filtro, base_1, base_2)")
    parser.add_argument("--limite", type=int, default=None, help="Limite de processos para testar")
    parser.add_argument("--delay", type=float, default=1.0, help="Delay entre requisições (s)")
    parser.add_argument("--verbose", action="store_true", help="Ativa log detalhado")

    args = parser.parse_args()
    log_level = logging.DEBUG if args.verbose else logging.INFO
    logging.basicConfig(level=log_level, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")

    executar_worker_coleta(
        worker_id=args.worker_id,
        slice_inicio=args.slice_start,
        slice_fim=args.slice_end,
        proxy_url=args.proxy,
        massa_nome=args.massa,
        limite=args.limite,
        delay=args.delay,
    )


if __name__ == "__main__":
    main()
