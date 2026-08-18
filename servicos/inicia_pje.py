import os.path
from time import sleep
from urllib.parse import urljoin

import requests
import re, json
from configurador.configura_path_pje import (url_base as url , url_pesquisa as pesquisa)
from parsers.parser_pje import PjeParser, montar_payload_pesquisa, extrair_resultados_pesquisa, aplicar_mascara_cnj
from requests import Session

from parsers.parser_documentos_imp import parse_detalhe_processo

from urllib.parse import urlparse

def is_valid_url(url):
    try:
        result = urlparse(url)
        # Verifica se tem o esquema (ex: http, https) e a localização da rede (ex: dominio.com)
        return all([result.scheme, result.netloc])
    except ValueError:
        return False

def faz_header():

    headers = {
        'accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,image/webp,image/apng,*/*;q=0.8,application/signed-exchange;v=b3;q=0.7',
        'accept-language': 'pt-BR,pt;q=0.9,en-US;q=0.8,en;q=0.7',
        'cache-control': 'no-cache',
       # 'cookie': cookies_string,  # <-- O pulo do gato: o -b vira o header 'cookie'
        'dnt': '1',
        'pragma': 'no-cache',
        'priority': 'u=0, i',
        'sec-ch-ua': '"Not;A=Brand";v="8", "Chromium";v="150", "Google Chrome";v="150"',
        'sec-ch-ua-mobile': '?0',
        'sec-ch-ua-platform': '"Linux"',
        'sec-fetch-dest': 'document',
        'sec-fetch-mode': 'navigate',
        'sec-fetch-site': 'none',
        'sec-fetch-user': '?1',
        'upgrade-insecure-requests': '1',
        'user-agent': 'Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/150.0.0.0 Safari/537.36'
    }
    return headers

def faz_sessao():
    cabecalho = faz_header()
    sessao = Session()
    sessao.verify = False
    sessao.headers.update(cabecalho)
    return sessao


def valida_consulta_base(html_content: str) -> bool:
    # Compilação das regex. A flag re.IGNORECASE pode ser útil, mas re.DOTALL é essencial para o frag 4.
    regras = {
        "Header Tabela": re.compile(r'<div\s+id="fPP:processosTable:(?:j_id\d+)?header:sortDiv">[^Pp]*Processo[^<]*</div>',
                                    re.IGNORECASE | re.M),
        "Label Referencia": re.compile(
            r'<label\s+for="fPP:(?:j_id\d+:)?processoReferenciaInput">[^<]*<p>Processo refer[^n]+ncia[^<]*</p>', re.IGNORECASE | re.M),
        "Botao Pesquisa": re.compile(
            r'<input[^>]+id="fPP:searchProcessos"[^>]+onclick="[^"]*executarReCaptcha[^"]*"[^>]+value="Pesquisar"[^>]*>',
            re.IGNORECASE | re.M),
        "Aviso CNJ": re.compile(
            r'<div[^c]+class="alert alert-info"[^>]*>.+?Resolu[^ ]+[^C]+Conselho Nacional de Justi',
            re.DOTALL | re.IGNORECASE | re.M)
    }

    erros = []
    for nome, padrao in regras.items():
        if not padrao.search(html_content):
            erros.append(nome)

    if erros:
        print(f"Falha na validação. Os seguintes elementos não foram encontrados: {', '.join(erros)}")
        return False

    print("Página validada com sucesso! Todos os elementos esperados estão presentes.")
    return True


def valida_consulta_resp(html_content: str) -> bool:
    # Compilação das regex. A flag re.IGNORECASE pode ser útil, mas re.DOTALL é essencial para o frag 4.
    regras = {
        "Header Tabela": re.compile(r'<div\s+id="fPP:processosTable:(?:j_id\d+)?header:sortDiv">[^Pp]*Processo[^<]*</div>',
                                    re.IGNORECASE | re.M),
        "Aviso CNJ": re.compile(
            r'<div[^c]+class="alert alert-info"[^>]*>.+?Resolu[^ ]+[^C]+Conselho Nacional de Justi',
            re.DOTALL | re.IGNORECASE | re.M),
        "Lista Processos": re.compile(
            r'<tr[^c]+?class=[^r]+rich-table-row rich-table-firstrow[^<]+<td',
            re.DOTALL | re.IGNORECASE | re.M)
    }

    erros = []
    for nome, padrao in regras.items():
        if not padrao.search(html_content):
            erros.append(nome)

    if erros:
        print(f"Falha na validação. Os seguintes elementos não foram encontrados: {', '.join(erros)}")
        return False

    print("Página validada com sucesso! Todos os elementos esperados estão presentes.")
    return True



def verificar_sem_resultados(html_content: str) -> bool:
    """
    Verifica se a página HTML contém a mensagem de nenhum processo encontrado.
    Retorna True se a pesquisa NÃO retornou resultados, e False caso contrário.
    """

    # A regex procura a tag <dl> com a classe 'rich-messages' (ignorando o ID exato),
    # e dentro dela, o texto específico indicando a ausência de resultados.
    # [\s\S]*? (ou re.DOTALL) é usado para permitir quebras de linha entre as tags.
    regex_sem_resultado = r'<dl[^>]+class="[^"]*rich-messages[^"]*"[^>]*>[\s\S]*?Sua pesquisa não encontrou nenhum processo disponível\.[\s\S]*?</dl>'

    # Busca o padrão no HTML passado
    match = re.search(regex_sem_resultado, html_content, re.IGNORECASE)

    # Se encontrou o bloco, significa que NÃO há resultados
    if match:
        return True

    return False


class busca_anexos():
    def __init__(self, sessao: requests.Session=None):
        self.parse_base = None
        self.http = sessao
        self.expirado = False
        self.url_base = url
        self.url_pesquisa = pesquisa

        self.faz_sessao()

    def faz_sessao(self, forca=False):
        def circuito():
            self.http = faz_sessao()
            testa = self.prepara_pesquisa()
            return testa
        if self.http is None or self.expirado or forca:
            testa = circuito()
            tolrancia = 3
            if not testa:
                for rag in range(0,tolrancia):
                    testa = circuito()
                    sleep(2)
                    if testa:
                        break
            if not testa:
                raise RuntimeError('CONEXAO COM PROBLEMAS OU FALHANDO')
            self.expirado = False
        return True

    def prepara_pesquisa(self):
        inicio = self.http.get(self.url_pesquisa, timeout=25)
        html = inicio.text if hasattr(inicio,'text') else None
        testa = valida_consulta_base(html)
        if testa:
            parser = PjeParser(html)
            self.parse_base = parser.analisar()
        self.expirado = not testa
        return testa

    def gera_payload_processo(self, numero_processo):
        procs = aplicar_mascara_cnj(numero_processo)
        paylooad = montar_payload_pesquisa(formulario_base=self.parse_base.form, numero_processo=procs)
        return paylooad

    def pesquisa_processo_base(self, numero_processo):
        payload = self.gera_payload_processo(numero_processo)
        pesq = self.http.post(self.url_pesquisa, data=payload, timeout=25)
        html = pesq.text if hasattr(pesq,'text') else ''
        if verificar_sem_resultados(html):
            return True, []
        elif not valida_consulta_resp(html):
            return False, []
        processos = extrair_resultados_pesquisa(html,numero_processo)
        return True, processos

from massas.base_5 import massa

def checa_metadados(processo):
    path = f'/srv/cursor/trabalho_tcc_deep/metadados_processos/{processo}.json'
    path_v = f'/srv/cursor/trabalho_tcc_deep/processos_vazios/{processo}.json'
    if os.path.isfile(path) or os.path.isfile(path_v):
        return True
    return False

def circuito_menor(url_req,sessao: requests.Session):
    for i in range(0,4):
        html = sessao.get(url_req)
        if html.status_code != 200 or not hasattr(html,'text'):
            continue
        dados_extraidos = parse_detalhe_processo(html.text)
        if len(dados_extraidos.get("dados_do_processo",{})) < 1:
            if i > 2:
                return False, {},html
            else:
                sleep(3)
                continue
        else:
            return True, dados_extraidos, None
    return False, {}, html

pmassa=[m for m in massa if not checa_metadados(m[1])][0:1000]
acumula_processos = {}
procesos_vazios = {}
processo_parser = []
processador = busca_anexos()
for trib, processo in pmassa:
    status, pars = processador.pesquisa_processo_base(processo)
    if status and len(pars) > 0:
        acumula_processos[processo]= pars
        lprocesso = []
        for k_s,pars_s  in enumerate(pars):
            novo_link = urljoin(url, pars_s.get('link_detalhe'))
            status, dados_extraidos, html = circuito_menor(novo_link,processador.http)
            if status:
                dados_extraidos['info'] = pars_s
                numero_docs = dados_extraidos.get('documentos_juntados_ao_processo',{}).get('total_resultados',0)
                if numero_docs > 0:
                    doc_processo = dados_extraidos.get('documentos_juntados_ao_processo',{}).get('itens',[])
                    for k,doc_base in enumerate(doc_processo):
                        doc_url = doc_base.get('link_documento')
                        nome_doc = doc_base.get('detalhes')
                        if not is_valid_url(doc_url):
                            continue
                        try:
                            resposta_documento = processador.http.get(doc_url)
                        except Exception as e:
                            print(e)
                            resposta_documento = None
                        sleep(1)
                        if resposta_documento.status_code == 200:
                            monta_path = '/srv/cursor/trabalho_tcc_deep/documentos_processos/' + processo + str(k).zfill(3) + nome_doc.replace(' ','_').replace('/','_') + '.txt'
                            with open(monta_path, 'w') as f:
                                f.write(resposta_documento.text)
                        doc_base['path_arquivo'] = monta_path
                nmpath = '/srv/cursor/trabalho_tcc_deep/metadados_processos/' + processo + (str(k_s).zfill(3) + '.json' if k_s > 0 else '.json')
                with open(nmpath, 'w') as f:
                    json.dump(dados_extraidos, f, indent=4)

    else:
        with open(f'/srv/cursor/trabalho_tcc_deep/processos_vazios/{processo}.json', 'w') as f:
            json.dump(
                {
                    "processo": processo,
                    "status": status,
                    "processos": pars
                },
                f,
                indent=4
            )
        procesos_vazios[processo] = pars
    processo_parser.append(pars)

import json

with open('/srv/cursor/trabalho_tcc_deep/massas/processos.json', 'w') as f:
    json.dump(processo_parser, f, indent=4)
print(json.dumps(processo_parser, indent=4))