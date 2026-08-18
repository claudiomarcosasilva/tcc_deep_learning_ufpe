import json
import threading
import time
import logging
from requests import Session
from configurador.acesso import chave
from configurador.configura_path import url_tribunais, tribunais_estaduais, tribunais_federais
import re, os

filtro_numeros = re.compile(r'[^0-9]+', re.M )

path_base = '/srv/jus_percorre'
if not os.path.isdir(path_base):
    os.mkdir(path_base)

path_base_prof = path_base + '/{dist}.json'

final_path = '/dados/cache_jud'
if not os.path.isdir(final_path):
    os.mkdir(final_path)

final_base_prof = final_path + '/{status}_{dist}.json'




def limpa(valor:str)->str:
    filtrado = filtro_numeros.sub('',valor).zfill(20)

    return filtrado


def faz_query(processo):
    payload = {
  "query": {
    "match": {
      "numeroProcesso": "{processo}".format(processo=limpa(processo))
    }
  }
}
    return payload

def faz_header(dicionario:dict=None):
    if dicionario is None:
        dicionario = {}
    headers = {
        'Authorization': 'ApiKey {key}'.format(key=chave),
        'Content-Type': 'application/json'
    }
    headers.update(dicionario)
    return headers

def faz_sessao()->Session:
    cabecalho = faz_header()
    sessao = Session()
    sessao.headers.update(cabecalho)
    return sessao

def guarda(processo,dado):
    if type(dado) is dict:
        dado = json.dumps(dado)
    path = path_base_prof.format(dist=processo)
    open(path, 'a').write(
        dado + '\n'
    )


def fguarda(processo,dado,status):
    if type(dado) is dict:
        dado = json.dumps(dado)
    path = final_base_prof.format(status=str(status),dist=processo)
    escrito = open(path, 'w').write(
        dado
    )
    return escrito >= len(dado)

def checa_fguarda(processo):
    path = final_base_prof.format(status='True',dist=processo)
    if os.path.isfile(path):
        return True


memoria_da_thread = threading.local()


def obter_sessao_thread_safe() -> Session:
    """
    Esta função verifica se a thread atual já tem uma sessão.
    Se não tiver, ela cria uma nova exclusiva para ela.
    """
    # Verifica se o objeto atual já possui o atributo 'sessao'
    if not hasattr(memoria_da_thread, "sessao"):
        cabecalho = faz_header()
        sessao_nova = Session()
        sessao_nova.headers.update(cabecalho)

        # Salva a sessão na memória exclusiva desta thread
        memoria_da_thread.sessao = sessao_nova

    return memoria_da_thread.sessao


def pega_info_processo(tribunal,processo, http:Session=None):
    if tribunal not in [*tribunais_federais, *tribunais_estaduais]:
        raise RuntimeError(f'tribunal {tribunal} não existe neste contexto')
    url_trib = url_tribunais.format(tribunal=tribunal)
    payload = faz_query(processo)
    prof_ini = time.time()
    if http is None:
        http = obter_sessao_thread_safe()
    retorno = http.post(
        url_trib,
        json=payload
    )
    if hasattr(retorno, 'json'):
        jret =  retorno.json()
    else:
        jret = {}
    if retorno.status_code == 200 and hasattr(retorno, 'json'):
        status =True
    else:
        status = False
    rest = time.time() - prof_ini
    """
    criar uma persistencia leve que possa acumular as chamadas e guardar imediatamente podendo ser num arquivo ou banco de dados local para guardar profilinig
    
    """
    guarda(processo,{'tempo':rest, 'status':status, 'processo':processo, 'tribunal':tribunal})
    return status, jret, rest

import httpx
def faz_sessao_async() -> httpx.AsyncClient:
    cabecalho = faz_header()
    config_timeout = httpx.Timeout(300.0)
    # O AsyncClient gerencia as conexões assíncronas por debaixo dos panos
    return httpx.AsyncClient(headers=cabecalho, timeout=config_timeout)


# A função de consulta também precisa ser assíncrona (async / await)
async def pega_info_processo_async(tribunal, processo, http: httpx.AsyncClient):
    # ... (validações do tribunal e payload continuam iguais) ...
    url_trib = url_tribunais.format(tribunal=tribunal)
    payload = faz_query(processo)

    prof_ini = time.time()

    # AQUI ESTÁ A MÁGICA: O 'await' libera o código para consultar outras APIs
    # enquanto esta aguarda a resposta da rede.
    retorno = await http.post(url_trib, json=payload)

    try:
        jret = retorno.json()
    except Exception:
        jret = {}

    status = (retorno.status_code == 200 and jret != {})
    rest = time.time() - prof_ini
    guarda(processo,{'tempo':rest, 'status':status, 'processo':processo, 'tribunal':tribunal})
    if status:
        guardou =fguarda(processo,jret,status)
        if not guardou:
            status = False
    nret = '{"status":' + '"ok"' if status else '"erro"' + ', "processo": "' + processo + '", "tribunal": "' + tribunal + '"}'
    return status, nret, rest


