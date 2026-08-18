from urllib.parse import urljoin

from parsers.parser_documentos_imp import parse_detalhe_processo
from configurador.configura_path_pje import url_base as url
import json
from requests import Session

def pega_dados():
    with open('/srv/cursor/trabalho_tcc_deep/massas/processos.json', 'r') as f:
        dados = json.load(f)
    return dados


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

http = faz_sessao()
nmassa = pega_dados()
det =  ["/pje/ConsultaPublica/DetalheProcessoConsultaPublica/listView.seam?ca=1c12eb7ef950db3e640842c2055b859672e29b7cf4f3f0ff"]
det = [i.get('link_detalhe') for o in nmassa for i in o if isinstance(i, dict) and 'link_detalhe' in i.keys()]

acumulados = []
for detalha in det:
    nurl = urljoin(url,detalha)
    html = http.get(nurl)
    dados_extraidos = parse_detalhe_processo(html.text)

    # Exibe o dicionário formatado como JSON para fácil visualização
    acumulados.append(dados_extraidos)
jacum = json.dumps(acumulados, indent=4, ensure_ascii=False)
with open('/srv/cursor/trabalho_tcc_deep/massas/dados_extraidos.json', 'w') as f:
    f.write(jacum)