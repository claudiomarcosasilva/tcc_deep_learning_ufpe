import base64
import json
from selectolax.parser import HTMLParser

def cacador_base64_json(html_str: str) -> list:
    tree = HTMLParser(html_str)
    descobertas = []

    # Itera sobre absolutamente todas as tags do HTML
    for node in tree.css("*"):
        # Ignora tags de imagem/fontes que sabidamente tem dados binários inúteis para texto
        if node.tag in ['img', 'svg', 'source']:
            continue

        # Analisa todos os atributos da tag atual
        for nome_attr, valor_attr in node.attributes.items():
            if not valor_attr or ' ' in valor_attr:
                continue  # Base64 não contém espaços

            try:
                # Tenta decodificar o valor
                decoded_str = base64.b64decode(valor_attr).decode('utf-8')

                # Heurística rápida: todo JSON válido começa com '{' ou '['
                if decoded_str.startswith('{') or decoded_str.startswith('['):
                    json_data = json.loads(decoded_str)

                    descobertas.append({
                        "tag": node.tag,
                        "id": node.attributes.get("id"),
                        "class": node.attributes.get("class"),
                        "atributo": nome_attr,
                        "conteudo_json": json_data
                    })
            except Exception:
                # Se falhar no b64decode, no decode('utf-8') ou no json.loads(),
                # significa que o atributo não era um JSON em Base64. Seguimos em frente.
                pass

    return descobertas


import base64
import json
from selectolax.parser import HTMLParser


def cacador_base64_json_avancado(html_str: str) -> list:
    tree = HTMLParser(html_str)
    descobertas = []

    for node in tree.css("*"):
        # Ignora tags visuais ou de metadados padrão
        if node.tag in ['img', 'svg', 'source', 'link', 'script', 'style', 'meta']:
            continue

        for nome_attr, valor_attr in node.attributes.items():
            # 1. Filtro rápido de tamanho e nulidade
            if not valor_attr or len(valor_attr) < 10:
                continue

            # 2. Higienização da String (Remove quebras de linha que o DOM pode injetar)
            valor_attr = valor_attr.strip().replace('\n', '').replace('\r', '')

            # 3. HEURÍSTICA DE OURO:
            # '{"' em Base64 sempre gera 'ey'
            # '["' em Base64 sempre gera 'Wy'
            if not (valor_attr.startswith('ey') or valor_attr.startswith('Wy')):
                continue

            # 4. Compatibilidade Universal (Converte URL-Safe para Base64 Padrão)
            valor_attr = valor_attr.replace('-', '+').replace('_', '/')

            # 5. Correção Dinâmica de Padding (=)
            padding = 4 - (len(valor_attr) % 4)
            if padding != 4:
                valor_attr += '=' * padding

            try:
                # 6. Decodificação Segura
                decoded_bytes = base64.b64decode(valor_attr)
                decoded_str = decoded_bytes.decode('utf-8', errors='ignore')

                # 7. Parse Final
                json_data = json.loads(decoded_str)

                descobertas.append({
                    "tag": node.tag,
                    "id": node.attributes.get("id"),
                    "class": node.attributes.get("class"),
                    "atributo": nome_attr,
                    "conteudo_json": json_data
                })
            except Exception:
                # Se falhar aqui, realmente não era um JSON válido.
                pass

    return descobertas


# Exemplo de Uso:
# html_bruto = open('documento_pje.html', 'r', encoding='utf-8').read()
# resultados = cacador_base64_json_avancado(html_bruto)
# print(json.dumps(resultados, indent=2, ensure_ascii=False))

def extrair_entidades_cabecalho(html_str: str) -> dict:
    tree = HTMLParser(html_str)

    # Busca especificamente a div do cabeçalho
    cabecalho = tree.css_first("div.bd-cabecalho")

    if not cabecalho:
        return {"erro": "Cabeçalho não encontrado"}

    payload = {}

    # Lista dos atributos que sabemos conter Base64
    atributos_alvo = ['data-polo', 'data-mostrar']

    for attr in atributos_alvo:
        valor_b64 = cabecalho.attributes.get(attr)
        if valor_b64:
            try:
                # Decodifica Base64 para String e depois converte de String JSON para Dicionário
                json_string = base64.b64decode(valor_b64).decode('utf-8')
                payload[attr] = json.loads(json_string)
            except Exception as e:
                payload[attr] = f"Erro na decodificação: {e}"

    return payload

# O retorno para o HTML enviado será:
# {
#   "data-polo": {
#     "polo_ativo": [{"tipo": "EXEQUENTE", "partes": ["INSTITUTO NACIONAL DO SEGURO SOCIAL - INSS"]}],
#     "polo_passivo": [{"tipo": "EXECUTADO", "partes": ["IRINEU ISRAEL SCHOLL"]}],
#     "representante_polo_ativo": "ADVOGADO do(a) EXEQUENTE: MARILIA CASTANHO PEREIRA DOS SANTOS - SP253065\n",
#     "representante_polo_passivo": "ADVOGADO do(a) EXECUTADO: NELSON ANTONIO OLIVEIRA BORZI - SP76280\n",
#     "terceiro_interessado": "",
#     "representante_terceiro_interessado": ""
#   },
#   "data-mostrar": { ... }
# }

from bs4 import BeautifulSoup


def cacador_base64_bs4(html_str: str, nome,processo) -> list:
    # Inicializa o BeautifulSoup (pode usar 'lxml' se preferir mais velocidade)
    soup = BeautifulSoup(html_str, 'html.parser')
    descobertas = {}
    # Busca absolutamente todas as tags do documento
    for tag in soup.find_all(True):

        # tag.attrs retorna um dicionário com os atributos da tag
        for nome_attr, valor_attr in tag.attrs.items():
            if nome_attr in ['class', 'id', 'style']:
                continue
            # O BS4 transforma alguns atributos em listas (ex: class="bd-cabecalho bd-rop" vira ['bd-cabecalho', 'bd-rop'])
            # Precisamos converter para string antes de contar os caracteres
            if isinstance(valor_attr, list):
                valor_str = " ".join(valor_attr)
            else:
                valor_str = str(valor_attr)

            # A SUA HEURÍSTICA: Só processa se tiver mais de 60 caracteres
            if len(valor_str) <= 160:
                continue

            # Removemos espaços e quebras de linha que o HTML pode ter jogado no meio
            valor_limpo = valor_str.strip().replace('\n', '').replace('\r', '').replace(' ', '')

            # Ajuste de URL-Safe para Base64 tradicional
            valor_limpo = valor_limpo.replace('-', '+').replace('_', '/')

            # Adiciona o padding (=) obrigatório do Python caso esteja faltando
            padding = 4 - (len(valor_limpo) % 4)
            if padding != 4:
                valor_limpo += '=' * padding

            try:
                # Tenta decodificar de Base64 para String
                decoded_bytes = base64.b64decode(valor_limpo)
                decoded_str = decoded_bytes.decode('utf-8')

                # Tenta converter de String para JSON
                try:
                    json_data = json.loads(decoded_str)
                except json.JSONDecodeError:
                    json_data = ''
                # Se não deu erro em nenhum passo acima, encontramos um tesouro!
                ob_cache ={
                    "processo":processo,
                    "nome":nome,
                    "tag_nome": tag.name,
                    "tag_id": tag.get('id'),
                    "tag_class": tag.get('class'),
                    "atributo_encontrado": nome_attr,
                    "conteudo_extraido": json_data
                }
                if nome not in descobertas.keys():
                    descobertas[nome] = []
                descobertas[nome].append(ob_cache)

            except Exception:
                # Se der qualquer erro (não era base64, não era UTF-8, não era JSON),
                # o código simplesmente ignora silenciosamente e vai para o próximo atributo.
                pass

    return descobertas

# --- COMO USAR ---
# com open('exemplo.txt', 'r', encoding='utf-8') as f:
#     html_exemplo = f.read()
#
# resultado = cacador_base64_bs4(html_exemplo)
# print(json.dumps(resultado, indent=2, ensure_ascii=False))