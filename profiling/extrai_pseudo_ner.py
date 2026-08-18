import os
import base64
import json
from selectolax.parser import HTMLParser


def extrair_e_salvar_entidades(html_input: str, nome: str, processo: str, pasta_saida: str) -> dict:
    """
    Extrai atributos Base64 de um HTML e salva em um arquivo JSON.

    :param html_input: Pode ser o caminho do arquivo (ex: 'docs/meu_arquivo.html') ou a string HTML pura.
    :param nome: Nome do arquivo que será salvo (sem a extensão .json).
    :param processo: Número do processo para compor o payload.
    :param pasta_saida: Diretório onde o JSON será salvo.
    """

    # 1. Verifica se a entrada é um arquivo existente; se for, lê o conteúdo. Caso contrário, assume que é a string HTML.
    if len(html_input) > 600:
        html_str = html_input
    elif os.path.isfile(html_input):
        with open(html_input, 'r', encoding='utf-8') as f:
            html_str = f.read()
    else:
        html_str = html_input

    tree = HTMLParser(html_str)

    # 2. Busca qualquer div que possua os atributos desejados
    alvo = tree.css_first("div[data-polo], div[data-mostrar]")

    # Estrutura base do payload solicitada
    payload = {
        "nome": nome,
        "processo": processo,
        "data-mostrar": None,
        "data-polo": None
    }

    if alvo:
        atributos_alvo = ['data-mostrar', 'data-polo']

        for attr in atributos_alvo:
            valor_b64 = alvo.attributes.get(attr)

            if valor_b64:
                # Higienização e correção do Base64 (Padding e URL-Safe)
                valor_limpo = valor_b64.strip().replace('\n', '').replace('\r', '').replace(' ', '')
                valor_limpo = valor_limpo.replace('-', '+').replace('_', '/')
                padding = 4 - (len(valor_limpo) % 4)
                if padding != 4:
                    valor_limpo += '=' * padding

                try:
                    # Decodifica Base64 e carrega o JSON
                    decoded_bytes = base64.b64decode(valor_limpo)
                    decoded_str = decoded_bytes.decode('utf-8', errors='ignore')
                    payload[attr] = json.loads(decoded_str)
                except Exception as e:
                    payload[attr] = f"Erro na decodificação: {str(e)}"

    # 3. Cria a pasta de saída caso ela não exista
    os.makedirs(pasta_saida, exist_ok=True)

    # 4. Salva o resultado no formato JSON
    # Se o nome já possuir extensão (.html ou .txt), você pode querer limpá-lo antes
    nome_limpo = nome.replace('.txt', '').replace('.html', '')
    caminho_arquivo = os.path.join(pasta_saida, f"{nome_limpo}.json")

    with open(caminho_arquivo, 'w', encoding='utf-8') as f:
        json.dump(payload, f, indent=4, ensure_ascii=False)

    print(f"✅ Arquivo salvo com sucesso em: {caminho_arquivo}")

    return payload

