import os
import json
from collections import defaultdict, Counter


def consolidar_relatorio_profiling(diretorio_origem="descoberta/tem", arquivo_saida="relatorio_consolidado.json"):
    """
    Lê os JSONs gerados pelo caçador base64, extrai o tipo do documento e
    consolida a frequência das tags, atributos e propriedades extraídas.
    """

    # Dicionário aninhado utilizando defaultdict e Counter para facilitar as contagens
    consolidado = defaultdict(lambda: {
        "arquivos_unicos": set(),  # Usado para contar quantos documentos únicos deste tipo existem
        "tags_encontradas": Counter(),
        "atributos_encontrados": Counter(),
        "propriedades_extraidas": Counter()
    })

    if not os.path.exists(diretorio_origem):
        print(f"Diretório '{diretorio_origem}' não encontrado.")
        return

    # Percorre todos os arquivos cacheados
    for nome_arquivo_json in os.listdir(diretorio_origem):
        if not nome_arquivo_json.endswith('.json'):
            continue

        caminho_arquivo = os.path.join(diretorio_origem, nome_arquivo_json)

        try:
            with open(caminho_arquivo, 'r', encoding='utf-8') as f:
                dados = json.load(f)

            # O dicionário raiz tem o nome original do .txt como chave
            for nome_original_txt, lista_descobertas in dados.items():

                # 1. Extração do Tipo de Arquivo
                # Split por '_-_' captura o último bloco (ex: 'Despacho_de_Inspeção_(Despacho_de_Inspeção).txt')
                tipo_arquivo = nome_original_txt.split('_-_')[-1].replace('.txt', '').strip()

                # Registra que esse arquivo faz parte desse tipo (para contagem de documentos totais)
                consolidado[tipo_arquivo]["arquivos_unicos"].add(nome_original_txt)

                # 2. Percorrendo cada objeto Base64 decodificado no documento
                for descoberta in lista_descobertas:
                    tag = descoberta.get("tag_nome", "desconhecida")
                    atributo = descoberta.get("atributo_encontrado", "desconhecido")
                    conteudo = descoberta.get("conteudo_extraido", {})

                    # Incrementa contadores primários
                    consolidado[tipo_arquivo]["tags_encontradas"][tag] += 1
                    consolidado[tipo_arquivo]["atributos_encontrados"][atributo] += 1

                    # 3. Extração e contagem das propriedades de dentro do JSON Base64
                    if isinstance(conteudo, dict):
                        for propriedade in conteudo.keys():
                            consolidado[tipo_arquivo]["propriedades_extraidas"][propriedade] += 1

                    elif isinstance(conteudo, list):
                        # Caso a propriedade seja uma matriz de objetos
                        for elemento in conteudo:
                            if isinstance(elemento, dict):
                                for propriedade in elemento.keys():
                                    consolidado[tipo_arquivo]["propriedades_extraidas"][propriedade] += 1

        except Exception as e:
            print(f"Erro ao processar {nome_arquivo_json}: {e}")

    # Formatação Final: Transforma os Counters e Sets em estruturas JSON amigáveis
    relatorio_final = {}
    for tipo_doc, dados_tipo in consolidado.items():
        relatorio_final[tipo_doc] = {
            "total_documentos": len(dados_tipo["arquivos_unicos"]),
            "ocorrencias_tags": dict(dados_tipo["tags_encontradas"].most_common()),
            "ocorrencias_atributos": dict(dados_tipo["atributos_encontrados"].most_common()),
            "ocorrencias_propriedades_extraidas": dict(dados_tipo["propriedades_extraidas"].most_common())
        }

    # Salva o relatório estruturado em disco
    with open(arquivo_saida, 'w', encoding='utf-8') as f:
        json.dump(relatorio_final, f, indent=4, ensure_ascii=False)

    print(f"Relatório consolidado salvo com sucesso em: {arquivo_saida}")
    return relatorio_final

# --- Execução ---
# relatorio = consolidar_relatorio_profiling()
# Para imprimir formatado no console:
# print(json.dumps(relatorio, indent=4, ensure_ascii=False))

import os
import json
from collections import defaultdict, Counter


def consolidar_por_tag_e_atributo(diretorio_origem="descoberta/tem", arquivo_saida="relatorio_tags_atributos.json"):
    """
    Lê os JSONs cacheados e inverte o agrupamento para a hierarquia:
    Tag HTML -> Atributo Base64 -> Tipo de Documento : Frequência
    """

    # Estrutura: consolidado[tag_nome][atributo_encontrado] = Counter(tipo_documento: ocorrencias)
    consolidado = defaultdict(lambda: defaultdict(Counter))

    if not os.path.exists(diretorio_origem):
        print(f"Diretório '{diretorio_origem}' não encontrado.")
        return

    # Percorre os arquivos na pasta
    for nome_arquivo_json in os.listdir(diretorio_origem):
        if not nome_arquivo_json.endswith('.json'):
            continue

        caminho_arquivo = os.path.join(diretorio_origem, nome_arquivo_json)

        try:
            with open(caminho_arquivo, 'r', encoding='utf-8') as f:
                dados = json.load(f)

            # Itera sobre as chaves raízes (que contêm o nome do arquivo .txt original)
            for nome_original_txt, lista_descobertas in dados.items():

                # Extrai o tipo do documento fatiando pelo '_-_' e removendo o '.txt'
                tipo_arquivo = nome_original_txt.split('_-_')[-1].replace('.txt', '').strip()

                # Percorre cada extração de Base64 encontrada dentro daquele documento
                for descoberta in lista_descobertas:
                    tag = descoberta.get("tag_nome", "desconhecida")
                    atributo = descoberta.get("atributo_encontrado", "desconhecido")

                    # Incrementa em +1 a ocorrência daquele tipo de arquivo para a combinação Tag -> Atributo
                    consolidado[tag][atributo][tipo_arquivo] += 1

        except Exception as e:
            print(f"Erro ao processar {nome_arquivo_json}: {e}")

    # Converte os objetos defaultdict e Counter em dicionários normais do Python
    # para permitir a serialização limpa em JSON.
    relatorio_final = {}
    for tag, atributos in consolidado.items():
        relatorio_final[tag] = {}
        for atributo, contador_tipos in atributos.items():
            # dict(Counter.most_common()) já entrega ordenado do mais frequente para o menos frequente
            relatorio_final[tag][atributo] = dict(contador_tipos.most_common())

    # Salva o arquivo em disco
    with open(arquivo_saida, 'w', encoding='utf-8') as f:
        json.dump(relatorio_final, f, indent=4, ensure_ascii=False)

    print(f"Relatório consolidado agrupado por Tag/Atributo salvo com sucesso em: {arquivo_saida}")
    return relatorio_final

# --- Execução ---
# relatorio = consolidar_por_tag_e_atributo()
# print(json.dumps(relatorio, indent=4, ensure_ascii=False))




def comparar_cobertura_extracao(dir_tem="descoberta/tem", dir_nao_tem="descoberta/nao_tem",
                                arquivo_saida="relatorio_cobertura.json"):
    """
    Varre as pastas 'tem' e 'nao_tem', extrai o tipo de documento do nome do arquivo
    e gera um relatório comparativo de frequências.
    """

    # Estrutura base: dicionário onde cada chave terá {'tem': 0, 'nao_tem': 0}
    consolidado = defaultdict(lambda: {'tem': 0, 'nao_tem': 0})

    # Função auxiliar para higienizar e extrair o tipo do documento
    def extrair_tipo_documento(nome_arquivo):
        # Remove as extensões para limpar o final da string
        nome_limpo = nome_arquivo.replace('.json', '').replace('.txt', '')

        # Isola a classificação do documento após o último '_-_'
        if '_-_' in nome_limpo:
            return nome_limpo.split('_-_')[-1].strip()
        return "Desconhecido"

    # 1. Contagem dos documentos na pasta "tem"
    if os.path.exists(dir_tem):
        for arquivo in os.listdir(dir_tem):
            if arquivo.endswith('.json') or arquivo.endswith('.txt'):
                tipo_doc = extrair_tipo_documento(arquivo)
                consolidado[tipo_doc]['tem'] += 1
    else:
        print(f"Aviso: Diretório '{dir_tem}' não localizado.")

    # 2. Contagem dos documentos na pasta "nao_tem"
    if os.path.exists(dir_nao_tem):
        for arquivo in os.listdir(dir_nao_tem):
            if arquivo.endswith('.json') or arquivo.endswith('.txt'):
                tipo_doc = extrair_tipo_documento(arquivo)
                consolidado[tipo_doc]['nao_tem'] += 1
    else:
        print(f"Aviso: Diretório '{dir_nao_tem}' não localizado.")

    # 3. Ordenação (Opcional: Ordena do tipo de documento mais frequente para o menos frequente)
    relatorio_final = dict(sorted(
        consolidado.items(),
        key=lambda item: item[1]['tem'] + item[1]['nao_tem'],
        reverse=True
    ))

    # 4. Salva o resultado consolidado em disco
    with open(arquivo_saida, 'w', encoding='utf-8') as f:
        json.dump(relatorio_final, f, indent=4, ensure_ascii=False)

    print(f"Relatório de cobertura gerado com sucesso em: {arquivo_saida}")
    return relatorio_final

# --- Execução do Script ---
# relatorio = comparar_cobertura_extracao()
# print(json.dumps(relatorio, indent=4, ensure_ascii=False))