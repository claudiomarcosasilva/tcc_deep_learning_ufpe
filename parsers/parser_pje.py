from bs4 import BeautifulSoup
from dataclasses import dataclass, asdict
from typing import Dict, Optional


# ==========================================
# 1. Objeto de Estrutura de Dados
# ==========================================
@dataclass
class PaginaPjeExtraida:
    """Objeto que representa a estrutura extraída da página do PJe"""
    cabecalho: Dict[str, Optional[str]]
    form: Dict[str, str]
    body: str
    footer: str

    def to_dict(self) -> dict:
        """Converte o objeto estruturado em um dicionário Python padrão"""
        return asdict(self)


# ==========================================
# 2. Classe Parser
# ==========================================
class PjeParser:
    def __init__(self, html_content: str):
        # Inicializa o parser
        self.soup = BeautifulSoup(html_content, 'html.parser')

    def _extrair_cabecalho(self) -> Dict[str, Optional[str]]:
        """Extrai título, url (via OpenGraph meta) e redirecionamentos"""
        titulo_tag = self.soup.find('title')
        titulo = titulo_tag.get_text(strip=True) if titulo_tag else None

        # O PJe usa meta properties do tipo og:url para a URL da página
        url_tag = self.soup.find('meta', property='og:url')
        url = url_tag.get('content') if url_tag else None

        # Busca por redirecionamentos automáticos via tag meta refresh
        redirect_tag = self.soup.find('meta', attrs={'http-equiv': 'refresh'})
        redirect = redirect_tag.get('content') if redirect_tag else None

        return {
            "titulo": titulo,
            "url": url,
            "redirect": redirect
        }

    def _extrair_formulario(self) -> Dict[str, str]:
        """Varre todos os formulários e extrai os inputs, selects e textareas"""
        form_data = {}

        # Pega todos os formulários da página
        for form in self.soup.find_all('form'):
            # Varre os campos de entrada dentro do form
            for campo in form.find_all(['input', 'select', 'textarea']):
                nome = campo.get('name')
                if not nome:
                    continue

                valor = campo.get('value', '')

                # Tratamento especial para o Select (pega a opção selecionada)
                if campo.name == 'select':
                    opcao_selecionada = campo.find('option', selected=True)
                    if opcao_selecionada:
                        valor = opcao_selecionada.get('value', '')

                form_data[nome] = valor

        # Atalho amigável: Cria uma chave simplificada para o view_state
        # (o JSF exige o nome complexo 'javax.faces.ViewState', mas criamos um alias)
        if 'javax.faces.ViewState' in form_data:
            form_data['view_state'] = form_data['javax.faces.ViewState']

        return form_data

    def _extrair_body_limpo(self) -> str:
        """Extrai os textos principais removendo lixo de javascript e css"""
        # Faz uma cópia da árvore para não destruir o parse original
        copia_soup = BeautifulSoup(str(self.soup), 'html.parser')

        # Remove tags invisíveis e que sujam o texto
        for elemento in copia_soup(["script", "style", "noscript", "link", "meta"]):
            elemento.decompose()

        # O PJe engloba o conteúdo principal na div 'pageBody'
        area_principal = copia_soup.find('div', id='pageBody')
        if area_principal:
            # Retorna o texto separando os blocos por quebra de linha
            return area_principal.get_text(separator='\n', strip=True)
        elif copia_soup.body:
            return copia_soup.body.get_text(separator='\n', strip=True)

        return ""

    def _extrair_footer(self) -> str:
        """
        O PJe geralmente não usa uma tag <footer> padronizada.
        As informações de rodapé e versão ficam em modais ocultos ou divs específicas.
        """
        textos_footer = []

        # Captura as informações de versão do sistema (Build, data de atualização, etc)
        modal_versao = self.soup.find('div', class_='modal-versao')
        if modal_versao:
            textos_footer.append(modal_versao.get_text(separator=' | ', strip=True))

        # Captura dados de contato
        modal_contato = self.soup.find('div', class_='modal-contato')
        if modal_contato:
            textos_footer.append("CONTATOS: " + modal_contato.get_text(separator=' ', strip=True)[:200] + "...")

        return "\n".join(textos_footer) if textos_footer else "Footer não localizado."

    def analisar(self) -> PaginaPjeExtraida:
        """
        Orquestra a extração e devolve o Objeto DataClass estruturado
        """
        return PaginaPjeExtraida(
            cabecalho=self._extrair_cabecalho(),
            form=self._extrair_formulario(),
            body=self._extrair_body_limpo(),
            footer=self._extrair_footer()
        )


def montar_payload_pesquisa(formulario_base: dict, **kwargs) -> dict:
    """
    Descarrega o formulário base e injeta os parâmetros de pesquisa e AJAX
    para o envio no PJe.

    Uso: payload = montar_payload_pesquisa(objeto.form, numero_processo='5014304...', nome_parte='Silva')
    """
    # 1. Faz uma cópia para não alterar o dicionário original extraído
    payload = formulario_base.copy()

    # Remove o alias amigável (mantendo o obrigatório 'javax.faces.ViewState')
    if 'view_state' in payload:
        del payload['view_state']

    # 2. Dicionário de tradução (De: nome amigável -> Para: ID bizarro do PJe)
    mapa_campos = {
        'numero_processo': 'fPP:numProcesso-inputNumeroProcessoDecoration:numProcesso-inputNumeroProcesso',
        'processo_referencia': 'fPP:j_id165:processoReferenciaInput',
        'nome_parte': 'fPP:dnp:nomeParte',
        'cpf_cnpj': 'fPP:dpDec:documentoParte',
        'nome_advogado': 'fPP:j_id183:nomeAdv',
        'oab_numero': 'fPP:Decoration:numeroOAB',
        'oab_letra': 'fPP:Decoration:j_id226',
        'oab_uf': 'fPP:Decoration:estadoComboOAB',
        'data_inicio': 'fPP:dataAutuacaoDecoration:dataAutuacaoInicioInputDate',
        'data_fim': 'fPP:dataAutuacaoDecoration:dataAutuacaoFimInputDate',
    }

    # 3. Preenche o payload com os valores passados pelo usuário
    for chave, valor in kwargs.items():
        if chave in mapa_campos:
            chave_real_jsf = mapa_campos[chave]
            payload[chave_real_jsf] = str(valor)

    # 4. Força as chaves de rádio que vêm marcadas por padrão (comportamento do navegador)
    payload['mascaraProcessoReferenciaRadio'] = 'on'
    payload['tipoMascaraDocumento'] = 'on'

    # 5. Injeta os parâmetros da requisição AJAX (RichFaces/Seam)
    payload['AJAXREQUEST'] = '_viewRoot'
    payload['AJAX:EVENTS_COUNT'] = '1'

    # ID dinâmico da ação (o que você capturou no curl)
    payload['fPP:j_id247'] = 'fPP:j_id247'
    # Fallback comum caso o ID dinâmico falhe:
    payload['fPP:searchProcessos'] = 'fPP:searchProcessos'

    return payload


from bs4 import BeautifulSoup
import re


def extrair_resultados_pesquisa(html_ajax, processo):
    """
    Faz o parse do HTML/XML retornado pelo PJe após a pesquisa
    e extrai o link limpo, as partes e a última movimentação.
    """
    soup = BeautifulSoup(html_ajax, 'html.parser')
    resultados = []

    # Encontra o corpo da tabela de processos
    tbody = soup.find('tbody', {'id': 'fPP:processosTable:tb'})

    if not tbody:
        print("Nenhum resultado encontrado ou tabela não localizada.")
        return resultados

    # Percorre todas as linhas (processos) encontradas
    for linha in tbody.find_all('tr'):
        colunas = linha.find_all('td')

        # Ignora linhas que não tenham a estrutura esperada (3 colunas)
        if len(colunas) < 3:
            continue

        # -------------------------------------------------------------
        # 1. Extração do Link (Limpando o javascript:openPopUp)
        # -------------------------------------------------------------
        link_detalhe = None
        botao_link = colunas[0].find('a')

        if botao_link and 'onclick' in botao_link.attrs:
            onclick_text = botao_link['onclick']
            # Usa Regex para capturar o que está entre aspas logo após 'Consulta pública',
            match = re.search(r"openPopUp\([^,]+,\s*'([^']+)'\)", onclick_text)
            if match:
                link_detalhe = match.group(1)

        # -------------------------------------------------------------
        # 2. Extração das Partes e Dados do Processo
        # -------------------------------------------------------------
        # A coluna 2 possui a seguinte estrutura:
        # TEXTO DA CLASSE <a> TEXTO DO PROCESSO E ASSUNTO </a> TEXTO DAS PARTES

        classe_judicial = ""
        numero_assunto = ""
        partes = ""

        tag_a_processo = colunas[1].find('a')
        if tag_a_processo:
            # O texto antes da tag <a> é a classe judicial
            if tag_a_processo.previous_sibling:
                classe_judicial = str(tag_a_processo.previous_sibling).strip()

            # O texto dentro da tag <a> é o número e assunto
            numero_assunto = tag_a_processo.get_text(strip=True)

            # O texto depois da tag <a> é o nome das partes (Ex: AUTOR X INSS)
            if tag_a_processo.next_sibling:
                partes = str(tag_a_processo.next_sibling).strip()

        # -------------------------------------------------------------
        # 3. Extração da Última Movimentação
        # -------------------------------------------------------------
        ultima_movimentacao = colunas[2].get_text(strip=True)

        if (link_detalhe is not None and len(link_detalhe) > 4):
            # Monta o dicionário para este processo
            dados_processo = {
                'processo': processo,
                'numero_assunto': numero_assunto,
                'classe_judicial': classe_judicial,
                'partes': partes,
                'ultima_movimentacao': ultima_movimentacao,
                'link_detalhe': link_detalhe
            }
            resultados.append(dados_processo)

    return resultados


def aplicar_mascara_cnj(entrada):
    # 1. Remove tudo que NÃO for número (letras, espaços, pontuações)
    numeros = re.sub(r'\D', '', str(entrada))

    # Se não houver números na entrada, retorna vazio
    if not numeros:
        return "Nenhum número encontrado."

    # 2. Garante que a string tenha exatamente 20 dígitos.
    # Se tiver menos de 20, preenche com zeros à esquerda (comum em processos mais antigos).
    # Se tiver mais de 20, corta para pegar apenas os 20 últimos.
    numeros = numeros.zfill(20)[-20:]

    # 3. Fatiamento aplicando a máscara: NNNNNNN-DD.AAAA.J.TR.OOOO
    mascarado = f"{numeros[:7]}-{numeros[7:9]}.{numeros[9:13]}.{numeros[13:14]}.{numeros[14:16]}.{numeros[16:]}"

    return mascarado

