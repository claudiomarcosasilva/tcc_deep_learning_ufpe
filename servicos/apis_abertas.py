from configurador.configura_path import uri_classes, uri_assuntos
import requests
import json

def pega_classe(id_classe):
    """
    Fetches a class based on the provided class identifier.

    This function takes an identifier for a class and retrieves
    the corresponding class details. The function assumes
    the identifier is valid and points to an existing class.

    :param id_classe: Identifier of the class.
    :type id_classe: Any
    :return: The class corresponding to the given identifier.
    :rtype: Any
    """
    """return api template:
 [
  {
    "data_versao": "11/09/2025",
    "cod_item": 14695,
    "nome": "Procedimento do Juizado Especial da Fazenda Pública",
    "dscGlossario": "<p>\n\t<span style=\"color: rgb(0, 51, 102); font-family: Arial, Helvetica, sans-serif; background-color: rgb(243, 247, 248);\">Classe a ser utilizada nos processos que tramitam nos Juizados Especiais da Fazenda P&uacute;blica.</span></p>\n",
    "complementos": null,
    "textoParametrizado": null,
    "cod_item_pai": 1107
  }
]
    """
    consumer = requests.session()
    retorno = consumer.get(uri_classes.format(classe=id_classe))
    if retorno.status_code == 200:
        try:
            json = retorno.json()
        except:
            return False
    else:
        return False
    return json


def pega_assunto(id_assunto):
    """
    Fetches an assignment based on the provided assignment identifier.
    :param id_assunto:
    :return:
    """
    """return api template:
    [
  {
    "data_versao": "11/09/2025",
    "cod_item": 899,
    "nome": "DIREITO CIVIL",
    "dscGlossario": "",
    "complementos": null,
    "textoParametrizado": null,
    "cod_item_pai": null
  }
]"""
    consumer = requests.session()
    retorno = consumer.get(uri_assuntos.format(assunto=id_assunto))
    if retorno.status_code == 200:
        try:
            json = retorno.json()
        except:
            return False
    else:
        return False
    return json