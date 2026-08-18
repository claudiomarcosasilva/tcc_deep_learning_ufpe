from valida_parser_documento.checa_label import parse_pje_generic
from valida_parser_documento.checa_match import (
    normalizar_para_comparacao,
    validar_parser_com_label,
)

# varrer a pasta documentos_processo para cada arquivo e fazer um loop
import os
import json


def possui_dados_no_polo(documento_json: dict) -> bool:
    """
    Verifica se a chave 'data-polo' existe no JSON e se pelo menos
    uma de suas propriedades contém algum dado válido.
    """
    # 1. Verifica se 'data-polo' existe e é um dicionário
    data_polo = documento_json.get("data-polo")
    if not data_polo or not isinstance(data_polo, dict):
        return False

    # 2. Itera sobre todas as propriedades dentro de 'data-polo'
    for chave, valor in data_polo.items():
        # Se for uma string, remove os espaços vazios e checa o tamanho
        if isinstance(valor, str) and len(valor.strip()) > 0:
            return True

        # Se for uma lista (ex: polo_ativo), checa se possui pelo menos 1 item
        elif isinstance(valor, list) and len(valor) > 0:
            return True

        # Se for um dicionário (caso o layout mude no futuro)
        elif isinstance(valor, dict) and len(valor) > 0:
            return True

    # 3. Se passar por todas as chaves e todas estiverem vazias ("", [], {})
    return False


def main():
    i = 0
    e = 0
    for file in os.listdir("../pseudo_label"):
        flag_erro = True
        with open(os.path.join("../pseudo_label", file), "r") as xfile:
            json_data = json.load(xfile)

        if possui_dados_no_polo(json_data):
            pfile = json_data.get("nome")
            with open(f"documentos_processos/{pfile}", "r", encoding="utf-8") as f:
                html = f.read()
            processo = pfile.split("ID")[0]
            respo = parse_pje_generic(html, processo, pfile)

            meta = respo.get("metadata", {})
            testa = validar_parser_com_label(meta, json_data)
            valido = testa["valido"]
            if valido:
                with open(f"valida_parser_documento/ok/{file}", "w", encoding="utf-8") as f:
                    f.write(json.dumps(testa, indent=4))
                e = e + 1
                flag_erro = False
            else:
                with open(f"valida_parser_documento/falha/{file}", "w", encoding="utf-8") as f:
                    f.write(json.dumps(testa, indent=4))
                i = i + 1
    print("numero de erros", e)
    print("numero de acertos", i)


if __name__ == "__main__":
    main()
