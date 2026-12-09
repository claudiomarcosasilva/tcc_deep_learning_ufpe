from profiling.extrai_pseudo_ner import extrair_e_salvar_entidades

# ==========================================
# EXEMPLOS DE USO
# ==========================================

# Exemplo 1: Passando uma String HTML
html_raw = '<div class="bd-cabecalho" data-mostrar="eyJwb2xvX2F0aXZvIjp0cnVlfQ==" data-polo="eyJwb2xvX2F0aXZvIjpbeyJ0aXBvIjoiQVVUT1IifV19"></div>'

'''resultado_str = extrair_e_salvar_entidades(
    html_input=html_raw,
    nome="exemplo_string",
    processo="00012750220174036003001",
    pasta_saida="resultados_extraidos"
)'''

# Exemplo 2: Passando o caminho de um arquivo físico
# resultado_arquivo = extrair_e_salvar_entidades(
#     html_input="caminho/para/o/documento_pje.html",
#     nome="documento_pje",
#     processo="5086867-92.2023.4.03.6301",
#     pasta_saida="resultados_extraidos"
# )

import os, json
def verifica(path):
    return os.path.exists(path)
for file in os.listdir('../descoberta/tem/'):
    nfile = file.split('.json')[0]
    xfile = file.split('.txt')[0]
    nova_pasta = 'pseudo_label'
    npaths = f'{nova_pasta}/{xfile}.json'
    if verifica(npaths):
        continue
    with open(f'documentos_processos/{nfile}', 'r', encoding='utf-8') as f:
        html = f.read()
    processo =  processo = file.split('ID')[0]
    nome = nfile
    resultado_arquivo = extrair_e_salvar_entidades(
         html_input=html,
         nome=nome,
         processo=processo,
         pasta_saida=nova_pasta
     )
    flag_erro = True
