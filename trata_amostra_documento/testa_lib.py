from processamento.libs import categorizar_nome_arquivo

import os
dir = '/amostra_dataset'
# percorrer todos os arquivos da pasta dir
for dir_arquivo in  os.listdir(dir):
    dir_arquivo = os.path.join(dir, dir_arquivo)
    for arquivo in os.listdir(dir_arquivo):
        tipo = categorizar_nome_arquivo(arquivo)
        ndir = f'{dir}_imp/{tipo}'
        if not os.path.exists(ndir):
            os.mkdir(ndir)
        oarquivo = os.path.join(dir_arquivo, arquivo)
        narquivo = os.path.join(ndir, arquivo)
        os.rename(oarquivo,narquivo)
        print('@',categorizar_nome_arquivo(arquivo))