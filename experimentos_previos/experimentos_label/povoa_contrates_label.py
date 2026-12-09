import json

from processamento.libs import categorizar_nome_arquivo

import os, shutil
dir = '/batimento_label'

xdir = '/srv/cursor/trabalho_tcc_deep/documentos_processos'
# percorrer todos os arquivos da pasta dir
for dir_arquivo in  os.listdir(dir):
    arquivo = os.path.join(dir, dir_arquivo)
    with open(arquivo, 'r', encoding='utf-8') as f:
        dados = json.load(f)
    ends = dados.get('dados_validacao_pseudo_label', {}).get('nome','')
    decalque = os.path.join(xdir, ends)
    #enda = categorizar_nome_arquivo(dados['nome_arquivo'])
    dir_dest = dir + '_complemento'
    if not os.path.exists(dir_dest):
        os.mkdir(dir_dest)
    arq_dest = shutil.copy(decalque, dir_dest)