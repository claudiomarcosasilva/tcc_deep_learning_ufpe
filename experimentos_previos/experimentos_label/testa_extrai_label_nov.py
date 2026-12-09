i=0
from valida_parser_documento.checa_label import parse_pje_generic
import os, json
ndir = '/srv/cursor/trabalho_tcc_deep/batimento_label_complemento'
ddir = '/srv/cursor/trabalho_tcc_deep/batimento_label_contra'
for file in os.listdir(ndir):
    #print(file)
    flag_erro = True
    with open(os.path.join(ndir, file), 'r') as xfile:
        html = xfile.read()

    processo = file.split('ID')[0]
    respo = parse_pje_generic(html, processo, file)
    nfile = file.replace('.txt','.json')
    with open(f'{ddir}/{file}', 'w', encoding='utf-8') as f:
        f.write(json.dumps(respo, indent=4))

