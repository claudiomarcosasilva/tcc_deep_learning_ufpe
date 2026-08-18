import json

from servicos.apis_abertas import pega_classe,pega_assunto
from massas.base import classe,assunto

#m = {str(i) : pega_assunto(str(i)) for i in assunto}
#with open('assuntos.json', 'w') as f:
#    f.write(json.dumps(m))

l = {str(i) : pega_classe(str(i)) for i in classe}
with open('../dicionario_insumo/classes.json', 'w') as f:
    f.write(json.dumps(l))