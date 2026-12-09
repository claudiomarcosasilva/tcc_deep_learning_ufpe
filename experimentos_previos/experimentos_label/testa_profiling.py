from profiling.checa_perfil import cacador_base64_bs4 as cacador_base64_json

def testa_profiling(file):
    if os.path.exists(f'descoberta/tem/{file}.json') or os.path.exists(f'descoberta/nao_tem/{file}.json'):
        return False
    return True
#varrer a pasta documentos_processo para cada arquivo e fazer um loop
import os, json
for file in os.listdir('../documentos_processos'):
    print(file)
    flag_erro = True
    if testa_profiling(file): # == '00000894120174036003000ID:_588381365_-_2026-07-13_11:40:16.458_-_Decisão_(Decisão).txt':
        with open(f'documentos_processos/{file}', 'r', encoding='utf-8') as f:
            html = f.read()
        processo = file.split('ID')[0]
        respo = cacador_base64_json(html, nome=file, processo=processo)
        if len(respo) > 0:
            flag_erro = False
        status = 'tem' if not flag_erro else 'nao_tem'
        with open(f'descoberta/{status}/{file}.json', 'w') as f:
            f.write(json.dumps(respo, indent=4))
            print(respo)