# relatorio = consolidar_relatorio_profiling()
# Para imprimir formatado no console:
# print(json.dumps(relatorio, indent=4, ensure_ascii=False))
import json
from profiling.consolida_profiling import consolidar_por_tag_e_atributo

relatorio = consolidar_por_tag_e_atributo()

print(json.dumps(relatorio, indent=4, ensure_ascii=False))