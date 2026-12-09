# relatorio = consolidar_relatorio_profiling()
# Para imprimir formatado no console:
# print(json.dumps(relatorio, indent=4, ensure_ascii=False))
import json
from profiling.consolida_profiling import comparar_cobertura_extracao

relatorio = comparar_cobertura_extracao()

print(json.dumps(relatorio, indent=4, ensure_ascii=False))