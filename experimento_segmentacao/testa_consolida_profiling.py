# relatorio = consolidar_relatorio_profiling()
# Para imprimir formatado no console:
# print(json.dumps(relatorio, indent=4, ensure_ascii=False))
import json
from profiling.consolida_profiling import consolidar_relatorio_profiling

relatorio = consolidar_relatorio_profiling()

print(json.dumps(relatorio, indent=4, ensure_ascii=False))