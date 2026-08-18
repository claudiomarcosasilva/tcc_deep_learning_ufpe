# ==========================================
# EXEMPLO DE EXECUÇÃO
# ==========================================
# Defina a pasta onde seus arquivos JSON de validação foram salvos
import json

from valida_parser_documento.relatorio import gerar_relatorio_qualidade_parser

pasta_jsons_validacao = "valida_parser_documento/consolidado"
arquivo_destino_json = "valida_parser_documento/relatorio.json"
relatorio = gerar_relatorio_qualidade_parser(pasta_jsons_validacao,arquivo_destino_json)
print(json.dumps(relatorio, indent=4, ensure_ascii=False))