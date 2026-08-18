# ==========================================
# EXEMPLO DE EXECUÇÃO
# ==========================================
# if __name__ == "__main__":
#     pasta_documentos = "caminho/para/seus/documentos_txt"
#     gerar_profiling_e_amostras(pasta_documentos, "perfil_amostras_dataset.json")
from parser_documentos.amostra_processo import gerar_profiling_e_amostras

pasta_documentos = "documentos_processos/"
gerar_profiling_e_amostras(pasta_documentos, "parser_documentos/perfil_amostras_dataset.json")