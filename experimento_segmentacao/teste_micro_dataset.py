# ==========================================
# EXEMPLO DE EXECUÇÃO
# ==========================================
# Seus caminhos de diretório
from parser_documentos.cria_microdaset import construir_dataset_fisico

pasta_dos_txts = "documentos_processos"
arquivo_json = "parser_documentos/perfil_amostras_dataset.json"
#
# Executar a função
construir_dataset_fisico(pasta_dos_txts, arquivo_json, "amostra_dataset")