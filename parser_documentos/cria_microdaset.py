import os
import json
import shutil


def construir_dataset_fisico(pasta_documentos: str, arquivo_perfil: str, pasta_saida: str = "amostra_dataset"):
    """
    Lê o JSON de profiling e copia fisicamente os arquivos listados na chave 'amostras'
    para uma nova estrutura de diretórios, separada por classe/tipo de documento.
    """

    # 1. Validação de segurança
    if not os.path.exists(arquivo_perfil):
        print(f"❌ Erro: O arquivo de perfil '{arquivo_perfil}' não foi encontrado.")
        return

    if not os.path.exists(pasta_documentos):
        print(f"❌ Erro: A pasta de origem '{pasta_documentos}' não foi encontrada.")
        return

    # 2. Carrega o JSON com os dados do profiling
    with open(arquivo_perfil, 'r', encoding='utf-8') as f:
        perfil = json.load(f)

    # 3. Cria a pasta raiz do Dataset
    os.makedirs(pasta_saida, exist_ok=True)

    contador_sucesso = 0
    contador_erros = 0

    print(f"Iniciando a cópia dos arquivos para o dataset '{pasta_saida}'...")

    # 4. Itera sobre cada classe de documento e suas respectivas amostras
    for tipo_doc, dados_tipo in perfil.items():
        lista_amostras = dados_tipo.get("amostras", [])

        if not lista_amostras:
            continue

        # Cria uma subpasta específica para a classe atual (ideal para Fine-Tuning)
        pasta_classe_destino = os.path.join(pasta_saida, tipo_doc)
        os.makedirs(pasta_classe_destino, exist_ok=True)

        # 5. Processo de cópia
        for nome_arquivo in lista_amostras:
            caminho_origem = os.path.join(pasta_documentos, nome_arquivo)
            caminho_destino = os.path.join(pasta_classe_destino, nome_arquivo)

            # Checa se o arquivo realmente está lá para evitar quebras
            if os.path.exists(caminho_origem):
                try:
                    # copy2 preserva os metadados do arquivo (data de criação, modificação)
                    shutil.copy2(caminho_origem, caminho_destino)
                    contador_sucesso += 1
                except Exception as e:
                    print(f"Erro ao copiar '{nome_arquivo}': {e}")
                    contador_erros += 1
            else:
                print(f"Aviso: Arquivo não encontrado na origem -> {nome_arquivo}")
                contador_erros += 1

    # 6. Relatório final de execução
    print("-" * 40)
    print("🎯 CONSTRUÇÃO DO DATASET CONCLUÍDA")
    print(f"✅ Arquivos copiados com sucesso: {contador_sucesso}")
    if contador_erros > 0:
        print(f"⚠️ Arquivos com erro/não encontrados: {contador_erros}")
    print("-" * 40)

# ==========================================
# EXEMPLO DE EXECUÇÃO
# ==========================================
# Seus caminhos de diretório
# pasta_dos_txts = "documentos_processos"
# arquivo_json = "perfil_amostras_dataset.json"
#
# Executar a função
# construir_dataset_fisico(pasta_dos_txts, arquivo_json, "amostra_dataset")