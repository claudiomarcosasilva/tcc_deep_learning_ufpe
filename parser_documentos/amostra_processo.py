import os
import json


def extrair_tipo_documento(nome_arquivo: str) -> str:
    """Extrai a classe do documento com base no padrão '_-_' do PJe."""
    nome_limpo = nome_arquivo.replace('.json', '').replace('.txt', '')
    if '_-_' in nome_limpo:
        return nome_limpo.split('_-_')[-1].strip()
    return "Desconhecido"


def selecionar_amostra_ideal(arquivos_com_tamanho: list, target_n: int = 220) -> list:
    """
    Seleciona uma amostra representativa de tamanho 'target_n'.
    Garante a inclusão dos extremos (edge-cases) e distribui o restante uniformemente.
    """
    # Se o total for menor ou igual à amostra desejada, retorna todos
    if len(arquivos_com_tamanho) <= target_n:
        return [arq[0] for arq in arquivos_com_tamanho]

    # Ordena os documentos por tamanho (em bytes)
    arquivos_ordenados = sorted(arquivos_com_tamanho, key=lambda x: x[1])
    amostras = set()

    # 1. Pega os 10 menores e 10 maiores (Edge-Cases)
    edge_cases_count = 10
    for i in range(edge_cases_count):
        amostras.add(arquivos_ordenados[i][0])  # Menores
        amostras.add(arquivos_ordenados[-(i + 1)][0])  # Maiores

    # 2. Preenche o restante (200 vagas) pegando itens espaçados uniformemente no "meio"
    vagas_restantes = target_n - len(amostras)
    pool_meio = arquivos_ordenados[edge_cases_count:-edge_cases_count]

    if vagas_restantes > 0 and len(pool_meio) > 0:
        # Define o tamanho do "salto" para pegar documentos distribuídos ao longo de todos os tamanhos
        passo = len(pool_meio) / vagas_restantes

        for i in range(vagas_restantes):
            idx = int(i * passo)
            if idx < len(pool_meio):
                amostras.add(pool_meio[idx][0])

    return list(amostras)


def gerar_profiling_e_amostras(diretorio_origem: str, arquivo_saida: str = "profiling_com_amostras.json"):
    """
    Varre os documentos, calcula métricas de tamanho (bytes) e gera o relatório final com as amostras ideais.
    """
    print(f"Iniciando profiling no diretório: {diretorio_origem}...")

    # Estrutura temporária: { "Ato_Ordinatório": [ ("nome_arquivo.txt", 5000), ... ] }
    dados_agrupados = {}

    for arquivo in os.listdir(diretorio_origem):
        caminho_completo = os.path.join(diretorio_origem, arquivo)

        if os.path.isfile(caminho_completo):
            tipo_doc = extrair_tipo_documento(arquivo)
            tamanho_bytes = os.path.getsize(caminho_completo)

            if tipo_doc not in dados_agrupados:
                dados_agrupados[tipo_doc] = []

            dados_agrupados[tipo_doc].append((arquivo, tamanho_bytes))

    # Construção do Relatório Final
    relatorio_final = {}

    for tipo, lista_arquivos in dados_agrupados.items():
        freq = len(lista_arquivos)
        tamanhos = [arq[1] for arq in lista_arquivos]

        # Consolidação de Métricas
        menor_tamanho = min(tamanhos)
        maior_tamanho = max(tamanhos)
        tamanho_medio = int(sum(tamanhos) / freq)

        # Executa o algoritmo de amostragem
        amostras_selecionadas = selecionar_amostra_ideal(lista_arquivos, target_n=220)

        relatorio_final[tipo] = {
            "freq": freq,
            "tamanho_medio": tamanho_medio,
            "menor_tamanho": menor_tamanho,
            "maior_tamanho": maior_tamanho,
            "amostras": amostras_selecionadas
        }

    # Ordena o JSON final pelas classes que mais aparecem (do maior freq para o menor)
    relatorio_final = dict(sorted(relatorio_final.items(), key=lambda x: x[1]['freq'], reverse=True))

    # Salva o arquivo em disco
    with open(arquivo_saida, 'w', encoding='utf-8') as f:
        json.dump(relatorio_final, f, indent=4, ensure_ascii=False)

    print(f"✅ Profiling e amostragem concluídos com sucesso! Relatório gerado em: {arquivo_saida}")
    return relatorio_final

# ==========================================
# EXEMPLO DE EXECUÇÃO
# ==========================================
# if __name__ == "__main__":
#     pasta_documentos = "caminho/para/seus/documentos_txt"
#     gerar_profiling_e_amostras(pasta_documentos, "perfil_amostras_dataset.json")