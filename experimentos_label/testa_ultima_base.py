import os
import json


def auditar_match_parcial(base_comparacao = "valida_parser_documento/consolidado",dir_pseudo_label="pseudo_label", dir_descoberta="descoberta/tem",
                          dir_saida="batimento_label"):
    """
    Filtra os arquivos com match parcial, junta o resultado da validação
    com o conteúdo extraído do parser (Base64) e salva em uma pasta de auditoria.
    """

    # Cria a pasta de saída se ela não existir
    os.makedirs(dir_saida, exist_ok=True)

    # Verifica se as pastas de origem existem
    if not os.path.exists(dir_pseudo_label):
        print(f"❌ Diretório '{dir_pseudo_label}' não encontrado.")
        return
    if not os.path.exists(dir_descoberta):
        print(f"❌ Diretório '{dir_descoberta}' não encontrado.")
        return

    contador_auditados = 0
    print(f"🔍 Buscando matches parciais em '{dir_pseudo_label}'...")

    for nome_arquivo in os.listdir(base_comparacao):
        if not nome_arquivo.endswith('.json'):
            continue

        caminho_pseudo = os.path.join(dir_pseudo_label, nome_arquivo)
        caminho_comparacao = os.path.join(base_comparacao, nome_arquivo)

        try:
            with open(caminho_comparacao, 'r', encoding='utf-8') as f:
                dados_pseudo = json.load(f)

            detalhes = dados_pseudo.get("detalhes", {})

            # Conta quantos valores "true" existem
            acertos = sum([
                bool(detalhes.get("match_polo_ativo", False)),
                bool(detalhes.get("match_polo_passivo", False)),
                bool(detalhes.get("match_advogado", False))
            ])

            # Condição para Match Parcial: 1 ou 2 acertos
            if 1 <= acertos <= 2:
                with open(caminho_pseudo, 'r', encoding='utf-8') as f:
                    dados_pseudo = json.load(f)
                # Calcula o nome do arquivo correspondente na pasta descoberta/tem/
                # Transforma 'arquivo.json' em 'arquivo.txt.json'
                nome_descoberta = nome_arquivo.replace('.json', '.txt.json')
                caminho_descoberta = os.path.join(dir_descoberta, nome_descoberta)

                if os.path.exists(caminho_descoberta):
                    with open(caminho_descoberta, 'r', encoding='utf-8') as f_desc:
                        dados_descoberta = json.load(f_desc)

                    # Consolida as informações em um único objeto JSON estruturado
                    documento_consolidado = {
                        "arquivo_origem": nome_arquivo,
                        'detalhes': detalhes,
                        "status_auditoria": "MATCH_PARCIAL",
                        "dados_validacao_pseudo_label": dados_pseudo,
                        "dados_extracao_bruta_descoberta": dados_descoberta
                    }

                    # Salva o arquivo consolidado na pasta batimento_label
                    caminho_saida = os.path.join(dir_saida, nome_arquivo)
                    with open(caminho_saida, 'w', encoding='utf-8') as f_saida:
                        json.dump(documento_consolidado, f_saida, indent=4, ensure_ascii=False)

                    contador_auditados += 1
                else:
                    print(
                        f"⚠️ Aviso: Arquivo de extração '{nome_descoberta}' não encontrado na pasta '{dir_descoberta}'.")

        except Exception as e:
            print(f"⚠️ Erro ao processar o arquivo {nome_arquivo}: {e}")

    print("-" * 50)
    print("🎯 CONSOLIDAÇÃO PARA AUDITORIA CONCLUÍDA")
    print(f"✅ Total de arquivos de match parcial salvos em '{dir_saida}': {contador_auditados}")
    print("-" * 50)

# ==========================================
# EXEMPLO DE EXECUÇÃO
# ==========================================
# Basta rodar a função indicando os caminhos corretos (caso sejam diferentes dos padrões)
#
auditar_match_parcial(
     dir_pseudo_label="../pseudo_label",
     dir_descoberta="../descoberta/tem",
     dir_saida="../batimento_label"
 )
