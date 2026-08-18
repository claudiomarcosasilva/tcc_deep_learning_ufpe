import os


def gerar_arvore(diretorio, prefixo="", ignorar_dirs=None, ignorar_ext=None):
    """Gera uma string representando a árvore de arquivos e pastas."""
    if ignorar_dirs is None: ignorar_dirs = set()
    if ignorar_ext is None: ignorar_ext = set()

    conteudo = []
    try:
        arquivos = sorted(os.listdir(diretorio))
    except PermissionError:
        return ""

    # Filtra os arquivos e pastas ignorados
    arquivos = [a for a in arquivos if a not in ignorar_dirs and os.path.splitext(a)[1].lower() not in ignorar_ext]

    for i, nome in enumerate(arquivos):
        caminho_completo = os.path.join(diretorio, nome)
        ultimo = (i == len(arquivos) - 1)
        marcador = "└── " if ultimo else "├── "

        conteudo.append(f"{prefixo}{marcador}{nome}\n")

        if os.path.isdir(caminho_completo):
            proximo_prefixo = prefixo + ("    " if ultimo else "│   ")
            conteudo.append(gerar_arvore(caminho_completo, proximo_prefixo, ignorar_dirs, ignorar_ext))

    return "".join(conteudo)


def consolidar_projeto_com_estrutura(diretorio_origem, arquivo_saida):
    ignorar_dirs = {'.git', '__pycache__', 'venv', '.env', '.idea', '.vscode', 'data', 'dist', 'build'}
    ignorar_ext = {'.pyc', '.png', '.jpg', '.pdf', '.sqlite3', '.log', '.csv', '.xml'}

    with open(arquivo_saida, 'w', encoding='utf-8') as f_out:
        f_out.write("<project>\n")

        # 1. Injeta a estrutura de pastas no início do XML
        f_out.write("  <directory_structure>\n<![CDATA[\n")
        f_out.write(f"{os.path.basename(os.path.abspath(diretorio_origem))}/\n")
        f_out.write(gerar_arvore(diretorio_origem, ignorar_dirs=ignorar_dirs, ignorar_ext=ignorar_ext))
        f_out.write("]]>\n  </directory_structure>\n\n")

        # 2. Injeta o conteúdo dos arquivos
        for root, dirs, files in os.walk(diretorio_origem):
            dirs[:] = [d for d in dirs if d not in ignorar_dirs]

            for file in files:
                ext = os.path.splitext(file)[1].lower()
                if ext in ignorar_ext or file == 'consolidar.py' or file == arquivo_saida:
                    continue

                caminho_completo = os.path.join(root, file)
                caminho_relativo = os.path.relpath(caminho_completo, diretorio_origem)

                f_out.write(f'  <file path="{caminho_relativo}">\n')
                f_out.write("<![CDATA[\n")
                try:
                    with open(caminho_completo, 'r', encoding='utf-8') as f_in:
                        f_out.write(f_in.read())
                except Exception as e:
                    f_out.write(f"    # Erro ao ler o arquivo: {e}\n")
                f_out.write("\n]]>\n")
                f_out.write("  </file>\n")

        f_out.write("\n</project>")
    print(f"Projeto e estrutura consolidados com sucesso em: {arquivo_saida}")


# Execução
consolidar_projeto_com_estrutura('/srv/server/central_service', 'codebase.xml')