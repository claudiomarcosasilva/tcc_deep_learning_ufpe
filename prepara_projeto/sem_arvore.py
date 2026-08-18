import os


def consolidar_projeto(diretorio_origem, arquivo_saida):
    # Pastas e extensões para ignorar e não poluir o contexto
    ignorar_dirs = {'.git', '__pycache__', 'venv', '.env', '.idea', '.vscode', 'data'}
    ignorar_ext = {'.pyc', '.png', '.jpg', '.pdf', '.sqlite3', '.log', '.csv'}

    with open(arquivo_saida, 'w', encoding='utf-8') as f_out:
        f_out.write("<project>\n")

        for root, dirs, files in os.walk(diretorio_origem):
            # Modifica a lista 'dirs' in-place para pular diretórios ignorados
            dirs[:] = [d for d in dirs if d not in ignorar_dirs]

            for file in files:
                ext = os.path.splitext(file)[1].lower()
                if ext in ignorar_ext or file == 'consolidar.py':
                    continue

                caminho_completo = os.path.join(root, file)
                caminho_relativo = os.path.relpath(caminho_completo, diretorio_origem)

                f_out.write(f'\n  <file path="{caminho_relativo}">\n')
                f_out.write("<![CDATA[\n")  # Protege o código de quebrar o XML
                try:
                    with open(caminho_completo, 'r', encoding='utf-8') as f_in:
                        f_out.write(f_in.read())
                except Exception as e:
                    f_out.write(f"    # Erro ao ler o arquivo: {e}\n")
                f_out.write("\n]]>\n")
                f_out.write("  </file>\n")

        f_out.write("\n</project>")
    print(f"Projeto consolidado em {arquivo_saida}")


# Execute apontando para a raiz do seu projeto
consolidar_projeto('.', 'codebase.xml')