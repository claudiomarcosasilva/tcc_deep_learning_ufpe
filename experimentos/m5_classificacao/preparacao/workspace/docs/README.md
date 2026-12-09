# Marco 5 — Preparação de Splits Disjuntos para Classificação (`preparacao`)

Geração de splits treino/validação/teste estratificados e estritamente disjuntos por `processo_id` (`zero leakage`) e conversão para o formato do classificador.

## Execução em ambiente isolado (`/workspace`)

```bash
cd /workspace
export TCC_REPO=/workspace
python3 -m pip install -r requirements.txt
```

## Comandos principais

```bash
python3 novos_experimentos/classificacao/gerar_split_processo.py --help
python3 novos_experimentos/classificacao/prepara_template_classificador.py --help
```
