# Marco 5 — Rotulagem via API e Reclassificação de Cauda (`prospecta_api`)

Auditoria, propagação de rótulos por MD5, criação de rótulos funcionais sobre `secoes.corpo` e reclassificação da cauda longa da `taxonomia_v1`.

## Execução em ambiente isolado (`/workspace`)

```bash
cd /workspace
export TCC_REPO=/workspace
python3 -m pip install -r requirements.txt
```

## Comandos principais

```bash
python3 novos_experimentos/classificacao/prospecta_api/criar_label_corpo.py --help
python3 novos_experimentos/classificacao/prospecta_api/reclassificar_cauda_longa.py --help
python3 novos_experimentos/classificacao/prospecta_api/auditar_e_propagar_rotulos.py --help
```

## Documentos copiados nesta pasta

- [`README.md`](README.md)
