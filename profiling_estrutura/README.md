# profiling_estrutura

Análises estruturais dos HTML PJe em `amostra_dataset/`.

- Tipos: **42**
- Documentos na corrida: **2543** (modo `sample`)
- Máscara de valores variáveis: `XXXXX`

## Layout

```
profiling_estrutura/
  README.md
  RELATORIO.md              # critério + Diagnóstico→Segmentação
  meta.json
  template_geral.html       # interseção 100%
  template_geral_quase95.html
  cobertura/                # tokens / suporte
  stats/                    # fingerprints + profiling SPEC
  por_tipo/<TIPO>/
    template.html
    cobertura.json
    tokens_core.json
    divergencias.json
    README.md
```

Ver `RELATORIO.md` para critérios de “elemento compartilhado”.

Reexecução:

```bash
python -m processamento.gerar_profiling_estrutura --n-por-tipo 80 --seed 42
```
