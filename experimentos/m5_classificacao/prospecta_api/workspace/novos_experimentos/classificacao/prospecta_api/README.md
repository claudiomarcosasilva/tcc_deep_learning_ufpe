# Prospecta API — Rotulagem Paralela de Templates (`secoes.corpo`)

Suíte assíncrona para atribuir rótulos jurídicos via API Runcrate (`DeepSeek-V4-Flash`) diretamente sobre os templates de `secoes.corpo` gerados por `prepara_template_classificador.py` e propagá-los para o fine-tuning do classificador (STJ IRIS).

## Arquivos

- `PROMPT_LABEL_CORPO.txt` — prompt de sistema otimizado para `secoes.corpo` (gramática `<ato>_<objeto>` em `snake_case`, 2–4 palavras, tratamento de `[...texto_omitido...]` e placeholders da versão `base` e `agressivo`).
- `criar_label_corpo.py` — cliente assíncrono (`asyncio` + `aiohttp`) com:
  - pool HTTP keep-alive e aquecimento prévio de prefix cache do system prompt;
  - controlador adaptativo **AIMD** para mitigar `HTTP 429`;
  - WAL append-only (`labels_stream.jsonl`) + checkpoints atômicos (`templates_labels.json` / `.csv`);
  - reaproveitamento de rótulos entre massas (`--reaproveitar-labels`), filtro `--min-docs`, teto `--budget-usd`, shutdown gracioso em `SIGINT`/`SIGTERM` e `--dry-run`.
- `auditar_e_propagar_rotulos.py` — consolida os rótulos de template para o nível de documento via `mapa_documento_para_md5.jsonl`, extrai `processo_id` (para split sem vazamento) e gera `auditoria_rotulos.json` + `documentos_rotulados.jsonl`.

## Comandos Prontos

### 1. Dry-run (sem gastar tokens)

```bash
python3 novos_experimentos/classificacao/prospecta_api/criar_label_corpo.py \
  --massa 250000 --versao agressivo --min-docs 2 --max-input-chars 4000 --dry-run
```

### 2. Piloto rápido (50 templates mais frequentes)

```bash
export RUNCRATE_API_KEY='...'
python3 novos_experimentos/classificacao/prospecta_api/criar_label_corpo.py \
  --massa 250000 --versao agressivo --limit 50 --concurrency 12 --max-input-chars 4000
```

### 3. Lote econômico (`n >= 2` docs por template: 26.961 templates cobrindo 61,9% dos 250k)

```bash
python3 novos_experimentos/classificacao/prospecta_api/criar_label_corpo.py \
  --massa 250000 --versao agressivo --min-docs 2 --concurrency 16 --max-input-chars 4000 --budget-usd 3.0
```

### 4. Lote completo `250k` e delta `200k` reaproveitando rótulos

```bash
# Passo A: rotular todos os 122.087 templates de template_250000/agressivo
python3 novos_experimentos/classificacao/prospecta_api/criar_label_corpo.py \
  --massa 250000 --versao agressivo --concurrency 16 --max-input-chars 4000

# Passo B: rotular apenas o delta (~5k templates) de template_200000/agressivo
python3 novos_experimentos/classificacao/prospecta_api/criar_label_corpo.py \
  --massa 200000 --versao agressivo --concurrency 16 --max-input-chars 4000 \
  --reaproveitar-labels resumo_experimentos/classificacao/template_250000/agressivo/rotulos/templates_labels.json
```

### 5. Auditar e propagar rótulos para o treino do STJ IRIS

```bash
python3 novos_experimentos/classificacao/prospecta_api/auditar_e_propagar_rotulos.py \
  --massa 250000 --versao agressivo --min-docs-classe 20
```

### 6. Reclassificação da Cauda Longa em Lista Fechada (`reclassificar_cauda_longa.py`)

Consome `taxonomia_v1/` (`cauda_longa_pendente.json` + `cauda_longa_rotulos_atuais.json` + `classes_canonicas_57.json`) e enquadra os `53.366` templates da cauda na lista fechada das **57 classes homologadas** (+ fallbacks `*_outros` e `template_invalido`), gerando automaticamente `templates_labels_final_consolidado.json`.

```bash
# Dry-run da cauda longa (sem custo)
python3 novos_experimentos/classificacao/prospecta_api/reclassificar_cauda_longa.py --dry-run

# Piloto rápido (50 templates mais frequentes da cauda)
python3 novos_experimentos/classificacao/prospecta_api/reclassificar_cauda_longa.py \
  --limit 50 --concurrency 12 --max-input-chars 4000

# Lote completo da cauda longa (retomada automática via cauda_stream.jsonl)
python3 novos_experimentos/classificacao/prospecta_api/reclassificar_cauda_longa.py \
  --concurrency 16 --max-input-chars 4000

# Propagação final para documentos após fechar a cauda
python3 novos_experimentos/classificacao/prospecta_api/auditar_e_propagar_rotulos.py \
  --massa 250000 --versao agressivo \
  --labels resumo_experimentos/classificacao/template_250000/agressivo/taxonomia_v1/reclassificacao_cauda/templates_labels_final_consolidado.json \
  --saida-dir resumo_experimentos/classificacao/template_250000/agressivo/taxonomia_v1/reclassificacao_cauda \
  --min-docs-classe 20
```
