# Experimentos — trabalho_tcc_deep

Este diretório contém os scripts de execução e benchmarks dos experimentos de pesquisa do TCC. Cada subpasta isola uma frente metodológica e contém runners com argumentos de linha de comando claros.

---

## Estrutura dos Experimentos

```
experimentos/
├── 01_coleta/                     # Testes do scraper PJe, proxies e integridade de rede
├── 02_ner_pseudo_label/           # Descoberta Base64, geração de pseudo-labels e batimento
├── 03_segmentacao_estrutura/      # Profiling estrutural de tags HTML e similaridade semântica
├── 04_extracao_texto_limpo/       # Extração de texto sem tags JSF/UI e stripping de imagens
└── 05_treino_micromodelos/        # Exportação de datasets e preparação de treino (BIO/HF)
```

---

## Como Executar Cada Experimento

### 1. Coleta PJe (`01_coleta/`)
Testar execução de um worker ou múltiplos workers simultâneos:
```bash
# Teste de um worker em fatia específica com limite
python -m experimentos.01_coleta.01_testa_worker_coleta --limite 10

# Teste do orquestrador com 2 workers paralelos
python -m experimentos.01_coleta.02_testa_multi_workers --num-workers 2 --limite 5
```

---

### 2. NER e Pseudo-Labels Base64 (`02_ner_pseudo_label/`)
Pipeline de Ground Truth fraco e auditoria de batimento:
```bash
# 1. Descoberta de Base64 nos HTMLs brutos
python -m experimentos.02_ner_pseudo_label.01_run_descoberta_base64 --limite 100

# 2. Extração de pseudo-labels das tags data-polo/data-mostrar
python -m experimentos.02_ner_pseudo_label.02_run_extracao_pseudo_label --limite 100

# 3. Batimento parser vs pseudo-label (gera MATCH_TOTAL, MATCH_PARCIAL, SEM_MATCH)
python -m experimentos.02_ner_pseudo_label.03_run_validacao_batimento --limite 100

# 4. Revalidação e auditoria dos 26.510 casos de match parcial
python -m experimentos.02_ner_pseudo_label.04_run_revalidacao_ataque --modo dict --limite 50
python -m experimentos.02_ner_pseudo_label.04_run_revalidacao_ataque --modo ataque --limite 50
```

---

### 3. Profiling Estrutural e Segmentação (`03_segmentacao_estrutura/`)
Análise da hierarquia de tags e representações vetoriais das seções:
```bash
# Mini profiling sobre a microamostra física (amostra_dataset)
python -m experimentos.03_segmentacao_estrutura.01_run_mini_profiling --n-por-tipo 20

# Listagem dos tipos de peças judiciais presentes na amostra
python -m experimentos.03_segmentacao_estrutura.01_run_mini_profiling --listar-tipos

# Profiling estrutural completo
python -m experimentos.03_segmentacao_estrutura.02_run_perfil_completo --modo sample --n-por-tipo 50
```

---

### 4. Extração de Texto Limpo (`04_extracao_texto_limpo/`)
Remoção de lixo de interface JSF e isolamento das seções:
```bash
python -m experimentos.04_extracao_texto_limpo.01_run_extrai_texto_amostras --limite 50
```

---

### 5. Preparação de Dados para Treino de Modelos (`05_treino_micromodelos/`)
Exporta os dados anotados para o formato HuggingFace JSONL / BIO:
```bash
python -m experimentos.05_treino_micromodelos.01_exportar_dataset_ner --limite 500 --split-val 0.2
```
