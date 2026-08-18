# trabalho_tcc_deep

Sandbox e pipeline para construção de dataset judicial do **PJe (TRF3)** e treinamento de micro-modelos (**NER**, segmentação, classificação e resumo).

---

## 1. Visão Geral da Arquitetura

O repositório está organizado em módulos reutilizáveis e trilhas de experimentos autocontidas:

```
trabalho_tcc_deep/
├── configurador/                 # Configuração de caminhos dinâmicos (PROJETO_ROOT) e URLs
├── cargas/                       # Pipeline de coleta PJe unificado (worker.py, runner.py)
├── parsers/                      # Parsers consolidados (pesquisa, detalhe, limpeza HTML)
├── profiling/                    # Descoberta de Base64 e profiling estrutural
├── valida_parser_documento/      # Batimento parser vs Base64 e auditoria de 26.510 matches
├── dataset/                      # CorpusItem unificado, amostragem e exportadores de treino
├── processamento/                # Análise estrutural, SBERT e BERTopic
├── experimentos/                 # Trilhas de experimentos práticos (01 a 05)
│   ├── 01_coleta/
│   ├── 02_ner_pseudo_label/
│   ├── 03_segmentacao_estrutura/
│   ├── 04_extracao_texto_limpo/
│   └── 05_treino_micromodelos/
├── docs/                         # Especificações (specs/), briefing e proposta do TCC
├── massas/                       # Listas de processos de entrada
└── [dados brutos e artefatos: metadados_processos, documentos_processos, descoberta, etc.]
```

---

## 2. Como Rodar a Coleta

### Worker Individual (Parametrizável)
```bash
# Executa um worker com proxy e fatia configurável
python -m cargas.worker --worker-id 1 --slice-start 0 --slice-end 25000 --proxy socks5h://192.168.15.15:1090
```

### Orquestrador Multi-Worker
```bash
# Dispara 4 workers concorrentes dividindo a massa automaticamente
python -m cargas.runner --num-workers 4 --proxy-base socks5h://192.168.15.15 --port-start 1081
```

*(Scripts legados `cargas/testa_processo*.py` continuam funcionando como wrappers).*

---

## 3. Trilhas de Experimentos

Todos os experimentos estão documentados em [`experimentos/README.md`](experimentos/README.md):

1. **NER e Ground Truth Fraco (Base64 + Batimento)**:
   - `python -m experimentos.02_ner_pseudo_label.01_run_descoberta_base64`
   - `python -m experimentos.02_ner_pseudo_label.02_run_extracao_pseudo_label`
   - `python -m experimentos.02_ner_pseudo_label.03_run_validacao_batimento`
   - `python -m experimentos.02_ner_pseudo_label.04_run_revalidacao_ataque --modo dict`

2. **Profiling Estrutural e Segmentação**:
   - `python -m experimentos.03_segmentacao_estrutura.01_run_mini_profiling --listar-tipos`
   - `python -m experimentos.03_segmentacao_estrutura.01_run_mini_profiling --n-por-tipo 20`

3. **Extração de Texto Limpo**:
   - `python -m experimentos.04_extracao_texto_limpo.01_run_extrai_texto_amostras --limite 50`

4. **Exportação de Dataset para Treino de Micro-modelos**:
   - `python -m experimentos.05_treino_micromodelos.01_exportar_dataset_ner --limite 500`

---

## 4. Ground Truth e Conjunto de Auditoria (26.510)

- **Ground Truth Fraco**: Decodificação de atributos `data-polo` e `data-mostrar` contendo entidades nomeadas (autor, réu, advogados).
- **Auditoria de Hard Examples**: **26.510** documentos classificados como `MATCH_PARCIAL` em `batimento_label/`, ideais para reforço e avaliação fina de NER.
- **Micro-Dataset Balanceado**: `amostra_dataset/` organizado por tipo de peça processual (~220 amostras/tipo).

---

## 5. Documentação Adicional

- [`AGENTS.md`](AGENTS.md): Regras e contexto operacional para agentes de IA.
- [`docs/TODO.md`](docs/TODO.md): Checklist e status das metas do projeto.
- [`docs/BRIEFING-PLANEJADOR.md`](docs/BRIEFING-PLANEJADOR.md): Detalhamento do sandbox e micro-modelos.
- [`docs/specs/`](docs/specs/): Especificações técnicas detalhadas.
