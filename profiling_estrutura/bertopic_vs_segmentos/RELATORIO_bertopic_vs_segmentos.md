# BERTopic × segmentador determinístico

- Gerado (UTC): `20260813T044446Z`
- Backend: **bertopic**
- Embedding: `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`
- Docs: **80** · Unidades (parágrafos): **1150** · Tópicos: **19**
- Seed: `42` · n_por_tipo: `10`
- Unidade de análise: **parágrafo** (split `\n\n`; fallback linhas agrupadas)

## Diagnóstico → Similaridade → Resolução → Segmentação

### Diagnóstico
- Veredito: **PARCIAL** — Clusters puros de assinatura/cabeçalho emergem (chrome PJe) e a ordem documental costuma aparecer; porém cada segmento gold espalha-se em vários tópicos (baixa completeness) e há mistura cabeçalho↔corpo. Não substitui âncoras DOM.
- Substitui âncoras DOM? **não**
- Papel recomendado: validação/exploração auxiliar

### Similaridade (métricas)
- Homogeneity: `0.6286`
- Completeness: `0.2837`
- V-measure: `0.3909`
- NMI: `0.3909`
- ARI: `0.229`
- Purity média **por tópico** (clusters puros?): `0.8459`
- Purity média **por gold** (1 tópico por segmento?): `0.3339` — baixa se um segmento (ex. assinatura) fragmenta-se em vários tópicos
- Tópicos chrome com purity≥0.85: `9`
- Docs com ordem cabeçalho→…→footer emergente: `71/80` (88.8%)
- Tópicos misturando chrome×teor: `12`

### Purity por segmento gold

| gold | n | purity | majority_topic |
|---|---:|---:|---|
| cabecalho | 312 | 0.18 | 0 |
| corpo | 406 | 0.56 | 0 |
| assinatura | 402 | 0.22 | 1 |
| footer | 6 | 0.83 | 3 |
| outro | 24 | 0.29 | -1 |

### Tabela tópico × gold (top)

| topic | cabecalho | corpo | assinatura | footer | outro | purity | majority |
|---|---:|---:|---:|---:|---:|---:|---|
| -1 | 44 | 22 | 0 | 0 | 7 | 0.60 | cabecalho |
| 0 | 55 | 228 | 0 | 0 | 1 | 0.80 | corpo |
| 1 | 1 | 10 | 88 | 0 | 0 | 0.89 | assinatura |
| 2 | 2 | 1 | 80 | 0 | 1 | 0.95 | assinatura |
| 3 | 1 | 2 | 75 | 5 | 0 | 0.90 | assinatura |
| 4 | 0 | 2 | 79 | 1 | 0 | 0.96 | assinatura |
| 5 | 0 | 0 | 80 | 0 | 0 | 1.00 | assinatura |
| 6 | 10 | 32 | 0 | 0 | 1 | 0.74 | corpo |
| 7 | 35 | 4 | 0 | 0 | 2 | 0.85 | cabecalho |
| 8 | 35 | 1 | 0 | 0 | 3 | 0.90 | cabecalho |
| 9 | 13 | 16 | 0 | 0 | 0 | 0.55 | corpo |
| 10 | 26 | 2 | 0 | 0 | 0 | 0.93 | cabecalho |
| 11 | 16 | 11 | 0 | 0 | 1 | 0.57 | cabecalho |
| 12 | 24 | 0 | 0 | 0 | 2 | 0.92 | cabecalho |
| 13 | 9 | 15 | 0 | 0 | 0 | 0.62 | corpo |
| 14 | 0 | 24 | 0 | 0 | 0 | 1.00 | corpo |
| 15 | 12 | 10 | 0 | 0 | 2 | 0.50 | cabecalho |
| 16 | 14 | 3 | 0 | 0 | 3 | 0.70 | cabecalho |
| 17 | 14 | 5 | 0 | 0 | 1 | 0.70 | cabecalho |
| 18 | 1 | 18 | 0 | 0 | 0 | 0.95 | corpo |

### Palavras por tópico

- **T0**: de, do, da, que, em, para, se, no
- **T1**: 2026, 2024, 16, 17, 05, 09, 2025, 15
- **T2**: 443, pje1g, seam, consultadocumento, listview, pje, https, trf3
- **T3**: 0645, 0xx67, 13054, 19111810074323300000022682104, 20051518550849900000024392425, 20051913395000000000031913242, 20071623341963600000032224999, 21050415255019800000047878088
- **T4**: documento, id, do, 1000810, 0396, 279984337, 265475696, 26683261
- **T5**: eletronicamente, assinado, por, , , , , 
- **T6**: inspeção, vistos, às, decido, despacho, em, ciência, se
- **T7**: autor, silva, maria, exequente, vieira, ferraz, oliveira, claudio
- **T8**: advogado, autor, contribuição, advogados, tempo, de, do, aposentadoria
- **T9**: de, do, da, que, em, nº, se, no
- **T10**: vara, 03, procedimento, cível, são, nº, paulo, federal
- **T11**: federal, juíza, juizado, região, 3ª, substituta, especial, paulo

### Mistura chrome × teor

- Tópico -1 (maj=cabecalho): 22/73 unidades de corpo (30%)
- Tópico 10 (maj=cabecalho): 2/28 unidades de corpo (7%)
- Tópico 7 (maj=cabecalho): 4/41 unidades de corpo (10%)
- Tópico 8 (maj=cabecalho): 1/39 unidades de corpo (3%)
- Tópico 4 (maj=assinatura): 2/82 unidades de corpo (2%)
- Tópico 1 (maj=assinatura): 10/99 unidades de corpo (10%)
- Tópico 2 (maj=assinatura): 1/84 unidades de corpo (1%)
- Tópico 3 (maj=assinatura): 2/83 unidades de corpo (2%)

### Resolução
- Segmentador determinístico continua a fonte operacional (DOM + âncoras).
- Clustering no texto total serve no máximo como **auditoria** de separabilidade semântica dos blocos.

### Segmentação
- Cortes gold: `segmentar()` → cabeçalho / corpo / assinatura / footer.
- BERTopic/NMF não usam HTML; só texto — logo não veem brasão/`imgSign`.

## Limitações
- Amostra pequena; HDBSCAN/NMF instáveis com poucos docs.
- Overlap gold por `str.find` sequencial — docs PARCIAL com cabeçalho vazio enviesam.
- Parágrafos curtos de UI podem colapsar com assinatura.

Reexecução: `python -m processamento.compara_bertopic_segmentos --n-por-tipo 10 --seed 42`
