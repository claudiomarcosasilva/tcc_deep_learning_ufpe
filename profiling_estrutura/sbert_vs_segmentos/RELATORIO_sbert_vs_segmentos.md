# SBERT como segmentador × cortes determinísticos

- Gerado (UTC): `20260813T045433Z`
- Modelo: `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`
- Docs: **80** · Unidades: **1150** (após filtrar `outro`: **1126**)
- Seed: `42` · n_por_tipo: `10`
- Split: GroupShuffleSplit por documento (test_size=0.3)

## Diagnóstico → Similaridade → Resolução → Segmentação

### Diagnóstico
- Veredito: **PARCIAL** — Com supervisão fraca (centróides/k-NN/protótipos) o SBERT separa bem assinatura vs teor e razoavelmente cabeçalho; change-point e KMeans puro são mais fracos. Não segmenta 'corretamente' sozinho sem rótulos/âncoras.
- Substitui segmentador DOM? **não**
- Footer: classe footer com support=2 no teste — métricas de footer são frágeis/inviáveis

### Similaridade (métricas)

#### 1) Centróide (treino→teste por doc)
- Accuracy: `0.6667` · F1 macro: `0.5683` · F1 weighted: `0.7198`
- Support teste: `{'cabecalho': 77, 'corpo': 95, 'assinatura': 120, 'footer': 2}`

| classe | P | R | F1 | support |
|---|---:|---:|---:|---:|
| cabecalho | 0.70 | 0.86 | 0.77 | 77 |
| corpo | 0.95 | 0.65 | 0.78 | 95 |
| assinatura | 0.80 | 0.55 | 0.65 | 120 |
| footer | 0.04 | 1.00 | 0.07 | 2 |

Confusion labels: `['cabecalho', 'corpo', 'assinatura', 'footer']`
Matrix: `[[66, 3, 3, 5], [20, 62, 13, 0], [8, 0, 66, 46], [0, 0, 0, 2]]`

#### 2) k-NN (k=5) no mesmo split
- Accuracy: `0.8912` · F1 macro: `0.6616` (macro puxado para baixo pelo footer; sem footer o F1 das 3 classes principais é alto)

| classe | P | R | F1 | support |
|---|---:|---:|---:|---:|
| cabecalho | 0.79 | 0.87 | 0.83 | 77 |
| corpo | 0.91 | 0.79 | 0.85 | 95 |
| assinatura | 0.94 | 1.00 | 0.97 | 120 |
| footer | 0.00 | 0.00 | 0.00 | 2 |

#### 3) Change-point (cosseno consecutivo, janela ±1)
- Threshold (quantil): `0.1993`
- Precision: `0.4969` · Recall: `0.8595` · F1: `0.6297`
- TP/FP/FN: `159` / `161` / `26`

#### 4) KMeans k=4 (unsupervised)
- NMI: `0.306` · ARI: `0.1759` · Purity: `0.6075`

#### 5) Protótipos manuais (NN)
- Accuracy: `0.4805` · F1 macro: `0.3591`

### Resolução
- BERTopic unsupervised (mesmo SBERT): NMI~0.39, purity gold~0.33 → PARCIAL.
- BERTopic unsupervised (mesmo MiniLM) foi PARCIAL com NMI~0.39 e purity gold~0.33. SBERT com centróides/k-NN usa o mesmo embedding mas com supervisão fraca (labels gold no treino) — ganho esperado em F1 de classificação de unidades; change-point e KMeans k=4 testam o embedding sem/com mínima supervisão.
- SBERT sozinho não vê brasão/`imgSign`; separa chrome lexical (Assinado eletronicamente, PODER JUDICIÁRIO, Imprimir) do teor.

### Segmentação
- Melhor uso: classificar unidades com centróides/k-NN **depois** de ter um seed de labels (ou âncoras DOM) — não como segmentador cold-start.
- Change-point ajuda a achar quebras mas gera muitos FP (drops internos no teor).

## Limitações
- Footer quase ausente nas unidades (≥15 chars) → métrica instável.
- Docs PARCIAL sem cabeçalho enviesam gold.
- Amostra 80 docs; não generalizar para 21k sem novo split.

Reexecução:
```bash
PYTHONPATH=. .venv_bertopic/bin/python -m processamento.compara_sbert_segmentos \
  --n-por-tipo 10 --seed 42
```
