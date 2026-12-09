# Distribuição original, redução e preservação em subamostragens

A distribuição integral do corpus limpo e segmentado está registrada em `resumo_experimentos/base_comum/adaptacao/corpus_dapt/corpus_total` (**1.041.566** documentos, **147** tipos documentais, **114.168** processos únicos, **2.150.347** janelas de 512 tokens, **IEOT = 0,6619** e Guiraud médio do documento **8,6573**). A pasta `corpus_1042000` (entrada original do pipeline de deduplicação) representa a mesma população (`TV = 0,0000` em tipo, comprimento e temperatura), porém sem as colunas mais recentes (`guiraud_doc_medio`, `score_dificuldade`, `faixa_curriculum`, `elegivel_so_corpo`, `bucket_mlm_64`). Por isso, todas as comparações partem de **`corpus_total`**.

Na origem, os **1.041.566** documentos correspondem a **99,87%** dos **1.042.904** textos auditados na retenção estrutural do marco M1 (separação de cabeçalho, corpo e assinatura a partir de **1.045.341** HTML coletados). A extração textual utilizada nas subamostragens em `dataset_creator/dapt_mlm_*` lê integralmente `/datasets/dados_experimentos/textos_limpos_total/{stem}.txt` (**`faltantes = 0`** e `100%` `texto_limpo_integral` nas cinco subamostras), preservando quebras e semântica originais.

## Visão unificada da cadeia de redução (7 massas)

*(Desambiguação de caminhos: na cadeia abaixo, `corpus_total` [`147` tipos] e `corpus_deduplicado` [`139` tipos] residem em `adaptacao/corpus_dapt/`, enquanto as cinco subamostras com `139/139` tipos preservados — rotuladas abreviadamente como `corpus_250000..corpus_25000` — correspondem aos diretórios **`dataset_creator/dapt_mlm_{250000,200000,150000,50000,25000}`**, distintos das pastas exploratórias antigas em `adaptacao/corpus_dapt/corpus_{150000,50000,25000}` com `80`, `55` e `50` tipos.)*

A cadeia mede dois fenômenos distintos e complementares:
1. **Redução estrutural por deduplicação (`corpus_total → corpus_deduplicado`, fator 2,28× / 43,77% retido):** remove **585.613** minutas e certidões padronizadas repetidas (`TV_tipo = 0,232433`), elevando a densidade informacional e o comprimento médio dos textos restantes.
2. **Subamostragem estratificada por múltiplos fatores (`corpus_deduplicado → 250k, 200k, 150k, 50k, 25k`, fatores de 1,82× a 18,24× sobre a deduplicada — e até 41,66× sobre a origem):** comprova que, mesmo reduzindo o volume de treino para frações menores, a mistura de tipos, a diversidade de vocabulário e o perfil de comprimentos permanecem invariantes.

| Massa | Documentos | Redução vs Total | Redução vs Dedup | Tipos | Processos únicos | Janelas (512 tok) | Tokens úteis/jan. | IEOT | DIUJ | Guiraud médio | Temp. média |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `corpus_total` | 1.041.566 | 1,00× | — | 147 | 114.168 | 2.150.347 | 338,87 | 0,6619 | 52,14 | 8,6573 | 0,8027 |
| `corpus_deduplicado` | 455.953 | 2,28× | 1,00× | 139 | 104.254 | 1.265.666 | 370,78 | 0,7242 | 49,78 | 9,7388 | 0,7581 |
| `corpus_250000` | 250.000 | 4,17× | 1,82× | 139 | 90.401 | 695.136 | 370,90 | 0,7244 | 73,33 | 9,7381 | 0,7581 |
| `corpus_200000` | 200.000 | 5,21× | 2,28× | 139 | 83.760 | 552.902 | 370,46 | 0,7235 | 73,58 | 9,7362 | 0,7582 |
| `corpus_150000` | 150.000 | 6,94× | 3,04× | 139 | 74.234 | 413.649 | 370,25 | 0,7231 | 73,70 | 9,7356 | 0,7584 |
| `corpus_50000` | 50.000 | 20,83× | 9,12× | 139 | 37.812 | 136.449 | 369,41 | 0,7215 | 74,01 | 9,7260 | 0,7589 |
| `corpus_25000` | 25.000 | 41,66× | 18,24× | 139 | 21.636 | 67.116 | 368,08 | 0,7189 | 74,42 | 9,7104 | 0,7598 |

Mesmo no maior fator de redução testado (**18,24×** sobre a deduplicada e **41,66×** sobre a origem, em `corpus_25000`), os **139 tipos documentais (100%)** permanecem presentes, o `IEOT` varia menos que **0,0053** (`0,7242 → 0,7189`), o Guiraud médio varia menos que **0,03** (`9,7388 → 9,7104`) e o aproveitamento médio das janelas de 512 tokens se mantém em torno de **368–371 tokens úteis**.

## Proporção por tipo documental nas 7 massas lado a lado

A comparação direta das fatias dos **8 principais tipos** confirma visualmente (ver gráfico de barras sobrepostas em cores diversas em [comparacao_massas.ipynb](comparacao_massas.ipynb)) que a única transição que desloca os percentuais é a deduplicação; a partir dela, todas as cinco escalas (`250k` a `25k`) se sobrepõem praticamente ao centésimo:

| Tipo documental | `corpus_total` | `corpus_dedup` | `250k` | `200k` | `150k` | `50k` | `25k` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `_despacho` | 16,85% | 23,85% | 23,85% | 23,84% | 23,84% | 23,81% | 23,76% |
| `_decisao` | 12,72% | 18,02% | 18,01% | 18,01% | 18,01% | 17,99% | 17,95% |
| `_sentenca` | 9,26% | 15,05% | 15,04% | 15,04% | 15,04% | 15,02% | 14,99% |
| `_atoordinatorio` | 26,37% | 14,59% | 14,59% | 14,59% | 14,58% | 14,57% | 14,54% |
| `_certidao` | 14,06% | 13,08% | 13,08% | 13,08% | 13,08% | 13,06% | 13,03% |
| `_acordao` | 3,70% | 7,03% | 7,03% | 7,03% | 7,02% | 7,01% | 7,00% |
| `_termodeaudiencia` | 0,76% | 1,55% | 1,55% | 1,55% | 1,55% | 1,55% | 1,54% |
| `_certidaotransitoemjulgado` | 4,16% | 1,55% | 1,55% | 1,55% | 1,55% | 1,55% | 1,54% |

## Graus de riqueza textual por tipo documental

O índice composto de riqueza textual em [sumarios/comparacao_agregados_improved.json](sumarios/comparacao_agregados_improved.json) reproduz os pesos de `score_dificuldade`:
$$\text{Índice de Riqueza} = 0,45\cdot \mathrm{posto}(\text{comprimento}) + 0,40\cdot \mathrm{posto}(\text{Guiraud}) + 0,15\cdot \mathrm{posto}(\text{densidade lexical})$$

Ele separa nitidamente peças jurisdicionais extensas e argumentativas de minutas repetitivas curtas (medido em `corpus_deduplicado` e preservado nas cinco subamostras):

| Tipo documental | Comprimento mediano (tok) | Guiraud médio | Densidade lexical | Índice de riqueza | IEOT da classe | Papel estrutural |
|---|---:|---:|---:|---:|---:|---|
| `_acordao` | 2.234,2 | 15,70 | 0,441 | **0,8413** | 0,8331 | Topo da escala de riqueza e ocupação de janela |
| `_sentenca` | 1.918,4 | 15,66 | 0,464 | **0,8286** | 0,8294 | Peça longa, alta diversidade vocabular |
| `_termodeaudiencia` | 469,8 | 9,67 | 0,678 | **0,7214** | 0,6968 | Complexidade intermediária-alta |
| `_decisao` | 432,0 | 10,64 | 0,585 | **0,7040** | 0,7272 | Base analítica intermediária |
| `_despacho` | 189,0 | 7,46 | 0,800 | **0,6370** | 0,4554 | Texto curto/médio, alta razão tipo/palavra local |
| `_atoordinatorio` | 182,2 | 6,94 | 0,817 | **0,6159** | 0,4202 | Forte presença de templates na origem |
| `_certidao` | 145,8 | 5,88 | 0,777 | **0,3582** | 0,3456 | Formulário curto de cartório |
| `_certidaotransitoemjulgado` | 148,5 | 5,55 | 0,850 | **0,3339** | 0,3148 | Formulário padronizado altamente repetitivo na origem |

## Varredura documento a documento (JSONL)

Os campos discretizados por quantil interno (`percentil_dificuldade_global`, `faixa_curriculum` e `classe_densidade`) mantêm terços (~`0,333`) e quartis (~`0,250`) constantes por construção. O sinal real de transformação estrutural e preservação aparece nos campos brutos de comprimento e temperatura:

| Dimensão (`corpus_total` → `corpus_dedup` → subamostras) | `corpus_total` | `corpus_dedup` | `250k` | `200k` | `150k` | `50k` | `25k` |
|---|---:|---:|---:|---:|---:|---:|---:|
| Peças curtas (`0–128` tokens) | **13,20%** | **9,07%** | 9,07% | 9,07% | 9,08% | 9,10% | 9,15% |
| Peças longas (`2.048+` tokens) | **7,60%** | **13,53%** | 13,53% | 13,52% | 13,48% | 13,41% | 13,26% |
| `elegivel_so_corpo = true` | **83,06%** | **89,32%** | 89,36% | 89,36% | 89,36% | 89,41% | 89,43% |
| `temperatura_documento >= 1` | **25,95%** | **22,98%** | 22,99% | 23,02% | 23,03% | 22,91% | 22,91% |
| `spillover_mlm < 3%` | **1,05%** | **1,50%** | — | — | — | — | — |

Da origem completa para a deduplicada há um alongamento real do corpus (`TV_tokens = 0,094367`, `TV_temperatura = 0,076782`, `TV_bucket_mlm = 0,102088`). Da deduplicada para qualquer uma das cinco subamostragens, essas mesmas distribuições variam no máximo `TV_tokens <= 0,003080` e `TV_temperatura <= 0,005346`.
