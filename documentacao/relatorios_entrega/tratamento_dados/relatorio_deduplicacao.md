# Deduplicação e invariância sob diferentes fatores de subamostragem

A deduplicação reduz a massa completa **`corpus_total`** (**1.041.566** documentos, **147** tipos, **114.168** processos únicos) para **`corpus_deduplicado`** / **`dapt_mlm_455953`** (**455.953** documentos, **139** tipos, **104.254** processos únicos), aplicando um fator de redução de **2,28×** (**43,77%** retidos; **585.613** documentos redundantes eliminados). A partir dessa matriz deduplicada, foram extraídas cinco subamostragens em escala progressiva (**250k, 200k, 150k, 50k e 25k**), cobrindo fatores de redução de **1,82× a 18,24×** sobre a deduplicada (**4,17× a 41,66×** sobre a origem).

## 1. Deduplicação: Drain + TF-IDF intra-classe (`corpus_total → corpus_deduplicado`)

O módulo `novos_experimentos/base_comum/dataset_creator/06_deduplicacao_tfidf_template.py` implementa remoção de near-duplicates baseada em Lee et al. (ACL 2022) em quatro etapas:
1. Leitura direta de `profiling_corpus.jsonl` sem varrer diretórios de 1 milhão de arquivos.
2. **Template Masking estilo Drain** (He et al., 2017) sobre corpo, cabeçalho e assinatura (substituindo processo, CPF, CNPJ, OAB, valores e prazos por tokens canônicos).
3. **TF-IDF L2 de n-gramas 2–4 + *leader clustering* intra-classe** (sem agrupar tipos documentais diferentes).
4. Seleção de um representante por combinação única corpo × cabeçalho (`arquivos_unicos_permutados.txt`).

O impacto estrutural da deduplicação (`TV_tipo = 0,232433`) concentra-se no corte de templates cartorários repetitivos e na valorização proporcional de decisões, sentenças e acórdãos. Os 8 tipos excluídos representavam apenas **0,0015%** (`0,000015`) da massa original:

| Tipo documental | Fatia na origem (`1.041.566`) | Fatia na dedup (`455.953`) | Projetado (base origem) | Observado na dedup | Resíduo estrutural |
|---|---:|---:|---:|---:|---:|
| `_atoordinatorio` | 26,37% | 14,59% | 120.216,44 | 66.524 | -53.692,44 |
| `_despacho` | 16,85% | 23,85% | 76.832,95 | 108.742 | +31.909,05 |
| `_sentenca` | 9,26% | 15,05% | 42.210,30 | 68.608 | +26.397,70 |
| `_decisao` | 12,72% | 18,02% | 57.975,69 | 82.151 | +24.175,31 |
| `_despachodeinspecao` | 4,77% | 1,20% | 21.749,97 | 5.467 | -16.282,97 |
| `_acordao` | 3,70% | 7,03% | 16.884,30 | 32.038 | +15.153,70 |
| `_intimacaodepauta` | 3,73% | 0,49% | 17.000,30 | 2.231 | -14.769,30 |
| `_certidaotransitoemjulgado` | 4,16% | 1,55% | 18.971,52 | 7.058 | -11.913,52 |

Consequências na qualidade textual da massa deduplicada:
- **IEOT:** sobe de **0,6619** para **0,7242** (`+0,0623`; padding cai de `33,81%` para `27,58%`).
- **Janelas de 512 tokens:** caem de **2.150.347** para **1.265.666**, com tokens úteis médios/janela subindo de **338,87** para **370,78**.
- **Riqueza lexical (Guiraud médio):** sobe de **8,6573** para **9,7388** (`+1,0815`).
- **Temperatura média:** cai de **0,8027** para **0,7581** (menos concentração extrema em minutas curtas idênticas).

## 2. Subamostragem fiel sob diferentes fatores de redução (`subamostrar_massa_fiel.py`)

O gerador `novos_experimentos/base_comum/dataset_creator/subamostrar_massa_fiel.py` garante que qualquer recorte de tamanho $N$ permaneça uma miniatura estatisticamente fiel da matriz deduplicada. *(Desambiguação de caminhos: os agregados com **`139/139` tipos preservados** na tabela abaixo referem-se às massas fiéis gravadas em `resumo_experimentos/base_comum/dataset_creator/dapt_mlm_{250000,200000,150000,50000,25000}`, enquanto as pastas homônimas preliminares em `adaptacao/corpus_dapt/corpus_{150000,50000,25000}` retêm os cortes exploratórios legados de `80`, `55` e `50` tipos.)*
1. **Alocação por *water-filling* com piso 1 + Largest Remainder de Hamilton:** preserva **100% dos 139 tipos**, arredondando cotas pelo maior resto sem inflar classes raras nem comprimir classes majoritárias.
2. **Estratificação multidimensional intra-classe:** dentro de cada `tipo_documento`, sorteia proporcionalmente pelos estratos `(faixa_curriculum, classe_densidade, bucket_mlm_64)`, garantindo simultaneamente equilíbrio de comprimento em tokens, densidade lexical e dificuldade.
3. **Leitura direta de `textos_limpos_total`:** extrai o campo `text` integral do arquivo limpo original (`faltantes = 0` nas cinco massas).

### 2.1. Cada subamostra contra a massa deduplicada (`455.953` docs)

| Subamostra | Retenção (vs dedup) | Fator redução | Tipos | `TV_tipo` | `TV_tokens` | `TV_temp` | `TV_dific` | `TV_curr` | Resíduo máx. (docs) | Resíduo máx. (pp) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `corpus_250000` | 54,83% | 1,82× | 139/139 | **0,000169** | **0,000089** | 0,000774 | 0,000757 | 0,000023 | 8,47 | **0,0034 pp** |
| `corpus_200000` | 43,86% | 2,28× | 139/139 | **0,000254** | **0,000225** | 0,001747 | 0,000751 | 0,000107 | 10,78 | **0,0054 pp** |
| `corpus_150000` | 32,90% | 3,04× | 139/139 | **0,000403** | **0,000483** | 0,001952 | 0,001600 | 0,000247 | 13,08 | **0,0087 pp** |
| `corpus_50000` | 10,97% | 9,12× | 139/139 | **0,001710** | **0,001424** | 0,003528 | 0,003198 | 0,000887 | 19,69 | **0,0394 pp** |
| `corpus_25000` | 5,48% | 18,24× | 139/139 | **0,003850** | **0,003080** | 0,005346 | 0,007487 | 0,002027 | 22,35 | **0,0894 pp** |

Mesmo quando o volume é reduzido **18,24×** (`455.953 → 25.000`), o maior desvio absoluto dentre todos os 139 tipos é de apenas **22,35 documentos** (`-0,0894 ponto percentual` em `_despacho`), e a distância total em distribuição de tipos é **0,003850**.

### 2.2. Consistência das subamostras entre si (`250k ↔ 200k ↔ 150k ↔ 50k ↔ 25k`)

Quando comparamos diretamente uma subamostra contra outra de menor escala (validando que resultados de DAPT/TAPT ou baselines entre 25k, 50k, 150k, 200k e 250k avaliam a **mesma distribuição jurídica**), todas as distâncias permanecem próximas de zero:

| Par (Origem → Destino) | Fator de redução relativo | Retenção relativa | `TV_tipo` entre si | `TV_tokens` entre si | `TV_temp` entre si | Resíduo máx. (docs) | Resíduo máx. (pp) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `250k → 200k` | 1,25× | 80,00% | **0,000125** | 0,000241 | 0,001219 | 4,00 | 0,0020 pp |
| `250k → 150k` | 1,67× | 60,00% | **0,000264** | 0,000517 | 0,001592 | 8,00 | 0,0053 pp |
| `200k → 150k` | 1,33× | 75,00% | **0,000190** | 0,000343 | 0,001613 | 5,00 | 0,0033 pp |
| `150k → 50k` | 3,00× | 33,33% | **0,001333** | 0,001073 | 0,002975 | 15,33 | 0,0307 pp |
| `50k → 25k` | 2,00× | 50,00% | **0,002200** | 0,001900 | 0,003880 | 12,50 | 0,0500 pp |
| `250k → 50k` | 5,00× | 20,00% | **0,001560** | 0,001444 | 0,003212 | 18,00 | 0,0360 pp |
| `250k → 25k` | 10,00× | 10,00% | **0,003700** | 0,003044 | 0,004780 | 21,50 | 0,0860 pp |

### 2.3. Distância de todas as subamostras contra a origem completa (`corpus_total`)

Em relação à origem bruta (`corpus_total`, 1.041.566 docs), todas as massas pós-deduplicação exibem praticamente o **mesmo afastamento estrutural desejado** provocado pela remoção de templates (`TV_tipo` entre **0,232433** e **0,233631**; `TV_tokens` entre **0,091536** e **0,094396**), provando que nenhuma subamostra regride ao viés de minutas repetitivas da coleta bruta. Os gráficos dinâmicos completos estão em [comparacao_massas.ipynb](comparacao_massas.ipynb).
