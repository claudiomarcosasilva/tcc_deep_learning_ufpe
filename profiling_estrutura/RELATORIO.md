# RELATÓRIO — Profiling estrutural (`profiling_estrutura`)

- Gerado (UTC): `20260812T190548Z`
- Raiz: `/srv/cursor/trabalho_tcc_deep/amostra_dataset`
- Saída: `/srv/cursor/trabalho_tcc_deep/profiling_estrutura`
- Modo: `sample` · n_por_tipo=80 · seed=42
- Tipos indexados: **42** · arquivos no índice: **21119**
- Documentos analisados nesta corrida: **2543**
- Erros: **0**
- Tempo: **14.47s**

## Critério de “elemento compartilhado”

| Escopo | Limiar | Significado | Artefato |
|---|---:|---|---|
| Template geral (estrito) | **100%** | presente em **todos** os docs da amostra | `template_geral.html` |
| Template geral (quase) | **95%** | grande maioria | `template_geral_quase95.html` |
| Template por tipo (core) | **95%** | estável dentro do tipo | `por_tipo/<TIPO>/template.html` |
| Maioria por tipo | **80%** | lista auxiliar | `tokens_maioria.json` |

Valores que **variam** (Base64, CNJ, IDs `j_id*`, hashes, timestamps, UUIDs, textos longos de teor, `data-polo` / `data-mostrar`, ViewState, etc.) são substituídos por `XXXXX` no skeleton.

Um **token** é uma unidade estrutural (`el:tag#id.classes@attr`, `class:`, `tag:`, `selector:`, `ui:`, `attr:`). Cobertura = fração de documentos em que o token aparece ≥1 vez.

## Contagens por tipo (índice completo da raiz)

| n | tipo |
|---:|---|
| 12914 | Certidão |
| 1376 | Ato_Ordinatório |
| 603 | Despacho |
| 565 | Decisão |
| 320 | Sentença |
| 300 | Sentença_tipo_A |
| 257 | Despacho_de_Prevenção |
| 257 | Sentença_tipo_B |
| 254 | Sentença_tipo_C |
| 239 | Sentença_tipo_M |
| 233 | Acórdão |
| 231 | Decisão_Monocrática_Terminativa_Com_Resolução_de_Mérito |
| 227 | Certidão_Trânsito_em_Julgado |
| 225 | Despacho_de_Inspeção |
| 224 | Termo_de_audiência |
| 223 | Certidão_de_Intimação_por_Aplicativo_Whatsapp |
| 221 | Admissibilidade_do_Pedido_de_Uniformização |
| 221 | Certidão_de_Correição |
| 221 | Certidão_de_levantamento_de_sobrestamento |
| 220 | Certidão_de_Inspeção |
| 220 | Certidão_de_movimentação_processual_-_Sobrestamento |
| 220 | Informação_de_Irregularidade |
| 220 | Intimação_de_Pauta |
| 220 | Sentença_Extintiva |
| 209 | Decisão_Extintiva_em_Recurso_Inominado |
| 201 | Certidão_de_transmissão_de_ofício_requisitório |
| 93 | Decisão_Monocrática_Terminativa_Sem_Resolução_de_Mérito |
| 92 | Decisão_Extintiva |
| 90 | Sentença_Extinção_Fiscal |
| 59 | Decisão_Terminativa |
| 49 | Certidão_de_retificação_de_movimentação_processual |
| 34 | Juízo_de_Admissibilidade_de_Recurso_Extraordinário |
| 27 | Certidão_de_Intimação |
| 9 | Certidão_de_Decurso_de_Prazo |
| 9 | Despacho_de_mero_expediente |
| 9 | Termo_de_penhora |
| 7 | Certidão_de_Autoinspeção |
| 5 | Certidão_de_Baixa_em_Diligência_Conciliação |
| 5 | Decisão_de_Admissibilidade_do_Recurso |
| 5 | Interlocutória |
| 4 | Certidão_de_Traslado |
| 1 | Juízo_de_Admissibilidade_de_Recurso_Especial |

## Tokens universais (100%) — amostra desta corrida

- `el:div#XXXXX`
- `el:div#XXXXX@style`
- `el:div#j_idXXXXX.container-fluid.content.impresso`
- `el:div#j_idXXXXX.folha`
- `selector:div.folha`
- `ui:Gerar PDF`
- `ui:ID do documento:`
- `ui:Imprimir`

Total tokens a 100%: **44** · a 95%: **46**

# Diagnóstico → Similaridade → Resolução → Segmentação

## Diagnóstico
- Documentos analisados (amostra): **2543**
- Erros de parse/leitura: **0**
- Tokens com suporte 100%: **44**
- Tokens com suporte ≥95%: **46**

### Blocos universais (100%) — principais
- `class:btn` (100%)
- `class:btn-default` (100%)
- `class:btn-sm` (100%)
- `class:text-center` (100%)
- `el:div#XXXXX` (100%)
- `el:div#XXXXX@style` (100%)
- `el:div#j_idXXXXX.container-fluid.content.impresso` (100%)
- `el:div#j_idXXXXX.folha` (100%)
- `selector:div.folha` (100%)
- `ui:Gerar PDF` (100%)
- `ui:ID do documento:` (100%)
- `ui:Imprimir` (100%)

### Seletor de teor (global)
- `div.folha`: 2543 (100.0%)

## Similaridade
- Shell PJe (`container-fluid content impresso` + `div.folha` + botões Imprimir/Gerar PDF + `ID do documento:` + barcode) é o núcleo compartilhado.
- Editor rico (`ProseMirror` / `bd-cabecalho` / `data-mostrar`) aparece em ~52% da amostra — comum em peças decisórias, raro em certidões “simples”.
- `data-polo` (Base64 de partes) ~33% global — útil para NER/pseudo-label, não para template universal.
- Assinaturas `shallow_sig_hash` variam por tipo (clusters de layout interno).
- Tipos volumosos (Despacho, Sentença, Certidão, Ato_Ordinatório) são **heterogêneos** no HTML interno: poucos tokens discriminativos ≥80%; segmentação deve preferir marcadores textuais (Vistos/DECIDO/CERTIFICO) e clusters de `shallow_sig_hash`.
- Critério template geral: interseção a **100%** (também reportado limiar **95%**).
- Critério template por tipo: elementos com suporte ≥ **95%** no tipo (core) e lista auxiliar ≥ **80%**.

## Resolução (extração)
- Seletor recomendado: `div.folha` (suporte 100.0%) → `bs4_main_content` / `div.folha`.
- Mascarar `data-polo` / `data-mostrar` (Base64) e IDs `j_id*` como `XXXXX` antes de comparar estruturas.

## Segmentação
- Âncoras por tipo (marcadores de texto):
  - `Juízo_de_Admissibilidade_de_Recurso_Especial`: `Int.` (suporte 100%, espec. 0.60)
  - `Sentença_Extinção_Fiscal`: `INTIME-SE` (suporte 90%, espec. 0.56)
  - `Sentença_Extinção_Fiscal`: `Intime-se` (suporte 90%, espec. 0.56)
  - `Sentença_Extintiva`: `Defiro` (suporte 76%, espec. 0.51)
  - `Sentença_tipo_A`: `Defiro` (suporte 49%, espec. 0.24)
  - `Sentença`: `Defiro` (suporte 31%, espec. 0.24)
  - `Decisão_de_Admissibilidade_do_Recurso`: `Cumpra-se` (suporte 100%, espec. 0.21)
  - `Decisão_de_Admissibilidade_do_Recurso`: `FUNDAMENTO` (suporte 100%, espec. 0.12)
  - `Sentença_Extintiva`: `Publique-se` (suporte 100%, espec. 0.10)
  - `Despacho_de_Prevenção`: `INTIME-SE` (suporte 44%, espec. 0.10)
  - `Despacho_de_Prevenção`: `Intime-se` (suporte 44%, espec. 0.10)
  - `Despacho`: `INTIME-SE` (suporte 41%, espec. 0.10)
- Templates em `por_tipo/<TIPO>/` capturam classes/paths estáveis do tipo para `detectar_blocos_estrutura`.

## Por tipo — destaques (tokens quase-universais no tipo, fracos no global)
- **Acórdão** (n=80)
- **Admissibilidade_do_Pedido_de_Uniformização** (n=80)
- **Ato_Ordinatório** (n=80)
- **Certidão** (n=80)
- **Certidão_Trânsito_em_Julgado** (n=80)
- **Certidão_de_Correição** (n=80)
- **Certidão_de_Inspeção** (n=80)
- **Certidão_de_Intimação_por_Aplicativo_Whatsapp** (n=80)
- **Certidão_de_levantamento_de_sobrestamento** (n=80)
- **Certidão_de_movimentação_processual_-_Sobrestamento** (n=80)
- **Certidão_de_transmissão_de_ofício_requisitório** (n=80)
- **Decisão** (n=80)
- **Decisão_Extintiva** (n=80)
- **Decisão_Extintiva_em_Recurso_Inominado** (n=80)
- **Decisão_Monocrática_Terminativa_Com_Resolução_de_Mérito** (n=80)
## Achados discriminativos por tipo (top)

### Acórdão
- `tag:hr` (tipo 85% / global 5%)
- `el:hr@style` (tipo 82% / global 3%)
- `el:p` (tipo 98% / global 39%)
- `class:bold-smaller` (tipo 95% / global 38%)
- `el:p.bold-smaller@style` (tipo 95% / global 38%)

### Certidão_de_Correição
- `class:bold-smaller` (tipo 100% / global 38%)
- `el:p.bold-smaller@style` (tipo 100% / global 38%)
- `el:img@src@style` (tipo 100% / global 41%)

### Certidão_de_transmissão_de_ofício_requisitório
- `class:bold-smaller` (tipo 100% / global 38%)
- `el:p.bold-smaller@style` (tipo 100% / global 38%)
- `el:p` (tipo 100% / global 39%)
- `el:img@src@style` (tipo 100% / global 41%)

### Decisão_Extintiva
- `class:bd-def-pcr` (tipo 100% / global 4%)
- `el:p.bd-def-pcr@style` (tipo 100% / global 4%)
- `class:bd-def-pctlz` (tipo 100% / global 11%)
- `el:p.bd-def-pctlz@style` (tipo 100% / global 11%)
- `class:bd-def-citacao` (tipo 100% / global 12%)

### Decisão_Extintiva_em_Recurso_Inominado
- `el:a@href` (tipo 99% / global 10%)
- `tag:link` (tipo 91% / global 13%)
- `el:div.bd-cabecalho.bd-rop@data-mostrar@style` (tipo 91% / global 20%)
- `class:ProseMirror-trailingBreak` (tipo 99% / global 28%)
- `el:br.ProseMirror-trailingBreak` (tipo 99% / global 28%)

### Decisão_Monocrática_Terminativa_Com_Resolução_de_Mérito
- `class:bd-assinatura` (tipo 100% / global 33%)
- `el:div.bd-assinatura.bd-rop@style` (tipo 100% / global 33%)
- `attr:data-polo` (tipo 98% / global 33%)
- `el:div.bd-cabecalho.bd-rop@data-mostrar@data-polo@style` (tipo 98% / global 33%)
- `class:bd-def-pp` (tipo 90% / global 37%)

### Decisão_Monocrática_Terminativa_Sem_Resolução_de_Mérito
- `class:bd-assinatura` (tipo 100% / global 33%)
- `el:div.bd-assinatura.bd-rop@style` (tipo 100% / global 33%)
- `attr:data-polo` (tipo 99% / global 33%)
- `el:div.bd-cabecalho.bd-rop@data-mostrar@data-polo@style` (tipo 99% / global 33%)
- `class:bd-def-pp` (tipo 80% / global 37%)


## Ligação com SPECs

- Extração: seletor `div.folha` → `SPEC-extracao-texto`
- Segmentação: marcadores/assinaturas por tipo → `SPEC-segmentacao`
- Fingerprints agregados: `stats/profiling_estrutura_*.md`
