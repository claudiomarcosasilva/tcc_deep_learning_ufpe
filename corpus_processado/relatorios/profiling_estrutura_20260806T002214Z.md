# Profiling estrutural — HTML PJe

## Meta
- **raiz**: `/srv/cursor/trabalho_tcc_deep/documentos_processos`
- **saida**: `/srv/cursor/trabalho_tcc_deep/corpus_processado/relatorios`
- **modo**: `sample`
- **tipos**: `['Despacho', 'Ato_Ordinatório', 'Certidão']`
- **n_por_tipo**: `5`
- **seed**: `42`
- **workers**: `2`
- **checkpoint**: `/srv/cursor/trabalho_tcc_deep/corpus_processado/relatorios/fingerprints_sample_20260806T002214Z.jsonl`
- **n_paths_selecionados**: `15`
- **contagens_index**: `{'Certidão': 25326, 'Despacho': 24404, 'Ato_Ordinatório': 22294}`
- **elapsed_s**: `1.29`
- **timestamp_utc**: `20260806T002214Z`

## Visão geral
- Fingerprints: **15**
- Erros: **0**

### Seletor de teor (global)
- `div.folha`: 15 (100.0%)

**Seletor recomendado para extração:** `div.folha` (suporte 100.0%)

## Padrões descobertos
| tipo | kind | evidencia | suporte | espec. | uso |
|---|---|---|---:|---:|---|
| * | selector | `div.folha` | 1.00 | 1.00 | extracao |
| Certidão | marcador | `CERTIFICO` | 1.00 | 1.00 | segmentacao |
| Certidão | marcador | `Certifico` | 1.00 | 1.00 | segmentacao |
| Despacho | marcador | `Int.` | 0.80 | 1.00 | segmentacao |
| Despacho | marcador | `INTIME-SE` | 0.60 | 1.00 | segmentacao |
| Despacho | marcador | `Intime-se` | 0.60 | 1.00 | segmentacao |
| Despacho | titulo | `D E S P A C H O` | 0.60 | 1.00 | inventario |
| Ato_Ordinatório | assinatura | `fdf5c2360cd7 :: div:-\|table:print-only\|table:-` | 0.40 | 0.00 | segmentacao |
| Certidão | assinatura | `fdf5c2360cd7 :: div:-\|table:print-only\|table:-` | 0.40 | 0.00 | segmentacao |
| Ato_Ordinatório | assinatura | `fb24ef4e4494 :: div:-*8\|p:bold-smaller*9\|p:-\|p:bold-smaller\|p:-*2\|p:MsoN...` | 0.20 | 0.00 | segmentacao |
| Ato_Ordinatório | assinatura | `5070bcc3e64f :: div:-*3\|p:bold-smaller*8\|p:-*2\|p:MsoNormal*8\|div:-\|table:-` | 0.20 | 0.00 | segmentacao |
| Ato_Ordinatório | assinatura | `1e5d293d6cc8 :: div:-*3\|p:bold-smaller*18\|p:-\|p:bold-smaller\|p:-\|p:bold-...` | 0.20 | 0.00 | segmentacao |
| Certidão | assinatura | `e08dec87fc26 :: div:-*3\|p:bold-smaller*8\|p:-*10\|table:-` | 0.20 | 0.00 | segmentacao |
| Certidão | assinatura | `0cc84338f710 :: div:-*3\|p:bold-smaller*7\|div:-\|p:-*9\|table:-` | 0.20 | 0.00 | segmentacao |
| Certidão | assinatura | `9824503badfd :: div:-*3\|p:-*6\|table:-` | 0.20 | 0.00 | segmentacao |
| Despacho | assinatura | `a219e05ea939 :: p:-\|div:-*3\|p:bold-smaller*8\|p:-\|p:bold-smaller\|p:-*10\|...` | 0.20 | 0.00 | segmentacao |
| Despacho | assinatura | `d2db0521e499 :: p:-\|div:-*3\|p:bold-smaller*8\|p:-\|p:bold-smaller\|p:-*4\|p...` | 0.20 | 0.00 | segmentacao |
| Despacho | assinatura | `fdf5c2360cd7 :: div:-\|table:print-only\|table:-` | 0.20 | 0.00 | segmentacao |
| Despacho | assinatura | `e769ecdfb015 :: div:-*3\|p:bold-smaller*9\|p:-*5\|p:MsoNormal*13\|p:-\|p:MsoN...` | 0.20 | 0.00 | segmentacao |
| Despacho | assinatura | `40da4493369a :: div:-*3\|p:bold-smaller*8\|p:-\|p:bold-smaller\|p:-*18\|table:-` | 0.20 | 0.00 | segmentacao |

## Por tipo
### Ato_Ordinatório (n=5)
- base64: 80.0% · html: 100.0%
- chars teor (p50/p90): 992 / 1796
- títulos: `A T O O R D I N A T Ó R I O` (40%)
- cluster top: `fdf5c2360cd7` (40%) `div:-|table:print-only|table:-`

### Certidão (n=5)
- base64: 80.0% · html: 100.0%
- chars teor (p50/p90): 857 / 1774
- títulos: `C E R T I D Ã O` (40%), `C E R T I D Ã O D E J U N T A D A` (20%)
- marcadores: `CERTIFICO` (100%), `Certifico` (100%)
- cluster top: `fdf5c2360cd7` (40%) `div:-|table:print-only|table:-`

### Despacho (n=5)
- base64: 100.0% · html: 100.0%
- chars teor (p50/p90): 1674 / 3485
- títulos: `D E S P A C H O` (60%)
- marcadores: `Int.` (80%), `INTIME-SE` (60%), `Intime-se` (60%), `Cumpra-se` (20%)
- cluster top: `a219e05ea939` (20%) `p:-|div:-*3|p:bold-smaller*8|p:-|p:bold-smaller|p:-*10|table:-`

## Uso sugerido
- `selector` / `classe` → estratégia `bs4_main_content` na extração
- `marcador` / `assinatura` → `detectar_blocos_estrutura` na segmentação
- `titulo` → inventário / rótulo fraco auxiliar
