# Profiling estrutural — HTML PJe

## Meta
- **raiz**: `/srv/cursor/trabalho_tcc_deep/amostra_dataset`
- **saida**: `/srv/cursor/trabalho_tcc_deep/profiling_estrutura/stats`
- **modo**: `sample`
- **layout**: `subpastas`
- **recursivo**: `True`
- **tipos**: `['Acórdão', 'Admissibilidade_do_Pedido_de_Uniformização', 'Ato_Ordinatório', 'Certidão', 'Certidão_Trânsito_em_Julgado', 'Certidão_de_Autoinspeção', 'Certidão_de_Baixa_em_Diligência_Conciliação', 'Certidão_de_Correição', 'Certidão_de_Decurso_de_Prazo', 'Certidão_de_Inspeção', 'Certidão_de_Intimação', 'Certidão_de_Intimação_por_Aplicativo_Whatsapp', 'Certidão_de_Traslado', 'Certidão_de_levantamento_de_sobrestamento', 'Certidão_de_movimentação_processual_-_Sobrestamento', 'Certidão_de_retificação_de_movimentação_processual', 'Certidão_de_transmissão_de_ofício_requisitório', 'Decisão', 'Decisão_Extintiva', 'Decisão_Extintiva_em_Recurso_Inominado', 'Decisão_Monocrática_Terminativa_Com_Resolução_de_Mérito', 'Decisão_Monocrática_Terminativa_Sem_Resolução_de_Mérito', 'Decisão_Terminativa', 'Decisão_de_Admissibilidade_do_Recurso', 'Despacho', 'Despacho_de_Inspeção', 'Despacho_de_Prevenção', 'Despacho_de_mero_expediente', 'Informação_de_Irregularidade', 'Interlocutória', 'Intimação_de_Pauta', 'Juízo_de_Admissibilidade_de_Recurso_Especial', 'Juízo_de_Admissibilidade_de_Recurso_Extraordinário', 'Sentença', 'Sentença_Extintiva', 'Sentença_Extinção_Fiscal', 'Sentença_tipo_A', 'Sentença_tipo_B', 'Sentença_tipo_C', 'Sentença_tipo_M', 'Termo_de_audiência', 'Termo_de_penhora']`
- **n_tipos**: `42`
- **n_por_tipo**: `80`
- **seed**: `42`
- **workers**: `6`
- **checkpoint**: `/srv/cursor/trabalho_tcc_deep/profiling_estrutura/stats/fingerprints_20260812T190254Z.jsonl`
- **n_paths_selecionados**: `2543`
- **contagens_index**: `{'Certidão': 12914, 'Ato_Ordinatório': 1376, 'Despacho': 603, 'Decisão': 565, 'Sentença': 320, 'Sentença_tipo_A': 300, 'Despacho_de_Prevenção': 257, 'Sentença_tipo_B': 257, 'Sentença_tipo_C': 254, 'Sentença_tipo_M': 239, 'Acórdão': 233, 'Decisão_Monocrática_Terminativa_Com_Resolução_de_Mérito': 231, 'Certidão_Trânsito_em_Julgado': 227, 'Despacho_de_Inspeção': 225, 'Termo_de_audiência': 224, 'Certidão_de_Intimação_por_Aplicativo_Whatsapp': 223, 'Admissibilidade_do_Pedido_de_Uniformização': 221, 'Certidão_de_Correição': 221, 'Certidão_de_levantamento_de_sobrestamento': 221, 'Certidão_de_Inspeção': 220, 'Certidão_de_movimentação_processual_-_Sobrestamento': 220, 'Informação_de_Irregularidade': 220, 'Intimação_de_Pauta': 220, 'Sentença_Extintiva': 220, 'Decisão_Extintiva_em_Recurso_Inominado': 209, 'Certidão_de_transmissão_de_ofício_requisitório': 201, 'Decisão_Monocrática_Terminativa_Sem_Resolução_de_Mérito': 93, 'Decisão_Extintiva': 92, 'Sentença_Extinção_Fiscal': 90, 'Decisão_Terminativa': 59, 'Certidão_de_retificação_de_movimentação_processual': 49, 'Juízo_de_Admissibilidade_de_Recurso_Extraordinário': 34, 'Certidão_de_Intimação': 27, 'Certidão_de_Decurso_de_Prazo': 9, 'Despacho_de_mero_expediente': 9, 'Termo_de_penhora': 9, 'Certidão_de_Autoinspeção': 7, 'Certidão_de_Baixa_em_Diligência_Conciliação': 5, 'Decisão_de_Admissibilidade_do_Recurso': 5, 'Interlocutória': 5, 'Certidão_de_Traslado': 4, 'Juízo_de_Admissibilidade_de_Recurso_Especial': 1}`
- **elapsed_s**: `7.26`
- **timestamp_utc**: `20260812T190255Z`

## Visão geral
- Fingerprints: **2543**
- Erros: **0**

### Seletor de teor (global)
- `div.folha`: 2543 (100.0%)

**Seletor recomendado para extração:** `div.folha` (suporte 100.0%)

## Padrões descobertos
| tipo | kind | evidencia | suporte | espec. | uso |
|---|---|---|---:|---:|---|
| * | selector | `div.folha` | 1.00 | 1.00 | extracao |
| Certidão_de_transmissão_de_ofício_requisitório | titulo | `C E R T I D Ã O D E T R A N S M I S S Ã O D E O F Í C I O R E Q U I S I T Ó R...` | 1.00 | 1.00 | inventario |
| Decisão_Extintiva | classe | `bd-def-pcr` | 1.00 | 1.00 | extracao |
| Intimação_de_Pauta | titulo | `I N T I M A Ç Ã O D E P A U T A D E J U L G A M E N T O` | 0.84 | 1.00 | inventario |
| Acórdão | titulo | `R E L A T Ó R I O` | 0.66 | 0.99 | inventario |
| Despacho_de_Inspeção | titulo | `D E S P A C H O D E I N S P E Ç Ã O` | 0.60 | 0.89 | inventario |
| Juízo_de_Admissibilidade_de_Recurso_Especial | titulo | `D E C I D O` | 1.00 | 0.80 | inventario |
| Juízo_de_Admissibilidade_de_Recurso_Especial | marcador | `Int.` | 1.00 | 0.60 | segmentacao |
| Sentença_Extinção_Fiscal | marcador | `INTIME-SE` | 0.90 | 0.56 | segmentacao |
| Sentença_Extinção_Fiscal | marcador | `Intime-se` | 0.90 | 0.56 | segmentacao |
| Sentença_Extintiva | marcador | `Defiro` | 0.76 | 0.51 | segmentacao |
| Sentença_tipo_A | marcador | `Defiro` | 0.49 | 0.24 | segmentacao |
| Sentença | marcador | `Defiro` | 0.31 | 0.24 | segmentacao |
| Decisão_de_Admissibilidade_do_Recurso | marcador | `Cumpra-se` | 1.00 | 0.21 | segmentacao |
| Decisão_de_Admissibilidade_do_Recurso | marcador | `FUNDAMENTO` | 1.00 | 0.12 | segmentacao |
| Sentença_Extintiva | marcador | `Publique-se` | 1.00 | 0.10 | segmentacao |
| Despacho_de_Prevenção | marcador | `INTIME-SE` | 0.44 | 0.10 | segmentacao |
| Despacho_de_Prevenção | marcador | `Intime-se` | 0.44 | 0.10 | segmentacao |
| Despacho | marcador | `INTIME-SE` | 0.41 | 0.10 | segmentacao |
| Despacho | marcador | `Intime-se` | 0.41 | 0.10 | segmentacao |
| Decisão | marcador | `INTIME-SE` | 0.35 | 0.10 | segmentacao |
| Decisão | marcador | `Intime-se` | 0.35 | 0.10 | segmentacao |
| Acórdão | marcador | `Vistos` | 1.00 | 0.00 | segmentacao |
| Acórdão | marcador | `Relatório` | 1.00 | 0.00 | segmentacao |
| Admissibilidade_do_Pedido_de_Uniformização | marcador | `Vistos` | 1.00 | 0.00 | segmentacao |
| Certidão_de_Baixa_em_Diligência_Conciliação | marcador | `CERTIFICO` | 1.00 | 0.00 | segmentacao |
| Certidão_de_Baixa_em_Diligência_Conciliação | marcador | `Certifico` | 1.00 | 0.00 | segmentacao |
| Certidão_de_Baixa_em_Diligência_Conciliação | assinatura | `fc6d8e148203 :: div:-*5\|p:bold-smaller*2\|p:-*3\|div:-\|p:-*12\|table:-` | 1.00 | 0.00 | segmentacao |
| Certidão_de_Correição | marcador | `Vistos` | 1.00 | 0.00 | segmentacao |
| Certidão_de_Correição | assinatura | `548a64e95824 :: div:-*3\|table:-` | 1.00 | 0.00 | segmentacao |
| Certidão_de_Decurso_de_Prazo | marcador | `CERTIFICO` | 1.00 | 0.00 | segmentacao |
| Certidão_de_Decurso_de_Prazo | marcador | `Certifico` | 1.00 | 0.00 | segmentacao |
| Certidão_de_Intimação | marcador | `CERTIFICO` | 1.00 | 0.00 | segmentacao |
| Certidão_de_Intimação | marcador | `Certifico` | 1.00 | 0.00 | segmentacao |
| Certidão_de_Traslado | marcador | `CERTIFICO` | 1.00 | 0.00 | segmentacao |
| Certidão_de_Traslado | marcador | `Certifico` | 1.00 | 0.00 | segmentacao |
| Certidão_de_Traslado | assinatura | `fdf5c2360cd7 :: div:-\|table:print-only\|table:-` | 1.00 | 0.00 | segmentacao |
| Certidão_de_transmissão_de_ofício_requisitório | marcador | `CERTIFICO` | 1.00 | 0.00 | segmentacao |
| Certidão_de_transmissão_de_ofício_requisitório | marcador | `Certifico` | 1.00 | 0.00 | segmentacao |
| Certidão_de_transmissão_de_ofício_requisitório | assinatura | `9e7ad0a0655a :: div:-*3\|p:bold-smaller*8\|p:-*13\|table:-` | 1.00 | 0.00 | segmentacao |
| Decisão_Extintiva | marcador | `Vistos` | 1.00 | 0.00 | segmentacao |
| Decisão_Extintiva | marcador | `DECIDO` | 1.00 | 0.00 | segmentacao |
| Decisão_Extintiva | marcador | `Decido` | 1.00 | 0.00 | segmentacao |
| Decisão_Extintiva | marcador | `Relatório` | 1.00 | 0.00 | segmentacao |
| Decisão_Extintiva | marcador | `DISPOSITIVO` | 1.00 | 0.00 | segmentacao |
| Decisão_de_Admissibilidade_do_Recurso | marcador | `Vistos` | 1.00 | 0.00 | segmentacao |
| Decisão_de_Admissibilidade_do_Recurso | marcador | `DECIDO` | 1.00 | 0.00 | segmentacao |
| Decisão_de_Admissibilidade_do_Recurso | marcador | `Decido` | 1.00 | 0.00 | segmentacao |
| Despacho_de_Inspeção | marcador | `Vistos` | 1.00 | 0.00 | segmentacao |
| Juízo_de_Admissibilidade_de_Recurso_Especial | marcador | `DISPOSITIVO` | 1.00 | 0.00 | segmentacao |
| Juízo_de_Admissibilidade_de_Recurso_Especial | assinatura | `7bfa30711bea :: div:-*2\|table:-*2\|p:-\|table:-*6\|p:-\|div:-*2\|table:-` | 1.00 | 0.00 | segmentacao |
| Juízo_de_Admissibilidade_de_Recurso_Extraordinário | marcador | `Vistos` | 1.00 | 0.00 | segmentacao |
| Sentença_Extintiva | marcador | `DECIDO` | 1.00 | 0.00 | segmentacao |
| Sentença_Extintiva | marcador | `Decido` | 1.00 | 0.00 | segmentacao |
| Sentença_Extintiva | marcador | `DISPOSITIVO` | 1.00 | 0.00 | segmentacao |
| Sentença_Extinção_Fiscal | marcador | `Relatório` | 1.00 | 0.00 | segmentacao |
| Sentença_tipo_C | assinatura | `fdf5c2360cd7 :: div:-\|table:print-only\|table:-` | 1.00 | 0.00 | segmentacao |
| Sentença_tipo_M | assinatura | `fdf5c2360cd7 :: div:-\|table:print-only\|table:-` | 1.00 | 0.00 | segmentacao |
| Decisão_Extintiva_em_Recurso_Inominado | marcador | `DISPOSITIVO` | 0.99 | 0.00 | segmentacao |
| Decisão_Monocrática_Terminativa_Com_Resolução_de_Mérito | assinatura | `fdf5c2360cd7 :: div:-\|table:print-only\|table:-` | 0.99 | 0.00 | segmentacao |
| Decisão_Monocrática_Terminativa_Sem_Resolução_de_Mérito | assinatura | `fdf5c2360cd7 :: div:-\|table:print-only\|table:-` | 0.99 | 0.00 | segmentacao |
| Decisão_Extintiva | assinatura | `f9ffd0422ac3 :: div:-\|table:print-only\|div:-*2\|table:-` | 0.97 | 0.00 | segmentacao |
| Certidão_Trânsito_em_Julgado | marcador | `CERTIFICO` | 0.96 | 0.00 | segmentacao |
| Certidão_Trânsito_em_Julgado | marcador | `Certifico` | 0.96 | 0.00 | segmentacao |
| Certidão_de_Intimação_por_Aplicativo_Whatsapp | marcador | `CERTIFICO` | 0.95 | 0.00 | segmentacao |
| Certidão_de_Intimação_por_Aplicativo_Whatsapp | marcador | `Certifico` | 0.95 | 0.00 | segmentacao |
| Admissibilidade_do_Pedido_de_Uniformização | marcador | `DECIDO` | 0.93 | 0.00 | segmentacao |
| Admissibilidade_do_Pedido_de_Uniformização | marcador | `Decido` | 0.93 | 0.00 | segmentacao |
| Certidão_de_Inspeção | marcador | `Vistos` | 0.91 | 0.00 | segmentacao |
| Decisão_Extintiva_em_Recurso_Inominado | assinatura | `f9ffd0422ac3 :: div:-\|table:print-only\|div:-*2\|table:-` | 0.91 | 0.00 | segmentacao |
| Sentença_Extinção_Fiscal | marcador | `DECIDO` | 0.90 | 0.00 | segmentacao |
| Sentença_Extinção_Fiscal | marcador | `Decido` | 0.90 | 0.00 | segmentacao |
| Sentença_Extinção_Fiscal | marcador | `Publique-se` | 0.90 | 0.00 | segmentacao |
| Sentença_tipo_A | assinatura | `fdf5c2360cd7 :: div:-\|table:print-only\|table:-` | 0.90 | 0.00 | segmentacao |
| Certidão | marcador | `CERTIFICO` | 0.89 | 0.00 | segmentacao |
| Certidão | marcador | `Certifico` | 0.89 | 0.00 | segmentacao |
| Sentença_Extinção_Fiscal | marcador | `FUNDAMENTO` | 0.88 | 0.00 | segmentacao |
| Sentença_tipo_A | marcador | `Relatório` | 0.88 | 0.00 | segmentacao |
| Sentença_tipo_B | assinatura | `fdf5c2360cd7 :: div:-\|table:print-only\|table:-` | 0.88 | 0.00 | segmentacao |
| Juízo_de_Admissibilidade_de_Recurso_Extraordinário | assinatura | `fdf5c2360cd7 :: div:-\|table:print-only\|table:-` | 0.85 | 0.00 | segmentacao |
| Sentença_Extinção_Fiscal | assinatura | `fdf5c2360cd7 :: div:-\|table:print-only\|table:-` | 0.85 | 0.00 | segmentacao |
| Sentença_Extintiva | assinatura | `fdf5c2360cd7 :: div:-\|table:print-only\|table:-` | 0.82 | 0.00 | segmentacao |
| Admissibilidade_do_Pedido_de_Uniformização | marcador | `Relatório` | 0.81 | 0.00 | segmentacao |
| Sentença_tipo_A | marcador | `DISPOSITIVO` | 0.81 | 0.00 | segmentacao |
| Decisão_de_Admissibilidade_do_Recurso | marcador | `DISPOSITIVO` | 0.80 | 0.00 | segmentacao |
| Decisão_de_Admissibilidade_do_Recurso | assinatura | `d235f4a26e1f :: p:-*3\|div:-\|p:-*36\|table:-` | 0.80 | 0.00 | segmentacao |
| Interlocutória | assinatura | `9d19ecc34c91 :: div:-*2\|table:-*2\|p:-\|table:-\|p:-\|div:-*2\|table:-` | 0.80 | 0.00 | segmentacao |
| Sentença_Extintiva | marcador | `FUNDAMENTO` | 0.80 | 0.00 | segmentacao |
| Sentença_tipo_B | marcador | `Publique-se` | 0.80 | 0.00 | segmentacao |
| Admissibilidade_do_Pedido_de_Uniformização | marcador | `Cumpra-se` | 0.79 | 0.00 | segmentacao |
| Certidão_de_movimentação_processual_-_Sobrestamento | marcador | `CERTIFICO` | 0.79 | 0.00 | segmentacao |
| Certidão_de_movimentação_processual_-_Sobrestamento | marcador | `Certifico` | 0.79 | 0.00 | segmentacao |
| Termo_de_penhora | assinatura | `fdf5c2360cd7 :: div:-\|table:print-only\|table:-` | 0.78 | 0.00 | segmentacao |
| Juízo_de_Admissibilidade_de_Recurso_Extraordinário | marcador | `DECIDO` | 0.76 | 0.00 | segmentacao |
| Juízo_de_Admissibilidade_de_Recurso_Extraordinário | marcador | `Decido` | 0.76 | 0.00 | segmentacao |
| Certidão_de_Autoinspeção | marcador | `Vistos` | 0.71 | 0.00 | segmentacao |
| Sentença_tipo_A | marcador | `Vistos` | 0.69 | 0.00 | segmentacao |
| Juízo_de_Admissibilidade_de_Recurso_Extraordinário | marcador | `DISPOSITIVO` | 0.68 | 0.00 | segmentacao |
| Decisão_Monocrática_Terminativa_Com_Resolução_de_Mérito | marcador | `Relatório` | 0.68 | 0.00 | segmentacao |
| Despacho_de_mero_expediente | assinatura | `9d19ecc34c91 :: div:-*2\|table:-*2\|p:-\|table:-\|p:-\|div:-*2\|table:-` | 0.67 | 0.00 | segmentacao |
| Sentença_tipo_C | marcador | `Publique-se` | 0.66 | 0.00 | segmentacao |
| Sentença_tipo_M | marcador | `DECIDO` | 0.66 | 0.00 | segmentacao |
| Sentença_tipo_M | marcador | `Decido` | 0.66 | 0.00 | segmentacao |
| Sentença_tipo_M | marcador | `Relatório` | 0.66 | 0.00 | segmentacao |
| Certidão_de_retificação_de_movimentação_processual | marcador | `CERTIFICO` | 0.65 | 0.00 | segmentacao |
| Certidão_de_retificação_de_movimentação_processual | marcador | `Certifico` | 0.65 | 0.00 | segmentacao |
| Sentença_tipo_C | marcador | `Relatório` | 0.64 | 0.00 | segmentacao |
| Certidão_de_retificação_de_movimentação_processual | assinatura | `fdf5c2360cd7 :: div:-\|table:print-only\|table:-` | 0.63 | 0.00 | segmentacao |
| Sentença | marcador | `Relatório` | 0.61 | 0.00 | segmentacao |
| Sentença_tipo_M | marcador | `FUNDAMENTO` | 0.61 | 0.00 | segmentacao |
| Decisão_Monocrática_Terminativa_Sem_Resolução_de_Mérito | marcador | `Relatório` | 0.60 | 0.00 | segmentacao |
| Sentença_tipo_A | marcador | `DECIDO` | 0.60 | 0.00 | segmentacao |
| Sentença_tipo_A | marcador | `Decido` | 0.60 | 0.00 | segmentacao |
| Sentença_tipo_A | marcador | `FUNDAMENTO` | 0.60 | 0.00 | segmentacao |
| Juízo_de_Admissibilidade_de_Recurso_Extraordinário | marcador | `FUNDAMENTO` | 0.59 | 0.00 | segmentacao |
| Decisão | assinatura | `fdf5c2360cd7 :: div:-\|table:print-only\|table:-` | 0.59 | 0.00 | segmentacao |
| Sentença_tipo_C | marcador | `DECIDO` | 0.59 | 0.00 | segmentacao |
| Sentença_tipo_C | marcador | `Decido` | 0.59 | 0.00 | segmentacao |
| Decisão_Monocrática_Terminativa_Com_Resolução_de_Mérito | marcador | `FUNDAMENTO` | 0.57 | 0.00 | segmentacao |
| Decisão_Monocrática_Terminativa_Com_Resolução_de_Mérito | marcador | `Vistos` | 0.57 | 0.00 | segmentacao |
| Decisão_Monocrática_Terminativa_Sem_Resolução_de_Mérito | marcador | `FUNDAMENTO` | 0.57 | 0.00 | segmentacao |
| Certidão_de_levantamento_de_sobrestamento | marcador | `CERTIFICO` | 0.56 | 0.00 | segmentacao |
| Certidão_de_levantamento_de_sobrestamento | marcador | `Certifico` | 0.56 | 0.00 | segmentacao |
| Sentença_tipo_A | marcador | `Publique-se` | 0.56 | 0.00 | segmentacao |
| Sentença_tipo_B | marcador | `Relatório` | 0.56 | 0.00 | segmentacao |
| Juízo_de_Admissibilidade_de_Recurso_Extraordinário | marcador | `Relatório` | 0.56 | 0.00 | segmentacao |
| Decisão_Monocrática_Terminativa_Com_Resolução_de_Mérito | marcador | `DISPOSITIVO` | 0.55 | 0.00 | segmentacao |
| Decisão_Monocrática_Terminativa_Sem_Resolução_de_Mérito | marcador | `Vistos` | 0.55 | 0.00 | segmentacao |
| Sentença | marcador | `Publique-se` | 0.54 | 0.00 | segmentacao |
| Despacho | assinatura | `fdf5c2360cd7 :: div:-\|table:print-only\|table:-` | 0.51 | 0.00 | segmentacao |
| Acórdão | marcador | `DISPOSITIVO` | 0.50 | 0.00 | segmentacao |
| Sentença_tipo_C | marcador | `FUNDAMENTO` | 0.50 | 0.00 | segmentacao |
| Decisão_Terminativa | marcador | `Cumpra-se` | 0.49 | 0.00 | segmentacao |
| Informação_de_Irregularidade | marcador | `Relatório` | 0.49 | 0.00 | segmentacao |
| Admissibilidade_do_Pedido_de_Uniformização | marcador | `DISPOSITIVO` | 0.47 | 0.00 | segmentacao |
| Sentença_tipo_M | marcador | `Publique-se` | 0.47 | 0.00 | segmentacao |
| Acórdão | marcador | `FUNDAMENTO` | 0.46 | 0.00 | segmentacao |
| Sentença | marcador | `Vistos` | 0.46 | 0.00 | segmentacao |
| Decisão_Monocrática_Terminativa_Sem_Resolução_de_Mérito | marcador | `DECIDO` | 0.45 | 0.00 | segmentacao |
| Decisão_Monocrática_Terminativa_Sem_Resolução_de_Mérito | marcador | `Decido` | 0.45 | 0.00 | segmentacao |
| Decisão_Monocrática_Terminativa_Sem_Resolução_de_Mérito | marcador | `DISPOSITIVO` | 0.45 | 0.00 | segmentacao |
| Sentença | assinatura | `fdf5c2360cd7 :: div:-\|table:print-only\|table:-` | 0.45 | 0.00 | segmentacao |
| Certidão_de_Decurso_de_Prazo | assinatura | `327bd9780596 :: div:-*3\|p:bold-smaller*8\|p:-\|p:bold-smaller\|p:-*9\|table:-` | 0.44 | 0.00 | segmentacao |
| Certidão_de_movimentação_processual_-_Sobrestamento | assinatura | `f9ffd0422ac3 :: div:-\|table:print-only\|div:-*2\|table:-` | 0.44 | 0.00 | segmentacao |
| Decisão_Monocrática_Terminativa_Com_Resolução_de_Mérito | marcador | `DECIDO` | 0.44 | 0.00 | segmentacao |
| Decisão_Monocrática_Terminativa_Com_Resolução_de_Mérito | marcador | `Decido` | 0.44 | 0.00 | segmentacao |
| Sentença | marcador | `DECIDO` | 0.44 | 0.00 | segmentacao |
| Sentença | marcador | `Decido` | 0.44 | 0.00 | segmentacao |
| Sentença | marcador | `FUNDAMENTO` | 0.44 | 0.00 | segmentacao |
| Certidão_de_Autoinspeção | assinatura | `753861137904 :: div:-*3\|p:bold-smaller*7\|p:-*9\|table:-` | 0.43 | 0.00 | segmentacao |
| Certidão_de_levantamento_de_sobrestamento | assinatura | `f9ffd0422ac3 :: div:-\|table:print-only\|div:-*2\|table:-` | 0.42 | 0.00 | segmentacao |
| Despacho_de_Inspeção | assinatura | `2d96e47659aa :: div:-*3\|p:bold-smaller*10\|p:-*7\|table:-` | 0.42 | 0.00 | segmentacao |
| Sentença | marcador | `DISPOSITIVO` | 0.41 | 0.00 | segmentacao |
| Certidão_de_Intimação | assinatura | `fdf5c2360cd7 :: div:-\|table:print-only\|table:-` | 0.41 | 0.00 | segmentacao |
| Interlocutória | marcador | `Vistos` | 0.40 | 0.00 | segmentacao |
| Interlocutória | marcador | `Int.` | 0.40 | 0.00 | segmentacao |
| Informação_de_Irregularidade | assinatura | `fdf5c2360cd7 :: div:-\|table:print-only\|table:-` | 0.39 | 0.00 | segmentacao |
| Decisão_Terminativa | marcador | `DECIDO` | 0.37 | 0.00 | segmentacao |
| Decisão_Terminativa | marcador | `Decido` | 0.37 | 0.00 | segmentacao |
| Decisão_Terminativa | marcador | `Vistos` | 0.36 | 0.00 | segmentacao |
| Decisão_Terminativa | marcador | `FUNDAMENTO` | 0.36 | 0.00 | segmentacao |
| Certidão | assinatura | `fdf5c2360cd7 :: div:-\|table:print-only\|table:-` | 0.35 | 0.00 | segmentacao |
| Certidão_Trânsito_em_Julgado | assinatura | `f9ffd0422ac3 :: div:-\|table:print-only\|div:-*2\|table:-` | 0.35 | 0.00 | segmentacao |
| Sentença_tipo_M | marcador | `Vistos` | 0.34 | 0.00 | segmentacao |
| Certidão_de_Decurso_de_Prazo | assinatura | `57919dabf0b1 :: div:-*5\|p:bold-smaller*9\|p:-*2\|div:-\|p:-*15\|table:-` | 0.33 | 0.00 | segmentacao |
| Despacho_de_mero_expediente | marcador | `Cumpra-se` | 0.33 | 0.00 | segmentacao |
| Certidão_de_Intimação_por_Aplicativo_Whatsapp | assinatura | `fdf5c2360cd7 :: div:-\|table:print-only\|table:-` | 0.33 | 0.00 | segmentacao |
| Decisão | marcador | `Vistos` | 0.31 | 0.00 | segmentacao |
| Decisão | marcador | `Cumpra-se` | 0.31 | 0.00 | segmentacao |
| Despacho | marcador | `Int.` | 0.30 | 0.00 | segmentacao |
| Sentença_tipo_M | marcador | `DISPOSITIVO` | 0.30 | 0.00 | segmentacao |
| Certidão_de_Intimação | assinatura | `19b7f129bf57 :: div:-*6\|p:bold-smaller*7\|p:-*2\|p:MsoNormal*4\|p:-\|table:-` | 0.30 | 0.00 | segmentacao |
| Certidão_de_Intimação | assinatura | `e80059451fb4 :: p:-\|p:MsoNormal*5\|p:-\|table:-` | 0.30 | 0.00 | segmentacao |
| Despacho_de_Prevenção | assinatura | `fdf5c2360cd7 :: div:-\|table:print-only\|table:-` | 0.29 | 0.00 | segmentacao |
| Certidão_de_Autoinspeção | assinatura | `55eebf6f4bf3 :: div:-*3\|p:bold-smaller*7\|p:-*12\|table:-` | 0.29 | 0.00 | segmentacao |
| Certidão_de_Intimação_por_Aplicativo_Whatsapp | assinatura | `15ebf5adc09b :: p:MsoNormal*3\|p:bold-smaller\|p:-\|p:bold-smaller\|p:-\|p:bo...` | 0.28 | 0.00 | segmentacao |
| Certidão_de_retificação_de_movimentação_processual | assinatura | `e3dd816b078b :: div:-*3\|p:bold-smaller*7\|div:-\|p:-*10\|table:-` | 0.27 | 0.00 | segmentacao |
| Acórdão | assinatura | `cbf758e70f37 :: div:-*6\|p:bold-smaller*9\|p:-*7\|div:-*2\|p:-*36` | 0.26 | 0.00 | segmentacao |
| Admissibilidade_do_Pedido_de_Uniformização | assinatura | `fdf5c2360cd7 :: div:-\|table:print-only\|table:-` | 0.26 | 0.00 | segmentacao |
| Informação_de_Irregularidade | assinatura | `548a64e95824 :: div:-*3\|table:-` | 0.26 | 0.00 | segmentacao |
| Certidão_de_Inspeção | assinatura | `f9ffd0422ac3 :: div:-\|table:print-only\|div:-*2\|table:-` | 0.25 | 0.00 | segmentacao |
| Certidão_de_Inspeção | assinatura | `e3dd816b078b :: div:-*3\|p:bold-smaller*7\|div:-\|p:-*10\|table:-` | 0.24 | 0.00 | segmentacao |
| Despacho_de_Inspeção | assinatura | `f9ffd0422ac3 :: div:-\|table:print-only\|div:-*2\|table:-` | 0.24 | 0.00 | segmentacao |
| Termo_de_audiência | assinatura | `fdf5c2360cd7 :: div:-\|table:print-only\|table:-` | 0.23 | 0.00 | segmentacao |
| Despacho_de_mero_expediente | assinatura | `d7797a53e4ff :: p:-*4\|p:MsoNormal*17\|p:MsoPlainText\|p:MsoNormal\|p:MsoPlai...` | 0.22 | 0.00 | segmentacao |
| Certidão_de_levantamento_de_sobrestamento | assinatura | `0cc84338f710 :: div:-*3\|p:bold-smaller*7\|div:-\|p:-*9\|table:-` | 0.21 | 0.00 | segmentacao |
| Decisão_Terminativa | assinatura | `fdf5c2360cd7 :: div:-\|table:print-only\|table:-` | 0.20 | 0.00 | segmentacao |
| Decisão_de_Admissibilidade_do_Recurso | assinatura | `bbd34d61836d :: p:-*2\|div:-\|p:-*57` | 0.20 | 0.00 | segmentacao |
| Interlocutória | assinatura | `0b368ce79bd4 :: div:-*2\|table:-*2\|p:-\|table:-*4\|p:-\|div:-*2\|table:-` | 0.20 | 0.00 | segmentacao |
| Certidão_Trânsito_em_Julgado | assinatura | `fdf5c2360cd7 :: div:-\|table:print-only\|table:-` | 0.19 | 0.00 | segmentacao |
| Certidão_de_movimentação_processual_-_Sobrestamento | assinatura | `0cc84338f710 :: div:-*3\|p:bold-smaller*7\|div:-\|p:-*9\|table:-` | 0.19 | 0.00 | segmentacao |
| Certidão_de_Intimação_por_Aplicativo_Whatsapp | assinatura | `42f167f439c0 :: div:-*3\|p:-*5\|table:-` | 0.17 | 0.00 | segmentacao |
| Sentença_Extintiva | assinatura | `f9ffd0422ac3 :: div:-\|table:print-only\|div:-*2\|table:-` | 0.17 | 0.00 | segmentacao |
| Ato_Ordinatório | assinatura | `fdf5c2360cd7 :: div:-\|table:print-only\|table:-` | 0.16 | 0.00 | segmentacao |
| Acórdão | assinatura | `fdf5c2360cd7 :: div:-\|table:print-only\|table:-` | 0.15 | 0.00 | segmentacao |

## Por tipo
### Acórdão (n=80)
- base64: 92.5% · html: 100.0%
- chars teor (p50/p90): 9049 / 34012
- títulos: `R E L A T Ó R I O` (66%), `V O T O` (6%), `R E L A T Ó R I O A` (6%), `R E L A T Ó R I O O` (1%), `E R E L A T Ó R I O A` (1%)
- marcadores: `Vistos` (100%), `Relatório` (100%), `DISPOSITIVO` (50%), `FUNDAMENTO` (46%), `DECIDO` (12%), `Decido` (12%), `Defiro` (10%), `Publique-se` (9%)
- cluster top: `cbf758e70f37` (26%) `div:-*6|p:bold-smaller*9|p:-*7|div:-*2|p:-*36`

### Admissibilidade_do_Pedido_de_Uniformização (n=80)
- base64: 100.0% · html: 100.0%
- chars teor (p50/p90): 5523 / 13020
- títulos: `D E C I S Ã O` (75%), `A D E C I S Ã O` (1%), `R E L A T Ó R I O` (1%), `E M E N T A` (1%), `N D E C I S Ã O` (1%)
- marcadores: `Vistos` (100%), `DECIDO` (92%), `Decido` (92%), `Relatório` (81%), `Cumpra-se` (79%), `DISPOSITIVO` (48%), `FUNDAMENTO` (25%), `INTIME-SE` (9%)
- cluster top: `fdf5c2360cd7` (26%) `div:-|table:print-only|table:-`

### Ato_Ordinatório (n=80)
- base64: 93.8% · html: 100.0%
- chars teor (p50/p90): 911 / 1856
- títulos: `A T O O R D I N A T Ó R I O` (35%), `E X P E D I D O` (1%), `A A T O O R D I N A T Ó R I O O` (1%), `A T O O R D I N A T Ó R I O O` (1%)
- marcadores: `CERTIFICO` (24%), `Certifico` (24%), `FUNDAMENTO` (1%)
- cluster top: `fdf5c2360cd7` (16%) `div:-|table:print-only|table:-`

### Certidão (n=80)
- base64: 95.0% · html: 100.0%
- chars teor (p50/p90): 746 / 1261
- títulos: `C E R T I D Ã O` (29%), `C E R T I D Ã O D E J U N T A D A` (8%), `A C E R T I D Ã O` (1%)
- marcadores: `CERTIFICO` (89%), `Certifico` (89%), `Relatório` (1%)
- cluster top: `fdf5c2360cd7` (35%) `div:-|table:print-only|table:-`

### Certidão_Trânsito_em_Julgado (n=80)
- base64: 92.5% · html: 100.0%
- chars teor (p50/p90): 773 / 1141
- títulos: `C E R T I D Ã O D E T R Â N S I T O E M J U` (15%), `C E R T I D Ã O D E T R Â N S I T O E M J U L G A D O` (8%), `C E R T I D Ã O` (5%), `A C E R T I D Ã O` (1%), `N C E R T I D Ã O` (1%)
- marcadores: `CERTIFICO` (96%), `Certifico` (96%), `DISPOSITIVO` (2%)
- cluster top: `f9ffd0422ac3` (35%) `div:-|table:print-only|div:-*2|table:-`

### Certidão_de_Correição (n=80)
- base64: 0.0% · html: 100.0%
- chars teor (p50/p90): 328 / 343
- marcadores: `Vistos` (100%)
- cluster top: `548a64e95824` (100%) `div:-*3|table:-`

### Certidão_de_Inspeção (n=80)
- base64: 33.8% · html: 100.0%
- chars teor (p50/p90): 540 / 792
- títulos: `C E R T I D Ã O D E I N S P E Ç Ã O` (57%), `C E R T I D Ã O` (2%), `V I S T O S` (1%)
- marcadores: `Vistos` (91%), `CERTIFICO` (2%), `Certifico` (2%)
- cluster top: `f9ffd0422ac3` (25%) `div:-|table:print-only|div:-*2|table:-`

### Certidão_de_Intimação_por_Aplicativo_Whatsapp (n=80)
- base64: 100.0% · html: 100.0%
- chars teor (p50/p90): 722 / 818
- títulos: `C E R T I D Ã O D E I N T I M A Ç Ã O P O R A P L I C A T I V O W H A T S A P P` (30%), `C E R T I D Ã O` (9%)
- marcadores: `CERTIFICO` (95%), `Certifico` (95%)
- cluster top: `fdf5c2360cd7` (32%) `div:-|table:print-only|table:-`

### Certidão_de_levantamento_de_sobrestamento (n=80)
- base64: 87.5% · html: 100.0%
- chars teor (p50/p90): 671 / 879
- títulos: `C E R T I D Ã O` (34%)
- marcadores: `CERTIFICO` (56%), `Certifico` (56%), `Vistos` (1%), `INTIME-SE` (1%), `Intime-se` (1%)
- cluster top: `f9ffd0422ac3` (42%) `div:-|table:print-only|div:-*2|table:-`

### Certidão_de_movimentação_processual_-_Sobrestamento (n=80)
- base64: 91.2% · html: 100.0%
- chars teor (p50/p90): 704 / 881
- títulos: `C E R T I D Ã O` (32%)
- marcadores: `CERTIFICO` (79%), `Certifico` (79%)
- cluster top: `f9ffd0422ac3` (44%) `div:-|table:print-only|div:-*2|table:-`

### Certidão_de_transmissão_de_ofício_requisitório (n=80)
- base64: 75.0% · html: 100.0%
- chars teor (p50/p90): 706 / 794
- títulos: `C E R T I D Ã O D E T R A N S M I S S Ã O D E O F Í C I O R E Q U I S I T Ó R I O` (100%)
- marcadores: `CERTIFICO` (100%), `Certifico` (100%)
- cluster top: `9e7ad0a0655a` (100%) `div:-*3|p:bold-smaller*8|p:-*13|table:-`

### Decisão (n=80)
- base64: 81.2% · html: 100.0%
- chars teor (p50/p90): 1933 / 6874
- títulos: `D E C I S Ã O` (21%), `D E S P A C H O` (1%), `A D E C I S Ã O` (1%)
- marcadores: `INTIME-SE` (35%), `Intime-se` (35%), `Vistos` (31%), `Cumpra-se` (31%), `Int.` (29%), `Defiro` (16%), `FUNDAMENTO` (15%), `DECIDO` (14%)
- cluster top: `fdf5c2360cd7` (59%) `div:-|table:print-only|table:-`

### Decisão_Extintiva (n=80)
- base64: 100.0% · html: 100.0%
- chars teor (p50/p90): 4308 / 4411
- marcadores: `Vistos` (100%), `DECIDO` (100%), `Decido` (100%), `Relatório` (100%), `DISPOSITIVO` (100%)
- cluster top: `f9ffd0422ac3` (98%) `div:-|table:print-only|div:-*2|table:-`

### Decisão_Extintiva_em_Recurso_Inominado (n=80)
- base64: 100.0% · html: 100.0%
- chars teor (p50/p90): 10648 / 10755
- marcadores: `DISPOSITIVO` (99%)
- cluster top: `f9ffd0422ac3` (91%) `div:-|table:print-only|div:-*2|table:-`

### Decisão_Monocrática_Terminativa_Com_Resolução_de_Mérito (n=80)
- base64: 100.0% · html: 100.0%
- chars teor (p50/p90): 10584 / 31991
- títulos: `B T G S` (1%)
- marcadores: `Relatório` (68%), `FUNDAMENTO` (57%), `Vistos` (57%), `DISPOSITIVO` (55%), `DECIDO` (44%), `Decido` (44%), `Publique-se` (19%), `INTIME-SE` (12%)
- cluster top: `fdf5c2360cd7` (99%) `div:-|table:print-only|table:-`

### Decisão_Monocrática_Terminativa_Sem_Resolução_de_Mérito (n=80)
- base64: 100.0% · html: 100.0%
- chars teor (p50/p90): 6082 / 18487
- títulos: `D E C I D O` (4%)
- marcadores: `Relatório` (60%), `FUNDAMENTO` (57%), `Vistos` (55%), `DECIDO` (45%), `Decido` (45%), `DISPOSITIVO` (45%), `Publique-se` (20%), `Int.` (10%)
- cluster top: `fdf5c2360cd7` (99%) `div:-|table:print-only|table:-`

### Despacho (n=80)
- base64: 93.8% · html: 100.0%
- chars teor (p50/p90): 1067 / 2881
- títulos: `D E S P A C H O` (29%), `D E S P A C H O A` (1%)
- marcadores: `INTIME-SE` (41%), `Intime-se` (41%), `Int.` (30%), `Cumpra-se` (25%), `Vistos` (18%), `Defiro` (8%), `DECIDO` (6%), `Decido` (6%)
- cluster top: `fdf5c2360cd7` (51%) `div:-|table:print-only|table:-`

### Despacho_de_Inspeção (n=80)
- base64: 61.3% · html: 100.0%
- chars teor (p50/p90): 562 / 719
- títulos: `D E S P A C H O D E I N S P E Ç Ã O` (60%), `D E S P A C H O` (1%)
- marcadores: `Vistos` (100%), `Cumpra-se` (1%)
- cluster top: `2d96e47659aa` (42%) `div:-*3|p:bold-smaller*10|p:-*7|table:-`

### Despacho_de_Prevenção (n=80)
- base64: 93.8% · html: 100.0%
- chars teor (p50/p90): 1136 / 1789
- títulos: `D E S P A C H O D E P R E V E N Ç Ã O` (55%), `D E S P A C H O` (4%)
- marcadores: `INTIME-SE` (44%), `Intime-se` (44%), `FUNDAMENTO` (29%), `Vistos` (14%), `Int.` (8%), `Defiro` (5%), `DECIDO` (5%), `Decido` (5%)
- cluster top: `fdf5c2360cd7` (29%) `div:-|table:print-only|table:-`

### Informação_de_Irregularidade (n=80)
- base64: 93.8% · html: 100.0%
- chars teor (p50/p90): 8249 / 10154
- títulos: `I N F O R M A Ç Ã O D E I R R E G U L A R I D A D E` (50%), `I N F O R M A Ç Ã O D E I R R E G U L A R I D A D E S` (1%)
- marcadores: `Relatório` (49%), `CERTIFICO` (2%), `Certifico` (2%), `INTIME-SE` (1%), `Intime-se` (1%)
- cluster top: `fdf5c2360cd7` (39%) `div:-|table:print-only|table:-`

### Intimação_de_Pauta (n=80)
- base64: 21.2% · html: 100.0%
- chars teor (p50/p90): 3103 / 3917
- títulos: `I N T I M A Ç Ã O D E P A U T A D E J U L G A M E N T O` (84%), `I N T I M A Ç Ã O D E P A U T A D E J U L G A M E N T O S` (8%), `I N T I M A` (4%)
- cluster top: `e8a3ff14e7e9` (10%) `p:-*9|ul:-|li:-*4|p:-*6|ul:-|li:-*3|p:-*3|ul:-|li:-|p:-*2|ul:-|li:-|p:-*2|ul:-|li:-|p:-*2|table:-`

### Sentença (n=80)
- base64: 93.8% · html: 100.0%
- chars teor (p50/p90): 7258 / 42488
- títulos: `S E N T E N Ç A` (35%), `S E N T E N Ç A H O M O L O G A T Ó R I A` (1%), `E M E N T A` (1%), `S E N T E N Ç A I` (1%)
- marcadores: `Relatório` (61%), `Publique-se` (54%), `Vistos` (46%), `DECIDO` (44%), `Decido` (44%), `FUNDAMENTO` (44%), `DISPOSITIVO` (41%), `Defiro` (31%)
- cluster top: `fdf5c2360cd7` (45%) `div:-|table:print-only|table:-`

### Sentença_Extintiva (n=80)
- base64: 100.0% · html: 100.0%
- chars teor (p50/p90): 6857 / 7081
- marcadores: `DECIDO` (100%), `Decido` (100%), `Publique-se` (100%), `DISPOSITIVO` (100%), `FUNDAMENTO` (80%), `Defiro` (76%), `Vistos` (4%)
- cluster top: `fdf5c2360cd7` (82%) `div:-|table:print-only|table:-`

### Sentença_Extinção_Fiscal (n=80)
- base64: 100.0% · html: 100.0%
- chars teor (p50/p90): 1373 / 3284
- títulos: `D E C I D O` (10%), `S E N T E N Ç A` (1%)
- marcadores: `Relatório` (100%), `DECIDO` (90%), `Decido` (90%), `INTIME-SE` (90%), `Intime-se` (90%), `Publique-se` (90%), `FUNDAMENTO` (88%), `Defiro` (10%)
- cluster top: `fdf5c2360cd7` (85%) `div:-|table:print-only|table:-`

### Sentença_tipo_A (n=80)
- base64: 100.0% · html: 100.0%
- chars teor (p50/p90): 14596 / 41953
- títulos: `S E N T E N Ç A` (9%), `S E N T E N Ç A I` (1%), `A C Ó R D Ã O` (1%), `E M E N T A` (1%)
- marcadores: `Relatório` (88%), `DISPOSITIVO` (81%), `Vistos` (69%), `DECIDO` (60%), `Decido` (60%), `FUNDAMENTO` (60%), `Publique-se` (56%), `Defiro` (49%)
- cluster top: `fdf5c2360cd7` (90%) `div:-|table:print-only|table:-`

### Sentença_tipo_B (n=80)
- base64: 100.0% · html: 100.0%
- chars teor (p50/p90): 3080 / 7359
- títulos: `S E N T E N Ç A` (4%), `S E N T E N Ç A I` (1%)
- marcadores: `Publique-se` (80%), `Relatório` (56%), `Vistos` (28%), `FUNDAMENTO` (26%), `DECIDO` (22%), `Decido` (22%), `DISPOSITIVO` (19%), `INTIME-SE` (12%)
- cluster top: `fdf5c2360cd7` (88%) `div:-|table:print-only|table:-`

### Sentença_tipo_C (n=80)
- base64: 100.0% · html: 100.0%
- chars teor (p50/p90): 2675 / 6520
- marcadores: `Publique-se` (66%), `Relatório` (64%), `DECIDO` (59%), `Decido` (59%), `FUNDAMENTO` (50%), `INTIME-SE` (26%), `Intime-se` (26%), `DISPOSITIVO` (19%)
- cluster top: `fdf5c2360cd7` (100%) `div:-|table:print-only|table:-`

### Sentença_tipo_M (n=80)
- base64: 100.0% · html: 100.0%
- chars teor (p50/p90): 3456 / 9697
- títulos: `E M E N T A` (1%)
- marcadores: `DECIDO` (66%), `Decido` (66%), `Relatório` (66%), `FUNDAMENTO` (61%), `Publique-se` (48%), `Vistos` (34%), `DISPOSITIVO` (30%), `INTIME-SE` (11%)
- cluster top: `fdf5c2360cd7` (100%) `div:-|table:print-only|table:-`

### Termo_de_audiência (n=80)
- base64: 77.5% · html: 100.0%
- chars teor (p50/p90): 2189 / 4889
- títulos: `T E R M O D E A U D I Ê N C I A` (48%), `S E N T E N Ç A I` (1%)
- marcadores: `Defiro` (11%), `DISPOSITIVO` (5%), `INTIME-SE` (5%), `Intime-se` (5%), `Vistos` (4%), `FUNDAMENTO` (4%), `CERTIFICO` (4%), `Certifico` (4%)
- cluster top: `fdf5c2360cd7` (22%) `div:-|table:print-only|table:-`

### Decisão_Terminativa (n=59)
- base64: 83.0% · html: 100.0%
- chars teor (p50/p90): 2174 / 7353
- títulos: `D E C I S Ã O` (59%), `D E C I S Ã O O` (8%), `A D E C I S Ã O` (2%)
- marcadores: `Cumpra-se` (49%), `DECIDO` (37%), `Decido` (37%), `Vistos` (36%), `FUNDAMENTO` (36%), `INTIME-SE` (24%), `Intime-se` (24%), `Relatório` (22%)
- cluster top: `fdf5c2360cd7` (20%) `div:-|table:print-only|table:-`

### Certidão_de_retificação_de_movimentação_processual (n=49)
- base64: 100.0% · html: 100.0%
- chars teor (p50/p90): 805 / 1077
- marcadores: `CERTIFICO` (65%), `Certifico` (65%)
- cluster top: `fdf5c2360cd7` (63%) `div:-|table:print-only|table:-`

### Juízo_de_Admissibilidade_de_Recurso_Extraordinário (n=34)
- base64: 94.1% · html: 100.0%
- chars teor (p50/p90): 5156 / 6590
- títulos: `D E C I D O` (6%)
- marcadores: `Vistos` (100%), `DECIDO` (76%), `Decido` (76%), `DISPOSITIVO` (68%), `FUNDAMENTO` (59%), `Relatório` (56%), `Cumpra-se` (6%), `Int.` (6%)
- cluster top: `fdf5c2360cd7` (85%) `div:-|table:print-only|table:-`

### Certidão_de_Intimação (n=27)
- base64: 70.4% · html: 100.0%
- chars teor (p50/p90): 788 / 1036
- marcadores: `CERTIFICO` (100%), `Certifico` (100%)
- cluster top: `fdf5c2360cd7` (41%) `div:-|table:print-only|table:-`

### Certidão_de_Decurso_de_Prazo (n=9)
- base64: 33.3% · html: 100.0%
- chars teor (p50/p90): 589 / 763
- títulos: `C E R T I D Ã O D E D E C U R S O` (56%), `C E R T I D Ã O D E D E C U R S O D E P R A Z O` (44%)
- marcadores: `CERTIFICO` (100%), `Certifico` (100%)
- cluster top: `327bd9780596` (44%) `div:-*3|p:bold-smaller*8|p:-|p:bold-smaller|p:-*9|table:-`

### Despacho_de_mero_expediente (n=9)
- base64: 22.2% · html: 100.0%
- chars teor (p50/p90): 1023 / 1257
- títulos: `D E S P A C H O` (22%), `D E S P A C H O D E I N S P E Ç Ã O` (11%)
- marcadores: `Cumpra-se` (33%), `Vistos` (22%), `INTIME-SE` (22%), `Intime-se` (22%)
- cluster top: `9d19ecc34c91` (67%) `div:-*2|table:-*2|p:-|table:-|p:-|div:-*2|table:-`

### Termo_de_penhora (n=9)
- base64: 100.0% · html: 100.0%
- chars teor (p50/p90): 1691 / 1795
- marcadores: `CERTIFICO` (11%), `Certifico` (11%)
- cluster top: `fdf5c2360cd7` (78%) `div:-|table:print-only|table:-`

### Certidão_de_Autoinspeção (n=7)
- base64: 71.4% · html: 100.0%
- chars teor (p50/p90): 524 / 551
- títulos: `C E R T I D Ã O D E I N S P E Ç Ã O` (29%)
- marcadores: `Vistos` (71%), `CERTIFICO` (29%), `Certifico` (29%)
- cluster top: `753861137904` (43%) `div:-*3|p:bold-smaller*7|p:-*9|table:-`

### Certidão_de_Baixa_em_Diligência_Conciliação (n=5)
- base64: 100.0% · html: 100.0%
- chars teor (p50/p90): 577 / 645
- títulos: `C E R T I D Ã O` (100%)
- marcadores: `CERTIFICO` (100%), `Certifico` (100%)
- cluster top: `fc6d8e148203` (100%) `div:-*5|p:bold-smaller*2|p:-*3|div:-|p:-*12|table:-`

### Decisão_de_Admissibilidade_do_Recurso (n=5)
- base64: 100.0% · html: 100.0%
- chars teor (p50/p90): 2779 / 8623
- títulos: `D E C I S Ã O` (100%)
- marcadores: `Vistos` (100%), `DECIDO` (100%), `Decido` (100%), `Cumpra-se` (100%), `FUNDAMENTO` (100%), `DISPOSITIVO` (80%), `Relatório` (20%)
- cluster top: `d235f4a26e1f` (80%) `p:-*3|div:-|p:-*36|table:-`

### Interlocutória (n=5)
- base64: 0.0% · html: 100.0%
- chars teor (p50/p90): 2398 / 13641
- títulos: `D E C I D O` (20%)
- marcadores: `Vistos` (40%), `Int.` (40%), `DECIDO` (20%), `Decido` (20%), `DISPOSITIVO` (20%), `FUNDAMENTO` (20%)
- cluster top: `9d19ecc34c91` (80%) `div:-*2|table:-*2|p:-|table:-|p:-|div:-*2|table:-`

### Certidão_de_Traslado (n=4)
- base64: 100.0% · html: 100.0%
- chars teor (p50/p90): 820 / 965
- marcadores: `CERTIFICO` (100%), `Certifico` (100%)
- cluster top: `fdf5c2360cd7` (100%) `div:-|table:print-only|table:-`

### Juízo_de_Admissibilidade_de_Recurso_Especial (n=1)
- base64: 0.0% · html: 100.0%
- chars teor (p50/p90): 4354 / 4354
- títulos: `D E C I D O` (100%)
- marcadores: `Int.` (100%), `DISPOSITIVO` (100%)
- cluster top: `7bfa30711bea` (100%) `div:-*2|table:-*2|p:-|table:-*6|p:-|div:-*2|table:-`

## Uso sugerido
- `selector` / `classe` → estratégia `bs4_main_content` na extração
- `marcador` / `assinatura` → `detectar_blocos_estrutura` na segmentação
- `titulo` → inventário / rótulo fraco auxiliar
