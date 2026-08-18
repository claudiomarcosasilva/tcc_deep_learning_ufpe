# Profiling estrutural — HTML PJe

## Meta
- **raiz**: `/srv/cursor/trabalho_tcc_deep/amostra_dataset`
- **saida**: `/srv/cursor/trabalho_tcc_deep/corpus_processado/relatorios/mini_smoke`
- **modo**: `sample`
- **layout**: `subpastas`
- **recursivo**: `True`
- **tipos**: `['Acórdão', 'Admissibilidade_do_Pedido_de_Uniformização', 'Ato_Ordinatório', 'Certidão', 'Certidão_Trânsito_em_Julgado', 'Certidão_de_Autoinspeção', 'Certidão_de_Baixa_em_Diligência_Conciliação', 'Certidão_de_Correição', 'Certidão_de_Decurso_de_Prazo', 'Certidão_de_Inspeção', 'Certidão_de_Intimação', 'Certidão_de_Intimação_por_Aplicativo_Whatsapp', 'Certidão_de_Traslado', 'Certidão_de_levantamento_de_sobrestamento', 'Certidão_de_movimentação_processual_-_Sobrestamento', 'Certidão_de_retificação_de_movimentação_processual', 'Certidão_de_transmissão_de_ofício_requisitório', 'Decisão', 'Decisão_Extintiva', 'Decisão_Extintiva_em_Recurso_Inominado', 'Decisão_Monocrática_Terminativa_Com_Resolução_de_Mérito', 'Decisão_Monocrática_Terminativa_Sem_Resolução_de_Mérito', 'Decisão_Terminativa', 'Decisão_de_Admissibilidade_do_Recurso', 'Despacho', 'Despacho_de_Inspeção', 'Despacho_de_Prevenção', 'Despacho_de_mero_expediente', 'Informação_de_Irregularidade', 'Interlocutória', 'Intimação_de_Pauta', 'Juízo_de_Admissibilidade_de_Recurso_Especial', 'Juízo_de_Admissibilidade_de_Recurso_Extraordinário', 'Sentença', 'Sentença_Extintiva', 'Sentença_Extinção_Fiscal', 'Sentença_tipo_A', 'Sentença_tipo_B', 'Sentença_tipo_C', 'Sentença_tipo_M', 'Termo_de_audiência', 'Termo_de_penhora']`
- **n_tipos**: `42`
- **n_por_tipo**: `2`
- **seed**: `42`
- **workers**: `2`
- **checkpoint**: `/srv/cursor/trabalho_tcc_deep/corpus_processado/relatorios/mini_smoke/fingerprints_mini.jsonl`
- **n_paths_selecionados**: `83`
- **contagens_index**: `{'Certidão': 12914, 'Ato_Ordinatório': 1376, 'Despacho': 603, 'Decisão': 565, 'Sentença': 320, 'Sentença_tipo_A': 300, 'Despacho_de_Prevenção': 257, 'Sentença_tipo_B': 257, 'Sentença_tipo_C': 254, 'Sentença_tipo_M': 239, 'Acórdão': 233, 'Decisão_Monocrática_Terminativa_Com_Resolução_de_Mérito': 231, 'Certidão_Trânsito_em_Julgado': 227, 'Despacho_de_Inspeção': 225, 'Termo_de_audiência': 224, 'Certidão_de_Intimação_por_Aplicativo_Whatsapp': 223, 'Admissibilidade_do_Pedido_de_Uniformização': 221, 'Certidão_de_Correição': 221, 'Certidão_de_levantamento_de_sobrestamento': 221, 'Certidão_de_Inspeção': 220, 'Certidão_de_movimentação_processual_-_Sobrestamento': 220, 'Informação_de_Irregularidade': 220, 'Intimação_de_Pauta': 220, 'Sentença_Extintiva': 220, 'Decisão_Extintiva_em_Recurso_Inominado': 209, 'Certidão_de_transmissão_de_ofício_requisitório': 201, 'Decisão_Monocrática_Terminativa_Sem_Resolução_de_Mérito': 93, 'Decisão_Extintiva': 92, 'Sentença_Extinção_Fiscal': 90, 'Decisão_Terminativa': 59, 'Certidão_de_retificação_de_movimentação_processual': 49, 'Juízo_de_Admissibilidade_de_Recurso_Extraordinário': 34, 'Certidão_de_Intimação': 27, 'Certidão_de_Decurso_de_Prazo': 9, 'Despacho_de_mero_expediente': 9, 'Termo_de_penhora': 9, 'Certidão_de_Autoinspeção': 7, 'Certidão_de_Baixa_em_Diligência_Conciliação': 5, 'Decisão_de_Admissibilidade_do_Recurso': 5, 'Interlocutória': 5, 'Certidão_de_Traslado': 4, 'Juízo_de_Admissibilidade_de_Recurso_Especial': 1}`
- **elapsed_s**: `1.03`
- **timestamp_utc**: `20260811T040710Z`

## Visão geral
- Fingerprints: **83**
- Erros: **0**

### Seletor de teor (global)
- `div.folha`: 83 (100.0%)

**Seletor recomendado para extração:** `div.folha` (suporte 100.0%)

## Padrões descobertos
| tipo | kind | evidencia | suporte | espec. | uso |
|---|---|---|---:|---:|---|
| * | selector | `div.folha` | 1.00 | 1.00 | extracao |
| Certidão_de_Baixa_em_Diligência_Conciliação | titulo | `C E R T I D Ã O` | 1.00 | 1.00 | inventario |
| Certidão_de_transmissão_de_ofício_requisitório | titulo | `C E R T I D Ã O D E T R A N S M I S S Ã O D E O F Í C I O R E Q U I S I T Ó R...` | 1.00 | 1.00 | inventario |
| Decisão_Extintiva | classe | `bd-def-pcr` | 1.00 | 1.00 | extracao |
| Despacho_de_Inspeção | titulo | `D E S P A C H O D E I N S P E Ç Ã O` | 1.00 | 1.00 | inventario |
| Intimação_de_Pauta | titulo | `I N T I M A Ç Ã O D E P A U T A D E J U L G A M E N T O` | 1.00 | 1.00 | inventario |
| Intimação_de_Pauta | classe | `NormalTextRun` | 1.00 | 1.00 | extracao |
| Intimação_de_Pauta | classe | `TextRun` | 1.00 | 1.00 | extracao |
| Intimação_de_Pauta | classe | `EOP` | 1.00 | 1.00 | extracao |
| Intimação_de_Pauta | classe | `Underlined` | 1.00 | 1.00 | extracao |
| Intimação_de_Pauta | classe | `Hyperlink` | 1.00 | 1.00 | extracao |
| Sentença | titulo | `S E N T E N Ç A` | 1.00 | 1.00 | inventario |
| Decisão_Terminativa | marcador | `Homologo` | 0.50 | 1.00 | segmentacao |
| Decisão | marcador | `Defiro` | 1.00 | 0.50 | segmentacao |
| Decisão_de_Admissibilidade_do_Recurso | marcador | `Cumpra-se` | 1.00 | 0.50 | segmentacao |
| Juízo_de_Admissibilidade_de_Recurso_Especial | marcador | `Int.` | 1.00 | 0.50 | segmentacao |
| Sentença_Extinção_Fiscal | marcador | `INTIME-SE` | 1.00 | 0.50 | segmentacao |
| Sentença_Extinção_Fiscal | marcador | `Intime-se` | 1.00 | 0.50 | segmentacao |
| Decisão | marcador | `Indefiro` | 0.50 | 0.50 | segmentacao |
| Decisão_Monocrática_Terminativa_Sem_Resolução_de_Mérito | marcador | `Indefiro` | 0.50 | 0.50 | segmentacao |
| Acórdão | marcador | `Vistos` | 1.00 | 0.00 | segmentacao |
| Acórdão | marcador | `Relatório` | 1.00 | 0.00 | segmentacao |
| Acórdão | marcador | `DISPOSITIVO` | 1.00 | 0.00 | segmentacao |
| Admissibilidade_do_Pedido_de_Uniformização | marcador | `Vistos` | 1.00 | 0.00 | segmentacao |
| Admissibilidade_do_Pedido_de_Uniformização | marcador | `DECIDO` | 1.00 | 0.00 | segmentacao |
| Admissibilidade_do_Pedido_de_Uniformização | marcador | `Decido` | 1.00 | 0.00 | segmentacao |
| Certidão | marcador | `CERTIFICO` | 1.00 | 0.00 | segmentacao |
| Certidão | marcador | `Certifico` | 1.00 | 0.00 | segmentacao |
| Certidão_Trânsito_em_Julgado | marcador | `CERTIFICO` | 1.00 | 0.00 | segmentacao |
| Certidão_Trânsito_em_Julgado | marcador | `Certifico` | 1.00 | 0.00 | segmentacao |
| Certidão_de_Baixa_em_Diligência_Conciliação | marcador | `CERTIFICO` | 1.00 | 0.00 | segmentacao |
| Certidão_de_Baixa_em_Diligência_Conciliação | marcador | `Certifico` | 1.00 | 0.00 | segmentacao |
| Certidão_de_Baixa_em_Diligência_Conciliação | assinatura | `fc6d8e148203 :: div:-*5\|p:bold-smaller*2\|p:-*3\|div:-\|p:-*12\|table:-` | 1.00 | 0.00 | segmentacao |
| Certidão_de_Correição | marcador | `Vistos` | 1.00 | 0.00 | segmentacao |
| Certidão_de_Correição | assinatura | `548a64e95824 :: div:-*3\|table:-` | 1.00 | 0.00 | segmentacao |
| Certidão_de_Decurso_de_Prazo | marcador | `CERTIFICO` | 1.00 | 0.00 | segmentacao |
| Certidão_de_Decurso_de_Prazo | marcador | `Certifico` | 1.00 | 0.00 | segmentacao |
| Certidão_de_Inspeção | marcador | `Vistos` | 1.00 | 0.00 | segmentacao |
| Certidão_de_Intimação | marcador | `CERTIFICO` | 1.00 | 0.00 | segmentacao |
| Certidão_de_Intimação | marcador | `Certifico` | 1.00 | 0.00 | segmentacao |
| Certidão_de_Intimação_por_Aplicativo_Whatsapp | marcador | `CERTIFICO` | 1.00 | 0.00 | segmentacao |
| Certidão_de_Intimação_por_Aplicativo_Whatsapp | marcador | `Certifico` | 1.00 | 0.00 | segmentacao |
| Certidão_de_Intimação_por_Aplicativo_Whatsapp | assinatura | `fdf5c2360cd7 :: div:-\|table:print-only\|table:-` | 1.00 | 0.00 | segmentacao |
| Certidão_de_Traslado | marcador | `CERTIFICO` | 1.00 | 0.00 | segmentacao |
| Certidão_de_Traslado | marcador | `Certifico` | 1.00 | 0.00 | segmentacao |
| Certidão_de_Traslado | assinatura | `fdf5c2360cd7 :: div:-\|table:print-only\|table:-` | 1.00 | 0.00 | segmentacao |
| Certidão_de_levantamento_de_sobrestamento | assinatura | `f9ffd0422ac3 :: div:-\|table:print-only\|div:-*2\|table:-` | 1.00 | 0.00 | segmentacao |
| Certidão_de_movimentação_processual_-_Sobrestamento | marcador | `CERTIFICO` | 1.00 | 0.00 | segmentacao |
| Certidão_de_movimentação_processual_-_Sobrestamento | marcador | `Certifico` | 1.00 | 0.00 | segmentacao |
| Certidão_de_movimentação_processual_-_Sobrestamento | assinatura | `f9ffd0422ac3 :: div:-\|table:print-only\|div:-*2\|table:-` | 1.00 | 0.00 | segmentacao |
| Certidão_de_transmissão_de_ofício_requisitório | marcador | `CERTIFICO` | 1.00 | 0.00 | segmentacao |
| Certidão_de_transmissão_de_ofício_requisitório | marcador | `Certifico` | 1.00 | 0.00 | segmentacao |
| Certidão_de_transmissão_de_ofício_requisitório | assinatura | `9e7ad0a0655a :: div:-*3\|p:bold-smaller*8\|p:-*13\|table:-` | 1.00 | 0.00 | segmentacao |
| Decisão_Extintiva | marcador | `Vistos` | 1.00 | 0.00 | segmentacao |
| Decisão_Extintiva | marcador | `DECIDO` | 1.00 | 0.00 | segmentacao |
| Decisão_Extintiva | marcador | `Decido` | 1.00 | 0.00 | segmentacao |
| Decisão_Extintiva | marcador | `Relatório` | 1.00 | 0.00 | segmentacao |
| Decisão_Extintiva | marcador | `DISPOSITIVO` | 1.00 | 0.00 | segmentacao |
| Decisão_Extintiva | assinatura | `f9ffd0422ac3 :: div:-\|table:print-only\|div:-*2\|table:-` | 1.00 | 0.00 | segmentacao |
| Decisão_Extintiva_em_Recurso_Inominado | marcador | `DISPOSITIVO` | 1.00 | 0.00 | segmentacao |
| Decisão_Extintiva_em_Recurso_Inominado | assinatura | `f9ffd0422ac3 :: div:-\|table:print-only\|div:-*2\|table:-` | 1.00 | 0.00 | segmentacao |
| Decisão_Monocrática_Terminativa_Com_Resolução_de_Mérito | marcador | `Relatório` | 1.00 | 0.00 | segmentacao |
| Decisão_Monocrática_Terminativa_Com_Resolução_de_Mérito | assinatura | `fdf5c2360cd7 :: div:-\|table:print-only\|table:-` | 1.00 | 0.00 | segmentacao |
| Decisão_Monocrática_Terminativa_Sem_Resolução_de_Mérito | marcador | `Vistos` | 1.00 | 0.00 | segmentacao |
| Decisão_Monocrática_Terminativa_Sem_Resolução_de_Mérito | marcador | `Relatório` | 1.00 | 0.00 | segmentacao |
| Decisão_Monocrática_Terminativa_Sem_Resolução_de_Mérito | marcador | `DISPOSITIVO` | 1.00 | 0.00 | segmentacao |
| Decisão_Monocrática_Terminativa_Sem_Resolução_de_Mérito | assinatura | `fdf5c2360cd7 :: div:-\|table:print-only\|table:-` | 1.00 | 0.00 | segmentacao |
| Decisão_de_Admissibilidade_do_Recurso | marcador | `Vistos` | 1.00 | 0.00 | segmentacao |
| Decisão_de_Admissibilidade_do_Recurso | marcador | `DECIDO` | 1.00 | 0.00 | segmentacao |
| Decisão_de_Admissibilidade_do_Recurso | marcador | `Decido` | 1.00 | 0.00 | segmentacao |
| Decisão_de_Admissibilidade_do_Recurso | marcador | `FUNDAMENTO` | 1.00 | 0.00 | segmentacao |
| Decisão_de_Admissibilidade_do_Recurso | marcador | `DISPOSITIVO` | 1.00 | 0.00 | segmentacao |
| Decisão_de_Admissibilidade_do_Recurso | assinatura | `d235f4a26e1f :: p:-*3\|div:-\|p:-*36\|table:-` | 1.00 | 0.00 | segmentacao |
| Despacho_de_Inspeção | marcador | `Vistos` | 1.00 | 0.00 | segmentacao |
| Interlocutória | assinatura | `9d19ecc34c91 :: div:-*2\|table:-*2\|p:-\|table:-\|p:-\|div:-*2\|table:-` | 1.00 | 0.00 | segmentacao |
| Juízo_de_Admissibilidade_de_Recurso_Especial | marcador | `DISPOSITIVO` | 1.00 | 0.00 | segmentacao |
| Juízo_de_Admissibilidade_de_Recurso_Especial | assinatura | `7bfa30711bea :: div:-*2\|table:-*2\|p:-\|table:-*6\|p:-\|div:-*2\|table:-` | 1.00 | 0.00 | segmentacao |
| Juízo_de_Admissibilidade_de_Recurso_Extraordinário | marcador | `Vistos` | 1.00 | 0.00 | segmentacao |
| Juízo_de_Admissibilidade_de_Recurso_Extraordinário | marcador | `DECIDO` | 1.00 | 0.00 | segmentacao |
| Juízo_de_Admissibilidade_de_Recurso_Extraordinário | marcador | `Decido` | 1.00 | 0.00 | segmentacao |
| Juízo_de_Admissibilidade_de_Recurso_Extraordinário | marcador | `FUNDAMENTO` | 1.00 | 0.00 | segmentacao |
| Juízo_de_Admissibilidade_de_Recurso_Extraordinário | assinatura | `fdf5c2360cd7 :: div:-\|table:print-only\|table:-` | 1.00 | 0.00 | segmentacao |
| Sentença | marcador | `Relatório` | 1.00 | 0.00 | segmentacao |
| Sentença | marcador | `FUNDAMENTO` | 1.00 | 0.00 | segmentacao |
| Sentença_Extintiva | marcador | `DECIDO` | 1.00 | 0.00 | segmentacao |
| Sentença_Extintiva | marcador | `Decido` | 1.00 | 0.00 | segmentacao |
| Sentença_Extintiva | marcador | `Publique-se` | 1.00 | 0.00 | segmentacao |
| Sentença_Extintiva | marcador | `DISPOSITIVO` | 1.00 | 0.00 | segmentacao |
| Sentença_Extinção_Fiscal | marcador | `DECIDO` | 1.00 | 0.00 | segmentacao |
| Sentença_Extinção_Fiscal | marcador | `Decido` | 1.00 | 0.00 | segmentacao |
| Sentença_Extinção_Fiscal | marcador | `Publique-se` | 1.00 | 0.00 | segmentacao |
| Sentença_Extinção_Fiscal | marcador | `Relatório` | 1.00 | 0.00 | segmentacao |
| Sentença_Extinção_Fiscal | marcador | `FUNDAMENTO` | 1.00 | 0.00 | segmentacao |
| Sentença_Extinção_Fiscal | assinatura | `fdf5c2360cd7 :: div:-\|table:print-only\|table:-` | 1.00 | 0.00 | segmentacao |
| Sentença_tipo_A | marcador | `Vistos` | 1.00 | 0.00 | segmentacao |
| Sentença_tipo_A | marcador | `DECIDO` | 1.00 | 0.00 | segmentacao |
| Sentença_tipo_A | marcador | `Decido` | 1.00 | 0.00 | segmentacao |
| Sentença_tipo_A | marcador | `Publique-se` | 1.00 | 0.00 | segmentacao |
| Sentença_tipo_A | marcador | `Relatório` | 1.00 | 0.00 | segmentacao |
| Sentença_tipo_A | assinatura | `fdf5c2360cd7 :: div:-\|table:print-only\|table:-` | 1.00 | 0.00 | segmentacao |
| Sentença_tipo_B | assinatura | `fdf5c2360cd7 :: div:-\|table:print-only\|table:-` | 1.00 | 0.00 | segmentacao |
| Sentença_tipo_C | marcador | `Publique-se` | 1.00 | 0.00 | segmentacao |
| Sentença_tipo_C | assinatura | `fdf5c2360cd7 :: div:-\|table:print-only\|table:-` | 1.00 | 0.00 | segmentacao |
| Sentença_tipo_M | marcador | `Relatório` | 1.00 | 0.00 | segmentacao |
| Sentença_tipo_M | assinatura | `fdf5c2360cd7 :: div:-\|table:print-only\|table:-` | 1.00 | 0.00 | segmentacao |
| Termo_de_penhora | assinatura | `fdf5c2360cd7 :: div:-\|table:print-only\|table:-` | 1.00 | 0.00 | segmentacao |
| Acórdão | marcador | `Defiro` | 0.50 | 0.00 | segmentacao |
| Acórdão | marcador | `FUNDAMENTO` | 0.50 | 0.00 | segmentacao |
| Acórdão | assinatura | `cbf758e70f37 :: div:-*6\|p:bold-smaller*9\|p:-*7\|div:-*2\|p:-*36` | 0.50 | 0.00 | segmentacao |
| Acórdão | assinatura | `ec5d000775bc :: div:-*6\|p:bold-smaller*9\|p:-*7\|div:-*2\|p:-*15\|div:-*16\|...` | 0.50 | 0.00 | segmentacao |
| Admissibilidade_do_Pedido_de_Uniformização | marcador | `Cumpra-se` | 0.50 | 0.00 | segmentacao |
| Admissibilidade_do_Pedido_de_Uniformização | marcador | `Relatório` | 0.50 | 0.00 | segmentacao |
| Admissibilidade_do_Pedido_de_Uniformização | marcador | `FUNDAMENTO` | 0.50 | 0.00 | segmentacao |
| Admissibilidade_do_Pedido_de_Uniformização | marcador | `DISPOSITIVO` | 0.50 | 0.00 | segmentacao |
| Admissibilidade_do_Pedido_de_Uniformização | assinatura | `4a179ebbba02 :: p:-*2\|div:-\|p:-*41\|table:-` | 0.50 | 0.00 | segmentacao |
| Admissibilidade_do_Pedido_de_Uniformização | assinatura | `30adc6ea940a :: p:-\|div:-*3\|p:-*56` | 0.50 | 0.00 | segmentacao |
| Ato_Ordinatório | marcador | `CERTIFICO` | 0.50 | 0.00 | segmentacao |
| Ato_Ordinatório | marcador | `Certifico` | 0.50 | 0.00 | segmentacao |
| Ato_Ordinatório | assinatura | `7dc617ee3479 :: div:-*2\|p:bold-smaller*7\|p:-*14\|table:-` | 0.50 | 0.00 | segmentacao |
| Ato_Ordinatório | assinatura | `45c50ffc30a7 :: div:-*3\|p:bold-smaller*8\|p:-\|p:bold-smaller\|p:-*7\|table:-` | 0.50 | 0.00 | segmentacao |
| Certidão | assinatura | `93d42f308c62 :: p:bold-smaller*19\|p:-*4\|table:-` | 0.50 | 0.00 | segmentacao |
| Certidão | assinatura | `4b077dc264da :: div:-*2\|p:bold-smaller*7\|p:-*6\|p:MsoNormal*2\|table:-` | 0.50 | 0.00 | segmentacao |
| Certidão_Trânsito_em_Julgado | assinatura | `02e8268aec10 :: div:-*5\|p:bold-smaller*9\|p:-*2\|div:-\|p:-*11\|table:-` | 0.50 | 0.00 | segmentacao |
| Certidão_Trânsito_em_Julgado | assinatura | `f9ffd0422ac3 :: div:-\|table:print-only\|div:-*2\|table:-` | 0.50 | 0.00 | segmentacao |
| Certidão_de_Autoinspeção | marcador | `Vistos` | 0.50 | 0.00 | segmentacao |
| Certidão_de_Autoinspeção | marcador | `CERTIFICO` | 0.50 | 0.00 | segmentacao |
| Certidão_de_Autoinspeção | marcador | `Certifico` | 0.50 | 0.00 | segmentacao |
| Certidão_de_Autoinspeção | assinatura | `55eebf6f4bf3 :: div:-*3\|p:bold-smaller*7\|p:-*12\|table:-` | 0.50 | 0.00 | segmentacao |
| Certidão_de_Autoinspeção | assinatura | `cee38043c0be :: div:-*3\|p:bold-smaller*7\|div:-\|p:-*5\|p:MsoNormal*2\|p:-\|...` | 0.50 | 0.00 | segmentacao |
| Certidão_de_Decurso_de_Prazo | assinatura | `327bd9780596 :: div:-*3\|p:bold-smaller*8\|p:-\|p:bold-smaller\|p:-*9\|table:-` | 0.50 | 0.00 | segmentacao |
| Certidão_de_Decurso_de_Prazo | assinatura | `57919dabf0b1 :: div:-*5\|p:bold-smaller*9\|p:-*2\|div:-\|p:-*15\|table:-` | 0.50 | 0.00 | segmentacao |
| Certidão_de_Inspeção | assinatura | `26524e5b7537 :: div:-*3\|p:bold-smaller*7\|div:-\|p:-*8\|table:-` | 0.50 | 0.00 | segmentacao |
| Certidão_de_Inspeção | assinatura | `f9ffd0422ac3 :: div:-\|table:print-only\|div:-*2\|table:-` | 0.50 | 0.00 | segmentacao |
| Certidão_de_Intimação | assinatura | `fdf5c2360cd7 :: div:-\|table:print-only\|table:-` | 0.50 | 0.00 | segmentacao |
| Certidão_de_Intimação | assinatura | `e80059451fb4 :: p:-\|p:MsoNormal*5\|p:-\|table:-` | 0.50 | 0.00 | segmentacao |
| Certidão_de_levantamento_de_sobrestamento | marcador | `CERTIFICO` | 0.50 | 0.00 | segmentacao |
| Certidão_de_levantamento_de_sobrestamento | marcador | `Certifico` | 0.50 | 0.00 | segmentacao |
| Certidão_de_retificação_de_movimentação_processual | marcador | `CERTIFICO` | 0.50 | 0.00 | segmentacao |
| Certidão_de_retificação_de_movimentação_processual | marcador | `Certifico` | 0.50 | 0.00 | segmentacao |
| Certidão_de_retificação_de_movimentação_processual | assinatura | `e3dd816b078b :: div:-*3\|p:bold-smaller*7\|div:-\|p:-*10\|table:-` | 0.50 | 0.00 | segmentacao |
| Certidão_de_retificação_de_movimentação_processual | assinatura | `fdf5c2360cd7 :: div:-\|table:print-only\|table:-` | 0.50 | 0.00 | segmentacao |
| Decisão | marcador | `DECIDO` | 0.50 | 0.00 | segmentacao |
| Decisão | marcador | `Decido` | 0.50 | 0.00 | segmentacao |
| Decisão | marcador | `Int.` | 0.50 | 0.00 | segmentacao |
| Decisão | marcador | `Cumpra-se` | 0.50 | 0.00 | segmentacao |
| Decisão | marcador | `DISPOSITIVO` | 0.50 | 0.00 | segmentacao |
| Decisão | assinatura | `fdf5c2360cd7 :: div:-\|table:print-only\|table:-` | 0.50 | 0.00 | segmentacao |
| Decisão | assinatura | `ebc181fbf86c :: div:-*2\|p:bold-smaller*11\|p:-*19\|div:-\|table:-` | 0.50 | 0.00 | segmentacao |
| Decisão_Monocrática_Terminativa_Com_Resolução_de_Mérito | marcador | `DECIDO` | 0.50 | 0.00 | segmentacao |
| Decisão_Monocrática_Terminativa_Com_Resolução_de_Mérito | marcador | `Decido` | 0.50 | 0.00 | segmentacao |
| Decisão_Monocrática_Terminativa_Com_Resolução_de_Mérito | marcador | `Vistos` | 0.50 | 0.00 | segmentacao |
| Decisão_Monocrática_Terminativa_Com_Resolução_de_Mérito | marcador | `INTIME-SE` | 0.50 | 0.00 | segmentacao |
| Decisão_Monocrática_Terminativa_Com_Resolução_de_Mérito | marcador | `Intime-se` | 0.50 | 0.00 | segmentacao |
| Decisão_Monocrática_Terminativa_Com_Resolução_de_Mérito | marcador | `Publique-se` | 0.50 | 0.00 | segmentacao |
| Decisão_Monocrática_Terminativa_Com_Resolução_de_Mérito | marcador | `FUNDAMENTO` | 0.50 | 0.00 | segmentacao |
| Decisão_Monocrática_Terminativa_Com_Resolução_de_Mérito | marcador | `DISPOSITIVO` | 0.50 | 0.00 | segmentacao |
| Decisão_Monocrática_Terminativa_Sem_Resolução_de_Mérito | marcador | `DECIDO` | 0.50 | 0.00 | segmentacao |
| Decisão_Monocrática_Terminativa_Sem_Resolução_de_Mérito | marcador | `Decido` | 0.50 | 0.00 | segmentacao |
| Decisão_Monocrática_Terminativa_Sem_Resolução_de_Mérito | marcador | `Defiro` | 0.50 | 0.00 | segmentacao |
| Decisão_Monocrática_Terminativa_Sem_Resolução_de_Mérito | marcador | `FUNDAMENTO` | 0.50 | 0.00 | segmentacao |
| Decisão_Terminativa | marcador | `DECIDO` | 0.50 | 0.00 | segmentacao |
| Decisão_Terminativa | marcador | `Decido` | 0.50 | 0.00 | segmentacao |
| Decisão_Terminativa | marcador | `Int.` | 0.50 | 0.00 | segmentacao |
| Decisão_Terminativa | marcador | `FUNDAMENTO` | 0.50 | 0.00 | segmentacao |
| Decisão_Terminativa | assinatura | `fdf5c2360cd7 :: div:-\|table:print-only\|table:-` | 0.50 | 0.00 | segmentacao |
| Decisão_Terminativa | assinatura | `88fe9e33ba8f :: div:-*3\|p:bold-smaller*8\|p:-*3\|p:MsoNormal\|p:-*4\|table:-` | 0.50 | 0.00 | segmentacao |
| Despacho | marcador | `Vistos` | 0.50 | 0.00 | segmentacao |
| Despacho | marcador | `DECIDO` | 0.50 | 0.00 | segmentacao |
| Despacho | marcador | `Decido` | 0.50 | 0.00 | segmentacao |
| Despacho | marcador | `Relatório` | 0.50 | 0.00 | segmentacao |
| Despacho | marcador | `Defiro` | 0.50 | 0.00 | segmentacao |
| Despacho | marcador | `Cumpra-se` | 0.50 | 0.00 | segmentacao |
| Despacho | assinatura | `493514d9b944 :: p:-\|div:-*3\|p:bold-smaller*8\|p:-\|p:bold-smaller\|p:-*25\|...` | 0.50 | 0.00 | segmentacao |
| Despacho | assinatura | `b5855b96afa0 :: div:-*3\|p:bold-smaller*8\|p:-*3\|p:bold-smaller\|p:-*8\|table:-` | 0.50 | 0.00 | segmentacao |
| Despacho_de_Inspeção | assinatura | `1587ee45b3cd :: div:-*3\|p:bold-smaller*10\|p:-*8\|table:-` | 0.50 | 0.00 | segmentacao |
| Despacho_de_Inspeção | assinatura | `e4d4c2b5947e :: div:-*2\|p:bold-smaller*9\|p:-*7\|table:-` | 0.50 | 0.00 | segmentacao |
| Despacho_de_Prevenção | marcador | `INTIME-SE` | 0.50 | 0.00 | segmentacao |
| Despacho_de_Prevenção | marcador | `Intime-se` | 0.50 | 0.00 | segmentacao |
| Despacho_de_Prevenção | marcador | `FUNDAMENTO` | 0.50 | 0.00 | segmentacao |
| Despacho_de_Prevenção | marcador | `Vistos` | 0.50 | 0.00 | segmentacao |
| Despacho_de_Prevenção | assinatura | `6e8f2feab7c2 :: p:-*25\|table:-` | 0.50 | 0.00 | segmentacao |
| Despacho_de_Prevenção | assinatura | `d4adb82e1e9b :: div:-*3\|p:bold-smaller*9\|p:-\|p:bold-smaller\|p:-*2\|p:MsoN...` | 0.50 | 0.00 | segmentacao |
| Despacho_de_mero_expediente | marcador | `INTIME-SE` | 0.50 | 0.00 | segmentacao |
| Despacho_de_mero_expediente | marcador | `Intime-se` | 0.50 | 0.00 | segmentacao |
| Despacho_de_mero_expediente | marcador | `Cumpra-se` | 0.50 | 0.00 | segmentacao |
| Despacho_de_mero_expediente | assinatura | `9d19ecc34c91 :: div:-*2\|table:-*2\|p:-\|table:-\|p:-\|div:-*2\|table:-` | 0.50 | 0.00 | segmentacao |
| Despacho_de_mero_expediente | assinatura | `d7797a53e4ff :: p:-*4\|p:MsoNormal*17\|p:MsoPlainText\|p:MsoNormal\|p:MsoPlai...` | 0.50 | 0.00 | segmentacao |
| Informação_de_Irregularidade | marcador | `INTIME-SE` | 0.50 | 0.00 | segmentacao |
| Informação_de_Irregularidade | marcador | `Intime-se` | 0.50 | 0.00 | segmentacao |
| Informação_de_Irregularidade | marcador | `Relatório` | 0.50 | 0.00 | segmentacao |
| Informação_de_Irregularidade | assinatura | `548a64e95824 :: div:-*3\|table:-` | 0.50 | 0.00 | segmentacao |
| Informação_de_Irregularidade | assinatura | `fdf5c2360cd7 :: div:-\|table:print-only\|table:-` | 0.50 | 0.00 | segmentacao |
| Interlocutória | marcador | `Vistos` | 0.50 | 0.00 | segmentacao |
| Interlocutória | marcador | `Int.` | 0.50 | 0.00 | segmentacao |
| Intimação_de_Pauta | assinatura | `59397f280819 :: p:-\|p:MsoNormal*21\|div:OutlineElement,Ltr\|p:Paragraph,SCXW...` | 0.50 | 0.00 | segmentacao |
| Intimação_de_Pauta | assinatura | `eb5dae14a6b4 :: p:-\|div:-*5\|p:bold-smaller*9\|p:-\|p:MsoNormal*5\|div:Outli...` | 0.50 | 0.00 | segmentacao |
| Juízo_de_Admissibilidade_de_Recurso_Extraordinário | marcador | `Relatório` | 0.50 | 0.00 | segmentacao |
| Juízo_de_Admissibilidade_de_Recurso_Extraordinário | marcador | `DISPOSITIVO` | 0.50 | 0.00 | segmentacao |
| Sentença | marcador | `Vistos` | 0.50 | 0.00 | segmentacao |
| Sentença | marcador | `DECIDO` | 0.50 | 0.00 | segmentacao |
| Sentença | marcador | `Decido` | 0.50 | 0.00 | segmentacao |
| Sentença | marcador | `INTIME-SE` | 0.50 | 0.00 | segmentacao |
| Sentença | marcador | `Intime-se` | 0.50 | 0.00 | segmentacao |
| Sentença | marcador | `Publique-se` | 0.50 | 0.00 | segmentacao |
| Sentença | marcador | `DISPOSITIVO` | 0.50 | 0.00 | segmentacao |
| Sentença | marcador | `Defiro` | 0.50 | 0.00 | segmentacao |
| Sentença | assinatura | `b2ec6f2dacaa :: div:-*3\|p:bold-smaller*11\|p:-\|p:bold-smaller\|p:-*29\|table:-` | 0.50 | 0.00 | segmentacao |
| Sentença | assinatura | `e9d4252fb1f2 :: div:-*3\|p:bold-smaller*8\|p:-*40\|table:-\|p:-*8` | 0.50 | 0.00 | segmentacao |
| Sentença_Extintiva | marcador | `FUNDAMENTO` | 0.50 | 0.00 | segmentacao |
| Sentença_Extintiva | marcador | `Defiro` | 0.50 | 0.00 | segmentacao |
| Sentença_Extintiva | assinatura | `f9ffd0422ac3 :: div:-\|table:print-only\|div:-*2\|table:-` | 0.50 | 0.00 | segmentacao |
| Sentença_Extintiva | assinatura | `fdf5c2360cd7 :: div:-\|table:print-only\|table:-` | 0.50 | 0.00 | segmentacao |
| Sentença_tipo_A | marcador | `INTIME-SE` | 0.50 | 0.00 | segmentacao |
| Sentença_tipo_A | marcador | `Intime-se` | 0.50 | 0.00 | segmentacao |
| Sentença_tipo_A | marcador | `Int.` | 0.50 | 0.00 | segmentacao |
| Sentença_tipo_A | marcador | `Defiro` | 0.50 | 0.00 | segmentacao |
| Sentença_tipo_A | marcador | `DISPOSITIVO` | 0.50 | 0.00 | segmentacao |
| Sentença_tipo_B | marcador | `Publique-se` | 0.50 | 0.00 | segmentacao |
| Sentença_tipo_B | marcador | `Vistos` | 0.50 | 0.00 | segmentacao |
| Sentença_tipo_B | marcador | `DISPOSITIVO` | 0.50 | 0.00 | segmentacao |
| Sentença_tipo_C | marcador | `INTIME-SE` | 0.50 | 0.00 | segmentacao |
| Sentença_tipo_C | marcador | `Intime-se` | 0.50 | 0.00 | segmentacao |
| Sentença_tipo_C | marcador | `DECIDO` | 0.50 | 0.00 | segmentacao |
| Sentença_tipo_C | marcador | `Decido` | 0.50 | 0.00 | segmentacao |
| Sentença_tipo_C | marcador | `Cumpra-se` | 0.50 | 0.00 | segmentacao |
| Sentença_tipo_C | marcador | `Relatório` | 0.50 | 0.00 | segmentacao |
| Sentença_tipo_M | marcador | `DECIDO` | 0.50 | 0.00 | segmentacao |
| Sentença_tipo_M | marcador | `Decido` | 0.50 | 0.00 | segmentacao |
| Sentença_tipo_M | marcador | `Publique-se` | 0.50 | 0.00 | segmentacao |
| Sentença_tipo_M | marcador | `FUNDAMENTO` | 0.50 | 0.00 | segmentacao |
| Termo_de_audiência | marcador | `Defiro` | 0.50 | 0.00 | segmentacao |
| Termo_de_audiência | assinatura | `1b324f2e16f1 :: div:-*3\|p:bold-smaller*6\|p:-*26\|p:bold-smaller\|table:-` | 0.50 | 0.00 | segmentacao |
| Termo_de_audiência | assinatura | `ef87b512daa8 :: div:-*3\|p:bold-smaller*19\|p:-\|p:bold-smaller\|p:-*6\|p:Mso...` | 0.50 | 0.00 | segmentacao |

## Por tipo
### Acórdão (n=2)
- base64: 100.0% · html: 100.0%
- chars teor (p50/p90): 7858 / 15258
- títulos: `R E L A T Ó R I O` (50%)
- marcadores: `Vistos` (100%), `Relatório` (100%), `DISPOSITIVO` (100%), `Defiro` (50%), `FUNDAMENTO` (50%)
- cluster top: `cbf758e70f37` (50%) `div:-*6|p:bold-smaller*9|p:-*7|div:-*2|p:-*36`

### Admissibilidade_do_Pedido_de_Uniformização (n=2)
- base64: 100.0% · html: 100.0%
- chars teor (p50/p90): 7256 / 16641
- títulos: `D E C I S Ã O` (100%)
- marcadores: `Vistos` (100%), `DECIDO` (100%), `Decido` (100%), `Cumpra-se` (50%), `Relatório` (50%), `FUNDAMENTO` (50%), `DISPOSITIVO` (50%)
- cluster top: `4a179ebbba02` (50%) `p:-*2|div:-|p:-*41|table:-`

### Ato_Ordinatório (n=2)
- base64: 50.0% · html: 100.0%
- chars teor (p50/p90): 610 / 680
- títulos: `A T O O R D I N A T Ó R I O` (50%)
- marcadores: `CERTIFICO` (50%), `Certifico` (50%)
- cluster top: `7dc617ee3479` (50%) `div:-*2|p:bold-smaller*7|p:-*14|table:-`

### Certidão (n=2)
- base64: 100.0% · html: 100.0%
- chars teor (p50/p90): 600 / 648
- marcadores: `CERTIFICO` (100%), `Certifico` (100%)
- cluster top: `93d42f308c62` (50%) `p:bold-smaller*19|p:-*4|table:-`

### Certidão_Trânsito_em_Julgado (n=2)
- base64: 100.0% · html: 100.0%
- chars teor (p50/p90): 747 / 853
- títulos: `C E R T I D Ã O D E T R Â N S I T O E M J U` (50%)
- marcadores: `CERTIFICO` (100%), `Certifico` (100%)
- cluster top: `02e8268aec10` (50%) `div:-*5|p:bold-smaller*9|p:-*2|div:-|p:-*11|table:-`

### Certidão_de_Autoinspeção (n=2)
- base64: 50.0% · html: 100.0%
- chars teor (p50/p90): 524 / 637
- títulos: `C E R T I D Ã O D E I N S P E Ç Ã O` (50%)
- marcadores: `Vistos` (50%), `CERTIFICO` (50%), `Certifico` (50%)
- cluster top: `55eebf6f4bf3` (50%) `div:-*3|p:bold-smaller*7|p:-*12|table:-`

### Certidão_de_Baixa_em_Diligência_Conciliação (n=2)
- base64: 100.0% · html: 100.0%
- chars teor (p50/p90): 577 / 577
- títulos: `C E R T I D Ã O` (100%)
- marcadores: `CERTIFICO` (100%), `Certifico` (100%)
- cluster top: `fc6d8e148203` (100%) `div:-*5|p:bold-smaller*2|p:-*3|div:-|p:-*12|table:-`

### Certidão_de_Correição (n=2)
- base64: 0.0% · html: 100.0%
- chars teor (p50/p90): 325 / 354
- marcadores: `Vistos` (100%)
- cluster top: `548a64e95824` (100%) `div:-*3|table:-`

### Certidão_de_Decurso_de_Prazo (n=2)
- base64: 50.0% · html: 100.0%
- chars teor (p50/p90): 560 / 694
- títulos: `C E R T I D Ã O D E D E C U R S O` (50%), `C E R T I D Ã O D E D E C U R S O D E P R A Z O` (50%)
- marcadores: `CERTIFICO` (100%), `Certifico` (100%)
- cluster top: `327bd9780596` (50%) `div:-*3|p:bold-smaller*8|p:-|p:bold-smaller|p:-*9|table:-`

### Certidão_de_Inspeção (n=2)
- base64: 50.0% · html: 100.0%
- chars teor (p50/p90): 594 / 797
- títulos: `C E R T I D Ã O D E I N S P E Ç Ã O` (50%)
- marcadores: `Vistos` (100%)
- cluster top: `26524e5b7537` (50%) `div:-*3|p:bold-smaller*7|div:-|p:-*8|table:-`

### Certidão_de_Intimação (n=2)
- base64: 50.0% · html: 100.0%
- chars teor (p50/p90): 436 / 947
- marcadores: `CERTIFICO` (100%), `Certifico` (100%)
- cluster top: `fdf5c2360cd7` (50%) `div:-|table:print-only|table:-`

### Certidão_de_Intimação_por_Aplicativo_Whatsapp (n=2)
- base64: 100.0% · html: 100.0%
- chars teor (p50/p90): 641 / 705
- marcadores: `CERTIFICO` (100%), `Certifico` (100%)
- cluster top: `fdf5c2360cd7` (100%) `div:-|table:print-only|table:-`

### Certidão_de_Traslado (n=2)
- base64: 100.0% · html: 100.0%
- chars teor (p50/p90): 727 / 744
- marcadores: `CERTIFICO` (100%), `Certifico` (100%)
- cluster top: `fdf5c2360cd7` (100%) `div:-|table:print-only|table:-`

### Certidão_de_levantamento_de_sobrestamento (n=2)
- base64: 100.0% · html: 100.0%
- chars teor (p50/p90): 821 / 979
- marcadores: `CERTIFICO` (50%), `Certifico` (50%)
- cluster top: `f9ffd0422ac3` (100%) `div:-|table:print-only|div:-*2|table:-`

### Certidão_de_movimentação_processual_-_Sobrestamento (n=2)
- base64: 100.0% · html: 100.0%
- chars teor (p50/p90): 678 / 828
- marcadores: `CERTIFICO` (100%), `Certifico` (100%)
- cluster top: `f9ffd0422ac3` (100%) `div:-|table:print-only|div:-*2|table:-`

### Certidão_de_retificação_de_movimentação_processual (n=2)
- base64: 100.0% · html: 100.0%
- chars teor (p50/p90): 614 / 867
- marcadores: `CERTIFICO` (50%), `Certifico` (50%)
- cluster top: `e3dd816b078b` (50%) `div:-*3|p:bold-smaller*7|div:-|p:-*10|table:-`

### Certidão_de_transmissão_de_ofício_requisitório (n=2)
- base64: 100.0% · html: 100.0%
- chars teor (p50/p90): 659 / 681
- títulos: `C E R T I D Ã O D E T R A N S M I S S Ã O D E O F Í C I O R E Q U I S I T Ó R I O` (100%)
- marcadores: `CERTIFICO` (100%), `Certifico` (100%)
- cluster top: `9e7ad0a0655a` (100%) `div:-*3|p:bold-smaller*8|p:-*13|table:-`

### Decisão (n=2)
- base64: 100.0% · html: 100.0%
- chars teor (p50/p90): 2454 / 2893
- marcadores: `Defiro` (100%), `DECIDO` (50%), `Decido` (50%), `Int.` (50%), `Cumpra-se` (50%), `DISPOSITIVO` (50%), `Indefiro` (50%)
- cluster top: `fdf5c2360cd7` (50%) `div:-|table:print-only|table:-`

### Decisão_Extintiva (n=2)
- base64: 100.0% · html: 100.0%
- chars teor (p50/p90): 4308 / 4353
- marcadores: `Vistos` (100%), `DECIDO` (100%), `Decido` (100%), `Relatório` (100%), `DISPOSITIVO` (100%)
- cluster top: `f9ffd0422ac3` (100%) `div:-|table:print-only|div:-*2|table:-`

### Decisão_Extintiva_em_Recurso_Inominado (n=2)
- base64: 100.0% · html: 100.0%
- chars teor (p50/p90): 10630 / 10739
- marcadores: `DISPOSITIVO` (100%)
- cluster top: `f9ffd0422ac3` (100%) `div:-|table:print-only|div:-*2|table:-`

### Decisão_Monocrática_Terminativa_Com_Resolução_de_Mérito (n=2)
- base64: 100.0% · html: 100.0%
- chars teor (p50/p90): 5244 / 28916
- títulos: `D E C I D O` (50%)
- marcadores: `Relatório` (100%), `DECIDO` (50%), `Decido` (50%), `Vistos` (50%), `INTIME-SE` (50%), `Intime-se` (50%), `Publique-se` (50%), `FUNDAMENTO` (50%)
- cluster top: `fdf5c2360cd7` (100%) `div:-|table:print-only|table:-`

### Decisão_Monocrática_Terminativa_Sem_Resolução_de_Mérito (n=2)
- base64: 100.0% · html: 100.0%
- chars teor (p50/p90): 4718 / 48939
- marcadores: `Vistos` (100%), `Relatório` (100%), `DISPOSITIVO` (100%), `DECIDO` (50%), `Decido` (50%), `Defiro` (50%), `Indefiro` (50%), `FUNDAMENTO` (50%)
- cluster top: `fdf5c2360cd7` (100%) `div:-|table:print-only|table:-`

### Decisão_Terminativa (n=2)
- base64: 100.0% · html: 100.0%
- chars teor (p50/p90): 1245 / 2142
- títulos: `D E C I S Ã O` (50%)
- marcadores: `DECIDO` (50%), `Decido` (50%), `Int.` (50%), `FUNDAMENTO` (50%), `Homologo` (50%)
- cluster top: `fdf5c2360cd7` (50%) `div:-|table:print-only|table:-`

### Decisão_de_Admissibilidade_do_Recurso (n=2)
- base64: 100.0% · html: 100.0%
- chars teor (p50/p90): 2766 / 2779
- títulos: `D E C I S Ã O` (100%)
- marcadores: `Vistos` (100%), `DECIDO` (100%), `Decido` (100%), `Cumpra-se` (100%), `FUNDAMENTO` (100%), `DISPOSITIVO` (100%)
- cluster top: `d235f4a26e1f` (100%) `p:-*3|div:-|p:-*36|table:-`

### Despacho (n=2)
- base64: 100.0% · html: 100.0%
- chars teor (p50/p90): 1169 / 2188
- títulos: `D E S P A C H O` (100%)
- marcadores: `Vistos` (50%), `DECIDO` (50%), `Decido` (50%), `Relatório` (50%), `Defiro` (50%), `Cumpra-se` (50%)
- cluster top: `493514d9b944` (50%) `p:-|div:-*3|p:bold-smaller*8|p:-|p:bold-smaller|p:-*25|table:-`

### Despacho_de_Inspeção (n=2)
- base64: 100.0% · html: 100.0%
- chars teor (p50/p90): 556 / 632
- títulos: `D E S P A C H O D E I N S P E Ç Ã O` (100%)
- marcadores: `Vistos` (100%)
- cluster top: `1587ee45b3cd` (50%) `div:-*3|p:bold-smaller*10|p:-*8|table:-`

### Despacho_de_Prevenção (n=2)
- base64: 100.0% · html: 100.0%
- chars teor (p50/p90): 676 / 1858
- títulos: `D E S P A C H O D E P R E V E N Ç Ã O` (50%)
- marcadores: `INTIME-SE` (50%), `Intime-se` (50%), `FUNDAMENTO` (50%), `Vistos` (50%)
- cluster top: `6e8f2feab7c2` (50%) `p:-*25|table:-`

### Despacho_de_mero_expediente (n=2)
- base64: 50.0% · html: 100.0%
- chars teor (p50/p90): 572 / 1131
- títulos: `D E S P A C H O` (50%)
- marcadores: `INTIME-SE` (50%), `Intime-se` (50%), `Cumpra-se` (50%)
- cluster top: `9d19ecc34c91` (50%) `div:-*2|table:-*2|p:-|table:-|p:-|div:-*2|table:-`

### Informação_de_Irregularidade (n=2)
- base64: 100.0% · html: 100.0%
- chars teor (p50/p90): 8211 / 10290
- títulos: `I N F O R M A Ç Ã O D E I R R E G U L A R I D A D E` (50%)
- marcadores: `INTIME-SE` (50%), `Intime-se` (50%), `Relatório` (50%)
- cluster top: `548a64e95824` (50%) `div:-*3|table:-`

### Interlocutória (n=2)
- base64: 0.0% · html: 100.0%
- chars teor (p50/p90): 1849 / 2398
- marcadores: `Vistos` (50%), `Int.` (50%)
- cluster top: `9d19ecc34c91` (100%) `div:-*2|table:-*2|p:-|table:-|p:-|div:-*2|table:-`

### Intimação_de_Pauta (n=2)
- base64: 50.0% · html: 100.0%
- chars teor (p50/p90): 2080 / 3146
- títulos: `I N T I M A Ç Ã O D E P A U T A D E J U L G A M E N T O` (100%)
- cluster top: `59397f280819` (50%) `p:-|p:MsoNormal*21|div:OutlineElement,Ltr|p:Paragraph,SCXW74484351|div:OutlineElement,Ltr|p:Paragrap`

### Juízo_de_Admissibilidade_de_Recurso_Extraordinário (n=2)
- base64: 100.0% · html: 100.0%
- chars teor (p50/p90): 5317 / 6590
- marcadores: `Vistos` (100%), `DECIDO` (100%), `Decido` (100%), `FUNDAMENTO` (100%), `Relatório` (50%), `DISPOSITIVO` (50%)
- cluster top: `fdf5c2360cd7` (100%) `div:-|table:print-only|table:-`

### Sentença (n=2)
- base64: 50.0% · html: 100.0%
- chars teor (p50/p90): 6758 / 16744
- títulos: `S E N T E N Ç A` (100%)
- marcadores: `Relatório` (100%), `FUNDAMENTO` (100%), `Vistos` (50%), `DECIDO` (50%), `Decido` (50%), `INTIME-SE` (50%), `Intime-se` (50%), `Publique-se` (50%)
- cluster top: `b2ec6f2dacaa` (50%) `div:-*3|p:bold-smaller*11|p:-|p:bold-smaller|p:-*29|table:-`

### Sentença_Extintiva (n=2)
- base64: 100.0% · html: 100.0%
- chars teor (p50/p90): 6710 / 6875
- marcadores: `DECIDO` (100%), `Decido` (100%), `Publique-se` (100%), `DISPOSITIVO` (100%), `FUNDAMENTO` (50%), `Defiro` (50%)
- cluster top: `f9ffd0422ac3` (50%) `div:-|table:print-only|div:-*2|table:-`

### Sentença_Extinção_Fiscal (n=2)
- base64: 100.0% · html: 100.0%
- chars teor (p50/p90): 1356 / 1360
- marcadores: `DECIDO` (100%), `Decido` (100%), `INTIME-SE` (100%), `Intime-se` (100%), `Publique-se` (100%), `Relatório` (100%), `FUNDAMENTO` (100%)
- cluster top: `fdf5c2360cd7` (100%) `div:-|table:print-only|table:-`

### Sentença_tipo_A (n=2)
- base64: 100.0% · html: 100.0%
- chars teor (p50/p90): 6434 / 11327
- marcadores: `Vistos` (100%), `DECIDO` (100%), `Decido` (100%), `Publique-se` (100%), `Relatório` (100%), `INTIME-SE` (50%), `Intime-se` (50%), `Int.` (50%)
- cluster top: `fdf5c2360cd7` (100%) `div:-|table:print-only|table:-`

### Sentença_tipo_B (n=2)
- base64: 100.0% · html: 100.0%
- chars teor (p50/p90): 1077 / 1115
- marcadores: `Publique-se` (50%), `Vistos` (50%), `DISPOSITIVO` (50%)
- cluster top: `fdf5c2360cd7` (100%) `div:-|table:print-only|table:-`

### Sentença_tipo_C (n=2)
- base64: 100.0% · html: 100.0%
- chars teor (p50/p90): 1177 / 3492
- marcadores: `Publique-se` (100%), `INTIME-SE` (50%), `Intime-se` (50%), `DECIDO` (50%), `Decido` (50%), `Cumpra-se` (50%), `Relatório` (50%)
- cluster top: `fdf5c2360cd7` (100%) `div:-|table:print-only|table:-`

### Sentença_tipo_M (n=2)
- base64: 100.0% · html: 100.0%
- chars teor (p50/p90): 3775 / 5227
- marcadores: `Relatório` (100%), `DECIDO` (50%), `Decido` (50%), `Publique-se` (50%), `FUNDAMENTO` (50%)
- cluster top: `fdf5c2360cd7` (100%) `div:-|table:print-only|table:-`

### Termo_de_audiência (n=2)
- base64: 100.0% · html: 100.0%
- chars teor (p50/p90): 1901 / 3059
- marcadores: `Defiro` (50%)
- cluster top: `1b324f2e16f1` (50%) `div:-*3|p:bold-smaller*6|p:-*26|p:bold-smaller|table:-`

### Termo_de_penhora (n=2)
- base64: 100.0% · html: 100.0%
- chars teor (p50/p90): 1546 / 1611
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
