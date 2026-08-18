# Profiling estrutural — HTML PJe

## Meta
- **raiz**: `/srv/cursor/trabalho_tcc_deep/amostra_dataset`
- **saida**: `/srv/cursor/trabalho_tcc_deep/corpus_processado/relatorios/mini`
- **modo**: `sample`
- **layout**: `subpastas`
- **recursivo**: `True`
- **tipos**: `['Acórdão', 'Admissibilidade_do_Pedido_de_Uniformização', 'Ato_Ordinatório', 'Certidão', 'Certidão_Trânsito_em_Julgado', 'Certidão_de_Autoinspeção', 'Certidão_de_Baixa_em_Diligência_Conciliação', 'Certidão_de_Correição', 'Certidão_de_Decurso_de_Prazo', 'Certidão_de_Inspeção', 'Certidão_de_Intimação', 'Certidão_de_Intimação_por_Aplicativo_Whatsapp', 'Certidão_de_Traslado', 'Certidão_de_levantamento_de_sobrestamento', 'Certidão_de_movimentação_processual_-_Sobrestamento', 'Certidão_de_retificação_de_movimentação_processual', 'Certidão_de_transmissão_de_ofício_requisitório', 'Decisão', 'Decisão_Extintiva', 'Decisão_Extintiva_em_Recurso_Inominado', 'Decisão_Monocrática_Terminativa_Com_Resolução_de_Mérito', 'Decisão_Monocrática_Terminativa_Sem_Resolução_de_Mérito', 'Decisão_Terminativa', 'Decisão_de_Admissibilidade_do_Recurso', 'Despacho', 'Despacho_de_Inspeção', 'Despacho_de_Prevenção', 'Despacho_de_mero_expediente', 'IDs._149551911_e_(Ato_Ordinatório', 'Informação_de_Irregularidade', 'Interlocutória', 'Intimação_de_Pauta', 'Juízo_de_Admissibilidade_de_Recurso_Especial', 'Juízo_de_Admissibilidade_de_Recurso_Extraordinário', 'Sentença', 'Sentença_Extintiva', 'Sentença_Extinção_Fiscal', 'Sentença_tipo_A', 'Sentença_tipo_B', 'Sentença_tipo_C', 'Sentença_tipo_M', 'TRANSMITIDOS_EM_17.02.25_(Certidão', 'Termo_de_audiência', 'Termo_de_penhora', '_nº_8000499-67.20_(Certidão', 'id_297489200,_id_297491703_e_id_(Certidão']`
- **n_tipos**: `46`
- **n_por_tipo**: `3`
- **seed**: `42`
- **workers**: `2`
- **checkpoint**: `/srv/cursor/trabalho_tcc_deep/corpus_processado/relatorios/mini/fingerprints_mini.jsonl`
- **n_paths_selecionados**: `128`
- **contagens_index**: `{'Certidão': 12911, 'Ato_Ordinatório': 1375, 'Despacho': 603, 'Decisão': 565, 'Sentença': 320, 'Sentença_tipo_A': 300, 'Despacho_de_Prevenção': 257, 'Sentença_tipo_B': 257, 'Sentença_tipo_C': 254, 'Sentença_tipo_M': 239, 'Acórdão': 233, 'Decisão_Monocrática_Terminativa_Com_Resolução_de_Mérito': 231, 'Certidão_Trânsito_em_Julgado': 227, 'Despacho_de_Inspeção': 225, 'Termo_de_audiência': 224, 'Certidão_de_Intimação_por_Aplicativo_Whatsapp': 223, 'Admissibilidade_do_Pedido_de_Uniformização': 221, 'Certidão_de_Correição': 221, 'Certidão_de_levantamento_de_sobrestamento': 221, 'Certidão_de_Inspeção': 220, 'Certidão_de_movimentação_processual_-_Sobrestamento': 220, 'Informação_de_Irregularidade': 220, 'Intimação_de_Pauta': 220, 'Sentença_Extintiva': 220, 'Decisão_Extintiva_em_Recurso_Inominado': 209, 'Certidão_de_transmissão_de_ofício_requisitório': 201, 'Decisão_Monocrática_Terminativa_Sem_Resolução_de_Mérito': 93, 'Decisão_Extintiva': 92, 'Sentença_Extinção_Fiscal': 90, 'Decisão_Terminativa': 59, 'Certidão_de_retificação_de_movimentação_processual': 49, 'Juízo_de_Admissibilidade_de_Recurso_Extraordinário': 34, 'Certidão_de_Intimação': 27, 'Certidão_de_Decurso_de_Prazo': 9, 'Despacho_de_mero_expediente': 9, 'Termo_de_penhora': 9, 'Certidão_de_Autoinspeção': 7, 'Certidão_de_Baixa_em_Diligência_Conciliação': 5, 'Decisão_de_Admissibilidade_do_Recurso': 5, 'Interlocutória': 5, 'Certidão_de_Traslado': 4, 'IDs._149551911_e_(Ato_Ordinatório': 1, 'Juízo_de_Admissibilidade_de_Recurso_Especial': 1, 'TRANSMITIDOS_EM_17.02.25_(Certidão': 1, '_nº_8000499-67.20_(Certidão': 1, 'id_297489200,_id_297491703_e_id_(Certidão': 1}`
- **elapsed_s**: `1.38`
- **timestamp_utc**: `20260811T040634Z`

## Visão geral
- Fingerprints: **128**
- Erros: **0**

### Seletor de teor (global)
- `div.folha`: 128 (100.0%)

**Seletor recomendado para extração:** `div.folha` (suporte 100.0%)

## Padrões descobertos
| tipo | kind | evidencia | suporte | espec. | uso |
|---|---|---|---:|---:|---|
| * | selector | `div.folha` | 1.00 | 1.00 | extracao |
| Certidão_Trânsito_em_Julgado | titulo | `C E R T I D Ã O D E T R Â N S I T O E M J U L G A D O` | 1.00 | 1.00 | inventario |
| Certidão_de_transmissão_de_ofício_requisitório | titulo | `C E R T I D Ã O D E T R A N S M I S S Ã O D E O F Í C I O R E Q U I S I T Ó R...` | 1.00 | 1.00 | inventario |
| Juízo_de_Admissibilidade_de_Recurso_Especial | titulo | `D E C I D O` | 1.00 | 1.00 | inventario |
| TRANSMITIDOS_EM_17.02.25_(Certidão | titulo | `C E R T I D Ã O D E J U N T A D A` | 1.00 | 1.00 | inventario |
| Ato_Ordinatório | titulo | `A T O O R D I N A T Ó R I O` | 0.67 | 1.00 | inventario |
| Certidão_de_Decurso_de_Prazo | titulo | `C E R T I D Ã O D E D E C U R S O D E P R A Z O` | 0.67 | 1.00 | inventario |
| Despacho_de_Inspeção | titulo | `D E S P A C H O D E I N S P E Ç Ã O` | 0.67 | 1.00 | inventario |
| Despacho_de_Prevenção | titulo | `D E S P A C H O D E P R E V E N Ç Ã O` | 0.67 | 1.00 | inventario |
| Informação_de_Irregularidade | classe | `bd-def-carta-compacta` | 0.67 | 1.00 | extracao |
| Informação_de_Irregularidade | classe | `xl66` | 0.67 | 1.00 | extracao |
| Informação_de_Irregularidade | classe | `xl74` | 0.67 | 1.00 | extracao |
| Informação_de_Irregularidade | classe | `xl65` | 0.67 | 1.00 | extracao |
| Informação_de_Irregularidade | classe | `xl67` | 0.67 | 1.00 | extracao |
| Intimação_de_Pauta | titulo | `I N T I M A Ç Ã O D E P A U T A D E J U L G A M E N T O` | 0.67 | 1.00 | inventario |
| Sentença | titulo | `S E N T E N Ç A` | 0.67 | 1.00 | inventario |
| Decisão_de_Admissibilidade_do_Recurso | marcador | `Cumpra-se` | 1.00 | 0.67 | segmentacao |
| Juízo_de_Admissibilidade_de_Recurso_Especial | marcador | `Int.` | 1.00 | 0.67 | segmentacao |
| Decisão | marcador | `Homologo` | 0.33 | 0.67 | segmentacao |
| Sentença | marcador | `Homologo` | 0.33 | 0.67 | segmentacao |
| Sentença_Extintiva | marcador | `Defiro` | 1.00 | 0.33 | segmentacao |
| Sentença_Extinção_Fiscal | marcador | `INTIME-SE` | 1.00 | 0.33 | segmentacao |
| Sentença_Extinção_Fiscal | marcador | `Intime-se` | 1.00 | 0.33 | segmentacao |
| Acórdão | marcador | `Vistos` | 1.00 | 0.00 | segmentacao |
| Acórdão | marcador | `Relatório` | 1.00 | 0.00 | segmentacao |
| Admissibilidade_do_Pedido_de_Uniformização | marcador | `Vistos` | 1.00 | 0.00 | segmentacao |
| Admissibilidade_do_Pedido_de_Uniformização | marcador | `DECIDO` | 1.00 | 0.00 | segmentacao |
| Admissibilidade_do_Pedido_de_Uniformização | marcador | `Decido` | 1.00 | 0.00 | segmentacao |
| Admissibilidade_do_Pedido_de_Uniformização | marcador | `Relatório` | 1.00 | 0.00 | segmentacao |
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
| Certidão_de_Intimação | marcador | `CERTIFICO` | 1.00 | 0.00 | segmentacao |
| Certidão_de_Intimação | marcador | `Certifico` | 1.00 | 0.00 | segmentacao |
| Certidão_de_Intimação_por_Aplicativo_Whatsapp | marcador | `CERTIFICO` | 1.00 | 0.00 | segmentacao |
| Certidão_de_Intimação_por_Aplicativo_Whatsapp | marcador | `Certifico` | 1.00 | 0.00 | segmentacao |
| Certidão_de_Traslado | marcador | `CERTIFICO` | 1.00 | 0.00 | segmentacao |
| Certidão_de_Traslado | marcador | `Certifico` | 1.00 | 0.00 | segmentacao |
| Certidão_de_Traslado | assinatura | `fdf5c2360cd7 :: div:-\|table:print-only\|table:-` | 1.00 | 0.00 | segmentacao |
| Certidão_de_movimentação_processual_-_Sobrestamento | marcador | `CERTIFICO` | 1.00 | 0.00 | segmentacao |
| Certidão_de_movimentação_processual_-_Sobrestamento | marcador | `Certifico` | 1.00 | 0.00 | segmentacao |
| Certidão_de_transmissão_de_ofício_requisitório | marcador | `CERTIFICO` | 1.00 | 0.00 | segmentacao |
| Certidão_de_transmissão_de_ofício_requisitório | marcador | `Certifico` | 1.00 | 0.00 | segmentacao |
| Certidão_de_transmissão_de_ofício_requisitório | assinatura | `9e7ad0a0655a :: div:-*3\|p:bold-smaller*8\|p:-*13\|table:-` | 1.00 | 0.00 | segmentacao |
| Decisão_Extintiva | marcador | `Vistos` | 1.00 | 0.00 | segmentacao |
| Decisão_Extintiva | marcador | `DECIDO` | 1.00 | 0.00 | segmentacao |
| Decisão_Extintiva | marcador | `Decido` | 1.00 | 0.00 | segmentacao |
| Decisão_Extintiva | marcador | `Relatório` | 1.00 | 0.00 | segmentacao |
| Decisão_Extintiva | marcador | `DISPOSITIVO` | 1.00 | 0.00 | segmentacao |
| Decisão_Extintiva_em_Recurso_Inominado | marcador | `DISPOSITIVO` | 1.00 | 0.00 | segmentacao |
| Decisão_Extintiva_em_Recurso_Inominado | assinatura | `f9ffd0422ac3 :: div:-\|table:print-only\|div:-*2\|table:-` | 1.00 | 0.00 | segmentacao |
| Decisão_Monocrática_Terminativa_Com_Resolução_de_Mérito | assinatura | `fdf5c2360cd7 :: div:-\|table:print-only\|table:-` | 1.00 | 0.00 | segmentacao |
| Decisão_Monocrática_Terminativa_Sem_Resolução_de_Mérito | marcador | `DISPOSITIVO` | 1.00 | 0.00 | segmentacao |
| Decisão_Monocrática_Terminativa_Sem_Resolução_de_Mérito | assinatura | `fdf5c2360cd7 :: div:-\|table:print-only\|table:-` | 1.00 | 0.00 | segmentacao |
| Decisão_de_Admissibilidade_do_Recurso | marcador | `Vistos` | 1.00 | 0.00 | segmentacao |
| Decisão_de_Admissibilidade_do_Recurso | marcador | `DECIDO` | 1.00 | 0.00 | segmentacao |
| Decisão_de_Admissibilidade_do_Recurso | marcador | `Decido` | 1.00 | 0.00 | segmentacao |
| Decisão_de_Admissibilidade_do_Recurso | marcador | `FUNDAMENTO` | 1.00 | 0.00 | segmentacao |
| Decisão_de_Admissibilidade_do_Recurso | marcador | `DISPOSITIVO` | 1.00 | 0.00 | segmentacao |
| Decisão_de_Admissibilidade_do_Recurso | assinatura | `d235f4a26e1f :: p:-*3\|div:-\|p:-*36\|table:-` | 1.00 | 0.00 | segmentacao |
| Despacho | assinatura | `fdf5c2360cd7 :: div:-\|table:print-only\|table:-` | 1.00 | 0.00 | segmentacao |
| Despacho_de_Inspeção | marcador | `Vistos` | 1.00 | 0.00 | segmentacao |
| Despacho_de_mero_expediente | assinatura | `9d19ecc34c91 :: div:-*2\|table:-*2\|p:-\|table:-\|p:-\|div:-*2\|table:-` | 1.00 | 0.00 | segmentacao |
| IDs._149551911_e_(Ato_Ordinatório | marcador | `CERTIFICO` | 1.00 | 0.00 | segmentacao |
| IDs._149551911_e_(Ato_Ordinatório | marcador | `Certifico` | 1.00 | 0.00 | segmentacao |
| IDs._149551911_e_(Ato_Ordinatório | assinatura | `3cb513233fc0 :: div:-*2\|p:MsoNormal\|p:-*14\|p:MsoNormal*2\|p:-*2\|p:MsoNorm...` | 1.00 | 0.00 | segmentacao |
| Interlocutória | assinatura | `9d19ecc34c91 :: div:-*2\|table:-*2\|p:-\|table:-\|p:-\|div:-*2\|table:-` | 1.00 | 0.00 | segmentacao |
| Juízo_de_Admissibilidade_de_Recurso_Especial | marcador | `DISPOSITIVO` | 1.00 | 0.00 | segmentacao |
| Juízo_de_Admissibilidade_de_Recurso_Especial | assinatura | `7bfa30711bea :: div:-*2\|table:-*2\|p:-\|table:-*6\|p:-\|div:-*2\|table:-` | 1.00 | 0.00 | segmentacao |
| Juízo_de_Admissibilidade_de_Recurso_Extraordinário | marcador | `Vistos` | 1.00 | 0.00 | segmentacao |
| Juízo_de_Admissibilidade_de_Recurso_Extraordinário | marcador | `DISPOSITIVO` | 1.00 | 0.00 | segmentacao |
| Juízo_de_Admissibilidade_de_Recurso_Extraordinário | assinatura | `fdf5c2360cd7 :: div:-\|table:print-only\|table:-` | 1.00 | 0.00 | segmentacao |
| Sentença | marcador | `FUNDAMENTO` | 1.00 | 0.00 | segmentacao |
| Sentença_Extintiva | marcador | `DECIDO` | 1.00 | 0.00 | segmentacao |
| Sentença_Extintiva | marcador | `Decido` | 1.00 | 0.00 | segmentacao |
| Sentença_Extintiva | marcador | `Publique-se` | 1.00 | 0.00 | segmentacao |
| Sentença_Extintiva | marcador | `FUNDAMENTO` | 1.00 | 0.00 | segmentacao |
| Sentença_Extintiva | marcador | `DISPOSITIVO` | 1.00 | 0.00 | segmentacao |
| Sentença_Extintiva | assinatura | `fdf5c2360cd7 :: div:-\|table:print-only\|table:-` | 1.00 | 0.00 | segmentacao |
| Sentença_Extinção_Fiscal | marcador | `DECIDO` | 1.00 | 0.00 | segmentacao |
| Sentença_Extinção_Fiscal | marcador | `Decido` | 1.00 | 0.00 | segmentacao |
| Sentença_Extinção_Fiscal | marcador | `Publique-se` | 1.00 | 0.00 | segmentacao |
| Sentença_Extinção_Fiscal | marcador | `Relatório` | 1.00 | 0.00 | segmentacao |
| Sentença_tipo_A | marcador | `Vistos` | 1.00 | 0.00 | segmentacao |
| Sentença_tipo_A | marcador | `Relatório` | 1.00 | 0.00 | segmentacao |
| Sentença_tipo_A | marcador | `FUNDAMENTO` | 1.00 | 0.00 | segmentacao |
| Sentença_tipo_A | assinatura | `fdf5c2360cd7 :: div:-\|table:print-only\|table:-` | 1.00 | 0.00 | segmentacao |
| Sentença_tipo_B | marcador | `Relatório` | 1.00 | 0.00 | segmentacao |
| Sentença_tipo_B | assinatura | `fdf5c2360cd7 :: div:-\|table:print-only\|table:-` | 1.00 | 0.00 | segmentacao |
| Sentença_tipo_C | marcador | `DECIDO` | 1.00 | 0.00 | segmentacao |
| Sentença_tipo_C | marcador | `Decido` | 1.00 | 0.00 | segmentacao |
| Sentença_tipo_C | marcador | `Publique-se` | 1.00 | 0.00 | segmentacao |
| Sentença_tipo_C | marcador | `FUNDAMENTO` | 1.00 | 0.00 | segmentacao |
| Sentença_tipo_C | assinatura | `fdf5c2360cd7 :: div:-\|table:print-only\|table:-` | 1.00 | 0.00 | segmentacao |
| Sentença_tipo_M | marcador | `DECIDO` | 1.00 | 0.00 | segmentacao |
| Sentença_tipo_M | marcador | `Decido` | 1.00 | 0.00 | segmentacao |
| Sentença_tipo_M | marcador | `Publique-se` | 1.00 | 0.00 | segmentacao |
| Sentença_tipo_M | assinatura | `fdf5c2360cd7 :: div:-\|table:print-only\|table:-` | 1.00 | 0.00 | segmentacao |
| TRANSMITIDOS_EM_17.02.25_(Certidão | assinatura | `81e68640a33f :: div:-*3\|p:bold-smaller*15\|table:-` | 1.00 | 0.00 | segmentacao |
| Termo_de_penhora | assinatura | `fdf5c2360cd7 :: div:-\|table:print-only\|table:-` | 1.00 | 0.00 | segmentacao |
| _nº_8000499-67.20_(Certidão | assinatura | `c1eeefefe11e :: p:-*3\|p:MsoNormal*15\|table:-` | 1.00 | 0.00 | segmentacao |
| id_297489200,_id_297491703_e_id_(Certidão | marcador | `CERTIFICO` | 1.00 | 0.00 | segmentacao |
| id_297489200,_id_297491703_e_id_(Certidão | marcador | `Certifico` | 1.00 | 0.00 | segmentacao |
| id_297489200,_id_297491703_e_id_(Certidão | assinatura | `d37665c9eac6 :: div:-*2\|p:bold-smaller\|p:-*4\|p:bold-smaller*8\|p:MsoNormal...` | 1.00 | 0.00 | segmentacao |
| Acórdão | marcador | `FUNDAMENTO` | 0.67 | 0.00 | segmentacao |
| Acórdão | marcador | `DISPOSITIVO` | 0.67 | 0.00 | segmentacao |
| Admissibilidade_do_Pedido_de_Uniformização | assinatura | `fdf5c2360cd7 :: div:-\|table:print-only\|table:-` | 0.67 | 0.00 | segmentacao |
| Certidão_de_Autoinspeção | marcador | `CERTIFICO` | 0.67 | 0.00 | segmentacao |
| Certidão_de_Autoinspeção | marcador | `Certifico` | 0.67 | 0.00 | segmentacao |
| Certidão_de_Decurso_de_Prazo | assinatura | `57919dabf0b1 :: div:-*5\|p:bold-smaller*9\|p:-*2\|div:-\|p:-*15\|table:-` | 0.67 | 0.00 | segmentacao |
| Certidão_de_Inspeção | marcador | `Vistos` | 0.67 | 0.00 | segmentacao |
| Certidão_de_Intimação | assinatura | `19b7f129bf57 :: div:-*6\|p:bold-smaller*7\|p:-*2\|p:MsoNormal*4\|p:-\|table:-` | 0.67 | 0.00 | segmentacao |
| Certidão_de_movimentação_processual_-_Sobrestamento | assinatura | `f9ffd0422ac3 :: div:-\|table:print-only\|div:-*2\|table:-` | 0.67 | 0.00 | segmentacao |
| Certidão_de_retificação_de_movimentação_processual | assinatura | `e3dd816b078b :: div:-*3\|p:bold-smaller*7\|div:-\|p:-*10\|table:-` | 0.67 | 0.00 | segmentacao |
| Decisão | marcador | `Vistos` | 0.67 | 0.00 | segmentacao |
| Decisão | assinatura | `fdf5c2360cd7 :: div:-\|table:print-only\|table:-` | 0.67 | 0.00 | segmentacao |
| Decisão_Extintiva | assinatura | `f9ffd0422ac3 :: div:-\|table:print-only\|div:-*2\|table:-` | 0.67 | 0.00 | segmentacao |
| Decisão_Monocrática_Terminativa_Com_Resolução_de_Mérito | marcador | `FUNDAMENTO` | 0.67 | 0.00 | segmentacao |
| Decisão_Monocrática_Terminativa_Sem_Resolução_de_Mérito | marcador | `Vistos` | 0.67 | 0.00 | segmentacao |
| Decisão_Monocrática_Terminativa_Sem_Resolução_de_Mérito | marcador | `DECIDO` | 0.67 | 0.00 | segmentacao |
| Decisão_Monocrática_Terminativa_Sem_Resolução_de_Mérito | marcador | `Decido` | 0.67 | 0.00 | segmentacao |
| Decisão_Monocrática_Terminativa_Sem_Resolução_de_Mérito | marcador | `Relatório` | 0.67 | 0.00 | segmentacao |
| Despacho | marcador | `INTIME-SE` | 0.67 | 0.00 | segmentacao |
| Despacho | marcador | `Intime-se` | 0.67 | 0.00 | segmentacao |
| Despacho_de_Inspeção | assinatura | `f9ffd0422ac3 :: div:-\|table:print-only\|div:-*2\|table:-` | 0.67 | 0.00 | segmentacao |
| Despacho_de_Prevenção | marcador | `INTIME-SE` | 0.67 | 0.00 | segmentacao |
| Despacho_de_Prevenção | marcador | `Intime-se` | 0.67 | 0.00 | segmentacao |
| Despacho_de_Prevenção | assinatura | `fdf5c2360cd7 :: div:-\|table:print-only\|table:-` | 0.67 | 0.00 | segmentacao |
| Informação_de_Irregularidade | marcador | `Relatório` | 0.67 | 0.00 | segmentacao |
| Informação_de_Irregularidade | assinatura | `fdf5c2360cd7 :: div:-\|table:print-only\|table:-` | 0.67 | 0.00 | segmentacao |
| Juízo_de_Admissibilidade_de_Recurso_Extraordinário | marcador | `Relatório` | 0.67 | 0.00 | segmentacao |
| Juízo_de_Admissibilidade_de_Recurso_Extraordinário | marcador | `DECIDO` | 0.67 | 0.00 | segmentacao |
| Juízo_de_Admissibilidade_de_Recurso_Extraordinário | marcador | `Decido` | 0.67 | 0.00 | segmentacao |
| Sentença | marcador | `Publique-se` | 0.67 | 0.00 | segmentacao |
| Sentença | marcador | `Vistos` | 0.67 | 0.00 | segmentacao |
| Sentença | marcador | `Relatório` | 0.67 | 0.00 | segmentacao |
| Sentença | marcador | `DISPOSITIVO` | 0.67 | 0.00 | segmentacao |
| Sentença_Extinção_Fiscal | marcador | `FUNDAMENTO` | 0.67 | 0.00 | segmentacao |
| Sentença_Extinção_Fiscal | assinatura | `fdf5c2360cd7 :: div:-\|table:print-only\|table:-` | 0.67 | 0.00 | segmentacao |
| Sentença_tipo_A | marcador | `DECIDO` | 0.67 | 0.00 | segmentacao |
| Sentença_tipo_A | marcador | `Decido` | 0.67 | 0.00 | segmentacao |
| Sentença_tipo_A | marcador | `Defiro` | 0.67 | 0.00 | segmentacao |
| Sentença_tipo_A | marcador | `DISPOSITIVO` | 0.67 | 0.00 | segmentacao |
| Sentença_tipo_B | marcador | `Publique-se` | 0.67 | 0.00 | segmentacao |
| Sentença_tipo_B | marcador | `DECIDO` | 0.67 | 0.00 | segmentacao |
| Sentença_tipo_B | marcador | `Decido` | 0.67 | 0.00 | segmentacao |
| Sentença_tipo_C | marcador | `Relatório` | 0.67 | 0.00 | segmentacao |
| Sentença_tipo_M | marcador | `Relatório` | 0.67 | 0.00 | segmentacao |
| Sentença_tipo_M | marcador | `FUNDAMENTO` | 0.67 | 0.00 | segmentacao |
| Acórdão | marcador | `Defiro` | 0.33 | 0.00 | segmentacao |
| Acórdão | marcador | `Int.` | 0.33 | 0.00 | segmentacao |
| Acórdão | assinatura | `ec5d000775bc :: div:-*6\|p:bold-smaller*9\|p:-*7\|div:-*2\|p:-*15\|div:-*16\|...` | 0.33 | 0.00 | segmentacao |
| Acórdão | assinatura | `cbf758e70f37 :: div:-*6\|p:bold-smaller*9\|p:-*7\|div:-*2\|p:-*36` | 0.33 | 0.00 | segmentacao |
| Acórdão | assinatura | `3aae49f17ae2 :: div:-\|table:-\|div:-\|table:-*2\|p:-*2\|table:-\|p:-\|div:-*...` | 0.33 | 0.00 | segmentacao |
| Admissibilidade_do_Pedido_de_Uniformização | marcador | `Cumpra-se` | 0.33 | 0.00 | segmentacao |
| Admissibilidade_do_Pedido_de_Uniformização | marcador | `FUNDAMENTO` | 0.33 | 0.00 | segmentacao |
| Admissibilidade_do_Pedido_de_Uniformização | marcador | `DISPOSITIVO` | 0.33 | 0.00 | segmentacao |
| Admissibilidade_do_Pedido_de_Uniformização | assinatura | `4a179ebbba02 :: p:-*2\|div:-\|p:-*41\|table:-` | 0.33 | 0.00 | segmentacao |
| Ato_Ordinatório | marcador | `INTIME-SE` | 0.33 | 0.00 | segmentacao |
| Ato_Ordinatório | marcador | `Intime-se` | 0.33 | 0.00 | segmentacao |
| Ato_Ordinatório | marcador | `Relatório` | 0.33 | 0.00 | segmentacao |
| Ato_Ordinatório | assinatura | `b84b58b1a6a8 :: div:-*3\|p:bold-smaller*8\|p:-\|p:bold-smaller\|p:-*4\|p:MsoN...` | 0.33 | 0.00 | segmentacao |
| Ato_Ordinatório | assinatura | `cc719ff44c6f :: div:-*4\|p:-\|p:MsoNormal*7\|p:-*2\|table:-` | 0.33 | 0.00 | segmentacao |
| Ato_Ordinatório | assinatura | `ce4b76dff83c :: p:-\|div:-*3\|p:bold-smaller*8\|p:-*2\|p:MsoNormal\|p:-\|p:Ms...` | 0.33 | 0.00 | segmentacao |
| Certidão | assinatura | `0cc84338f710 :: div:-*3\|p:bold-smaller*7\|div:-\|p:-*9\|table:-` | 0.33 | 0.00 | segmentacao |
| Certidão | assinatura | `e4d4c2b5947e :: div:-*2\|p:bold-smaller*9\|p:-*7\|table:-` | 0.33 | 0.00 | segmentacao |
| Certidão | assinatura | `fdf5c2360cd7 :: div:-\|table:print-only\|table:-` | 0.33 | 0.00 | segmentacao |
| Certidão_Trânsito_em_Julgado | assinatura | `d23994a3d1a3 :: div:-*2\|p:bold-smaller*9\|p:-*8\|p:A240160\|p:-\|table:-` | 0.33 | 0.00 | segmentacao |
| Certidão_Trânsito_em_Julgado | assinatura | `8ae5307203f6 :: div:-*3\|p:bold-smaller*8\|p:-*9\|table:-` | 0.33 | 0.00 | segmentacao |
| Certidão_Trânsito_em_Julgado | assinatura | `ecae7ca6aa72 :: div:-*3\|p:bold-smaller*8\|p:-\|p:bold-smaller\|p:-*10\|table:-` | 0.33 | 0.00 | segmentacao |
| Certidão_de_Autoinspeção | marcador | `Vistos` | 0.33 | 0.00 | segmentacao |
| Certidão_de_Autoinspeção | assinatura | `f83ea0853ea4 :: div:-*3\|p:bold-smaller*7\|div:-\|p:-*6\|p:MsoNormal\|p:-*3\|...` | 0.33 | 0.00 | segmentacao |
| Certidão_de_Autoinspeção | assinatura | `cee38043c0be :: div:-*3\|p:bold-smaller*7\|div:-\|p:-*5\|p:MsoNormal*2\|p:-\|...` | 0.33 | 0.00 | segmentacao |
| Certidão_de_Autoinspeção | assinatura | `55eebf6f4bf3 :: div:-*3\|p:bold-smaller*7\|p:-*12\|table:-` | 0.33 | 0.00 | segmentacao |
| Certidão_de_Decurso_de_Prazo | assinatura | `dddda82089c3 :: div:-*3\|p:bold-smaller*8\|p:-\|p:bold-smaller\|p:-*7\|p:MsoN...` | 0.33 | 0.00 | segmentacao |
| Certidão_de_Inspeção | assinatura | `a6dca9bd9633 :: div:-*3\|p:bold-smaller*7\|div:-\|p:-*9\|div:-\|table:-` | 0.33 | 0.00 | segmentacao |
| Certidão_de_Inspeção | assinatura | `e3dd816b078b :: div:-*3\|p:bold-smaller*7\|div:-\|p:-*10\|table:-` | 0.33 | 0.00 | segmentacao |
| Certidão_de_Inspeção | assinatura | `f9ffd0422ac3 :: div:-\|table:print-only\|div:-*2\|table:-` | 0.33 | 0.00 | segmentacao |
| Certidão_de_Intimação | assinatura | `fdf5c2360cd7 :: div:-\|table:print-only\|table:-` | 0.33 | 0.00 | segmentacao |
| Certidão_de_Intimação_por_Aplicativo_Whatsapp | assinatura | `15ebf5adc09b :: p:MsoNormal*3\|p:bold-smaller\|p:-\|p:bold-smaller\|p:-\|p:bo...` | 0.33 | 0.00 | segmentacao |
| Certidão_de_Intimação_por_Aplicativo_Whatsapp | assinatura | `e7de72e88647 :: div:-*3\|p:bold-smaller*8\|p:-*8\|table:-` | 0.33 | 0.00 | segmentacao |
| Certidão_de_Intimação_por_Aplicativo_Whatsapp | assinatura | `fdf5c2360cd7 :: div:-\|table:print-only\|table:-` | 0.33 | 0.00 | segmentacao |
| Certidão_de_levantamento_de_sobrestamento | marcador | `CERTIFICO` | 0.33 | 0.00 | segmentacao |
| Certidão_de_levantamento_de_sobrestamento | marcador | `Certifico` | 0.33 | 0.00 | segmentacao |
| Certidão_de_levantamento_de_sobrestamento | assinatura | `0cc84338f710 :: div:-*3\|p:bold-smaller*7\|div:-\|p:-*9\|table:-` | 0.33 | 0.00 | segmentacao |
| Certidão_de_levantamento_de_sobrestamento | assinatura | `fdf5c2360cd7 :: div:-\|table:print-only\|table:-` | 0.33 | 0.00 | segmentacao |
| Certidão_de_levantamento_de_sobrestamento | assinatura | `548a64e95824 :: div:-*3\|table:-` | 0.33 | 0.00 | segmentacao |
| Certidão_de_movimentação_processual_-_Sobrestamento | assinatura | `0cc84338f710 :: div:-*3\|p:bold-smaller*7\|div:-\|p:-*9\|table:-` | 0.33 | 0.00 | segmentacao |
| Certidão_de_retificação_de_movimentação_processual | marcador | `CERTIFICO` | 0.33 | 0.00 | segmentacao |
| Certidão_de_retificação_de_movimentação_processual | marcador | `Certifico` | 0.33 | 0.00 | segmentacao |
| Certidão_de_retificação_de_movimentação_processual | assinatura | `fdf5c2360cd7 :: div:-\|table:print-only\|table:-` | 0.33 | 0.00 | segmentacao |
| Decisão | marcador | `Relatório` | 0.33 | 0.00 | segmentacao |
| Decisão | marcador | `DECIDO` | 0.33 | 0.00 | segmentacao |
| Decisão | marcador | `Decido` | 0.33 | 0.00 | segmentacao |
| Decisão | marcador | `Cumpra-se` | 0.33 | 0.00 | segmentacao |
| Decisão | marcador | `FUNDAMENTO` | 0.33 | 0.00 | segmentacao |
| Decisão | assinatura | `9232634027fa :: div:-*5\|p:bold-smaller*9\|p:-*2\|div:-*2\|p:-*42` | 0.33 | 0.00 | segmentacao |
| Decisão_Extintiva | assinatura | `fdf5c2360cd7 :: div:-\|table:print-only\|table:-` | 0.33 | 0.00 | segmentacao |
| Decisão_Monocrática_Terminativa_Com_Resolução_de_Mérito | marcador | `Vistos` | 0.33 | 0.00 | segmentacao |
| Decisão_Monocrática_Terminativa_Com_Resolução_de_Mérito | marcador | `Relatório` | 0.33 | 0.00 | segmentacao |
| Decisão_Monocrática_Terminativa_Com_Resolução_de_Mérito | marcador | `DISPOSITIVO` | 0.33 | 0.00 | segmentacao |
| Decisão_Monocrática_Terminativa_Sem_Resolução_de_Mérito | marcador | `Publique-se` | 0.33 | 0.00 | segmentacao |
| Decisão_Terminativa | marcador | `Vistos` | 0.33 | 0.00 | segmentacao |
| Decisão_Terminativa | marcador | `Relatório` | 0.33 | 0.00 | segmentacao |
| Decisão_Terminativa | marcador | `FUNDAMENTO` | 0.33 | 0.00 | segmentacao |
| Decisão_Terminativa | assinatura | `cce0baaa6a91 :: div:-*3\|p:bold-smaller*8\|p:-*14\|table:-` | 0.33 | 0.00 | segmentacao |
| Decisão_Terminativa | assinatura | `88fe9e33ba8f :: div:-*3\|p:bold-smaller*8\|p:-*3\|p:MsoNormal\|p:-*4\|table:-` | 0.33 | 0.00 | segmentacao |
| Decisão_Terminativa | assinatura | `9d19ecc34c91 :: div:-*2\|table:-*2\|p:-\|table:-\|p:-\|div:-*2\|table:-` | 0.33 | 0.00 | segmentacao |
| Despacho | marcador | `FUNDAMENTO` | 0.33 | 0.00 | segmentacao |
| Despacho | marcador | `Int.` | 0.33 | 0.00 | segmentacao |
| Despacho | marcador | `Defiro` | 0.33 | 0.00 | segmentacao |
| Despacho_de_Inspeção | assinatura | `2d96e47659aa :: div:-*3\|p:bold-smaller*10\|p:-*7\|table:-` | 0.33 | 0.00 | segmentacao |
| Despacho_de_Prevenção | assinatura | `2f736e74acac :: div:-*3\|p:bold-smaller*8\|p:-\|p:bold-smaller\|p:-*8\|table:-` | 0.33 | 0.00 | segmentacao |
| Despacho_de_mero_expediente | marcador | `INTIME-SE` | 0.33 | 0.00 | segmentacao |
| Despacho_de_mero_expediente | marcador | `Intime-se` | 0.33 | 0.00 | segmentacao |
| Informação_de_Irregularidade | assinatura | `548a64e95824 :: div:-*3\|table:-` | 0.33 | 0.00 | segmentacao |
| Interlocutória | marcador | `DECIDO` | 0.33 | 0.00 | segmentacao |
| Interlocutória | marcador | `Decido` | 0.33 | 0.00 | segmentacao |
| Interlocutória | marcador | `DISPOSITIVO` | 0.33 | 0.00 | segmentacao |
| Intimação_de_Pauta | assinatura | `86dd99ef5fc8 :: p:-*9\|ul:-\|li:-*4\|p:-*2\|p:Texto_Justificado_Recuo_Primeir...` | 0.33 | 0.00 | segmentacao |
| Intimação_de_Pauta | assinatura | `b2320c8caf9d :: p:-\|p:MsoNormal*19\|p:paragraph*15\|p:MsoNormal*2\|div:Outli...` | 0.33 | 0.00 | segmentacao |
| Intimação_de_Pauta | assinatura | `8d3f674f6ed4 :: div:-*2\|p:-\|div:-*12\|table:-` | 0.33 | 0.00 | segmentacao |
| Juízo_de_Admissibilidade_de_Recurso_Extraordinário | marcador | `FUNDAMENTO` | 0.33 | 0.00 | segmentacao |
| Sentença | marcador | `Defiro` | 0.33 | 0.00 | segmentacao |
| Sentença | marcador | `DECIDO` | 0.33 | 0.00 | segmentacao |
| Sentença | marcador | `Decido` | 0.33 | 0.00 | segmentacao |
| Sentença | assinatura | `288b506e8f36 :: div:-*3\|p:bold-smaller*8\|p:-\|p:bold-smaller\|p:-*4\|p:MsoN...` | 0.33 | 0.00 | segmentacao |
| Sentença | assinatura | `16918db4ee80 :: div:-*3\|p:bold-smaller*8\|p:-\|p:bold-smaller\|p:-*46\|ol:-` | 0.33 | 0.00 | segmentacao |
| Sentença | assinatura | `a59f8e48b4ae :: p:-*2\|div:-*2\|p:bold-smaller*12\|p:MsoNormal\|p:-\|p:MsoNor...` | 0.33 | 0.00 | segmentacao |
| Sentença_Extintiva | marcador | `Vistos` | 0.33 | 0.00 | segmentacao |
| Sentença_Extinção_Fiscal | marcador | `Vistos` | 0.33 | 0.00 | segmentacao |
| Sentença_Extinção_Fiscal | assinatura | `9607b70e8781 :: div:-*2\|p:bold-smaller*9\|p:-*24\|table:-` | 0.33 | 0.00 | segmentacao |
| Sentença_tipo_A | marcador | `Publique-se` | 0.33 | 0.00 | segmentacao |
| Sentença_tipo_B | marcador | `Cumpra-se` | 0.33 | 0.00 | segmentacao |
| Sentença_tipo_B | marcador | `FUNDAMENTO` | 0.33 | 0.00 | segmentacao |
| Sentença_tipo_B | marcador | `Vistos` | 0.33 | 0.00 | segmentacao |
| Sentença_tipo_B | marcador | `DISPOSITIVO` | 0.33 | 0.00 | segmentacao |
| Sentença_tipo_B | marcador | `Defiro` | 0.33 | 0.00 | segmentacao |
| Sentença_tipo_C | marcador | `Defiro` | 0.33 | 0.00 | segmentacao |
| Sentença_tipo_M | marcador | `DISPOSITIVO` | 0.33 | 0.00 | segmentacao |
| Termo_de_audiência | marcador | `INTIME-SE` | 0.33 | 0.00 | segmentacao |
| Termo_de_audiência | marcador | `Intime-se` | 0.33 | 0.00 | segmentacao |
| Termo_de_audiência | marcador | `Relatório` | 0.33 | 0.00 | segmentacao |
| Termo_de_audiência | marcador | `FUNDAMENTO` | 0.33 | 0.00 | segmentacao |
| Termo_de_audiência | marcador | `DISPOSITIVO` | 0.33 | 0.00 | segmentacao |
| Termo_de_audiência | assinatura | `144dd4eb7dc2 :: div:-*3\|p:bold-smaller*7\|p:-\|h3:-\|p:-*17\|table:-` | 0.33 | 0.00 | segmentacao |
| Termo_de_audiência | assinatura | `fdf5c2360cd7 :: div:-\|table:print-only\|table:-` | 0.33 | 0.00 | segmentacao |
| Termo_de_audiência | assinatura | `a421e103be7f :: div:-*3\|p:bold-smaller*8\|p:-\|p:bold-smaller\|p:-*3\|p:bold...` | 0.33 | 0.00 | segmentacao |

## Por tipo
### Acórdão (n=3)
- base64: 66.7% · html: 100.0%
- chars teor (p50/p90): 7858 / 15258
- títulos: `R E L A T Ó R I O` (33%)
- marcadores: `Vistos` (100%), `Relatório` (100%), `FUNDAMENTO` (67%), `DISPOSITIVO` (67%), `Defiro` (33%), `Int.` (33%)
- cluster top: `ec5d000775bc` (33%) `div:-*6|p:bold-smaller*9|p:-*7|div:-*2|p:-*15|div:-*16|table:-`

### Admissibilidade_do_Pedido_de_Uniformização (n=3)
- base64: 100.0% · html: 100.0%
- chars teor (p50/p90): 7256 / 17430
- títulos: `D E C I S Ã O` (33%), `A D E C I S Ã O` (33%)
- marcadores: `Vistos` (100%), `DECIDO` (100%), `Decido` (100%), `Relatório` (100%), `Cumpra-se` (33%), `FUNDAMENTO` (33%), `DISPOSITIVO` (33%)
- cluster top: `fdf5c2360cd7` (67%) `div:-|table:print-only|table:-`

### Ato_Ordinatório (n=3)
- base64: 66.7% · html: 100.0%
- chars teor (p50/p90): 1231 / 1364
- títulos: `A T O O R D I N A T Ó R I O` (67%)
- marcadores: `INTIME-SE` (33%), `Intime-se` (33%), `Relatório` (33%)
- cluster top: `b84b58b1a6a8` (33%) `div:-*3|p:bold-smaller*8|p:-|p:bold-smaller|p:-*4|p:MsoNormal|p:-*7|table:-`

### Certidão (n=3)
- base64: 100.0% · html: 100.0%
- chars teor (p50/p90): 702 / 1726
- títulos: `C E R T I D Ã O` (33%)
- marcadores: `CERTIFICO` (100%), `Certifico` (100%)
- cluster top: `0cc84338f710` (33%) `div:-*3|p:bold-smaller*7|div:-|p:-*9|table:-`

### Certidão_Trânsito_em_Julgado (n=3)
- base64: 100.0% · html: 100.0%
- chars teor (p50/p90): 617 / 657
- títulos: `C E R T I D Ã O D E T R Â N S I T O E M J U L G A D O` (100%)
- marcadores: `CERTIFICO` (100%), `Certifico` (100%)
- cluster top: `d23994a3d1a3` (33%) `div:-*2|p:bold-smaller*9|p:-*8|p:A240160|p:-|table:-`

### Certidão_de_Autoinspeção (n=3)
- base64: 33.3% · html: 100.0%
- chars teor (p50/p90): 551 / 637
- títulos: `C E R T I D Ã O D E I N S P E Ç Ã O` (67%)
- marcadores: `CERTIFICO` (67%), `Certifico` (67%), `Vistos` (33%)
- cluster top: `f83ea0853ea4` (33%) `div:-*3|p:bold-smaller*7|div:-|p:-*6|p:MsoNormal|p:-*3|table:-`

### Certidão_de_Baixa_em_Diligência_Conciliação (n=3)
- base64: 100.0% · html: 100.0%
- chars teor (p50/p90): 577 / 645
- títulos: `C E R T I D Ã O` (100%)
- marcadores: `CERTIFICO` (100%), `Certifico` (100%)
- cluster top: `fc6d8e148203` (100%) `div:-*5|p:bold-smaller*2|p:-*3|div:-|p:-*12|table:-`

### Certidão_de_Correição (n=3)
- base64: 0.0% · html: 100.0%
- chars teor (p50/p90): 328 / 357
- marcadores: `Vistos` (100%)
- cluster top: `548a64e95824` (100%) `div:-*3|table:-`

### Certidão_de_Decurso_de_Prazo (n=3)
- base64: 66.7% · html: 100.0%
- chars teor (p50/p90): 694 / 763
- títulos: `C E R T I D Ã O D E D E C U R S O D E P R A Z O` (67%), `C E R T I D Ã O D E D E C U R S O` (33%)
- marcadores: `CERTIFICO` (100%), `Certifico` (100%)
- cluster top: `57919dabf0b1` (67%) `div:-*5|p:bold-smaller*9|p:-*2|div:-|p:-*15|table:-`

### Certidão_de_Inspeção (n=3)
- base64: 33.3% · html: 100.0%
- chars teor (p50/p90): 549 / 1159
- títulos: `C E R T I D Ã O` (33%), `C E R T I D Ã O D E I N S P E Ç Ã O` (33%)
- marcadores: `Vistos` (67%)
- cluster top: `a6dca9bd9633` (33%) `div:-*3|p:bold-smaller*7|div:-|p:-*9|div:-|table:-`

### Certidão_de_Intimação (n=3)
- base64: 100.0% · html: 100.0%
- chars teor (p50/p90): 788 / 1202
- marcadores: `CERTIFICO` (100%), `Certifico` (100%)
- cluster top: `19b7f129bf57` (67%) `div:-*6|p:bold-smaller*7|p:-*2|p:MsoNormal*4|p:-|table:-`

### Certidão_de_Intimação_por_Aplicativo_Whatsapp (n=3)
- base64: 100.0% · html: 100.0%
- chars teor (p50/p90): 675 / 769
- títulos: `C E R T I D Ã O` (33%)
- marcadores: `CERTIFICO` (100%), `Certifico` (100%)
- cluster top: `15ebf5adc09b` (33%) `p:MsoNormal*3|p:bold-smaller|p:-|p:bold-smaller|p:-|p:bold-smaller|p:-|p:bold-smaller|p:-|p:bold-sma`

### Certidão_de_Traslado (n=3)
- base64: 100.0% · html: 100.0%
- chars teor (p50/p90): 744 / 820
- marcadores: `CERTIFICO` (100%), `Certifico` (100%)
- cluster top: `fdf5c2360cd7` (100%) `div:-|table:print-only|table:-`

### Certidão_de_levantamento_de_sobrestamento (n=3)
- base64: 100.0% · html: 100.0%
- chars teor (p50/p90): 682 / 835
- títulos: `C E R T I D Ã O` (33%)
- marcadores: `CERTIFICO` (33%), `Certifico` (33%)
- cluster top: `0cc84338f710` (33%) `div:-*3|p:bold-smaller*7|div:-|p:-*9|table:-`

### Certidão_de_movimentação_processual_-_Sobrestamento (n=3)
- base64: 100.0% · html: 100.0%
- chars teor (p50/p90): 707 / 1198
- títulos: `C E R T I D Ã O` (33%)
- marcadores: `CERTIFICO` (100%), `Certifico` (100%)
- cluster top: `f9ffd0422ac3` (67%) `div:-|table:print-only|div:-*2|table:-`

### Certidão_de_retificação_de_movimentação_processual (n=3)
- base64: 100.0% · html: 100.0%
- chars teor (p50/p90): 654 / 833
- marcadores: `CERTIFICO` (33%), `Certifico` (33%)
- cluster top: `e3dd816b078b` (67%) `div:-*3|p:bold-smaller*7|div:-|p:-*10|table:-`

### Certidão_de_transmissão_de_ofício_requisitório (n=3)
- base64: 66.7% · html: 100.0%
- chars teor (p50/p90): 683 / 780
- títulos: `C E R T I D Ã O D E T R A N S M I S S Ã O D E O F Í C I O R E Q U I S I T Ó R I O` (100%)
- marcadores: `CERTIFICO` (100%), `Certifico` (100%)
- cluster top: `9e7ad0a0655a` (100%) `div:-*3|p:bold-smaller*8|p:-*13|table:-`

### Decisão (n=3)
- base64: 100.0% · html: 100.0%
- chars teor (p50/p90): 4809 / 8783
- títulos: `D E C I S Ã O` (33%)
- marcadores: `Vistos` (67%), `Homologo` (33%), `Relatório` (33%), `DECIDO` (33%), `Decido` (33%), `Cumpra-se` (33%), `FUNDAMENTO` (33%)
- cluster top: `fdf5c2360cd7` (67%) `div:-|table:print-only|table:-`

### Decisão_Extintiva (n=3)
- base64: 100.0% · html: 100.0%
- chars teor (p50/p90): 4297 / 4345
- marcadores: `Vistos` (100%), `DECIDO` (100%), `Decido` (100%), `Relatório` (100%), `DISPOSITIVO` (100%)
- cluster top: `f9ffd0422ac3` (67%) `div:-|table:print-only|div:-*2|table:-`

### Decisão_Extintiva_em_Recurso_Inominado (n=3)
- base64: 100.0% · html: 100.0%
- chars teor (p50/p90): 10682 / 10808
- marcadores: `DISPOSITIVO` (100%)
- cluster top: `f9ffd0422ac3` (100%) `div:-|table:print-only|div:-*2|table:-`

### Decisão_Monocrática_Terminativa_Com_Resolução_de_Mérito (n=3)
- base64: 100.0% · html: 100.0%
- chars teor (p50/p90): 13669 / 38809
- marcadores: `FUNDAMENTO` (67%), `Vistos` (33%), `Relatório` (33%), `DISPOSITIVO` (33%)
- cluster top: `fdf5c2360cd7` (100%) `div:-|table:print-only|table:-`

### Decisão_Monocrática_Terminativa_Sem_Resolução_de_Mérito (n=3)
- base64: 100.0% · html: 100.0%
- chars teor (p50/p90): 18761 / 42368
- marcadores: `DISPOSITIVO` (100%), `Vistos` (67%), `DECIDO` (67%), `Decido` (67%), `Relatório` (67%), `Publique-se` (33%)
- cluster top: `fdf5c2360cd7` (100%) `div:-|table:print-only|table:-`

### Decisão_Terminativa (n=3)
- base64: 33.3% · html: 100.0%
- chars teor (p50/p90): 1419 / 11016
- títulos: `D E C I S Ã O` (67%)
- marcadores: `Vistos` (33%), `Relatório` (33%), `FUNDAMENTO` (33%)
- cluster top: `cce0baaa6a91` (33%) `div:-*3|p:bold-smaller*8|p:-*14|table:-`

### Decisão_de_Admissibilidade_do_Recurso (n=3)
- base64: 100.0% · html: 100.0%
- chars teor (p50/p90): 2779 / 2981
- títulos: `D E C I S Ã O` (100%)
- marcadores: `Vistos` (100%), `DECIDO` (100%), `Decido` (100%), `Cumpra-se` (100%), `FUNDAMENTO` (100%), `DISPOSITIVO` (100%)
- cluster top: `d235f4a26e1f` (100%) `p:-*3|div:-|p:-*36|table:-`

### Despacho (n=3)
- base64: 100.0% · html: 100.0%
- chars teor (p50/p90): 2089 / 2520
- marcadores: `INTIME-SE` (67%), `Intime-se` (67%), `FUNDAMENTO` (33%), `Int.` (33%), `Defiro` (33%)
- cluster top: `fdf5c2360cd7` (100%) `div:-|table:print-only|table:-`

### Despacho_de_Inspeção (n=3)
- base64: 66.7% · html: 100.0%
- chars teor (p50/p90): 712 / 1262
- títulos: `D E S P A C H O D E I N S P E Ç Ã O` (67%)
- marcadores: `Vistos` (100%)
- cluster top: `f9ffd0422ac3` (67%) `div:-|table:print-only|div:-*2|table:-`

### Despacho_de_Prevenção (n=3)
- base64: 66.7% · html: 100.0%
- chars teor (p50/p90): 1299 / 1677
- títulos: `D E S P A C H O D E P R E V E N Ç Ã O` (67%)
- marcadores: `INTIME-SE` (67%), `Intime-se` (67%)
- cluster top: `fdf5c2360cd7` (67%) `div:-|table:print-only|table:-`

### Despacho_de_mero_expediente (n=3)
- base64: 0.0% · html: 100.0%
- chars teor (p50/p90): 1006 / 1116
- marcadores: `INTIME-SE` (33%), `Intime-se` (33%)
- cluster top: `9d19ecc34c91` (100%) `div:-*2|table:-*2|p:-|table:-|p:-|div:-*2|table:-`

### Informação_de_Irregularidade (n=3)
- base64: 100.0% · html: 100.0%
- chars teor (p50/p90): 8199 / 10062
- títulos: `I N F O R M A Ç Ã O D E I R R E G U L A R I D A D E` (33%)
- marcadores: `Relatório` (67%)
- cluster top: `fdf5c2360cd7` (67%) `div:-|table:print-only|table:-`

### Interlocutória (n=3)
- base64: 0.0% · html: 100.0%
- chars teor (p50/p90): 1969 / 13641
- marcadores: `DECIDO` (33%), `Decido` (33%), `DISPOSITIVO` (33%)
- cluster top: `9d19ecc34c91` (100%) `div:-*2|table:-*2|p:-|table:-|p:-|div:-*2|table:-`

### Intimação_de_Pauta (n=3)
- base64: 0.0% · html: 100.0%
- chars teor (p50/p90): 3321 / 3917
- títulos: `I N T I M A Ç Ã O D E P A U T A D E J U L G A M E N T O` (67%)
- cluster top: `86dd99ef5fc8` (33%) `p:-*9|ul:-|li:-*4|p:-*2|p:Texto_Justificado_Recuo_Primeira_Linha*2|p:-*4|ul:-|li:-*3|p:-*3|ul:-|li:-`

### Juízo_de_Admissibilidade_de_Recurso_Extraordinário (n=3)
- base64: 100.0% · html: 100.0%
- chars teor (p50/p90): 3914 / 8399
- marcadores: `Vistos` (100%), `DISPOSITIVO` (100%), `Relatório` (67%), `DECIDO` (67%), `Decido` (67%), `FUNDAMENTO` (33%)
- cluster top: `fdf5c2360cd7` (100%) `div:-|table:print-only|table:-`

### Sentença (n=3)
- base64: 66.7% · html: 100.0%
- chars teor (p50/p90): 31125 / 44405
- títulos: `S E N T E N Ç A` (67%)
- marcadores: `FUNDAMENTO` (100%), `Publique-se` (67%), `Vistos` (67%), `Relatório` (67%), `DISPOSITIVO` (67%), `Homologo` (33%), `Defiro` (33%), `DECIDO` (33%)
- cluster top: `288b506e8f36` (33%) `div:-*3|p:bold-smaller*8|p:-|p:bold-smaller|p:-*4|p:MsoNormal*4|p:-*3|table:-`

### Sentença_Extintiva (n=3)
- base64: 100.0% · html: 100.0%
- chars teor (p50/p90): 6862 / 6892
- marcadores: `DECIDO` (100%), `Decido` (100%), `Publique-se` (100%), `FUNDAMENTO` (100%), `DISPOSITIVO` (100%), `Defiro` (100%), `Vistos` (33%)
- cluster top: `fdf5c2360cd7` (100%) `div:-|table:print-only|table:-`

### Sentença_Extinção_Fiscal (n=3)
- base64: 100.0% · html: 100.0%
- chars teor (p50/p90): 1371 / 2304
- marcadores: `DECIDO` (100%), `Decido` (100%), `INTIME-SE` (100%), `Intime-se` (100%), `Publique-se` (100%), `Relatório` (100%), `FUNDAMENTO` (67%), `Vistos` (33%)
- cluster top: `fdf5c2360cd7` (67%) `div:-|table:print-only|table:-`

### Sentença_tipo_A (n=3)
- base64: 100.0% · html: 100.0%
- chars teor (p50/p90): 20413 / 75344
- marcadores: `Vistos` (100%), `Relatório` (100%), `FUNDAMENTO` (100%), `DECIDO` (67%), `Decido` (67%), `Defiro` (67%), `DISPOSITIVO` (67%), `Publique-se` (33%)
- cluster top: `fdf5c2360cd7` (100%) `div:-|table:print-only|table:-`

### Sentença_tipo_B (n=3)
- base64: 100.0% · html: 100.0%
- chars teor (p50/p90): 5866 / 8100
- marcadores: `Relatório` (100%), `Publique-se` (67%), `DECIDO` (67%), `Decido` (67%), `Cumpra-se` (33%), `FUNDAMENTO` (33%), `Vistos` (33%), `DISPOSITIVO` (33%)
- cluster top: `fdf5c2360cd7` (100%) `div:-|table:print-only|table:-`

### Sentença_tipo_C (n=3)
- base64: 100.0% · html: 100.0%
- chars teor (p50/p90): 1561 / 2205
- marcadores: `DECIDO` (100%), `Decido` (100%), `Publique-se` (100%), `FUNDAMENTO` (100%), `Relatório` (67%), `Defiro` (33%)
- cluster top: `fdf5c2360cd7` (100%) `div:-|table:print-only|table:-`

### Sentença_tipo_M (n=3)
- base64: 100.0% · html: 100.0%
- chars teor (p50/p90): 3089 / 6655
- marcadores: `DECIDO` (100%), `Decido` (100%), `Publique-se` (100%), `Relatório` (67%), `FUNDAMENTO` (67%), `DISPOSITIVO` (33%)
- cluster top: `fdf5c2360cd7` (100%) `div:-|table:print-only|table:-`

### Termo_de_audiência (n=3)
- base64: 33.3% · html: 100.0%
- chars teor (p50/p90): 2587 / 8298
- títulos: `T E R M O D E A U D I Ê N C I A` (33%)
- marcadores: `INTIME-SE` (33%), `Intime-se` (33%), `Relatório` (33%), `FUNDAMENTO` (33%), `DISPOSITIVO` (33%)
- cluster top: `144dd4eb7dc2` (33%) `div:-*3|p:bold-smaller*7|p:-|h3:-|p:-*17|table:-`

### Termo_de_penhora (n=3)
- base64: 100.0% · html: 100.0%
- chars teor (p50/p90): 1611 / 1795
- cluster top: `fdf5c2360cd7` (100%) `div:-|table:print-only|table:-`

### IDs._149551911_e_(Ato_Ordinatório (n=1)
- base64: 100.0% · html: 100.0%
- chars teor (p50/p90): 725 / 725
- marcadores: `CERTIFICO` (100%), `Certifico` (100%)
- cluster top: `3cb513233fc0` (100%) `div:-*2|p:MsoNormal|p:-*14|p:MsoNormal*2|p:-*2|p:MsoNormal|p:-|p:MsoNormal|p:-|p:MsoNormal*2|p:-*2|p`

### Juízo_de_Admissibilidade_de_Recurso_Especial (n=1)
- base64: 0.0% · html: 100.0%
- chars teor (p50/p90): 4354 / 4354
- títulos: `D E C I D O` (100%)
- marcadores: `Int.` (100%), `DISPOSITIVO` (100%)
- cluster top: `7bfa30711bea` (100%) `div:-*2|table:-*2|p:-|table:-*6|p:-|div:-*2|table:-`

### TRANSMITIDOS_EM_17.02.25_(Certidão (n=1)
- base64: 100.0% · html: 100.0%
- chars teor (p50/p90): 636 / 636
- títulos: `C E R T I D Ã O D E J U N T A D A` (100%)
- cluster top: `81e68640a33f` (100%) `div:-*3|p:bold-smaller*15|table:-`

### _nº_8000499-67.20_(Certidão (n=1)
- base64: 100.0% · html: 100.0%
- chars teor (p50/p90): 859 / 859
- cluster top: `c1eeefefe11e` (100%) `p:-*3|p:MsoNormal*15|table:-`

### id_297489200,_id_297491703_e_id_(Certidão (n=1)
- base64: 100.0% · html: 100.0%
- chars teor (p50/p90): 758 / 758
- marcadores: `CERTIFICO` (100%), `Certifico` (100%)
- cluster top: `d37665c9eac6` (100%) `div:-*2|p:bold-smaller|p:-*4|p:bold-smaller*8|p:MsoNormal|p:-*2|table:-`

## Uso sugerido
- `selector` / `classe` → estratégia `bs4_main_content` na extração
- `marcador` / `assinatura` → `detectar_blocos_estrutura` na segmentação
- `titulo` → inventário / rótulo fraco auxiliar
