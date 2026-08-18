# Profiling estrutural — HTML PJe

## Meta
- **raiz**: `/srv/dados_2/server/trabalho_tcc_deep/amostra_dataset`
- **saida**: `/srv/dados_2/server/trabalho_tcc_deep/corpus_processado/relatorios`
- **modo**: `sample`
- **layout**: `subpastas`
- **recursivo**: `True`
- **tipos**: `['Acórdão', 'Admissibilidade_do_Pedido_de_Uniformização', 'Ato_Ordinatório', 'Certidão', 'Certidão_Trânsito_em_Julgado', 'Certidão_de_Autoinspeção', 'Certidão_de_Baixa_em_Diligência_Conciliação', 'Certidão_de_Correição', 'Certidão_de_Decurso_de_Prazo', 'Certidão_de_Inspeção', 'Certidão_de_Intimação', 'Certidão_de_Intimação_por_Aplicativo_Whatsapp', 'Certidão_de_Traslado', 'Certidão_de_levantamento_de_sobrestamento', 'Certidão_de_movimentação_processual_-_Sobrestamento', 'Certidão_de_retificação_de_movimentação_processual', 'Certidão_de_transmissão_de_ofício_requisitório', 'Decisão', 'Decisão_Extintiva', 'Decisão_Extintiva_em_Recurso_Inominado', 'Decisão_Monocrática_Terminativa_Com_Resolução_de_Mérito', 'Decisão_Monocrática_Terminativa_Sem_Resolução_de_Mérito', 'Decisão_Terminativa', 'Decisão_de_Admissibilidade_do_Recurso', 'Despacho', 'Despacho_de_Inspeção', 'Despacho_de_Prevenção', 'Despacho_de_mero_expediente', 'Informação_de_Irregularidade', 'Interlocutória', 'Intimação_de_Pauta', 'Juízo_de_Admissibilidade_de_Recurso_Especial', 'Juízo_de_Admissibilidade_de_Recurso_Extraordinário', 'Sentença', 'Sentença_Extintiva', 'Sentença_Extinção_Fiscal', 'Sentença_tipo_A', 'Sentença_tipo_B', 'Sentença_tipo_C', 'Sentença_tipo_M', 'Termo_de_audiência', 'Termo_de_penhora']`
- **n_tipos**: `42`
- **n_por_tipo**: `80`
- **seed**: `42`
- **workers**: `8`
- **checkpoint**: `/srv/dados_2/server/trabalho_tcc_deep/corpus_processado/relatorios/fingerprints_sample_20260811T043747Z.jsonl`
- **n_paths_selecionados**: `2543`
- **contagens_index**: `{'Certidão': 12914, 'Ato_Ordinatório': 1376, 'Despacho': 603, 'Decisão': 565, 'Sentença': 320, 'Sentença_tipo_A': 300, 'Despacho_de_Prevenção': 257, 'Sentença_tipo_B': 257, 'Sentença_tipo_C': 254, 'Sentença_tipo_M': 239, 'Acórdão': 233, 'Decisão_Monocrática_Terminativa_Com_Resolução_de_Mérito': 231, 'Certidão_Trânsito_em_Julgado': 227, 'Despacho_de_Inspeção': 225, 'Termo_de_audiência': 224, 'Certidão_de_Intimação_por_Aplicativo_Whatsapp': 223, 'Admissibilidade_do_Pedido_de_Uniformização': 221, 'Certidão_de_Correição': 221, 'Certidão_de_levantamento_de_sobrestamento': 221, 'Certidão_de_Inspeção': 220, 'Certidão_de_movimentação_processual_-_Sobrestamento': 220, 'Informação_de_Irregularidade': 220, 'Intimação_de_Pauta': 220, 'Sentença_Extintiva': 220, 'Decisão_Extintiva_em_Recurso_Inominado': 209, 'Certidão_de_transmissão_de_ofício_requisitório': 201, 'Decisão_Monocrática_Terminativa_Sem_Resolução_de_Mérito': 93, 'Decisão_Extintiva': 92, 'Sentença_Extinção_Fiscal': 90, 'Decisão_Terminativa': 59, 'Certidão_de_retificação_de_movimentação_processual': 49, 'Juízo_de_Admissibilidade_de_Recurso_Extraordinário': 34, 'Certidão_de_Intimação': 27, 'Certidão_de_Decurso_de_Prazo': 9, 'Despacho_de_mero_expediente': 9, 'Termo_de_penhora': 9, 'Certidão_de_Autoinspeção': 7, 'Certidão_de_Baixa_em_Diligência_Conciliação': 5, 'Decisão_de_Admissibilidade_do_Recurso': 5, 'Interlocutória': 5, 'Certidão_de_Traslado': 4, 'Juízo_de_Admissibilidade_de_Recurso_Especial': 1}`
- **elapsed_s**: `3.35`
- **timestamp_utc**: `20260811T043747Z`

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
| Decisão_Extintiva | classe | `bd-def-pcr` | 1.00 | 1.00 | extracao |
| Intimação_de_Pauta | titulo | `I N T I M A Ç Ã O D E P A U T A D E J U L G A M E N T O` | 0.79 | 1.00 | inventario |
| Certidão_de_transmissão_de_ofício_requisitório | titulo | `C E R T I D Ã O D E T R A N S M I S S Ã O D E O F Í C I O R E Q U I S I T Ó R...` | 1.00 | 0.99 | inventario |
| Despacho_de_Inspeção | titulo | `D E S P A C H O D E I N S P E Ç Ã O` | 0.61 | 0.89 | inventario |
| Juízo_de_Admissibilidade_de_Recurso_Especial | titulo | `D E C I D O` | 1.00 | 0.80 | inventario |
| Juízo_de_Admissibilidade_de_Recurso_Especial | marcador | `Int.` | 1.00 | 0.60 | segmentacao |
| Sentença_Extinção_Fiscal | marcador | `INTIME-SE` | 0.88 | 0.54 | segmentacao |
| Sentença_Extinção_Fiscal | marcador | `Intime-se` | 0.88 | 0.54 | segmentacao |
| Sentença_Extintiva | marcador | `Defiro` | 0.76 | 0.44 | segmentacao |
| Sentença_tipo_A | marcador | `Defiro` | 0.56 | 0.24 | segmentacao |
| Sentença | marcador | `Defiro` | 0.30 | 0.24 | segmentacao |
| Decisão_de_Admissibilidade_do_Recurso | marcador | `Cumpra-se` | 1.00 | 0.15 | segmentacao |
| Sentença_Extintiva | marcador | `Publique-se` | 0.99 | 0.12 | segmentacao |
| Despacho | marcador | `INTIME-SE` | 0.46 | 0.12 | segmentacao |
| Despacho | marcador | `Intime-se` | 0.46 | 0.12 | segmentacao |
| Decisão | marcador | `INTIME-SE` | 0.36 | 0.12 | segmentacao |
| Decisão | marcador | `Intime-se` | 0.36 | 0.12 | segmentacao |
| Despacho_de_Prevenção | marcador | `INTIME-SE` | 0.35 | 0.12 | segmentacao |
| Despacho_de_Prevenção | marcador | `Intime-se` | 0.35 | 0.12 | segmentacao |
| Decisão_de_Admissibilidade_do_Recurso | marcador | `FUNDAMENTO` | 1.00 | 0.11 | segmentacao |
| Sentença_Extinção_Fiscal | marcador | `Publique-se` | 0.88 | 0.01 | segmentacao |
| Sentença_tipo_A | marcador | `Publique-se` | 0.78 | 0.01 | segmentacao |
| Sentença_tipo_B | marcador | `Publique-se` | 0.72 | 0.01 | segmentacao |
| Sentença_tipo_C | marcador | `Publique-se` | 0.71 | 0.01 | segmentacao |
| Sentença_tipo_M | marcador | `Publique-se` | 0.51 | 0.01 | segmentacao |
| Sentença | marcador | `Publique-se` | 0.49 | 0.01 | segmentacao |
| Acórdão | marcador | `Vistos` | 1.00 | 0.00 | segmentacao |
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
| Decisão_Monocrática_Terminativa_Com_Resolução_de_Mérito | assinatura | `fdf5c2360cd7 :: div:-\|table:print-only\|table:-` | 1.00 | 0.00 | segmentacao |
| Decisão_de_Admissibilidade_do_Recurso | marcador | `Vistos` | 1.00 | 0.00 | segmentacao |
| Decisão_de_Admissibilidade_do_Recurso | marcador | `DECIDO` | 1.00 | 0.00 | segmentacao |
| Decisão_de_Admissibilidade_do_Recurso | marcador | `Decido` | 1.00 | 0.00 | segmentacao |
| Interlocutória | assinatura | `14df6888603a :: div:-*2\|table:-` | 1.00 | 0.00 | segmentacao |
| Juízo_de_Admissibilidade_de_Recurso_Especial | marcador | `DISPOSITIVO` | 1.00 | 0.00 | segmentacao |
| Juízo_de_Admissibilidade_de_Recurso_Especial | assinatura | `14df6888603a :: div:-*2\|table:-` | 1.00 | 0.00 | segmentacao |
| Juízo_de_Admissibilidade_de_Recurso_Extraordinário | marcador | `Vistos` | 1.00 | 0.00 | segmentacao |
| Sentença_Extinção_Fiscal | marcador | `Relatório` | 1.00 | 0.00 | segmentacao |
| Sentença_tipo_C | assinatura | `fdf5c2360cd7 :: div:-\|table:print-only\|table:-` | 1.00 | 0.00 | segmentacao |
| Sentença_tipo_M | assinatura | `fdf5c2360cd7 :: div:-\|table:print-only\|table:-` | 1.00 | 0.00 | segmentacao |
| Acórdão | marcador | `Relatório` | 0.99 | 0.00 | segmentacao |
| Decisão_Extintiva_em_Recurso_Inominado | marcador | `DISPOSITIVO` | 0.99 | 0.00 | segmentacao |
| Decisão_Monocrática_Terminativa_Sem_Resolução_de_Mérito | assinatura | `fdf5c2360cd7 :: div:-\|table:print-only\|table:-` | 0.99 | 0.00 | segmentacao |
| Sentença_Extintiva | marcador | `DECIDO` | 0.99 | 0.00 | segmentacao |
| Sentença_Extintiva | marcador | `Decido` | 0.99 | 0.00 | segmentacao |
| Sentença_Extintiva | marcador | `DISPOSITIVO` | 0.99 | 0.00 | segmentacao |
| Decisão_Extintiva | assinatura | `90166008d8e7 :: div:-\|table:print-only\|div:-\|table:-` | 0.97 | 0.00 | segmentacao |
| Despacho_de_Inspeção | marcador | `Vistos` | 0.96 | 0.00 | segmentacao |
| Decisão_Extintiva_em_Recurso_Inominado | assinatura | `90166008d8e7 :: div:-\|table:print-only\|div:-\|table:-` | 0.95 | 0.00 | segmentacao |
| Admissibilidade_do_Pedido_de_Uniformização | marcador | `DECIDO` | 0.94 | 0.00 | segmentacao |
| Admissibilidade_do_Pedido_de_Uniformização | marcador | `Decido` | 0.94 | 0.00 | segmentacao |
| Certidão_Trânsito_em_Julgado | marcador | `CERTIFICO` | 0.94 | 0.00 | segmentacao |
| Certidão_Trânsito_em_Julgado | marcador | `Certifico` | 0.94 | 0.00 | segmentacao |
| Certidão_de_Inspeção | marcador | `Vistos` | 0.94 | 0.00 | segmentacao |
| Certidão_de_Intimação_por_Aplicativo_Whatsapp | marcador | `CERTIFICO` | 0.94 | 0.00 | segmentacao |
| Certidão_de_Intimação_por_Aplicativo_Whatsapp | marcador | `Certifico` | 0.94 | 0.00 | segmentacao |
| Sentença_Extinção_Fiscal | marcador | `FUNDAMENTO` | 0.89 | 0.00 | segmentacao |
| Sentença_Extinção_Fiscal | marcador | `DECIDO` | 0.88 | 0.00 | segmentacao |
| Sentença_Extinção_Fiscal | marcador | `Decido` | 0.88 | 0.00 | segmentacao |
| Sentença_Extinção_Fiscal | assinatura | `fdf5c2360cd7 :: div:-\|table:print-only\|table:-` | 0.86 | 0.00 | segmentacao |
| Sentença_tipo_B | assinatura | `fdf5c2360cd7 :: div:-\|table:print-only\|table:-` | 0.86 | 0.00 | segmentacao |
| Juízo_de_Admissibilidade_de_Recurso_Extraordinário | assinatura | `fdf5c2360cd7 :: div:-\|table:print-only\|table:-` | 0.85 | 0.00 | segmentacao |
| Admissibilidade_do_Pedido_de_Uniformização | marcador | `Cumpra-se` | 0.85 | 0.00 | segmentacao |
| Sentença_Extintiva | assinatura | `fdf5c2360cd7 :: div:-\|table:print-only\|table:-` | 0.84 | 0.00 | segmentacao |
| Sentença_tipo_A | assinatura | `fdf5c2360cd7 :: div:-\|table:print-only\|table:-` | 0.84 | 0.00 | segmentacao |
| Sentença_tipo_A | marcador | `Relatório` | 0.81 | 0.00 | segmentacao |
| Admissibilidade_do_Pedido_de_Uniformização | marcador | `Relatório` | 0.80 | 0.00 | segmentacao |
| Decisão_de_Admissibilidade_do_Recurso | marcador | `DISPOSITIVO` | 0.80 | 0.00 | segmentacao |
| Decisão_de_Admissibilidade_do_Recurso | assinatura | `d235f4a26e1f :: p:-*3\|div:-\|p:-*36\|table:-` | 0.80 | 0.00 | segmentacao |
| Sentença_Extintiva | marcador | `FUNDAMENTO` | 0.79 | 0.00 | segmentacao |
| Sentença_tipo_A | marcador | `DISPOSITIVO` | 0.79 | 0.00 | segmentacao |
| Termo_de_penhora | assinatura | `fdf5c2360cd7 :: div:-\|table:print-only\|table:-` | 0.78 | 0.00 | segmentacao |
| Certidão | marcador | `CERTIFICO` | 0.78 | 0.00 | segmentacao |
| Certidão | marcador | `Certifico` | 0.78 | 0.00 | segmentacao |
| Certidão_de_movimentação_processual_-_Sobrestamento | marcador | `CERTIFICO` | 0.78 | 0.00 | segmentacao |
| Certidão_de_movimentação_processual_-_Sobrestamento | marcador | `Certifico` | 0.78 | 0.00 | segmentacao |
| Juízo_de_Admissibilidade_de_Recurso_Extraordinário | marcador | `DECIDO` | 0.76 | 0.00 | segmentacao |
| Juízo_de_Admissibilidade_de_Recurso_Extraordinário | marcador | `Decido` | 0.76 | 0.00 | segmentacao |
| Sentença | marcador | `Relatório` | 0.76 | 0.00 | segmentacao |
| Decisão_Monocrática_Terminativa_Com_Resolução_de_Mérito | marcador | `Relatório` | 0.74 | 0.00 | segmentacao |
| Sentença_tipo_M | marcador | `DECIDO` | 0.72 | 0.00 | segmentacao |
| Sentença_tipo_M | marcador | `Decido` | 0.72 | 0.00 | segmentacao |
| Certidão_de_Autoinspeção | marcador | `Vistos` | 0.71 | 0.00 | segmentacao |
| Sentença_tipo_A | marcador | `DECIDO` | 0.70 | 0.00 | segmentacao |
| Sentença_tipo_A | marcador | `Decido` | 0.70 | 0.00 | segmentacao |
| Juízo_de_Admissibilidade_de_Recurso_Extraordinário | marcador | `DISPOSITIVO` | 0.68 | 0.00 | segmentacao |
| Despacho_de_mero_expediente | assinatura | `14df6888603a :: div:-*2\|table:-` | 0.67 | 0.00 | segmentacao |
| Sentença_tipo_M | marcador | `Relatório` | 0.66 | 0.00 | segmentacao |
| Certidão_de_retificação_de_movimentação_processual | marcador | `CERTIFICO` | 0.65 | 0.00 | segmentacao |
| Certidão_de_retificação_de_movimentação_processual | marcador | `Certifico` | 0.65 | 0.00 | segmentacao |
| Certidão_de_retificação_de_movimentação_processual | assinatura | `fdf5c2360cd7 :: div:-\|table:print-only\|table:-` | 0.63 | 0.00 | segmentacao |
| Decisão_Monocrática_Terminativa_Com_Resolução_de_Mérito | marcador | `FUNDAMENTO` | 0.62 | 0.00 | segmentacao |
| Certidão_de_levantamento_de_sobrestamento | marcador | `CERTIFICO` | 0.60 | 0.00 | segmentacao |
| Certidão_de_levantamento_de_sobrestamento | marcador | `Certifico` | 0.60 | 0.00 | segmentacao |
| Juízo_de_Admissibilidade_de_Recurso_Extraordinário | marcador | `FUNDAMENTO` | 0.59 | 0.00 | segmentacao |
| Decisão | assinatura | `fdf5c2360cd7 :: div:-\|table:print-only\|table:-` | 0.59 | 0.00 | segmentacao |
| Decisão_Monocrática_Terminativa_Com_Resolução_de_Mérito | marcador | `DISPOSITIVO` | 0.59 | 0.00 | segmentacao |
| Despacho | assinatura | `fdf5c2360cd7 :: div:-\|table:print-only\|table:-` | 0.59 | 0.00 | segmentacao |
| Sentença_tipo_B | marcador | `Relatório` | 0.59 | 0.00 | segmentacao |
| Sentença_tipo_A | marcador | `Vistos` | 0.57 | 0.00 | segmentacao |
| Sentença_tipo_M | marcador | `FUNDAMENTO` | 0.57 | 0.00 | segmentacao |
| Decisão_Monocrática_Terminativa_Sem_Resolução_de_Mérito | marcador | `Vistos` | 0.56 | 0.00 | segmentacao |
| Decisão_Monocrática_Terminativa_Sem_Resolução_de_Mérito | marcador | `Relatório` | 0.56 | 0.00 | segmentacao |
| Sentença | marcador | `FUNDAMENTO` | 0.56 | 0.00 | segmentacao |
| Sentença_tipo_A | marcador | `FUNDAMENTO` | 0.56 | 0.00 | segmentacao |
| Juízo_de_Admissibilidade_de_Recurso_Extraordinário | marcador | `Relatório` | 0.56 | 0.00 | segmentacao |
| Informação_de_Irregularidade | marcador | `Relatório` | 0.55 | 0.00 | segmentacao |
| Sentença | marcador | `DECIDO` | 0.55 | 0.00 | segmentacao |
| Sentença | marcador | `Decido` | 0.55 | 0.00 | segmentacao |
| Decisão_Monocrática_Terminativa_Com_Resolução_de_Mérito | marcador | `DECIDO` | 0.54 | 0.00 | segmentacao |
| Decisão_Monocrática_Terminativa_Com_Resolução_de_Mérito | marcador | `Decido` | 0.54 | 0.00 | segmentacao |
| Decisão_Monocrática_Terminativa_Sem_Resolução_de_Mérito | marcador | `FUNDAMENTO` | 0.54 | 0.00 | segmentacao |
| Decisão_Monocrática_Terminativa_Com_Resolução_de_Mérito | marcador | `Vistos` | 0.53 | 0.00 | segmentacao |
| Sentença | marcador | `Vistos` | 0.51 | 0.00 | segmentacao |
| Sentença_tipo_C | marcador | `Relatório` | 0.50 | 0.00 | segmentacao |
| Decisão_Terminativa | marcador | `Cumpra-se` | 0.49 | 0.00 | segmentacao |
| Certidão_de_movimentação_processual_-_Sobrestamento | assinatura | `90166008d8e7 :: div:-\|table:print-only\|div:-\|table:-` | 0.49 | 0.00 | segmentacao |
| Acórdão | marcador | `DISPOSITIVO` | 0.47 | 0.00 | segmentacao |
| Admissibilidade_do_Pedido_de_Uniformização | marcador | `DISPOSITIVO` | 0.47 | 0.00 | segmentacao |
| Despacho_de_Inspeção | assinatura | `2d96e47659aa :: div:-*3\|p:bold-smaller*10\|p:-*7\|table:-` | 0.46 | 0.00 | segmentacao |
| Sentença_tipo_C | marcador | `DECIDO` | 0.46 | 0.00 | segmentacao |
| Sentença_tipo_C | marcador | `Decido` | 0.46 | 0.00 | segmentacao |
| Decisão_Monocrática_Terminativa_Sem_Resolução_de_Mérito | marcador | `DISPOSITIVO` | 0.45 | 0.00 | segmentacao |
| Sentença | marcador | `DISPOSITIVO` | 0.45 | 0.00 | segmentacao |
| Certidão_de_Decurso_de_Prazo | assinatura | `327bd9780596 :: div:-*3\|p:bold-smaller*8\|p:-\|p:bold-smaller\|p:-*9\|table:-` | 0.44 | 0.00 | segmentacao |
| Acórdão | marcador | `FUNDAMENTO` | 0.44 | 0.00 | segmentacao |
| Certidão_de_levantamento_de_sobrestamento | assinatura | `90166008d8e7 :: div:-\|table:print-only\|div:-\|table:-` | 0.44 | 0.00 | segmentacao |
| Decisão_Monocrática_Terminativa_Sem_Resolução_de_Mérito | marcador | `DECIDO` | 0.44 | 0.00 | segmentacao |
| Decisão_Monocrática_Terminativa_Sem_Resolução_de_Mérito | marcador | `Decido` | 0.44 | 0.00 | segmentacao |
| Informação_de_Irregularidade | assinatura | `fdf5c2360cd7 :: div:-\|table:print-only\|table:-` | 0.44 | 0.00 | segmentacao |
| Sentença | assinatura | `fdf5c2360cd7 :: div:-\|table:print-only\|table:-` | 0.44 | 0.00 | segmentacao |
| Sentença_tipo_C | marcador | `FUNDAMENTO` | 0.44 | 0.00 | segmentacao |
| Certidão_de_Autoinspeção | assinatura | `753861137904 :: div:-*3\|p:bold-smaller*7\|p:-*9\|table:-` | 0.43 | 0.00 | segmentacao |
| Certidão_de_Intimação | assinatura | `fdf5c2360cd7 :: div:-\|table:print-only\|table:-` | 0.41 | 0.00 | segmentacao |
| Interlocutória | marcador | `Vistos` | 0.40 | 0.00 | segmentacao |
| Interlocutória | marcador | `Int.` | 0.40 | 0.00 | segmentacao |
| Certidão_Trânsito_em_Julgado | assinatura | `90166008d8e7 :: div:-\|table:print-only\|div:-\|table:-` | 0.38 | 0.00 | segmentacao |
| Decisão_Terminativa | marcador | `DECIDO` | 0.37 | 0.00 | segmentacao |
| Decisão_Terminativa | marcador | `Decido` | 0.37 | 0.00 | segmentacao |
| Despacho_de_Prevenção | assinatura | `fdf5c2360cd7 :: div:-\|table:print-only\|table:-` | 0.36 | 0.00 | segmentacao |
| Decisão_Terminativa | marcador | `Vistos` | 0.36 | 0.00 | segmentacao |
| Decisão_Terminativa | marcador | `FUNDAMENTO` | 0.36 | 0.00 | segmentacao |
| Certidão | assinatura | `fdf5c2360cd7 :: div:-\|table:print-only\|table:-` | 0.35 | 0.00 | segmentacao |
| Despacho_de_Prevenção | marcador | `FUNDAMENTO` | 0.35 | 0.00 | segmentacao |
| Sentença_tipo_M | marcador | `DISPOSITIVO` | 0.35 | 0.00 | segmentacao |
| Certidão_de_Intimação_por_Aplicativo_Whatsapp | assinatura | `fdf5c2360cd7 :: div:-\|table:print-only\|table:-` | 0.34 | 0.00 | segmentacao |
| Decisão | marcador | `Vistos` | 0.34 | 0.00 | segmentacao |
| Certidão_de_Decurso_de_Prazo | assinatura | `57919dabf0b1 :: div:-*5\|p:bold-smaller*9\|p:-*2\|div:-\|p:-*15\|table:-` | 0.33 | 0.00 | segmentacao |
| Despacho_de_mero_expediente | marcador | `Cumpra-se` | 0.33 | 0.00 | segmentacao |
| Sentença_tipo_M | marcador | `Vistos` | 0.31 | 0.00 | segmentacao |
| Certidão_de_Inspeção | assinatura | `90166008d8e7 :: div:-\|table:print-only\|div:-\|table:-` | 0.30 | 0.00 | segmentacao |
| Sentença_tipo_B | marcador | `FUNDAMENTO` | 0.30 | 0.00 | segmentacao |
| Sentença_tipo_B | marcador | `Vistos` | 0.30 | 0.00 | segmentacao |
| Certidão_de_Intimação | assinatura | `e80059451fb4 :: p:-\|p:MsoNormal*5\|p:-\|table:-` | 0.30 | 0.00 | segmentacao |
| Certidão_de_Intimação | assinatura | `19b7f129bf57 :: div:-*6\|p:bold-smaller*7\|p:-*2\|p:MsoNormal*4\|p:-\|table:-` | 0.30 | 0.00 | segmentacao |
| Admissibilidade_do_Pedido_de_Uniformização | assinatura | `fdf5c2360cd7 :: div:-\|table:print-only\|table:-` | 0.29 | 0.00 | segmentacao |
| Certidão_de_Autoinspeção | assinatura | `55eebf6f4bf3 :: div:-*3\|p:bold-smaller*7\|p:-*12\|table:-` | 0.29 | 0.00 | segmentacao |
| Certidão_de_retificação_de_movimentação_processual | assinatura | `e3dd816b078b :: div:-*3\|p:bold-smaller*7\|div:-\|p:-*10\|table:-` | 0.27 | 0.00 | segmentacao |
| Termo_de_audiência | assinatura | `fdf5c2360cd7 :: div:-\|table:print-only\|table:-` | 0.25 | 0.00 | segmentacao |
| Acórdão | assinatura | `cbf758e70f37 :: div:-*6\|p:bold-smaller*9\|p:-*7\|div:-*2\|p:-*36` | 0.24 | 0.00 | segmentacao |
| Despacho_de_Inspeção | assinatura | `90166008d8e7 :: div:-\|table:print-only\|div:-\|table:-` | 0.24 | 0.00 | segmentacao |
| Certidão_de_Inspeção | assinatura | `e3dd816b078b :: div:-*3\|p:bold-smaller*7\|div:-\|p:-*10\|table:-` | 0.23 | 0.00 | segmentacao |
| Certidão_de_Intimação_por_Aplicativo_Whatsapp | assinatura | `42f167f439c0 :: div:-*3\|p:-*5\|table:-` | 0.23 | 0.00 | segmentacao |
| Certidão_de_levantamento_de_sobrestamento | assinatura | `0cc84338f710 :: div:-*3\|p:bold-smaller*7\|div:-\|p:-*9\|table:-` | 0.23 | 0.00 | segmentacao |
| Informação_de_Irregularidade | assinatura | `548a64e95824 :: div:-*3\|table:-` | 0.23 | 0.00 | segmentacao |
| Despacho_de_mero_expediente | assinatura | `d7797a53e4ff :: p:-*4\|p:MsoNormal*17\|p:MsoPlainText\|p:MsoNormal\|p:MsoPlai...` | 0.22 | 0.00 | segmentacao |
| Ato_Ordinatório | assinatura | `fdf5c2360cd7 :: div:-\|table:print-only\|table:-` | 0.21 | 0.00 | segmentacao |
| Certidão_de_Intimação_por_Aplicativo_Whatsapp | assinatura | `15ebf5adc09b :: p:MsoNormal*3\|p:bold-smaller\|p:-\|p:bold-smaller\|p:-\|p:bo...` | 0.21 | 0.00 | segmentacao |
| Decisão_Terminativa | assinatura | `fdf5c2360cd7 :: div:-\|table:print-only\|table:-` | 0.20 | 0.00 | segmentacao |
| Decisão_de_Admissibilidade_do_Recurso | assinatura | `bbd34d61836d :: p:-*2\|div:-\|p:-*57` | 0.20 | 0.00 | segmentacao |
| Sentença_Extintiva | assinatura | `90166008d8e7 :: div:-\|table:print-only\|div:-\|table:-` | 0.15 | 0.00 | segmentacao |

## Por tipo
### Acórdão (n=80)
- base64: 87.5% · html: 100.0%
- chars teor (p50/p90): 8773 / 29882
- títulos: `R E L A T Ó R I O` (52%), `V O T O` (11%), `R E L A T Ó R I O O` (8%), `E M E N T A` (2%), `R E L A T Ó R I O A` (1%)
- marcadores: `Vistos` (100%), `Relatório` (99%), `DISPOSITIVO` (48%), `FUNDAMENTO` (44%), `DECIDO` (12%), `Decido` (12%), `Defiro` (11%), `Publique-se` (9%)
- cluster top: `cbf758e70f37` (24%) `div:-*6|p:bold-smaller*9|p:-*7|div:-*2|p:-*36`

### Admissibilidade_do_Pedido_de_Uniformização (n=80)
- base64: 100.0% · html: 100.0%
- chars teor (p50/p90): 5242 / 12285
- títulos: `D E C I S Ã O` (71%), `R E L A T Ó R I O` (4%), `A D E C I S Ã O` (1%), `N D E C I S Ã O` (1%)
- marcadores: `Vistos` (100%), `DECIDO` (94%), `Decido` (94%), `Cumpra-se` (85%), `Relatório` (80%), `DISPOSITIVO` (48%), `FUNDAMENTO` (28%), `INTIME-SE` (6%)
- cluster top: `fdf5c2360cd7` (29%) `div:-|table:print-only|table:-`

### Ato_Ordinatório (n=80)
- base64: 97.5% · html: 100.0%
- chars teor (p50/p90): 937 / 2054
- títulos: `A T O O R D I N A T Ó R I O` (30%), `A A T O O R D I N A T Ó R I O O` (4%)
- marcadores: `CERTIFICO` (28%), `Certifico` (28%), `INTIME-SE` (4%), `Intime-se` (4%), `FUNDAMENTO` (2%), `Vistos` (1%), `DISPOSITIVO` (1%)
- cluster top: `fdf5c2360cd7` (21%) `div:-|table:print-only|table:-`

### Certidão (n=80)
- base64: 88.8% · html: 100.0%
- chars teor (p50/p90): 725 / 1365
- títulos: `C E R T I D Ã O` (22%), `C E R T I D Ã O D E J U N T A D A` (10%), `C E R T I D Ã O D E T R A N S M I S S Ã O D E O F Í C I O R E Q U I S I T Ó R I O` (1%)
- marcadores: `CERTIFICO` (78%), `Certifico` (78%), `DISPOSITIVO` (1%), `FUNDAMENTO` (1%)
- cluster top: `fdf5c2360cd7` (35%) `div:-|table:print-only|table:-`

### Certidão_Trânsito_em_Julgado (n=80)
- base64: 91.2% · html: 100.0%
- chars teor (p50/p90): 768 / 1129
- títulos: `C E R T I D Ã O D E T R Â N S I T O E M J U` (20%), `C E R T I D Ã O D E T R Â N S I T O E M J U L G A D O` (8%), `C E R T I D Ã O` (6%), `C E R T I D Ã O D E R E T I F I C A Ç Ã O D O T R Â N S I T O E M J U L G A D O` (2%)
- marcadores: `CERTIFICO` (94%), `Certifico` (94%), `DISPOSITIVO` (1%)
- cluster top: `90166008d8e7` (38%) `div:-|table:print-only|div:-|table:-`

### Certidão_de_Correição (n=80)
- base64: 3.8% · html: 100.0%
- chars teor (p50/p90): 328 / 356
- marcadores: `Vistos` (100%), `Cumpra-se` (4%)
- cluster top: `548a64e95824` (100%) `div:-*3|table:-`

### Certidão_de_Inspeção (n=80)
- base64: 41.2% · html: 100.0%
- chars teor (p50/p90): 585 / 839
- títulos: `C E R T I D Ã O D E I N S P E Ç Ã O` (57%), `C E R T I D Ã O` (2%), `V I S T O S` (1%)
- marcadores: `Vistos` (94%), `CERTIFICO` (2%), `Certifico` (2%)
- cluster top: `90166008d8e7` (30%) `div:-|table:print-only|div:-|table:-`

### Certidão_de_Intimação_por_Aplicativo_Whatsapp (n=80)
- base64: 100.0% · html: 100.0%
- chars teor (p50/p90): 704 / 899
- títulos: `C E R T I D Ã O D E I N T I M A Ç Ã O P O R A P L I C A T I V O W H A T S A P P` (35%), `C E R T I D Ã O` (8%), `C E R T I D Ã O N O V O A P L I C A T I V O W H A T S A P P` (1%)
- marcadores: `CERTIFICO` (94%), `Certifico` (94%)
- cluster top: `fdf5c2360cd7` (34%) `div:-|table:print-only|table:-`

### Certidão_de_levantamento_de_sobrestamento (n=80)
- base64: 93.8% · html: 100.0%
- chars teor (p50/p90): 670 / 880
- títulos: `C E R T I D Ã O` (36%)
- marcadores: `CERTIFICO` (60%), `Certifico` (60%)
- cluster top: `90166008d8e7` (44%) `div:-|table:print-only|div:-|table:-`

### Certidão_de_movimentação_processual_-_Sobrestamento (n=80)
- base64: 92.5% · html: 100.0%
- chars teor (p50/p90): 726 / 998
- títulos: `C E R T I D Ã O` (26%), `C E R T I D Ã O D E J U N T A D A` (1%)
- marcadores: `CERTIFICO` (78%), `Certifico` (78%)
- cluster top: `90166008d8e7` (49%) `div:-|table:print-only|div:-|table:-`

### Certidão_de_transmissão_de_ofício_requisitório (n=80)
- base64: 80.0% · html: 100.0%
- chars teor (p50/p90): 700 / 788
- títulos: `C E R T I D Ã O D E T R A N S M I S S Ã O D E O F Í C I O R E Q U I S I T Ó R I O` (100%)
- marcadores: `CERTIFICO` (100%), `Certifico` (100%)
- cluster top: `9e7ad0a0655a` (100%) `div:-*3|p:bold-smaller*8|p:-*13|table:-`

### Decisão (n=80)
- base64: 87.5% · html: 100.0%
- chars teor (p50/p90): 2656 / 8528
- títulos: `D E C I S Ã O` (25%), `D E C I S Ã O A` (1%), `R E S O L V E M` (1%), `D E C I S Ã O O` (1%), `I D E C I S Ã O` (1%)
- marcadores: `INTIME-SE` (36%), `Intime-se` (36%), `Vistos` (34%), `Cumpra-se` (25%), `Defiro` (25%), `Int.` (25%), `Indefiro` (14%), `Relatório` (14%)
- cluster top: `fdf5c2360cd7` (59%) `div:-|table:print-only|table:-`

### Decisão_Extintiva (n=80)
- base64: 100.0% · html: 100.0%
- chars teor (p50/p90): 4308 / 4418
- marcadores: `Vistos` (100%), `DECIDO` (100%), `Decido` (100%), `Relatório` (100%), `DISPOSITIVO` (100%)
- cluster top: `90166008d8e7` (98%) `div:-|table:print-only|div:-|table:-`

### Decisão_Extintiva_em_Recurso_Inominado (n=80)
- base64: 100.0% · html: 100.0%
- chars teor (p50/p90): 10648 / 10739
- marcadores: `DISPOSITIVO` (99%)
- cluster top: `90166008d8e7` (95%) `div:-|table:print-only|div:-|table:-`

### Decisão_Monocrática_Terminativa_Com_Resolução_de_Mérito (n=80)
- base64: 100.0% · html: 100.0%
- chars teor (p50/p90): 11382 / 40282
- títulos: `V O T O A` (1%), `E M E N T A` (1%), `D E C I S Ã O A` (1%)
- marcadores: `Relatório` (74%), `FUNDAMENTO` (62%), `DISPOSITIVO` (59%), `DECIDO` (54%), `Decido` (54%), `Vistos` (52%), `Publique-se` (22%), `INTIME-SE` (11%)
- cluster top: `fdf5c2360cd7` (100%) `div:-|table:print-only|table:-`

### Decisão_Monocrática_Terminativa_Sem_Resolução_de_Mérito (n=80)
- base64: 100.0% · html: 100.0%
- chars teor (p50/p90): 5777 / 20065
- títulos: `D E C I D O` (4%)
- marcadores: `Vistos` (56%), `Relatório` (56%), `FUNDAMENTO` (54%), `DISPOSITIVO` (45%), `DECIDO` (44%), `Decido` (44%), `Publique-se` (21%), `Int.` (12%)
- cluster top: `fdf5c2360cd7` (99%) `div:-|table:print-only|table:-`

### Despacho (n=80)
- base64: 96.2% · html: 100.0%
- chars teor (p50/p90): 1251 / 3463
- títulos: `D E S P A C H O` (20%), `D E C I S Ã O` (1%)
- marcadores: `INTIME-SE` (46%), `Intime-se` (46%), `Cumpra-se` (29%), `Vistos` (22%), `Int.` (22%), `Defiro` (12%), `DECIDO` (10%), `Decido` (10%)
- cluster top: `fdf5c2360cd7` (59%) `div:-|table:print-only|table:-`

### Despacho_de_Inspeção (n=80)
- base64: 66.2% · html: 100.0%
- chars teor (p50/p90): 606 / 741
- títulos: `D E S P A C H O D E I N S P E Ç Ã O` (61%), `D E S P A C H O` (1%), `D E C I S Ã O` (1%)
- marcadores: `Vistos` (96%)
- cluster top: `2d96e47659aa` (46%) `div:-*3|p:bold-smaller*10|p:-*7|table:-`

### Despacho_de_Prevenção (n=80)
- base64: 92.5% · html: 100.0%
- chars teor (p50/p90): 1158 / 1918
- títulos: `D E S P A C H O D E P R E V E N Ç Ã O` (54%), `D E S P A C H O D E I N S P E Ç Ã O` (1%)
- marcadores: `INTIME-SE` (35%), `Intime-se` (35%), `FUNDAMENTO` (35%), `Int.` (15%), `Defiro` (14%), `Vistos` (9%), `DISPOSITIVO` (4%), `Indefiro` (4%)
- cluster top: `fdf5c2360cd7` (36%) `div:-|table:print-only|table:-`

### Informação_de_Irregularidade (n=80)
- base64: 93.8% · html: 100.0%
- chars teor (p50/p90): 8244 / 10088
- títulos: `I N F O R M A Ç Ã O D E I R R E G U L A R I D A D E` (46%)
- marcadores: `Relatório` (55%), `CERTIFICO` (1%), `Certifico` (1%)
- cluster top: `fdf5c2360cd7` (44%) `div:-|table:print-only|table:-`

### Intimação_de_Pauta (n=80)
- base64: 20.0% · html: 100.0%
- chars teor (p50/p90): 3098 / 3918
- títulos: `I N T I M A Ç Ã O D E P A U T A D E J U L G A M E N T O` (79%), `I N T I M A Ç Ã O D E P A U T A D E J U L G A M E N T O S` (6%), `I N T I M A` (2%)
- cluster top: `8d3f674f6ed4` (12%) `div:-*2|p:-|div:-*12|table:-`

### Sentença (n=80)
- base64: 87.5% · html: 100.0%
- chars teor (p50/p90): 8035 / 35351
- títulos: `S E N T E N Ç A` (35%), `S E N T E N Ç A I` (1%), `E M E N T A` (1%), `S E N T E N Ç A A` (1%)
- marcadores: `Relatório` (76%), `FUNDAMENTO` (56%), `DECIDO` (55%), `Decido` (55%), `Vistos` (51%), `Publique-se` (49%), `DISPOSITIVO` (45%), `Defiro` (30%)
- cluster top: `fdf5c2360cd7` (44%) `div:-|table:print-only|table:-`

### Sentença_Extintiva (n=80)
- base64: 100.0% · html: 100.0%
- chars teor (p50/p90): 6875 / 7229
- títulos: `S E N T E N Ç A` (1%)
- marcadores: `DECIDO` (99%), `Decido` (99%), `Publique-se` (99%), `DISPOSITIVO` (99%), `FUNDAMENTO` (79%), `Defiro` (76%), `Vistos` (6%), `INTIME-SE` (1%)
- cluster top: `fdf5c2360cd7` (84%) `div:-|table:print-only|table:-`

### Sentença_Extinção_Fiscal (n=80)
- base64: 100.0% · html: 100.0%
- chars teor (p50/p90): 1374 / 3461
- títulos: `D E C I D O` (12%), `S E N T E N Ç A` (1%)
- marcadores: `Relatório` (100%), `FUNDAMENTO` (89%), `DECIDO` (88%), `Decido` (88%), `INTIME-SE` (88%), `Intime-se` (88%), `Publique-se` (88%), `Defiro` (12%)
- cluster top: `fdf5c2360cd7` (86%) `div:-|table:print-only|table:-`

### Sentença_tipo_A (n=80)
- base64: 100.0% · html: 100.0%
- chars teor (p50/p90): 14486 / 47882
- títulos: `S E N T E N Ç A` (14%), `E M E N T A` (2%), `S E N T E N Ç A I` (1%), `D E C I S Ã O` (1%), `V O T O` (1%)
- marcadores: `Relatório` (81%), `DISPOSITIVO` (79%), `Publique-se` (78%), `DECIDO` (70%), `Decido` (70%), `Vistos` (57%), `Defiro` (56%), `FUNDAMENTO` (56%)
- cluster top: `fdf5c2360cd7` (84%) `div:-|table:print-only|table:-`

### Sentença_tipo_B (n=80)
- base64: 100.0% · html: 100.0%
- chars teor (p50/p90): 3116 / 6118
- títulos: `S E N T E N Ç A` (6%)
- marcadores: `Publique-se` (72%), `Relatório` (59%), `FUNDAMENTO` (30%), `Vistos` (30%), `DECIDO` (28%), `Decido` (28%), `DISPOSITIVO` (19%), `INTIME-SE` (12%)
- cluster top: `fdf5c2360cd7` (86%) `div:-|table:print-only|table:-`

### Sentença_tipo_C (n=80)
- base64: 100.0% · html: 100.0%
- chars teor (p50/p90): 2491 / 6520
- marcadores: `Publique-se` (71%), `Relatório` (50%), `DECIDO` (46%), `Decido` (46%), `FUNDAMENTO` (44%), `INTIME-SE` (29%), `Intime-se` (29%), `Vistos` (20%)
- cluster top: `fdf5c2360cd7` (100%) `div:-|table:print-only|table:-`

### Sentença_tipo_M (n=80)
- base64: 100.0% · html: 100.0%
- chars teor (p50/p90): 3719 / 9484
- títulos: `E M E N T A` (1%)
- marcadores: `DECIDO` (72%), `Decido` (72%), `Relatório` (66%), `FUNDAMENTO` (57%), `Publique-se` (51%), `DISPOSITIVO` (35%), `Vistos` (31%), `Cumpra-se` (12%)
- cluster top: `fdf5c2360cd7` (100%) `div:-|table:print-only|table:-`

### Termo_de_audiência (n=80)
- base64: 78.8% · html: 100.0%
- chars teor (p50/p90): 2373 / 5280
- títulos: `T E R M O D E A U D I Ê N C I A` (41%), `D E C I S Ã O` (1%)
- marcadores: `Defiro` (10%), `DISPOSITIVO` (6%), `INTIME-SE` (5%), `Intime-se` (5%), `CERTIFICO` (5%), `Certifico` (5%), `Homologo` (4%), `Vistos` (4%)
- cluster top: `fdf5c2360cd7` (25%) `div:-|table:print-only|table:-`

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
- marcadores: `Vistos` (100%), `DECIDO` (76%), `Decido` (76%), `DISPOSITIVO` (68%), `FUNDAMENTO` (59%), `Relatório` (56%), `Int.` (6%), `Cumpra-se` (6%)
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
- cluster top: `14df6888603a` (67%) `div:-*2|table:-`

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
- marcadores: `Vistos` (40%), `Int.` (40%), `FUNDAMENTO` (20%), `DECIDO` (20%), `Decido` (20%), `DISPOSITIVO` (20%)
- cluster top: `14df6888603a` (100%) `div:-*2|table:-`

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
- cluster top: `14df6888603a` (100%) `div:-*2|table:-`

## Uso sugerido
- `selector` / `classe` → estratégia `bs4_main_content` na extração
- `marcador` / `assinatura` → `detectar_blocos_estrutura` na segmentação
- `titulo` → inventário / rótulo fraco auxiliar
