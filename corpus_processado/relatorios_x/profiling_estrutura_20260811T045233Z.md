# Profiling estrutural — HTML PJe

## Meta
- **raiz**: `/srv/dados_2/server/trabalho_tcc_deep/documentos_processos`
- **saida**: `/srv/dados_2/server/trabalho_tcc_deep/corpus_processado/relatorios_x`
- **modo**: `sample`
- **layout**: `plano`
- **recursivo**: `False`
- **tipos**: `['Acórdão', 'Admissibilidade_do_Pedido_de_Uniformização', 'Ato_Ordinatório', 'Certidão', 'Certidão_Trânsito_em_Julgado', 'Certidão_de_Autoinspeção', 'Certidão_de_Baixa_em_Diligência_Conciliação', 'Certidão_de_Correição', 'Certidão_de_Decurso_de_Prazo', 'Certidão_de_Inspeção', 'Certidão_de_Intimação', 'Certidão_de_Intimação_por_Aplicativo_Whatsapp', 'Certidão_de_Traslado', 'Certidão_de_levantamento_de_sobrestamento', 'Certidão_de_movimentação_processual_-_Sobrestamento', 'Certidão_de_retificação_de_movimentação_processual', 'Certidão_de_transmissão_de_ofício_requisitório', 'Decisão', 'Decisão_Extintiva', 'Decisão_Extintiva_em_Recurso_Inominado', 'Decisão_Monocrática_Terminativa_Com_Resolução_de_Mérito', 'Decisão_Monocrática_Terminativa_Sem_Resolução_de_Mérito', 'Decisão_Terminativa', 'Decisão_de_Admissibilidade_do_Recurso', 'Despacho', 'Despacho_de_Inspeção', 'Despacho_de_Prevenção', 'Despacho_de_mero_expediente', 'Informação_de_Irregularidade', 'Interlocutória', 'Intimação_de_Pauta', 'Juízo_de_Admissibilidade_de_Recurso_Especial', 'Juízo_de_Admissibilidade_de_Recurso_Extraordinário', 'Sentença', 'Sentença_Extintiva', 'Sentença_Extinção_Fiscal', 'Sentença_de_Extinção', 'Sentença_tipo_A', 'Sentença_tipo_B', 'Sentença_tipo_C', 'Sentença_tipo_M', 'Termo_de_audiência', 'Termo_de_penhora']`
- **n_tipos**: `43`
- **n_por_tipo**: `80`
- **seed**: `42`
- **workers**: `8`
- **checkpoint**: `/srv/dados_2/server/trabalho_tcc_deep/corpus_processado/relatorios_x/fingerprints_sample_20260811T045233Z.jsonl`
- **n_paths_selecionados**: `2606`
- **contagens_index**: `{'Ato_Ordinatório': 206669, 'Despacho': 175550, 'Certidão': 147015, 'Decisão': 98933, 'Sentença': 74048, 'Despacho_de_Inspeção': 49689, 'Certidão_Trânsito_em_Julgado': 43340, 'Intimação_de_Pauta': 38835, 'Acórdão': 29025, 'Termo_de_audiência': 6179, 'Informação_de_Irregularidade': 5614, 'Despacho_de_Prevenção': 5323, 'Certidão_de_movimentação_processual_-_Sobrestamento': 4582, 'Sentença_tipo_A': 3916, 'Sentença_tipo_B': 3221, 'Decisão_Monocrática_Terminativa_Com_Resolução_de_Mérito': 1667, 'Sentença_tipo_C': 1496, 'Certidão_de_levantamento_de_sobrestamento': 1439, 'Admissibilidade_do_Pedido_de_Uniformização': 1196, 'Sentença_Extintiva': 1119, 'Certidão_de_Correição': 883, 'Sentença_tipo_M': 602, 'Certidão_de_Inspeção': 562, 'Certidão_de_Intimação_por_Aplicativo_Whatsapp': 292, 'Decisão_Extintiva_em_Recurso_Inominado': 235, 'Certidão_de_transmissão_de_ofício_requisitório': 221, 'Decisão_Monocrática_Terminativa_Sem_Resolução_de_Mérito': 132, 'Decisão_Terminativa': 117, 'Decisão_Extintiva': 111, 'Sentença_Extinção_Fiscal': 90, 'Juízo_de_Admissibilidade_de_Recurso_Extraordinário': 59, 'Certidão_de_retificação_de_movimentação_processual': 56, 'Certidão_de_Intimação': 28, 'Certidão_de_Decurso_de_Prazo': 9, 'Despacho_de_mero_expediente': 9, 'Termo_de_penhora': 9, 'Certidão_de_Autoinspeção': 8, 'Juízo_de_Admissibilidade_de_Recurso_Especial': 7, 'Certidão_de_Baixa_em_Diligência_Conciliação': 5, 'Certidão_de_Traslado': 5, 'Decisão_de_Admissibilidade_do_Recurso': 5, 'Interlocutória': 5, 'Sentença_de_Extinção': 1}`
- **elapsed_s**: `13.21`
- **timestamp_utc**: `20260811T045233Z`

## Visão geral
- Fingerprints: **2606**
- Erros: **0**

### Seletor de teor (global)
- `div.folha`: 2606 (100.0%)

**Seletor recomendado para extração:** `div.folha` (suporte 100.0%)

## Padrões descobertos
| tipo | kind | evidencia | suporte | espec. | uso |
|---|---|---|---:|---:|---|
| * | selector | `div.folha` | 1.00 | 1.00 | extracao |
| Certidão_de_transmissão_de_ofício_requisitório | titulo | `C E R T I D Ã O D E T R A N S M I S S Ã O D E O F Í C I O R E Q U I S I T Ó R...` | 1.00 | 1.00 | inventario |
| Intimação_de_Pauta | titulo | `I N T I M A Ç Ã O D E P A U T A D E J U L G A M E N T O` | 0.84 | 1.00 | inventario |
| Despacho_de_Prevenção | titulo | `D E S P A C H O D E P R E V E N Ç Ã O` | 0.61 | 1.00 | inventario |
| Decisão_Extintiva | classe | `bd-def-pcr` | 1.00 | 0.95 | extracao |
| Despacho_de_Inspeção | titulo | `D E S P A C H O D E I N S P E Ç Ã O` | 0.68 | 0.89 | inventario |
| Sentença_de_Extinção | marcador | `Homologo` | 1.00 | 0.86 | segmentacao |
| Juízo_de_Admissibilidade_de_Recurso_Especial | marcador | `Int.` | 0.57 | 0.60 | segmentacao |
| Sentença_Extinção_Fiscal | marcador | `INTIME-SE` | 0.90 | 0.59 | segmentacao |
| Sentença_Extinção_Fiscal | marcador | `Intime-se` | 0.90 | 0.59 | segmentacao |
| Sentença_Extintiva | marcador | `Defiro` | 0.79 | 0.53 | segmentacao |
| Interlocutória | marcador | `Int.` | 0.40 | 0.43 | segmentacao |
| Despacho | marcador | `Int.` | 0.36 | 0.43 | segmentacao |
| Decisão_de_Admissibilidade_do_Recurso | marcador | `Cumpra-se` | 1.00 | 0.25 | segmentacao |
| Sentença_tipo_A | marcador | `Defiro` | 0.47 | 0.21 | segmentacao |
| Sentença | marcador | `Defiro` | 0.38 | 0.21 | segmentacao |
| Decisão | marcador | `Defiro` | 0.30 | 0.21 | segmentacao |
| Decisão | marcador | `INTIME-SE` | 0.41 | 0.10 | segmentacao |
| Decisão | marcador | `Intime-se` | 0.41 | 0.10 | segmentacao |
| Sentença_tipo_A | marcador | `INTIME-SE` | 0.41 | 0.10 | segmentacao |
| Sentença_tipo_A | marcador | `Intime-se` | 0.41 | 0.10 | segmentacao |
| Despacho | marcador | `INTIME-SE` | 0.39 | 0.10 | segmentacao |
| Despacho | marcador | `Intime-se` | 0.39 | 0.10 | segmentacao |
| Despacho_de_Prevenção | marcador | `INTIME-SE` | 0.31 | 0.10 | segmentacao |
| Despacho_de_Prevenção | marcador | `Intime-se` | 0.31 | 0.10 | segmentacao |
| Sentença | marcador | `INTIME-SE` | 0.30 | 0.10 | segmentacao |
| Sentença | marcador | `Intime-se` | 0.30 | 0.10 | segmentacao |
| Sentença_de_Extinção | marcador | `Publique-se` | 1.00 | 0.01 | segmentacao |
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
| Decisão_Extintiva_em_Recurso_Inominado | marcador | `DISPOSITIVO` | 1.00 | 0.00 | segmentacao |
| Decisão_de_Admissibilidade_do_Recurso | marcador | `Vistos` | 1.00 | 0.00 | segmentacao |
| Decisão_de_Admissibilidade_do_Recurso | marcador | `DECIDO` | 1.00 | 0.00 | segmentacao |
| Decisão_de_Admissibilidade_do_Recurso | marcador | `Decido` | 1.00 | 0.00 | segmentacao |
| Decisão_de_Admissibilidade_do_Recurso | marcador | `FUNDAMENTO` | 1.00 | 0.00 | segmentacao |
| Interlocutória | assinatura | `14df6888603a :: div:-*2\|table:-` | 1.00 | 0.00 | segmentacao |
| Juízo_de_Admissibilidade_de_Recurso_Especial | assinatura | `14df6888603a :: div:-*2\|table:-` | 1.00 | 0.00 | segmentacao |
| Sentença_Extinção_Fiscal | marcador | `Relatório` | 1.00 | 0.00 | segmentacao |
| Sentença_de_Extinção | marcador | `Relatório` | 1.00 | 0.00 | segmentacao |
| Sentença_de_Extinção | marcador | `FUNDAMENTO` | 1.00 | 0.00 | segmentacao |
| Sentença_de_Extinção | marcador | `DISPOSITIVO` | 1.00 | 0.00 | segmentacao |
| Sentença_de_Extinção | assinatura | `fdf5c2360cd7 :: div:-\|table:print-only\|table:-` | 1.00 | 0.00 | segmentacao |
| Sentença_tipo_C | assinatura | `fdf5c2360cd7 :: div:-\|table:print-only\|table:-` | 1.00 | 0.00 | segmentacao |
| Sentença_tipo_M | assinatura | `fdf5c2360cd7 :: div:-\|table:print-only\|table:-` | 1.00 | 0.00 | segmentacao |
| Certidão_Trânsito_em_Julgado | marcador | `CERTIFICO` | 0.99 | 0.00 | segmentacao |
| Certidão_Trânsito_em_Julgado | marcador | `Certifico` | 0.99 | 0.00 | segmentacao |
| Decisão_Monocrática_Terminativa_Sem_Resolução_de_Mérito | assinatura | `fdf5c2360cd7 :: div:-\|table:print-only\|table:-` | 0.99 | 0.00 | segmentacao |
| Sentença_Extintiva | marcador | `DECIDO` | 0.99 | 0.00 | segmentacao |
| Sentença_Extintiva | marcador | `Decido` | 0.99 | 0.00 | segmentacao |
| Sentença_Extintiva | marcador | `Publique-se` | 0.99 | 0.00 | segmentacao |
| Sentença_Extintiva | marcador | `DISPOSITIVO` | 0.99 | 0.00 | segmentacao |
| Decisão_Extintiva | assinatura | `90166008d8e7 :: div:-\|table:print-only\|div:-\|table:-` | 0.97 | 0.00 | segmentacao |
| Decisão_Monocrática_Terminativa_Com_Resolução_de_Mérito | assinatura | `fdf5c2360cd7 :: div:-\|table:print-only\|table:-` | 0.97 | 0.00 | segmentacao |
| Decisão_Extintiva_em_Recurso_Inominado | assinatura | `90166008d8e7 :: div:-\|table:print-only\|div:-\|table:-` | 0.96 | 0.00 | segmentacao |
| Certidão_de_Inspeção | marcador | `Vistos` | 0.95 | 0.00 | segmentacao |
| Despacho_de_Inspeção | marcador | `Vistos` | 0.95 | 0.00 | segmentacao |
| Certidão_de_Intimação_por_Aplicativo_Whatsapp | marcador | `CERTIFICO` | 0.94 | 0.00 | segmentacao |
| Certidão_de_Intimação_por_Aplicativo_Whatsapp | marcador | `Certifico` | 0.94 | 0.00 | segmentacao |
| Juízo_de_Admissibilidade_de_Recurso_Extraordinário | marcador | `Vistos` | 0.93 | 0.00 | segmentacao |
| Admissibilidade_do_Pedido_de_Uniformização | marcador | `DECIDO` | 0.90 | 0.00 | segmentacao |
| Admissibilidade_do_Pedido_de_Uniformização | marcador | `Decido` | 0.90 | 0.00 | segmentacao |
| Certidão | marcador | `CERTIFICO` | 0.90 | 0.00 | segmentacao |
| Certidão | marcador | `Certifico` | 0.90 | 0.00 | segmentacao |
| Sentença_Extinção_Fiscal | marcador | `DECIDO` | 0.90 | 0.00 | segmentacao |
| Sentença_Extinção_Fiscal | marcador | `Decido` | 0.90 | 0.00 | segmentacao |
| Sentença_Extinção_Fiscal | marcador | `Publique-se` | 0.90 | 0.00 | segmentacao |
| Sentença_tipo_A | assinatura | `fdf5c2360cd7 :: div:-\|table:print-only\|table:-` | 0.90 | 0.00 | segmentacao |
| Sentença_Extinção_Fiscal | marcador | `FUNDAMENTO` | 0.89 | 0.00 | segmentacao |
| Sentença_tipo_B | assinatura | `fdf5c2360cd7 :: div:-\|table:print-only\|table:-` | 0.88 | 0.00 | segmentacao |
| Sentença_Extinção_Fiscal | assinatura | `fdf5c2360cd7 :: div:-\|table:print-only\|table:-` | 0.86 | 0.00 | segmentacao |
| Admissibilidade_do_Pedido_de_Uniformização | marcador | `Relatório` | 0.85 | 0.00 | segmentacao |
| Juízo_de_Admissibilidade_de_Recurso_Extraordinário | assinatura | `fdf5c2360cd7 :: div:-\|table:print-only\|table:-` | 0.85 | 0.00 | segmentacao |
| Sentença_Extintiva | assinatura | `fdf5c2360cd7 :: div:-\|table:print-only\|table:-` | 0.82 | 0.00 | segmentacao |
| Sentença_tipo_A | marcador | `Relatório` | 0.82 | 0.00 | segmentacao |
| Sentença_tipo_A | marcador | `DISPOSITIVO` | 0.81 | 0.00 | segmentacao |
| Decisão_de_Admissibilidade_do_Recurso | marcador | `DISPOSITIVO` | 0.80 | 0.00 | segmentacao |
| Decisão_de_Admissibilidade_do_Recurso | assinatura | `d235f4a26e1f :: p:-*3\|div:-\|p:-*36\|table:-` | 0.80 | 0.00 | segmentacao |
| Sentença_Extintiva | marcador | `FUNDAMENTO` | 0.79 | 0.00 | segmentacao |
| Termo_de_penhora | assinatura | `fdf5c2360cd7 :: div:-\|table:print-only\|table:-` | 0.78 | 0.00 | segmentacao |
| Certidão_de_movimentação_processual_-_Sobrestamento | marcador | `CERTIFICO` | 0.76 | 0.00 | segmentacao |
| Certidão_de_movimentação_processual_-_Sobrestamento | marcador | `Certifico` | 0.76 | 0.00 | segmentacao |
| Admissibilidade_do_Pedido_de_Uniformização | marcador | `Cumpra-se` | 0.75 | 0.00 | segmentacao |
| Certidão_de_Autoinspeção | marcador | `Vistos` | 0.75 | 0.00 | segmentacao |
| Decisão_Monocrática_Terminativa_Com_Resolução_de_Mérito | marcador | `Relatório` | 0.75 | 0.00 | segmentacao |
| Juízo_de_Admissibilidade_de_Recurso_Extraordinário | marcador | `DECIDO` | 0.73 | 0.00 | segmentacao |
| Juízo_de_Admissibilidade_de_Recurso_Extraordinário | marcador | `Decido` | 0.73 | 0.00 | segmentacao |
| Sentença_tipo_M | marcador | `DECIDO` | 0.72 | 0.00 | segmentacao |
| Sentença_tipo_M | marcador | `Decido` | 0.72 | 0.00 | segmentacao |
| Sentença | marcador | `Relatório` | 0.71 | 0.00 | segmentacao |
| Sentença_tipo_C | marcador | `Publique-se` | 0.70 | 0.00 | segmentacao |
| Sentença_tipo_B | marcador | `Publique-se` | 0.69 | 0.00 | segmentacao |
| Sentença_tipo_M | marcador | `Relatório` | 0.68 | 0.00 | segmentacao |
| Despacho_de_mero_expediente | assinatura | `14df6888603a :: div:-*2\|table:-` | 0.67 | 0.00 | segmentacao |
| Sentença_tipo_C | marcador | `Relatório` | 0.66 | 0.00 | segmentacao |
| Certidão_de_retificação_de_movimentação_processual | marcador | `CERTIFICO` | 0.66 | 0.00 | segmentacao |
| Certidão_de_retificação_de_movimentação_processual | marcador | `Certifico` | 0.66 | 0.00 | segmentacao |
| Juízo_de_Admissibilidade_de_Recurso_Extraordinário | marcador | `DISPOSITIVO` | 0.64 | 0.00 | segmentacao |
| Certidão_de_retificação_de_movimentação_processual | assinatura | `fdf5c2360cd7 :: div:-\|table:print-only\|table:-` | 0.64 | 0.00 | segmentacao |
| Sentença_tipo_A | marcador | `Vistos` | 0.64 | 0.00 | segmentacao |
| Sentença_tipo_M | marcador | `FUNDAMENTO` | 0.64 | 0.00 | segmentacao |
| Decisão_Monocrática_Terminativa_Com_Resolução_de_Mérito | marcador | `FUNDAMENTO` | 0.62 | 0.00 | segmentacao |
| Sentença | marcador | `Publique-se` | 0.61 | 0.00 | segmentacao |
| Acórdão | marcador | `DISPOSITIVO` | 0.59 | 0.00 | segmentacao |
| Decisão_Monocrática_Terminativa_Sem_Resolução_de_Mérito | marcador | `FUNDAMENTO` | 0.59 | 0.00 | segmentacao |
| Juízo_de_Admissibilidade_de_Recurso_Especial | marcador | `DECIDO` | 0.57 | 0.00 | segmentacao |
| Juízo_de_Admissibilidade_de_Recurso_Especial | marcador | `Decido` | 0.57 | 0.00 | segmentacao |
| Juízo_de_Admissibilidade_de_Recurso_Especial | marcador | `FUNDAMENTO` | 0.57 | 0.00 | segmentacao |
| Certidão_de_movimentação_processual_-_Sobrestamento | assinatura | `90166008d8e7 :: div:-\|table:print-only\|div:-\|table:-` | 0.56 | 0.00 | segmentacao |
| Decisão_Monocrática_Terminativa_Com_Resolução_de_Mérito | marcador | `DECIDO` | 0.56 | 0.00 | segmentacao |
| Decisão_Monocrática_Terminativa_Com_Resolução_de_Mérito | marcador | `Decido` | 0.56 | 0.00 | segmentacao |
| Decisão_Monocrática_Terminativa_Sem_Resolução_de_Mérito | marcador | `Relatório` | 0.56 | 0.00 | segmentacao |
| Sentença_tipo_A | marcador | `Publique-se` | 0.56 | 0.00 | segmentacao |
| Juízo_de_Admissibilidade_de_Recurso_Extraordinário | marcador | `FUNDAMENTO` | 0.56 | 0.00 | segmentacao |
| Certidão_de_levantamento_de_sobrestamento | marcador | `CERTIFICO` | 0.55 | 0.00 | segmentacao |
| Certidão_de_levantamento_de_sobrestamento | marcador | `Certifico` | 0.55 | 0.00 | segmentacao |
| Sentença_tipo_A | marcador | `FUNDAMENTO` | 0.55 | 0.00 | segmentacao |
| Decisão_Monocrática_Terminativa_Sem_Resolução_de_Mérito | marcador | `Vistos` | 0.54 | 0.00 | segmentacao |
| Sentença | marcador | `DECIDO` | 0.54 | 0.00 | segmentacao |
| Sentença | marcador | `Decido` | 0.54 | 0.00 | segmentacao |
| Sentença_tipo_C | marcador | `DECIDO` | 0.54 | 0.00 | segmentacao |
| Sentença_tipo_C | marcador | `Decido` | 0.54 | 0.00 | segmentacao |
| Sentença_tipo_M | marcador | `Publique-se` | 0.54 | 0.00 | segmentacao |
| Acórdão | marcador | `FUNDAMENTO` | 0.53 | 0.00 | segmentacao |
| Decisão_Monocrática_Terminativa_Com_Resolução_de_Mérito | marcador | `DISPOSITIVO` | 0.53 | 0.00 | segmentacao |
| Sentença_tipo_C | marcador | `FUNDAMENTO` | 0.53 | 0.00 | segmentacao |
| Sentença_tipo_B | marcador | `Relatório` | 0.51 | 0.00 | segmentacao |
| Certidão_de_Autoinspeção | assinatura | `753861137904 :: div:-*3\|p:bold-smaller*7\|p:-*9\|table:-` | 0.50 | 0.00 | segmentacao |
| Sentença_tipo_A | marcador | `DECIDO` | 0.50 | 0.00 | segmentacao |
| Sentença_tipo_A | marcador | `Decido` | 0.50 | 0.00 | segmentacao |
| Decisão_Monocrática_Terminativa_Com_Resolução_de_Mérito | marcador | `Vistos` | 0.49 | 0.00 | segmentacao |
| Informação_de_Irregularidade | marcador | `Relatório` | 0.49 | 0.00 | segmentacao |
| Certidão_de_levantamento_de_sobrestamento | assinatura | `90166008d8e7 :: div:-\|table:print-only\|div:-\|table:-` | 0.47 | 0.00 | segmentacao |
| Juízo_de_Admissibilidade_de_Recurso_Extraordinário | marcador | `Relatório` | 0.47 | 0.00 | segmentacao |
| Admissibilidade_do_Pedido_de_Uniformização | marcador | `DISPOSITIVO` | 0.46 | 0.00 | segmentacao |
| Decisão_Monocrática_Terminativa_Sem_Resolução_de_Mérito | marcador | `DECIDO` | 0.45 | 0.00 | segmentacao |
| Decisão_Monocrática_Terminativa_Sem_Resolução_de_Mérito | marcador | `Decido` | 0.45 | 0.00 | segmentacao |
| Decisão_Monocrática_Terminativa_Sem_Resolução_de_Mérito | marcador | `DISPOSITIVO` | 0.45 | 0.00 | segmentacao |
| Decisão_Terminativa | marcador | `Vistos` | 0.45 | 0.00 | segmentacao |
| Certidão_de_Decurso_de_Prazo | assinatura | `327bd9780596 :: div:-*3\|p:bold-smaller*8\|p:-\|p:bold-smaller\|p:-*9\|table:-` | 0.44 | 0.00 | segmentacao |
| Despacho_de_Inspeção | assinatura | `2d96e47659aa :: div:-*3\|p:bold-smaller*10\|p:-*7\|table:-` | 0.44 | 0.00 | segmentacao |
| Sentença | marcador | `DISPOSITIVO` | 0.44 | 0.00 | segmentacao |
| Juízo_de_Admissibilidade_de_Recurso_Especial | marcador | `DISPOSITIVO` | 0.43 | 0.00 | segmentacao |
| Decisão_Terminativa | marcador | `FUNDAMENTO` | 0.42 | 0.00 | segmentacao |
| Sentença | marcador | `FUNDAMENTO` | 0.42 | 0.00 | segmentacao |
| Decisão_Terminativa | marcador | `Cumpra-se` | 0.41 | 0.00 | segmentacao |
| Sentença | marcador | `Vistos` | 0.41 | 0.00 | segmentacao |
| Decisão_Terminativa | marcador | `DECIDO` | 0.40 | 0.00 | segmentacao |
| Decisão_Terminativa | marcador | `Decido` | 0.40 | 0.00 | segmentacao |
| Interlocutória | marcador | `Vistos` | 0.40 | 0.00 | segmentacao |
| Certidão_de_Intimação | assinatura | `fdf5c2360cd7 :: div:-\|table:print-only\|table:-` | 0.39 | 0.00 | segmentacao |
| Decisão_Terminativa | marcador | `Relatório` | 0.38 | 0.00 | segmentacao |
| Sentença_tipo_M | marcador | `DISPOSITIVO` | 0.38 | 0.00 | segmentacao |
| Informação_de_Irregularidade | assinatura | `fdf5c2360cd7 :: div:-\|table:print-only\|table:-` | 0.36 | 0.00 | segmentacao |
| Admissibilidade_do_Pedido_de_Uniformização | assinatura | `fdf5c2360cd7 :: div:-\|table:print-only\|table:-` | 0.35 | 0.00 | segmentacao |
| Certidão_Trânsito_em_Julgado | assinatura | `90166008d8e7 :: div:-\|table:print-only\|div:-\|table:-` | 0.34 | 0.00 | segmentacao |
| Certidão_de_Decurso_de_Prazo | assinatura | `57919dabf0b1 :: div:-*5\|p:bold-smaller*9\|p:-*2\|div:-\|p:-*15\|table:-` | 0.33 | 0.00 | segmentacao |
| Despacho_de_mero_expediente | marcador | `Cumpra-se` | 0.33 | 0.00 | segmentacao |
| Certidão_de_Intimação | assinatura | `e80059451fb4 :: p:-\|p:MsoNormal*5\|p:-\|table:-` | 0.32 | 0.00 | segmentacao |
| Certidão | assinatura | `fdf5c2360cd7 :: div:-\|table:print-only\|table:-` | 0.31 | 0.00 | segmentacao |
| Certidão_de_Inspeção | assinatura | `90166008d8e7 :: div:-\|table:print-only\|div:-\|table:-` | 0.31 | 0.00 | segmentacao |
| Certidão_de_Intimação_por_Aplicativo_Whatsapp | assinatura | `15ebf5adc09b :: p:MsoNormal*3\|p:bold-smaller\|p:-\|p:bold-smaller\|p:-\|p:bo...` | 0.31 | 0.00 | segmentacao |
| Sentença_tipo_M | marcador | `Vistos` | 0.31 | 0.00 | segmentacao |
| Acórdão | assinatura | `cbf758e70f37 :: div:-*6\|p:bold-smaller*9\|p:-*7\|div:-*2\|p:-*36` | 0.29 | 0.00 | segmentacao |
| Decisão | assinatura | `fdf5c2360cd7 :: div:-\|table:print-only\|table:-` | 0.29 | 0.00 | segmentacao |
| Informação_de_Irregularidade | assinatura | `548a64e95824 :: div:-*3\|table:-` | 0.29 | 0.00 | segmentacao |
| Certidão_de_Intimação | assinatura | `19b7f129bf57 :: div:-*6\|p:bold-smaller*7\|p:-*2\|p:MsoNormal*4\|p:-\|table:-` | 0.29 | 0.00 | segmentacao |
| Certidão_de_Inspeção | assinatura | `e3dd816b078b :: div:-*3\|p:bold-smaller*7\|div:-\|p:-*10\|table:-` | 0.28 | 0.00 | segmentacao |
| Certidão_de_Intimação_por_Aplicativo_Whatsapp | assinatura | `fdf5c2360cd7 :: div:-\|table:print-only\|table:-` | 0.28 | 0.00 | segmentacao |
| Certidão_de_retificação_de_movimentação_processual | assinatura | `e3dd816b078b :: div:-*3\|p:bold-smaller*7\|div:-\|p:-*10\|table:-` | 0.27 | 0.00 | segmentacao |
| Despacho | assinatura | `fdf5c2360cd7 :: div:-\|table:print-only\|table:-` | 0.26 | 0.00 | segmentacao |
| Certidão_de_Autoinspeção | assinatura | `55eebf6f4bf3 :: div:-*3\|p:bold-smaller*7\|p:-*12\|table:-` | 0.25 | 0.00 | segmentacao |
| Despacho_de_Prevenção | assinatura | `fdf5c2360cd7 :: div:-\|table:print-only\|table:-` | 0.25 | 0.00 | segmentacao |
| Decisão_Terminativa | assinatura | `14df6888603a :: div:-*2\|table:-` | 0.24 | 0.00 | segmentacao |
| Certidão_de_Intimação_por_Aplicativo_Whatsapp | assinatura | `42f167f439c0 :: div:-*3\|p:-*5\|table:-` | 0.23 | 0.00 | segmentacao |
| Despacho_de_Inspeção | assinatura | `90166008d8e7 :: div:-\|table:print-only\|div:-\|table:-` | 0.23 | 0.00 | segmentacao |
| Despacho_de_mero_expediente | assinatura | `d7797a53e4ff :: p:-*4\|p:MsoNormal*17\|p:MsoPlainText\|p:MsoNormal\|p:MsoPlai...` | 0.22 | 0.00 | segmentacao |
| Termo_de_audiência | assinatura | `fdf5c2360cd7 :: div:-\|table:print-only\|table:-` | 0.21 | 0.00 | segmentacao |
| Decisão_de_Admissibilidade_do_Recurso | assinatura | `bbd34d61836d :: p:-*2\|div:-\|p:-*57` | 0.20 | 0.00 | segmentacao |
| Acórdão | assinatura | `8d572f690dad :: div:-*6\|p:bold-smaller*9\|p:-*6\|div:-\|p:-*38` | 0.19 | 0.00 | segmentacao |
| Certidão_Trânsito_em_Julgado | assinatura | `02e8268aec10 :: div:-*5\|p:bold-smaller*9\|p:-*2\|div:-\|p:-*11\|table:-` | 0.19 | 0.00 | segmentacao |
| Certidão_de_levantamento_de_sobrestamento | assinatura | `0cc84338f710 :: div:-*3\|p:bold-smaller*7\|div:-\|p:-*9\|table:-` | 0.19 | 0.00 | segmentacao |
| Sentença | assinatura | `fdf5c2360cd7 :: div:-\|table:print-only\|table:-` | 0.16 | 0.00 | segmentacao |
| Sentença_Extintiva | assinatura | `90166008d8e7 :: div:-\|table:print-only\|div:-\|table:-` | 0.16 | 0.00 | segmentacao |
| Acórdão | assinatura | `fdf5c2360cd7 :: div:-\|table:print-only\|table:-` | 0.15 | 0.00 | segmentacao |
| Certidão_Trânsito_em_Julgado | assinatura | `fdf5c2360cd7 :: div:-\|table:print-only\|table:-` | 0.15 | 0.00 | segmentacao |

## Por tipo
### Acórdão (n=80)
- base64: 98.8% · html: 100.0%
- chars teor (p50/p90): 11889 / 26902
- títulos: `R E L A T Ó R I O` (54%), `R E L A T Ó R I O O` (15%), `R E L A T Ó R I O A` (6%), `A R E L A T Ó R I O A` (2%), `V O T O` (2%)
- marcadores: `Vistos` (100%), `Relatório` (100%), `DISPOSITIVO` (59%), `FUNDAMENTO` (52%), `DECIDO` (11%), `Decido` (11%), `Defiro` (11%), `Publique-se` (9%)
- cluster top: `cbf758e70f37` (29%) `div:-*6|p:bold-smaller*9|p:-*7|div:-*2|p:-*36`

### Admissibilidade_do_Pedido_de_Uniformização (n=80)
- base64: 100.0% · html: 100.0%
- chars teor (p50/p90): 5283 / 11073
- títulos: `D E C I S Ã O` (65%), `N D E C I S Ã O` (1%)
- marcadores: `Vistos` (100%), `DECIDO` (90%), `Decido` (90%), `Relatório` (85%), `Cumpra-se` (75%), `DISPOSITIVO` (46%), `FUNDAMENTO` (26%), `INTIME-SE` (5%)
- cluster top: `fdf5c2360cd7` (35%) `div:-|table:print-only|table:-`

### Ato_Ordinatório (n=80)
- base64: 92.5% · html: 100.0%
- chars teor (p50/p90): 941 / 2130
- títulos: `A T O O R D I N A T Ó R I O` (44%), `A A T O O R D I N A T Ó R I O I N T I M A Ç Ã O D A P A U T A D E J U L G A M E N T O O` (1%)
- marcadores: `INTIME-SE` (11%), `Intime-se` (11%), `CERTIFICO` (9%), `Certifico` (9%), `FUNDAMENTO` (4%), `Publique-se` (1%)
- cluster top: `fdf5c2360cd7` (14%) `div:-|table:print-only|table:-`

### Certidão (n=80)
- base64: 88.8% · html: 100.0%
- chars teor (p50/p90): 768 / 1171
- títulos: `C E R T I D Ã O` (29%), `C E R T I D Ã O D E J U N T A D A` (8%), `C E R T I F I C A Ç Ã O A U T O M Á T I C A` (1%), `C E R T I D Ã O D E R E C E B I M E N T O E C U S T A S` (1%)
- marcadores: `CERTIFICO` (90%), `Certifico` (90%), `Homologo` (1%), `Relatório` (1%)
- cluster top: `fdf5c2360cd7` (31%) `div:-|table:print-only|table:-`

### Certidão_Trânsito_em_Julgado (n=80)
- base64: 97.5% · html: 100.0%
- chars teor (p50/p90): 770 / 1050
- títulos: `C E R T I D Ã O D E T R Â N S I T O E M J U` (26%), `C E R T I D Ã O` (6%), `C E R T I D Ã O D E T R Â N S I T O E M J U L G A D O` (6%), `A C E R T I D Ã O D E T R Â N S I T O E M J U L G A D O` (1%), `B C E R T I D Ã O` (1%)
- marcadores: `CERTIFICO` (99%), `Certifico` (99%), `DISPOSITIVO` (2%), `Relatório` (1%)
- cluster top: `90166008d8e7` (34%) `div:-|table:print-only|div:-|table:-`

### Certidão_de_Correição (n=80)
- base64: 0.0% · html: 100.0%
- chars teor (p50/p90): 328 / 355
- marcadores: `Vistos` (100%)
- cluster top: `548a64e95824` (100%) `div:-*3|table:-`

### Certidão_de_Inspeção (n=80)
- base64: 41.2% · html: 100.0%
- chars teor (p50/p90): 589 / 782
- títulos: `C E R T I D Ã O D E I N S P E Ç Ã O` (60%), `C E R T I D Ã O` (4%), `V I S T O S` (1%)
- marcadores: `Vistos` (95%), `CERTIFICO` (1%), `Certifico` (1%)
- cluster top: `90166008d8e7` (31%) `div:-|table:print-only|div:-|table:-`

### Certidão_de_Intimação_por_Aplicativo_Whatsapp (n=80)
- base64: 100.0% · html: 100.0%
- chars teor (p50/p90): 711 / 827
- títulos: `C E R T I D Ã O D E I N T I M A Ç Ã O P O R A P L I C A T I V O W H A T S A P P` (32%), `C E R T I D Ã O` (5%)
- marcadores: `CERTIFICO` (94%), `Certifico` (94%)
- cluster top: `15ebf5adc09b` (31%) `p:MsoNormal*3|p:bold-smaller|p:-|p:bold-smaller|p:-|p:bold-smaller|p:-|p:bold-smaller|p:-|p:bold-sma`

### Certidão_de_levantamento_de_sobrestamento (n=80)
- base64: 90.0% · html: 100.0%
- chars teor (p50/p90): 680 / 847
- títulos: `C E R T I D Ã O` (35%), `A C E R T I D Ã O` (2%)
- marcadores: `CERTIFICO` (55%), `Certifico` (55%)
- cluster top: `90166008d8e7` (48%) `div:-|table:print-only|div:-|table:-`

### Certidão_de_movimentação_processual_-_Sobrestamento (n=80)
- base64: 90.0% · html: 100.0%
- chars teor (p50/p90): 736 / 869
- títulos: `C E R T I D Ã O` (25%)
- marcadores: `CERTIFICO` (76%), `Certifico` (76%)
- cluster top: `90166008d8e7` (56%) `div:-|table:print-only|div:-|table:-`

### Certidão_de_transmissão_de_ofício_requisitório (n=80)
- base64: 83.8% · html: 100.0%
- chars teor (p50/p90): 706 / 822
- títulos: `C E R T I D Ã O D E T R A N S M I S S Ã O D E O F Í C I O R E Q U I S I T Ó R I O` (100%)
- marcadores: `CERTIFICO` (100%), `Certifico` (100%)
- cluster top: `9e7ad0a0655a` (100%) `div:-*3|p:bold-smaller*8|p:-*13|table:-`

### Decisão (n=80)
- base64: 86.2% · html: 100.0%
- chars teor (p50/p90): 2206 / 6434
- títulos: `D E C I S Ã O` (42%), `D E C I S Ã O I` (1%), `D E C I S Ã O A` (1%), `R E S O L V E M` (1%)
- marcadores: `INTIME-SE` (41%), `Intime-se` (41%), `Defiro` (30%), `Indefiro` (25%), `Cumpra-se` (21%), `DECIDO` (20%), `Decido` (20%), `Vistos` (20%)
- cluster top: `fdf5c2360cd7` (29%) `div:-|table:print-only|table:-`

### Decisão_Extintiva (n=80)
- base64: 100.0% · html: 100.0%
- chars teor (p50/p90): 4308 / 4380
- marcadores: `Vistos` (100%), `DECIDO` (100%), `Decido` (100%), `Relatório` (100%), `DISPOSITIVO` (100%)
- cluster top: `90166008d8e7` (98%) `div:-|table:print-only|div:-|table:-`

### Decisão_Extintiva_em_Recurso_Inominado (n=80)
- base64: 100.0% · html: 100.0%
- chars teor (p50/p90): 10658 / 10808
- marcadores: `DISPOSITIVO` (100%)
- cluster top: `90166008d8e7` (96%) `div:-|table:print-only|div:-|table:-`

### Decisão_Monocrática_Terminativa_Com_Resolução_de_Mérito (n=80)
- base64: 100.0% · html: 100.0%
- chars teor (p50/p90): 10483 / 34223
- marcadores: `Relatório` (75%), `FUNDAMENTO` (62%), `DECIDO` (56%), `Decido` (56%), `DISPOSITIVO` (52%), `Vistos` (49%), `Publique-se` (15%), `INTIME-SE` (14%)
- cluster top: `fdf5c2360cd7` (98%) `div:-|table:print-only|table:-`

### Decisão_Monocrática_Terminativa_Sem_Resolução_de_Mérito (n=80)
- base64: 100.0% · html: 100.0%
- chars teor (p50/p90): 6300 / 23548
- títulos: `D E C I D O` (2%)
- marcadores: `FUNDAMENTO` (59%), `Relatório` (56%), `Vistos` (54%), `DECIDO` (45%), `Decido` (45%), `DISPOSITIVO` (45%), `Publique-se` (16%), `Int.` (12%)
- cluster top: `fdf5c2360cd7` (99%) `div:-|table:print-only|table:-`

### Decisão_Terminativa (n=80)
- base64: 65.0% · html: 100.0%
- chars teor (p50/p90): 3881 / 14777
- títulos: `D E C I S Ã O` (51%), `D E C I S Ã O O` (5%), `A D E C I S Ã O` (1%), `D E C I S Ã O I` (1%)
- marcadores: `Vistos` (45%), `FUNDAMENTO` (42%), `Cumpra-se` (41%), `DECIDO` (40%), `Decido` (40%), `Relatório` (38%), `INTIME-SE` (24%), `Intime-se` (24%)
- cluster top: `14df6888603a` (24%) `div:-*2|table:-`

### Despacho (n=80)
- base64: 93.8% · html: 100.0%
- chars teor (p50/p90): 1062 / 1980
- títulos: `D E S P A C H O` (42%), `D E S P A C H O O` (2%), `A D E S P A C H O` (1%)
- marcadores: `INTIME-SE` (39%), `Intime-se` (39%), `Int.` (36%), `Cumpra-se` (22%), `Defiro` (16%), `Vistos` (10%), `Homologo` (5%), `FUNDAMENTO` (4%)
- cluster top: `fdf5c2360cd7` (26%) `div:-|table:print-only|table:-`

### Despacho_de_Inspeção (n=80)
- base64: 65.0% · html: 100.0%
- chars teor (p50/p90): 584 / 775
- títulos: `D E S P A C H O D E I N S P E Ç Ã O` (68%), `D E C I S Ã O` (1%)
- marcadores: `Vistos` (95%)
- cluster top: `2d96e47659aa` (44%) `div:-*3|p:bold-smaller*10|p:-*7|table:-`

### Despacho_de_Prevenção (n=80)
- base64: 95.0% · html: 100.0%
- chars teor (p50/p90): 1038 / 1862
- títulos: `D E S P A C H O D E P R E V E N Ç Ã O` (61%), `D E S P A C H O` (1%)
- marcadores: `INTIME-SE` (31%), `Intime-se` (31%), `FUNDAMENTO` (26%), `Vistos` (10%), `Defiro` (9%), `Cumpra-se` (8%), `Int.` (5%), `DECIDO` (4%)
- cluster top: `fdf5c2360cd7` (25%) `div:-|table:print-only|table:-`

### Informação_de_Irregularidade (n=80)
- base64: 100.0% · html: 100.0%
- chars teor (p50/p90): 8271 / 10086
- títulos: `I N F O R M A Ç Ã O D E I R R E G U L A R I D A D E` (49%)
- marcadores: `Relatório` (49%), `INTIME-SE` (1%), `Intime-se` (1%)
- cluster top: `fdf5c2360cd7` (36%) `div:-|table:print-only|table:-`

### Intimação_de_Pauta (n=80)
- base64: 18.8% · html: 100.0%
- chars teor (p50/p90): 3149 / 3917
- títulos: `I N T I M A Ç Ã O D E P A U T A D E J U L G A M E N T O` (84%), `I N T I M A Ç Ã O D E P A U T A D E J U L G A M E N T O S` (10%), `I N T I M A` (2%), `A I N T I M A Ç Ã O D E P A U T A D E J U L G A M E N T O` (1%), `I N T I M A Ç Ã O D E P A U T A D E J U L G A M E N T O O` (1%)
- cluster top: `86dd99ef5fc8` (10%) `p:-*9|ul:-|li:-*4|p:-*2|p:Texto_Justificado_Recuo_Primeira_Linha*2|p:-*4|ul:-|li:-*3|p:-*3|ul:-|li:-`

### Sentença (n=80)
- base64: 83.8% · html: 100.0%
- chars teor (p50/p90): 7003 / 26816
- títulos: `S E N T E N Ç A` (52%), `S E N T E N Ç A A` (2%), `S E N T E N Ç A I` (2%), `S E N T E N Ç A E M E M B A R G O S A` (1%), `E M E N T A` (1%)
- marcadores: `Relatório` (71%), `Publique-se` (61%), `DECIDO` (54%), `Decido` (54%), `DISPOSITIVO` (44%), `FUNDAMENTO` (42%), `Vistos` (41%), `Defiro` (38%)
- cluster top: `fdf5c2360cd7` (16%) `div:-|table:print-only|table:-`

### Sentença_Extintiva (n=80)
- base64: 100.0% · html: 100.0%
- chars teor (p50/p90): 6867 / 7153
- títulos: `S E N T E N Ç A` (1%)
- marcadores: `DECIDO` (99%), `Decido` (99%), `Publique-se` (99%), `DISPOSITIVO` (99%), `FUNDAMENTO` (79%), `Defiro` (79%), `Vistos` (1%), `INTIME-SE` (1%)
- cluster top: `fdf5c2360cd7` (82%) `div:-|table:print-only|table:-`

### Sentença_Extinção_Fiscal (n=80)
- base64: 100.0% · html: 100.0%
- chars teor (p50/p90): 1372 / 3284
- títulos: `D E C I D O` (10%), `S E N T E N Ç A` (1%)
- marcadores: `Relatório` (100%), `DECIDO` (90%), `Decido` (90%), `INTIME-SE` (90%), `Intime-se` (90%), `Publique-se` (90%), `FUNDAMENTO` (89%), `Defiro` (10%)
- cluster top: `fdf5c2360cd7` (86%) `div:-|table:print-only|table:-`

### Sentença_tipo_A (n=80)
- base64: 100.0% · html: 100.0%
- chars teor (p50/p90): 15228 / 50060
- títulos: `S E N T E N Ç A` (6%), `E M E N T A` (2%), `S E N T E N Ç A I` (2%), `S E N T E N Ç A T I P O` (1%)
- marcadores: `Relatório` (82%), `DISPOSITIVO` (81%), `Vistos` (64%), `Publique-se` (56%), `FUNDAMENTO` (55%), `DECIDO` (50%), `Decido` (50%), `Defiro` (48%)
- cluster top: `fdf5c2360cd7` (90%) `div:-|table:print-only|table:-`

### Sentença_tipo_B (n=80)
- base64: 100.0% · html: 100.0%
- chars teor (p50/p90): 2496 / 4617
- títulos: `S E N T E N Ç A` (2%)
- marcadores: `Publique-se` (69%), `Relatório` (51%), `FUNDAMENTO` (22%), `Vistos` (21%), `DECIDO` (16%), `Decido` (16%), `DISPOSITIVO` (14%), `INTIME-SE` (10%)
- cluster top: `fdf5c2360cd7` (88%) `div:-|table:print-only|table:-`

### Sentença_tipo_C (n=80)
- base64: 100.0% · html: 100.0%
- chars teor (p50/p90): 2381 / 5866
- marcadores: `Publique-se` (70%), `Relatório` (66%), `DECIDO` (54%), `Decido` (54%), `FUNDAMENTO` (52%), `Vistos` (28%), `INTIME-SE` (16%), `Intime-se` (16%)
- cluster top: `fdf5c2360cd7` (100%) `div:-|table:print-only|table:-`

### Sentença_tipo_M (n=80)
- base64: 100.0% · html: 100.0%
- chars teor (p50/p90): 3875 / 9010
- marcadores: `DECIDO` (72%), `Decido` (72%), `Relatório` (68%), `FUNDAMENTO` (64%), `Publique-se` (54%), `DISPOSITIVO` (38%), `Vistos` (31%), `INTIME-SE` (10%)
- cluster top: `fdf5c2360cd7` (100%) `div:-|table:print-only|table:-`

### Termo_de_audiência (n=80)
- base64: 80.0% · html: 100.0%
- chars teor (p50/p90): 2461 / 5595
- títulos: `T E R M O D E A U D I Ê N C I A` (56%), `T E R M O D E A U D I Ê N C I A A` (1%)
- marcadores: `Defiro` (15%), `DISPOSITIVO` (9%), `INTIME-SE` (8%), `Intime-se` (8%), `CERTIFICO` (6%), `Certifico` (6%), `Vistos` (5%), `Homologo` (4%)
- cluster top: `fdf5c2360cd7` (21%) `div:-|table:print-only|table:-`

### Juízo_de_Admissibilidade_de_Recurso_Extraordinário (n=59)
- base64: 89.8% · html: 100.0%
- chars teor (p50/p90): 4701 / 6559
- títulos: `D E C I D O` (7%)
- marcadores: `Vistos` (93%), `DECIDO` (73%), `Decido` (73%), `DISPOSITIVO` (64%), `FUNDAMENTO` (56%), `Relatório` (47%), `Int.` (7%), `Cumpra-se` (5%)
- cluster top: `fdf5c2360cd7` (85%) `div:-|table:print-only|table:-`

### Certidão_de_retificação_de_movimentação_processual (n=56)
- base64: 100.0% · html: 100.0%
- chars teor (p50/p90): 805 / 1077
- marcadores: `CERTIFICO` (66%), `Certifico` (66%)
- cluster top: `fdf5c2360cd7` (64%) `div:-|table:print-only|table:-`

### Certidão_de_Intimação (n=28)
- base64: 67.9% · html: 100.0%
- chars teor (p50/p90): 788 / 1036
- marcadores: `CERTIFICO` (100%), `Certifico` (100%)
- cluster top: `fdf5c2360cd7` (39%) `div:-|table:print-only|table:-`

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

### Certidão_de_Autoinspeção (n=8)
- base64: 75.0% · html: 100.0%
- chars teor (p50/p90): 524 / 551
- títulos: `C E R T I D Ã O D E I N S P E Ç Ã O` (25%)
- marcadores: `Vistos` (75%), `CERTIFICO` (25%), `Certifico` (25%)
- cluster top: `753861137904` (50%) `div:-*3|p:bold-smaller*7|p:-*9|table:-`

### Juízo_de_Admissibilidade_de_Recurso_Especial (n=7)
- base64: 0.0% · html: 100.0%
- chars teor (p50/p90): 5715 / 11461
- títulos: `D E C I D O` (14%)
- marcadores: `DECIDO` (57%), `Decido` (57%), `Int.` (57%), `FUNDAMENTO` (57%), `DISPOSITIVO` (43%), `Vistos` (14%), `Homologo` (14%)
- cluster top: `14df6888603a` (100%) `div:-*2|table:-`

### Certidão_de_Baixa_em_Diligência_Conciliação (n=5)
- base64: 100.0% · html: 100.0%
- chars teor (p50/p90): 577 / 645
- títulos: `C E R T I D Ã O` (100%)
- marcadores: `CERTIFICO` (100%), `Certifico` (100%)
- cluster top: `fc6d8e148203` (100%) `div:-*5|p:bold-smaller*2|p:-*3|div:-|p:-*12|table:-`

### Certidão_de_Traslado (n=5)
- base64: 100.0% · html: 100.0%
- chars teor (p50/p90): 801 / 965
- marcadores: `CERTIFICO` (100%), `Certifico` (100%)
- cluster top: `fdf5c2360cd7` (100%) `div:-|table:print-only|table:-`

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

### Sentença_de_Extinção (n=1)
- base64: 100.0% · html: 100.0%
- chars teor (p50/p90): 8024 / 8024
- marcadores: `Publique-se` (100%), `Relatório` (100%), `FUNDAMENTO` (100%), `DISPOSITIVO` (100%), `Homologo` (100%)
- cluster top: `fdf5c2360cd7` (100%) `div:-|table:print-only|table:-`

## Uso sugerido
- `selector` / `classe` → estratégia `bs4_main_content` na extração
- `marcador` / `assinatura` → `detectar_blocos_estrutura` na segmentação
- `titulo` → inventário / rótulo fraco auxiliar
