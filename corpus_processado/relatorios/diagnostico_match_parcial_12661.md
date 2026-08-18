# Diagnóstico MATCH_PARCIAL residual (12661)

## Universo (disco)
- `batimento_label`: 26510
- MATCH_TOTAL promovidos (revalidado ∪ ataque): 13849
- Residual: **12661** = **12628** `list_of_dict|list_of_dict` + **33** dict pós-ataque

## Achado crítico
- Rematch com matcher atual + `batimento_label_contra` (sem reparse): **0/12628** → TOTAL.
- Reparse HTML `batimento_label_complemento` + matcher (amostra estratificada n=267, seed=42): **~7180/12628 (~56.9%)** tenderiam a TOTAL.
- Logo: schema list **não** é falso negativo do matcher; o gargalo é **parser/contra desatualizado** + lacunas reais.

## Extrapolação por detalhes originais (reparse)
- `(False, False, True)`: n=5041, taxa amostra=92.5%, est. promo≈4663, restam≈378
- `(False, True, True)`: n=2541, taxa amostra=97.5%, est. promo≈2477, restam≈64
- `(True, False, True)`: n=806, taxa amostra=5.0%, est. promo≈40, restam≈766
- `(True, True, False)`: n=4133, taxa amostra=0.0%, est. promo≈0, restam≈4133
- `(False, True, False)`: n=86, taxa amostra=0.0%, est. promo≈0, restam≈86
- `(True, False, False)`: n=21, taxa amostra=0.0%, est. promo≈0, restam≈21

## Clusters
| Cluster | ~Qtd | %/12661 | Natureza | Ação |
|---|---:|---:|---|---|
| A_reparse_recupera_polos | 7180 | 56.7% | Falso negativo operacional: contra antigo sem polos; regex atual recupera | Rodar ataque/reparse list→saída nova |
| B_ttf_adv_ausente_texto | 4133 | 32.6% | Polos ok; advogado só no Base64/label ou sem padrão Advogado: | Não forçar TOTAL; NER via label; matcher opcional skip adv |
| C_tft_passivo_eq_adv | 766 | 6.1% | Regex passivo captura advogado (RE: curto / 1ª ocorrência errada) | Endurecer PADRAO_PASSIVO; validar OAB≠parte; finditer+score |
| D_fft_reparse_residual | 378 | 3.0% | Mesmo com regex ampliada, polos não batem / layout atípico | Auditoria HTML + papéis fora do padrão |
| E_ftt_reparse_residual | 64 | 0.5% | Ativo ainda null/errado pós-reparse | Cobrir marcadores Juízo/Subseção vs parte real |
| F_ftf_tff_lixo | 107 | 0.8% | Capturas lixo (prazo, cláusula) ou 1 polo só | Filtros anti-lixo no parser |
| G_estrutural_33 | 33 | 0.3% | Roles LITISCONSORTE/ASSISTENTE/SUCEDIDO no passivo excluídos do regex de propósito | Canal multi-parte / papéis estruturais; não misturar com TOTAL frágil |

## Síntese FN vs falha real
- **Falso negativo operacional (reparse resolve)**: ~7180 (56.7%)
- **Falha real de parser / texto sem adv**: ~5448 list + 0 matcher-only ≈ 5448 (43.0%)
- **Residual estrutural (33)**: 33 (0.26%)
