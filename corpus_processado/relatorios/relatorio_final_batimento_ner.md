# Relatório final — conformidade dos pseudo-labels NER

**Universo:** 26510 casos de `batimento_label/` (todos originalmente `MATCH_PARCIAL`).  
**Pergunta:** quantos pseudo-labels estão **inadequados** em relação aos que agora têm **match total**.  
**Fontes:** `_resumo_revalidacao.json`, `_resumo_ataque.json`, `_resumo_ataque_list.json`, `ataque_list_placar.json`, `diagnostico_match_parcial_12661.md`.  
**Data do placar:** pós revalidação dict + ataque dict + ataque list (sem regenerar batimento).

---

## Diagnóstico

Dos **26510** pares pseudo-label ↔ documento auditados, **21150 (79,8%)** foram promovidos a `MATCH_TOTAL` nas revalidações — parser e pseudo-label alinhados nos três eixos (ativo, passivo, advogado). Restam **5360 (20,2%)** ainda `MATCH_PARCIAL`: pseudo-label **não conforme** / não confirmado totalmente pelo parser ou pelo texto.

| Situação | Qtd | % dos 26510 |
|---|---:|---:|
| Pseudo-label adequado (MATCH_TOTAL agora) | 21150 | 79,8% |
| Pseudo-label inadequado / não conforme (ainda parcial) | 5360 | 20,2% |
| **Total** | **26510** | **100%** |

**Resposta direta:** **5360** pseudo-labels inadequados frente a **21150** com match total.

### Como os 21150 totais foram obtidos (fases)

| Fase | MATCH_TOTAL ganhos | Acumulado | Ainda parcial |
|---|---:|---:|---:|
| Batimento original | — | 0 | 26510 |
| 1. Revalidação schema **dict** (`batimento_label_revalidado`) | 12031 | 12031 | — |
| 2. Ataque **dict** residual (`…_ataque`) | 1818 | 13849 | 12661 |
| 3. Ataque schema **list** (`…_ataque_list`) | 7301 | **21150** | **5360** |

Check: 12031 + 1818 + 7301 = **21150**; 21150 + 5360 = **26510**.

---

## Análise de Similaridade

Composição do residual inadequado (**5360**). Tuplas = `(match_polo_ativo, match_polo_passivo, match_advogado)`.

| Cluster | Detalhes (A,P,Adv) | Qtd | % dos 5360 | Natureza |
|---|---|---:|---:|---|
| **B — TTF** advogado ausente no texto | `(T,T,F)` | **4133** | 77,1% | Polos ok; advogado só no Base64/label ou sem padrão `Advogado:` no HTML |
| **C — TFT** residual (list) | `(T,F,T)` | **1025** | 19,1% | Passivo falha (regex captura advogado / 1ª ocorrência errada; roles atípicos) |
| **F — FTF/TFF** lixo / incompleto | `(F,T,F)` + `(T,F,F)` | **107** | 2,0% | Capturas lixo ou só 1 polo |
| **D/E — FFT/FTT** residual pós-reparse | `(F,F,T)` + `(F,T,T)` | **62** | 1,2% | Polos ainda não batem após regex ampliada (list: 39+23) |
| **G — estrutural dict** | residual ataque dict | **33** | 0,6% | Roles LITISCONSORTE/ASSISTENTE/SUCEDIDO etc. excluídos do regex de propósito |
| **Total inadequado** | | **5360** | **100%** | |

Agrupamento operacional (mesmo placar):

| Origem | Qtd |
|---|---:|
| List fora do filtro de ataque (TTF+FTF+TFF) | 4240 |
| List processado, ainda parcial (TFT≈1025 + FFT 39 + FTT 23) | 1087 |
| Dict estrutural pós-ataque | 33 |
| **Soma** | **5360** |

**Síntese:** ~77% do inadequado é **TTF** (texto sem advogado explícito — falha de cobertura do documento, não do matcher de polos). ~19% é **TFT** residual (parser de passivo / papéis). O restante (~4%) é lixo, residual de reparse e 33 casos estruturais multi-parte.

Na corrida list, strata recuperáveis tiveram taxas altas (FFT 93,8%, FTT 98,0%); TFT só 10,0% — confirma que o gargalo residual recuperável é passivo/roles, não “falso negativo genérico”.

---

## Estratégia de Resolução

O que ainda falta (sem regenerar `batimento_label` em massa):

1. **TTF (4133)** — não forçar `MATCH_TOTAL`. Tratar advogado via pseudo-label / metadado; opcional matcher com skip de advogado para auditoria de polos. Útil como silver label de PARTES; advogado com confiança menor no texto.
2. **TFT residual (~1025)** — endurecer `PADRAO_PASSIVO`, validar OAB ≠ parte, `finditer`+score; papéis RECORRENTE/RECORRIDO, APELANTE/APELADO dominam o residual de roles.
3. **FTF/TFF (107)** — filtros anti-lixo no parser; não misturar no gold de treino.
4. **FFT/FTT residual (62)** — auditoria pontual de HTML/layout atípico; baixa prioridade em volume.
5. **Estrutural 33** — canal multi-parte / papéis estruturais; não promover a total frágil.

Prioridade de volume: **B (TTF) → C (TFT) → F → D/E/G**.

---

## Ação de Segmentação (treino NER)

| Faixa | Qtd | Uso recomendado |
|---|---:|---|
| **Gold / reforço forte** — `MATCH_TOTAL` (21150) | 21150 | Export NER principal: spans de polos + advogado confirmados no texto |
| **Silver polos** — TTF (4133) | 4133 | Treino/validação de PARTES (ativo/passivo); advogado só como label fraca ou excluído do loss de span |
| **Hold-out / debug parser** — TFT+FFT+FTT residual (~1087+ contagens) | ~1087 | Não misturar no gold até parser de passivo melhorar; amostra para regressão de regex |
| **Excluir / quarentena** — FTF/TFF + estrutural frágil | ~140 | Fora do treino supervised estrito; eventual multi-entidade depois |

Fluxo prático: segmentar corpus a partir dos stems em `batimento_label_revalidado*` + `…_ataque_list`, filtrar por `status_auditoria` e tupla de detalhes; escrever textos limpos em `corpus_processado/` sem sobrescrever coleta bruta.

---

## Arquivos de referência

- `batimento_label_revalidado/_resumo_revalidacao.json`
- `batimento_label_revalidado_ataque/_resumo_ataque.json`
- `batimento_label_revalidado_ataque_list/_resumo_ataque_list.json`
- `corpus_processado/relatorios/ataque_list_placar.json`
- `corpus_processado/relatorios/ataque_list_resultado.md`
- `corpus_processado/relatorios/diagnostico_match_parcial_12661.md`
- Este relatório: `corpus_processado/relatorios/relatorio_final_batimento_ner.md`
- JSON máquina: `corpus_processado/relatorios/relatorio_final_batimento_ner.json`
