# CLS-TF-00 — Perfil de Etiquetas e Complexidade (PPL) para Buckets de Fine-Tuning

Gera o perfil quantitativo de cada uma das **60 etiquetas** (`taxonomia_v1`) e de todos os **198.755 documentos de treino**, combinando indicadores estruturais, institucionais, de origem do rótulo e **pseudo-perplexidade (PPL)** do STJ IRIS pós-DAPT para guiar a construção dos buckets e do currículo do fine-tuning.

| Campo | Valor |
|---|---|
| Script | `novos_experimentos/classificacao/tipo_fino/perfil_etiquetas_finetuning.py` |
| Entradas principais | `resumo_experimentos/classificacao/template_250000/agressivo/taxonomia_v1/splits/` + `dapt_mlm_250000/profiling_corpus.jsonl` |
| Modelo referência PPL | `resumo_experimentos/base_comum/dapt_bert/modelo_stj` *(pós-DAPT imparcial; evita viés dos 47,5k docs vistos no TAPT)* |
| Saída JSON (etiquetas) | `resumo_experimentos/classificacao/tipo_fino/perfil_etiquetas/perfil_etiquetas_finetuning.json` |
| Saída CSV (tabela) | `resumo_experimentos/classificacao/tipo_fino/perfil_etiquetas/perfil_etiquetas_finetuning.csv` |
| Saída JSONL (docs treino) | `resumo_experimentos/classificacao/tipo_fino/perfil_etiquetas/docs_treino_com_complexidade.jsonl` |

---

## 1. Fundamentação científica dos indicadores

1. **Raridade vs. Memorização ($N_c$, $P_c$):** volume de documentos e processos únicos em `treino_60.jsonl`; suporte baixo não implica necessariamente classe difícil (*Feldman & Zhang, NeurIPS 2020*).
2. **Estereotipia vs. Heterogeneidade estrutural ($T_c/N_c$, `top5_template_share`, `pct_docs_em_singletons`):** mede concentração em templates deduplicados vs. texto livre redacional; classes fortemente padronizadas favorecem *shortcut learning* (*Lee et al., ACL 2022*).
3. **Dispersão entre categorias PJe ($N_{\text{eff}}(Y \mid c) = 2^{H(Y \mid c)}$):** Número Efetivo de Hill de ordem 1 (*Hill, 1973; Jost, 2006*). Separa atos monomodais ($N_{\text{eff}} \approx 1$) de atos polimórficos no PJe ($N_{\text{eff}} \ge 3$, espalhados entre Despacho, Decisão, Ato Ordinatório e Acórdão).
4. **Complexidade linguística intrínseca — Pseudo-Perplexidade ($\text{PPL}(d)$):** calculada por *stride-masking* determinístico ($K=4$ passes cobrindo 100% dos tokens da janela `cabeca_cauda` 256+256) via `BertForMaskedLM` (*Salazar et al., ACL 2020*), permitindo currículo *clean/easy-first* (*Platanios et al., NAACL 2019*) e análise pós-treino por faixa de complexidade (*Swayamdipta et al., EMNLP 2020*).
5. **Rebalanceamento de cauda longa:** priors $\ln(N_c/N)$ e pesos suaves ($N_c^{-0{,}25}$, $N_c^{-0{,}50}$) para uso no estágio desacoplado de recalibração (*Kang et al., ICLR 2020*).

---

## 2. Arquétipos observados no `treino_60.jsonl` (`198.755` docs)

Regra automática aplicada por etiqueta:

- `atipica_residual`: buckets abertos `*_outros` (**3** classes: `despacho_outros`, `certidao_outros`, `decisao_outros`);
- `rara_tipica`: $N < 1.000$ e $T/N < 0{,}25$ (**3** classes);
- `tipica_padronizada`: $T/N < 0{,}25$ e $N_{\text{eff}}(Y) < 2{,}5$ (**4** classes);
- `dispersa_polimorfica`: $N_{\text{eff}}(Y) \ge 3{,}0$ (**10** classes);
- `heterogenea_redacional`: $T/N \ge 0{,}65$ (**10** classes);
- `intermediaria`: demais classes (**30** classes).

### Exemplo real do JSON (`etiquetas["manifestacao_ciencia"]`)

```json
{
  "etiqueta": "manifestacao_ciencia",
  "label_id_60": 51,
  "grupo_taxonomia": "principal_57_recomposta",
  "recomposta_manualmente": true,
  "etiquetas_origem_count": 6,
  "arquetipo": "dispersa_polimorfica",
  "n_docs_treino": 10059,
  "n_processos_treino": 8854,
  "n_templates_treino": 4532,
  "razao_templates_por_doc": 0.4505,
  "num_efetivo_tipos_pje": 3.052,
  "pct_md5_inedito_val": 32.8,
  "pct_md5_inedito_teste": 31.34,
  "origem_rotulo_treino": {
    "pct_cabeca_direta": 0.0,
    "pct_cabeca_alias": 87.81,
    "pct_cauda_reconvergida": 12.19
  },
  "parametros_finetuning": {
    "peso_classe_suave_g025": 0.6691,
    "cap_sugerido_por_md5_bucket": 30
  }
}
```

*(Nota: as 11 classes consolidadas manualmente pelo autor somam `74.965` docs — `37,72%` do treino — e estão sinalizadas com `recomposta_manualmente: true`, sem penalização artificial na loss.)*

---

## 3. Como executar

### Sem GPU (Demiurgo-dev — gera imediatamente métricas estruturais e JSONL base)
```bash
python3 novos_experimentos/classificacao/tipo_fino/perfil_etiquetas_finetuning.py --sem-gpu
```

### Smoke rápido da PPL em GPU (Neuron / RTX 5060 Ti — ~500 templates, ~30s)
```bash
/srv/virtual_env/tcc/bin/python3 novos_experimentos/classificacao/tipo_fino/perfil_etiquetas_finetuning.py \
  --calcular-ppl --limite-md5 500 --k-passes 4 --batch-size 64
```

### Cálculo completo de PPL por `md5` único (`121.735` templates — ~12–18 min em `bf16`, retomável)
```bash
/srv/virtual_env/tcc/bin/python3 novos_experimentos/classificacao/tipo_fino/perfil_etiquetas_finetuning.py \
  --calcular-ppl --k-passes 4 --batch-size 64
```

O script grava incrementalmente `ppl_por_md5.jsonl` com `flush()` a cada lote; se interrompido, basta repetir o mesmo comando para retomar do ponto de parada e atualizar `perfil_etiquetas_finetuning.json`, `perfil_etiquetas_finetuning.csv` e `docs_treino_com_complexidade.jsonl` (incluindo `rank_pct_ppl_intraclasse`).
