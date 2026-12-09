# Comparativo Consolidado de Sumarizacao (N = 2500 docs comuns)

| Modelo | ROUGE-1 | ROUGE-2 | ROUGE-L | Cosseno TF-IDF | Ancoragem Num. | Alucinacao Num. | Dispositivo Acc | Paragrafo Unico |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `extrativo` | 0.3801 | 0.1753 | 0.2674 | 0.2100 | 1.0000 | 0.0000 | 0.2300 | 1.0000 |
| `s5_zeroshot` | 0.5880 | 0.3763 | 0.4410 | 0.4032 | 0.9743 | 0.0257 | 0.4231 | 1.0000 |
| `s5_lora_30k` | 0.7607 | 0.6127 | 0.6866 | 0.6073 | 0.9841 | 0.0159 | 0.8954 | 1.0000 |

## Bootstrap Pareado (N_boot = 1000, referencia `extrativo`)

- **s5_zeroshot_vs_extrativo**: ΔROUGE-L = `+0.1735` (IC95% `[+0.1683, +0.1786]`, p=`0.0000`) | ΔAncoragem = `-0.0214` (p=`0.0000`)
- **s5_lora_30k_vs_extrativo**: ΔROUGE-L = `+0.4192` (IC95% `[+0.4123, +0.4261]`, p=`0.0000`) | ΔAncoragem = `-0.0103` (p=`0.0000`)
