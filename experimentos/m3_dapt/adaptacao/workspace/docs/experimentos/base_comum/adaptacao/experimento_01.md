# BC-04 — Amostra estratificada

Ato ordinatório, despacho e certidão são a maioria e são curtos. A cota de cada família é proporcional a `contagem ** (1/T)`, com T = 2. Isso achata a distribuição para uma época de MLM não passar só por esses três tipos.

| Campo | Valor |
|---|---|
| Script | `novos_experimentos/base_comum/dataset_creator/04_amostra_estratificada.py` |
| Cota | 20.000 documentos |
| Temperatura | 2 |
| Semente | 42 |
| Saída | `amostra_estratificada.jsonl` |

```bash
python3 novos_experimentos/base_comum/dataset_creator/04_amostra_estratificada.py \
  --origem /datasets/dados_experimentos/textos_limpos_total \
  --saida /srv/refator/trabalho_tcc_deep/resumo_experimentos/base_comum/adaptacao \
  --limite 20000 --temperatura 2 --seed 42
```

No Demiurgo o mesmo comando só aceita a mini. A família sai do último parêntese do nome do arquivo. O JSONL resultante é a entrada do BC-05 e, se o resumo perder do piso, do BC-07.
