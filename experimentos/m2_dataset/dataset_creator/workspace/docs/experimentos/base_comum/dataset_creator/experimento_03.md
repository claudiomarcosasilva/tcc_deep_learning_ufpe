# Amostra estratificada do piloto

O arquivo `04_amostra_estratificada.py` está neste experimento. O ponto no protocolo continua BC-04. A cota de cada família é `contagem ** (1/T)`, com T = 2, limite 20.000 e semente 42. A família sai do último parêntese do nome. Este não é o dataset do `05_montar_dataset.py` nem a subamostra por `peso_intra`.

`resumo_experimentos/base_comum/adaptacao/amostra_estratificada.jsonl` e `adaptacao/experimento_01.jsonl` não estão neste depósito. Sem essas linhas, o piloto não entra no confronto deste experimento.

```bash
python3 novos_experimentos/base_comum/dataset_creator/04_amostra_estratificada.py \
  --origem /datasets/dados_experimentos/textos_limpos_total \
  --saida /srv/refator/trabalho_tcc_deep/resumo_experimentos/base_comum/adaptacao \
  --limite 20000 --temperatura 2 --seed 42
```

No Demiurgo a origem é a mini.
