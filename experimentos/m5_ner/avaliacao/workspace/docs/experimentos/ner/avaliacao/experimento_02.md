# NER-07 — Soup de três sementes

Média dos tensores de três fine-tunings do encoder que venceu a cauda. No HAREM essa média subiu o F1 cerca de 1,7 a 2,2 pontos. Aqui o conjunto tem 279 mil documentos, então o ganho deve ser menor. A inferência não fica mais cara.

As sementes são 42, 19 e 43, gravadas em diretórios diferentes pelo NER-03 ou pelo NER-04, o que tiver o melhor F1 de papel na cauda. Três cópias da mesma semente não são este ponto.

| Campo | Valor |
|---|---|
| Script | `novos_experimentos/ner/avaliacao/07_soup_tres_sementes.py` |
| Entrada | três checkpoints, adaptador ou modelo completo |
| Saída | a média, mais o `adapter_config.json` do primeiro |

```bash
python3 novos_experimentos/ner/avaliacao/07_soup_tres_sementes.py \
  --checkpoint /volume/sdb1/checkpoints_tcc/ner_stj_s42 \
  --checkpoint /volume/sdb1/checkpoints_tcc/ner_stj_s19 \
  --checkpoint /volume/sdb1/checkpoints_tcc/ner_stj_s43 \
  --saida /volume/sdb1/checkpoints_tcc/ner_soup
```

O script recusa uma quantidade diferente de três. A avaliação do diretório médio volta ao NER-08.
