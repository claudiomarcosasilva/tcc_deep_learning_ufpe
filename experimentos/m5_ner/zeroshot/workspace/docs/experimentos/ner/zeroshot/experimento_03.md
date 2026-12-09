# NER-11 — Zero-shot LeNER-base no BIOES

O mesmo passe do NER-10, com outra cabeça. O modelo é `pierreguillou/ner-bert-base-cased-pt-lenerbr`: base, 12 camadas, hidden 768, vocabulário 29.794, cabeça de token-classification. O `id2label` publicado é `PESSOA`, `ORGANIZACAO`, `LOCAL`, `TEMPO`, `LEGISLACAO`, `JURISPRUDENCIA`.

`pierreguillou/bert-base-cased-pt-lenerbr` é `BertForMaskedLM` e não tem `id2label`. Esse checkpoint não entra neste ponto.

O NER-01 continua no LeNER-large. O NER-10 continua no legal-BERT-NER. Este ponto não ajusta peso. A janela é 512, o stride é 64 e o batch é 8.

| Campo | Valor |
|---|---|
| Script | `novos_experimentos/ner/zeroshot/02.1_zeroshot_legal_bert.py` |
| Modelo | `pierreguillou/ner-bert-base-cased-pt-lenerbr` |
| Entrada | a mesma do NER-10, `bioes/test.jsonl` ou o recorte menor |
| Saída | `/volume/sdb1/checkpoints_tcc/ner11_zeroshot_lener_base` |
| Retorno | `resumo_experimentos/ner/zeroshot/experimento_03.jsonl` |

```bash
python3 novos_experimentos/ner/zeroshot/02.1_zeroshot_legal_bert.py \
  --servidor neuron \
  --entrada /srv/refator/trabalho_tcc_deep/dados_experimentos/ner/bioes/test.jsonl \
  --saida /volume/sdb1/checkpoints_tcc/ner11_zeroshot_lener_base \
  --limite 0 --executar
```

`--limite 0` percorre o arquivo inteiro e roda no `192.168.15.15`. No Demiurgo o script recusa esse passe. A saída não reaproveita a pasta do NER-10.

O realinhamento de menção, quando o `predicoes.jsonl` existir, usa o mesmo `03_realinhar_mencao.py` apontando para esta saída. A comparação com o NER-10 espera as duas linhas no mesmo JSONL de teste.
