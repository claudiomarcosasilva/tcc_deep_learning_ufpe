# NER-01 — Zero-shot LeNER-large

O segundo relatório IEEE mediu, em outro recorte, recall de menção com sobreposição 0,8398, recall com tipo 0,7057 e F1 de papel processual igual a zero. Este ponto repete a conta no JSONL em que o offset bate com o campo `texto`.

O tagset do LeNER (pessoa, jurisprudência, legislação) não é o dos papéis do PJe. O F1 de rótulo exato deve continuar perto de zero. A menção sobreposta é o outro número. Não há mapa que transforme `PESSOA` em `POLO_ATIVO`.

| Campo | Valor |
|---|---|
| Script | `novos_experimentos/ner/zeroshot/01_zeroshot_lener.py` |
| Modelo | `pierreguillou/ner-bert-large-cased-pt-lenerbr` |
| Janela | 512, stride 64 |
| Padrão de `--limite` | 32 |

```bash
python3 novos_experimentos/ner/zeroshot/01_zeroshot_lener.py \
  --entrada /datasets_experimentos/entrada_ner/datasets_modelos/ner/validation.jsonl \
  --saida /volume/sdb1/checkpoints_tcc/ner01_zeroshot \
  --limite 0 --executar
```

`--limite 0` percorre o arquivo inteiro e exige CUDA. A saída `predicoes.jsonl` alimenta o NER-08. O fine-tuning que vem depois troca a cabeça; este ponto não ajusta peso.
