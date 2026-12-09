# NER-10 — Zero-shot legal-BERT-NER no BIOES

Inferência da cabeça `dominguesm/legal-bert-ner-base-cased-ptbr` no `base_test.jsonl` BIOES. O NER-01 continua no LeNER-large e neste arquivo não entra. Este ponto não ajusta peso.

O `id2label` publicado dessa cabeça é `PESSOA`, `ORGANIZACAO`, `LOCAL`, `TEMPO`, `LEGISLACAO`, `JURISPRUDENCIA`. O tokenizer do checkpoint tem `do_lower_case` false e 29.794 peças. A carga usa esse tokenizer.

O teste menor tem `tokens` e `ner_tags`. O texto da inferência é a junção dos tokens com um espaço, e o span de ouro usa esse offset. A cabeça emite BIO. A conta é no span, nas três camadas: menção, LeNER mapeado e papel cru.

| Campo | Valor |
|---|---|
| Script | `novos_experimentos/ner/zeroshot/02_zeroshot_legal_bert.py` |
| Modelo | `dominguesm/legal-bert-ner-base-cased-ptbr` |
| Entrada conferida | `dados_experimentos/ner/bioes_menor/base_test.jsonl` |
| Janela | 512, stride 64 |
| Batch | 8 |
| Retorno | `resumo_experimentos/ner/zeroshot/experimento_02.jsonl` |

```bash
python3 novos_experimentos/ner/zeroshot/02_zeroshot_legal_bert.py \
  --servidor neuron \
  --entrada /srv/refator/trabalho_tcc_deep/dados_experimentos/ner/bioes_menor/base_test.jsonl \
  --saida /volume/sdb1/checkpoints_tcc/ner10_zeroshot_legal \
  --limite 0 --executar
```

`--limite 0` percorre o arquivo inteiro e roda no `192.168.15.15`. No Demiurgo o script recusa esse passe. `--conferir` só conta documentos, spans e rótulos, sem carregar a cabeça.

O mapa da camada LeNER é o que já está em `experimentos/experimento_ner/descoberta_zero_shot/config.py`. `NUMERO_PROCESSO`, `MAGISTRADO`, `OAB` e `VALOR_CAUSA` ficam sem par nessa camada. A camada de papel compara o rótulo cru e não transforma `PESSOA` em `POLO_ATIVO`.

`03_realinhar_mencao.py` faz a outra conta, em cima do `predicoes.jsonl`. O nome do rótulo sai. Se a previsão cobre algum caractere da entidade do BIOES, essa entidade acerta. Se não cobre, erra. O que a cabeça marcou fora do ouro fica em `extras`.

O fine-tuning depois do DAPT, NER-04, lê `texto` e `spans` e trunca em 512 numa vista de cabeça ou cauda. A linha dele neste `base_test.jsonl` ainda não existe. Enquanto essa linha não estiver no mesmo JSONL, a comparação fica pendente.
