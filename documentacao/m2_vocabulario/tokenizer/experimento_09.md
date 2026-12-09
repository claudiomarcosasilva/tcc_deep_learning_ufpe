# BC-14 — Acréscimo ao BPE da RoBERTa

Grava o tokenizer de `rdenadai/BR_BERTo` com strings que esse BPE ainda parte. A linha nova é a média dos ids em que o tokenizer antigo parte a string. A regra é a do BC-13, noutro modelo. Não lê a amostra 2,8849 contra 2,2186 e não carrega o `vocab.txt` do WordPiece.

O teto padrão é 4.000 termos, com máximo de 5.000. O limiar é 20 ocorrências. Hapax de número CNJ e as marcas de seção ficam de fora. `--confirmar` grava o tokenizer; quem decide se ele segue é a fertilidade posterior do BC-12, no held-out.

| Campo | Valor |
|---|---|
| Script | `novos_experimentos/base_comum/tokenizer/14_acrescentar_bpe_roberta.py` |
| Modelo | `rdenadai/BR_BERTo` |
| Host | `192.168.15.15` |
| Saída | `resumo_experimentos/base_comum/tokenizer/bpe_roberta/` |

```bash
python3 novos_experimentos/base_comum/tokenizer/14_acrescentar_bpe_roberta.py \
  --candidatos /srv/refator/trabalho_tcc_deep/resumo_experimentos/base_comum/tokenizer/candidatos_vocabulario.json \
  --saida /srv/refator/trabalho_tcc_deep/resumo_experimentos/base_comum/tokenizer/bpe_roberta \
  --confirmar --executar
```

A cópia das linhas novas exige `--executar` no servidor de treino. O MLM que assentaria esses vetores não tem script aqui e fica bloqueado até a queda de 0,10. O retorno é `experimento_09.jsonl`.
