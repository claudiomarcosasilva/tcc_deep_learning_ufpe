# BC-13 — Acréscimo ao BPE do Qwen

Grava o tokenizer de `Qwen/Qwen2.5-1.5B-Instruct` com strings que esse BPE ainda parte. A linha nova é a média dos ids em que o tokenizer antigo parte a string. Não lê `queda_relativa`, não lê a amostra 2,5178 contra 2,2186 e não carrega o `vocab.txt` do WordPiece.

O teto padrão é 4.000 termos, com máximo de 5.000. Entram termos com pelo menos 20 ocorrências. Hapax de número CNJ e as marcas `[CABECALHO]`, `[CORPO]` e `[ASSINATURA_RODAPE]` ficam de fora. `--confirmar` não significa que o portão de 0,10 já passou: a decisão de seguir este tokenizer é a fertilidade posterior do BC-11, no held-out.

| Campo | Valor |
|---|---|
| Script | `novos_experimentos/base_comum/tokenizer/13_acrescentar_bpe_qwen.py` |
| Modelo | `Qwen/Qwen2.5-1.5B-Instruct` |
| Host | `192.168.15.15` |
| Saída | `resumo_experimentos/base_comum/tokenizer/bpe_qwen/` |

```bash
python3 novos_experimentos/base_comum/tokenizer/13_acrescentar_bpe_qwen.py \
  --candidatos /srv/refator/trabalho_tcc_deep/resumo_experimentos/base_comum/tokenizer/candidatos_vocabulario.json \
  --saida /srv/refator/trabalho_tcc_deep/resumo_experimentos/base_comum/tokenizer/bpe_qwen \
  --confirmar --executar
```

A cópia das linhas novas exige `--executar` no servidor de treino. O QLoRA que assentaria esses vetores não tem script aqui: gravaria checkpoint e fica na adaptação, bloqueado até a queda de 0,10. O retorno é `experimento_08.jsonl`.
