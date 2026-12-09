# NER-09 — Resíduo com Qwen 1.5B

Única cadeia generativa da avaliação. O encoder segue no grosso do acervo. Entram no resíduo os documentos sem span previsto ou com score mínimo abaixo de 0,5. Predição sem score não entra só por isso: score ausente não é confiança baixa.

Com `--treinar --executar`, o Qwen2.5-1.5B em QLoRA aprende a emitir só o JSON dos spans. A perda fica nos tokens do JSON. Offset ausente ou JSON inválido vira lista vazia no NER-08. O script não procura o texto da entidade para inventar o offset.

| Campo | Valor |
|---|---|
| Script | `novos_experimentos/ner/residuo/09_residuo_qwen.py` |
| Modelo | `Qwen/Qwen2.5-1.5B-Instruct` |
| Limiar | 0,5 |
| Sequência | 2048 |
| Host do treino | `192.168.15.15` |

```bash
python3 novos_experimentos/ner/residuo/09_residuo_qwen.py \
  --predicoes /caminho/predicoes_encoder.jsonl \
  --saida /volume/sdb1/checkpoints_tcc/ner_residuo \
  --limiar 0.5

python3 novos_experimentos/ner/residuo/09_residuo_qwen.py \
  --predicoes /caminho/predicoes_encoder.jsonl \
  --saida /volume/sdb1/checkpoints_tcc/ner_residuo \
  --treinar --executar
```

A comparação com o encoder, na fatia `residuo.jsonl`, é o F1 do NER-08 e o tempo do passe. Multi-Chain Reasoning não entra: fundir várias cadeias perderia o offset.
