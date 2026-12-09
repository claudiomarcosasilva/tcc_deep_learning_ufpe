# SEG-01 — Piso por âncoras

Sem treino. O cabeçalho vai até a primeira linha que abre o corpo (`Vistos`, `RELATÓRIO`, `Trata-se`, `Cuida-se`). A assinatura começa na última linha de assinatura eletrônica ou de cargo do magistrado. Se a âncora não fecha um intervalo válido, o documento sai como `regra=fallback` e não entra no acerto de fronteira.

O Sentence-BERT já separou layout (acurácia 0,8912 no k-NN) e não delimitou a fronteira. Este piso é a régua do SEG-02.

| Campo | Valor |
|---|---|
| Script | `novos_experimentos/segmentacao/fronteira/01_baseline_ancoras.py` |
| Tolerância | 80 caracteres no início de `CORPO` e de `ASSINATURA` |
| Entrada | JSONL de vistas, com `texto` e `spans` |

```bash
python3 novos_experimentos/segmentacao/fronteira/01_baseline_ancoras.py \
  --entrada /datasets_experimentos/entrada_ner/datasets_modelos/segmentacao/validation.jsonl \
  --saida /tmp/seg01
```

Na mini o mesmo comando ensaia o script. O número publicado sai do validation completo, no servidor de treino, porque a montagem das vistas percorre o milhão de JSON.
