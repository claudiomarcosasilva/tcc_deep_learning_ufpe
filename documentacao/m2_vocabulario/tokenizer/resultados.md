# Resultados

Confronto das expectativas (`expectativas.md`) com os retornos reais: jsonl do protocolo e JSON de resultado de cada variante treinada/avaliada, ambos em `transf_estatisticas`. Onde há várias variantes, cada uma tem a sua linha.

Contagem: 1 alcançada, 1 frustrada, 2 não executada, 1 pendente, 4 registrada.

## Confronto

| id_metrica | variante | expectativa | retorno | juízo | fonte |
|---|---|---|---|---|---|
| tokens_por_palavra | — | informativa | 1.3971 | registrada | m2_vocabulario/tokenizer/experimento_04.jsonl (BC-09, 2026-11-10) |
| queda_relativa | — | ≥ 0.10 | 0.3168 | alcançada | m2_vocabulario/tokenizer/experimento_04.jsonl (BC-09, 2026-11-10) |
| palavras_a_mais_na_janela | — | informativa | — | pendente | sem retorno no jsonl nem nos JSON de resultado |
| tokens_por_palavra_bpe_qwen | — | informativa | 2.3937 | registrada | m2_vocabulario/tokenizer/experimento_06.jsonl (BC-11, 2026-11-10) |
| tokens_por_palavra_bpe_roberta | — | informativa | 2.5681 | registrada | m2_vocabulario/tokenizer/experimento_07.jsonl (BC-12, 2026-11-10) |
| tokens_por_palavra_bpe_qwen_estendido | — | informativa | — | não executada | BPE estendido do Qwen não foi gerado (`bpe_qwen/` só tem `protocolo.json`) |
| tokens_por_palavra_bpe_roberta_estendido | — | informativa | 2.3312 | registrada | m2_vocabulario/tokenizer/experimento_07.jsonl (BC-12, 2026-11-10) |
| queda_relativa_bpe_qwen | — | ≥ 0.10 | — | não executada | depende do BPE estendido do Qwen, não gerado |
| queda_relativa_bpe_roberta | BR_BERTo 1.024.000 docs (recorte integral, não held-out) | ≥ 0.10 | 0.0922 | frustrada | calculado: (2,5681 − 2,3312) / 2,5681 de `fertilidade_bpe_roberta*/fertilidade.json` |

## Arquivos de resultado

- [`acervo_1024000/candidatos_vocabulario.json`](../../../transf_estatisticas/m2_vocabulario/tokenizer/acervo_1024000/candidatos_vocabulario.json)
- [`acervo_1024000/diferenca_vocab.json`](../../../transf_estatisticas/m2_vocabulario/tokenizer/acervo_1024000/diferenca_vocab.json)
- [`acervo_1024000/fertilidade.json`](../../../transf_estatisticas/m2_vocabulario/tokenizer/acervo_1024000/fertilidade.json)
- [`acervo_1024000/fertilidade_bertimbau_estendido/fertilidade.json`](../../../transf_estatisticas/m2_vocabulario/tokenizer/acervo_1024000/fertilidade_bertimbau_estendido/fertilidade.json)
- [`acervo_1024000/fertilidade_pos_retreino.json`](../../../transf_estatisticas/m2_vocabulario/tokenizer/acervo_1024000/fertilidade_pos_retreino.json)
- [`acervo_1024000/fertilidade_stj_estendido/fertilidade.json`](../../../transf_estatisticas/m2_vocabulario/tokenizer/acervo_1024000/fertilidade_stj_estendido/fertilidade.json)
- [`acervo_1024000/protocolo.json`](../../../transf_estatisticas/m2_vocabulario/tokenizer/acervo_1024000/protocolo.json)
- [`acervo_1024000/stj_wordpiece_pje/protocolo.json`](../../../transf_estatisticas/m2_vocabulario/tokenizer/acervo_1024000/stj_wordpiece_pje/protocolo.json)
- [`acervo_1024000/stj_wordpiece_pje/transferencia.json`](../../../transf_estatisticas/m2_vocabulario/tokenizer/acervo_1024000/stj_wordpiece_pje/transferencia.json)
- [`acervo_1024000/vocab_bertimbau/protocolo.json`](../../../transf_estatisticas/m2_vocabulario/tokenizer/acervo_1024000/vocab_bertimbau/protocolo.json)
- [`acervo_1024000/wordpiece_pje/protocolo.json`](../../../transf_estatisticas/m2_vocabulario/tokenizer/acervo_1024000/wordpiece_pje/protocolo.json)
- [`bpe_qwen/protocolo.json`](../../../transf_estatisticas/m2_vocabulario/tokenizer/bpe_qwen/protocolo.json)
- [`bpe_qwen3/protocolo.json`](../../../transf_estatisticas/m2_vocabulario/tokenizer/bpe_qwen3/protocolo.json)
- [`bpe_roberta/protocolo.json`](../../../transf_estatisticas/m2_vocabulario/tokenizer/bpe_roberta/protocolo.json)
- [`candidatos_vocabulario.json`](../../../transf_estatisticas/m2_vocabulario/tokenizer/candidatos_vocabulario.json)
- [`fertilidade.json`](../../../transf_estatisticas/m2_vocabulario/tokenizer/fertilidade.json)
- [`fertilidade_bertimbau_estendido/fertilidade.json`](../../../transf_estatisticas/m2_vocabulario/tokenizer/fertilidade_bertimbau_estendido/fertilidade.json)
- [`fertilidade_bpe_qwen/fertilidade.json`](../../../transf_estatisticas/m2_vocabulario/tokenizer/fertilidade_bpe_qwen/fertilidade.json)
- [`fertilidade_bpe_qwen/protocolo.json`](../../../transf_estatisticas/m2_vocabulario/tokenizer/fertilidade_bpe_qwen/protocolo.json)
- [`fertilidade_bpe_qwen3/fertilidade.json`](../../../transf_estatisticas/m2_vocabulario/tokenizer/fertilidade_bpe_qwen3/fertilidade.json)
- [`fertilidade_bpe_qwen3/protocolo.json`](../../../transf_estatisticas/m2_vocabulario/tokenizer/fertilidade_bpe_qwen3/protocolo.json)
- [`fertilidade_bpe_roberta/fertilidade.json`](../../../transf_estatisticas/m2_vocabulario/tokenizer/fertilidade_bpe_roberta/fertilidade.json)
- [`fertilidade_bpe_roberta/protocolo.json`](../../../transf_estatisticas/m2_vocabulario/tokenizer/fertilidade_bpe_roberta/protocolo.json)
- [`fertilidade_bpe_roberta_estendido/fertilidade.json`](../../../transf_estatisticas/m2_vocabulario/tokenizer/fertilidade_bpe_roberta_estendido/fertilidade.json)
- [`fertilidade_bpe_roberta_estendido/protocolo.json`](../../../transf_estatisticas/m2_vocabulario/tokenizer/fertilidade_bpe_roberta_estendido/protocolo.json)
- [`fertilidade_pos_retreino.json`](../../../transf_estatisticas/m2_vocabulario/tokenizer/fertilidade_pos_retreino.json)
- [`fertilidade_stj_estendido/fertilidade.json`](../../../transf_estatisticas/m2_vocabulario/tokenizer/fertilidade_stj_estendido/fertilidade.json)
- [`protocolo.json`](../../../transf_estatisticas/m2_vocabulario/tokenizer/protocolo.json)
- [`stj_wordpiece_pje/protocolo.json`](../../../transf_estatisticas/m2_vocabulario/tokenizer/stj_wordpiece_pje/protocolo.json)
- [`stj_wordpiece_pje/transferencia.json`](../../../transf_estatisticas/m2_vocabulario/tokenizer/stj_wordpiece_pje/transferencia.json)
- [`valida_token_familias.json`](../../../transf_estatisticas/m2_vocabulario/tokenizer/valida_token_familias.json)
- [`vocab_bertimbau/protocolo.json`](../../../transf_estatisticas/m2_vocabulario/tokenizer/vocab_bertimbau/protocolo.json)
- [`vocab_bertimbau_large/protocolo.json`](../../../transf_estatisticas/m2_vocabulario/tokenizer/vocab_bertimbau_large/protocolo.json)
- [`vocab_stjiris/protocolo.json`](../../../transf_estatisticas/m2_vocabulario/tokenizer/vocab_stjiris/protocolo.json)
- [`wordpiece_pje/protocolo.json`](../../../transf_estatisticas/m2_vocabulario/tokenizer/wordpiece_pje/protocolo.json)

## Reprodução

Código autônomo: [`transf_experimentos/m2_vocabulario/tokenizer/workspace/COMO_RODAR.md`](../../../transf_experimentos/m2_vocabulario/tokenizer/workspace/COMO_RODAR.md).
