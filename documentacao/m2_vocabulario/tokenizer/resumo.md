# Resumo

Considerações depois da corrida. O bloco entre os marcadores foi regenerado em `documentacao` cruzando o jsonl com os JSON de resultado (detalhe em `resultados.md`).

## Confronto com as expectativas

<!-- confronto:inicio -->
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
<!-- confronto:fim -->

## Considerações

O relatório de finalização está em `relatorio_finalizacao.md`. O atualizador leu o jsonl e gravou este juízo: `tokens_por_palavra` 1.3971, registrada; `queda_relativa` 0.3168, alcançada diante do portão 0,10; `palavras_a_mais_na_janela` pendente. O 1,3971 é a taxa do WordPiece no held-out do retreino de 1.024.000 documentos, a última linha dessa métrica. O operador é informativo: registrada anota o número medido e deixa a hipótese 1,06 a 1,10 sem veredito de alcançada ou frustrada. O portão de janela, nesse mesmo recorte, ficou acima de 0,10. O piloto de 20.000, medido fora de `ids_treino.json`, tem queda 0,3199 na linha anterior e também passa o portão; a tabela de confronto mostra só o último valor.

A trilha BPE foi medida no prefixo de 1.024.000 documentos e 532.716.254 palavras, o mesmo recorte em que BERTimbau e STJ IRIS ficam em 2,0563. O atualizador gravou `tokens_por_palavra_bpe_qwen` 2.3937, registrada, e esse número é o BPE de `Qwen/Qwen2.5-1.5B-Instruct`. A tentativa das 02:10 (America/Sao_Paulo) nomeia `Qwen/Qwen3-4B-Base` e só gravou protocolo, sem taxa. `tokens_por_palavra_bpe_roberta` 2.5681, registrada; `tokens_por_palavra_bpe_roberta_estendido` 2.3312, registrada. `tokens_por_palavra_bpe_qwen_estendido` continua pendente. As quedas `queda_relativa_bpe_qwen` e `queda_relativa_bpe_roberta` também: `held_out` é false e `excluidos` é 0, então o portão de 0,10 não foi julgado. A amostra de 20.000 (Qwen 2,5178, RoBERTa 2,8849) não é esse retorno. O `vocab.txt` do WordPiece PJe não entra nesses modelos. O detalhe está em `relatorio_finalizacao.md`.

## Extensão cased, fora do jsonl

O ciclo cased usa `vocab_stjiris`. A extensão do BERTimbau large ficou aquém de 0,10 neste recorte pareado. O WordPiece do 09 e a transferência do 05 continuam o outro caminho, e o 05 gravado não realizou a transferência.

Estas taxas saíram de chamadas diretas de `scripts_experimentos/preparacao_modelo/02_benchmark_fertilidade.py`, sem `gravar()`. O `01_fertilidade_tokenizers.py` (BC-01) dispara esse script, e ele também aceita chamada à mão. Lê `*.txt` na raiz de `--textos`, com `add_special_tokens=False`, e grava `fertilidade.json` em `--saida`. Estas quatro saídas não sobrescreveram o `fertilidade.json` da raiz do depósito. Texto plano, os dois lados cased. A queda é `(taxa_stj − taxa) / taxa_stj`. Como não há linha no jsonl, o bloco de confronto acima não muda: o 1,3971 continua registrado e o 0,3168 continua o portão do WordPiece em minúsculas.

No recorte de 1.042.000 documentos e 540.879.878 palavras, o STJ original ficou em 2,0566, `vocab_stjiris` em 1,8305 (queda 0,1099) e `vocab_bertimbau_large` em 1,9008 (queda 0,0758). Arquivos: `acervo_1024000/fertilidade_stj_estendido/fertilidade.json` e `acervo_1024000/fertilidade_bertimbau_estendido/fertilidade.json`. Em 512 tokens esse recorte cabe 249 palavras no STJ original, 280 em `vocab_stjiris` e 269 em `vocab_bertimbau_large`. O 2,0566 é este recorte. O 2,0563 já depositado é o prefixo de 1.024.000 documentos e 532.716.254 palavras.

No recorte de 20.000 documentos e 7.526.781 palavras, o STJ original ficou em 2,2186, `vocab_stjiris` em 1,9410 (queda 0,1251) e `vocab_bertimbau_large` em 2,0347 (queda 0,0829). A taxa 2,2186 confere com a fertilidade já conhecida desse prefixo. Arquivos: `fertilidade_stj_estendido/fertilidade.json` e `fertilidade_bertimbau_estendido/fertilidade.json`.

O portão de 0,10, neste recorte pareado, passa em `vocab_stjiris` e fica aquém em `vocab_bertimbau_large`. Essas taxas não substituem o 1,3971 do `vocab.txt` do experimento 04. Aquele número continua a taxa medida com minúsculas, e a queda 0,3168 mistura vocabulário novo com perda de caixa e acento.

`vocab_stjiris` parte de `stjiris/bert-large-portuguese-cased-legal-mlm`, com 37.418 grafias novas, `vocab_size` 67.212, hidden 1024, 24 camadas, embeddings `[67212, 1024]` e `model.safetensors` de 1,49 GB, sem cabeça de MLM. `vocab_bertimbau_large` usa as mesmas 37.236 grafias do diff do base, sobre `neuralmind/bert-large-portuguese-cased`, `vocab_size` 67.030, hidden 1024, 24 camadas e `model.safetensors` de 1,49 GB. Os vetores novos nascem dos subtokens do large. `vocab_bertimbau` é o base `neuralmind/bert-base-portuguese-cased`, também com 37.236 novos, `vocab_size` 67.030, hidden 768, 12 camadas, embeddings `[67030, 768]` e `model.safetensors` de 550 MB, sem cabeça de MLM. `BertTokenizerFast` lê `tokenizer.json`: o WordPiece original de 29.794 fica em `model.vocab` e as grafias novas ficam em `added_tokens`. Essas pastas não têm `vocab.txt`.

`09_treinar_wordpiece.py` treina `BertWordPieceTokenizer()` do zero nos `.txt`, com minúsculas ligadas no construtor, e grava `wordpiece_pje/vocab.txt`. O `tokenizer.json` dessa pasta tem 5 peças. O experimento 05 usa o STJ em `--modelo`, dono dos pesos e tokenizer antigo, e `wordpiece_pje` em `--tokenizer-novo`, o tokenizer que passa a valer. Em `stj_wordpiece_pje/`, `transferencia.json` registra `copiados` 5, `novos` 0 e `vocabulario` 5. `vocab_size` 5. O embedding ficou `[5, 1024]`. O encoder large continua, com 391 tensores e 1,2 GB. A leitura foi o `tokenizer.json` de 5 especiais, não o `vocab.txt`.

## O que segue para a adaptação

O produto deste experimento são os WordPiece cased. `vocab_stjiris` tem 67.212 peças e 40.885 unidades semânticas (minúscula, sem acento). `vocab_bertimbau_large` tem 67.030 peças e as mesmas 40.885 unidades; o BERTimbau base repete esse conjunto de peças com os pesos do base. O original das três famílias tem 29.794 peças e 25.884 unidades. Nenhuma peça nova cai numa forma que o original já cobria. A linha do tempo, o erro de misturar extensão em minúscula com o original cased, e o descarte do BPE de Qwen e RoBERTa estão nas seções 7 e 8 de `relatorio_finalizacao.md`. A conta está em `resumo_experimentos/base_comum/tokenizer/valida_token_familias.json`.

No recorte de 1.042.000, a taxa que esses tokenizadores mostraram é 1,8305 no STJ estendido (queda 0,1099 contra 2,0566) e 1,9008 no BERTimbau large (queda 0,0758). O 1,3971 do confronto continua o WordPiece em minúsculas. Qwen, RoBERTa e S5-nano não carregam estes arquivos.
