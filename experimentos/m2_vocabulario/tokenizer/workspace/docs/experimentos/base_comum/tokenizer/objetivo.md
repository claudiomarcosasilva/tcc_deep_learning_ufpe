# Objetivo

Medir se um vocabulário treinado no acervo PJe encurta a sequência e se essa diferença aparece no NER da cauda.

O WordPiece de uso geral parte EXEQUENTE, LITISCONSORTE e o jargão de primeiro grau. A conversa propõe três caminhos: acrescentar 3 a 5 mil peças com o vetor inicial na média dos subtokens, treinar um WordPiece novo e transferir os vetores, ou treinar o modelo inteiro do zero. O terceiro não entra neste ciclo. A extensão gravada com `arquitetura: secoes` usa o tamanho de `vocab_extensao`: 37.236 grafias no diff do base e 37.418 no diff do STJ. O vetor inicial é a média dos subtokens do modelo carregado. O LeNER-large público usa o WordPiece do BERT português, não um vocabulário próprio. O STJ IRIS viu acórdãos de tribunal superior, não a petição inicial do TRF3.

A fertilidade 1,35 contra 1,06 a 1,10 é hipótese. A conta (1,35 − 1,06) / 1,35 dá 21,5% de sequência mais curta e cerca de 27% a mais de palavras na janela. Os 35% a 40% de velocidade só existem se o passo usa o comprimento real. Padding fixo em 512 não reduz o FLOP de atenção.

As marcas `[CABECALHO]`, `[CORPO]` e `[ASSINATURA_RODAPE]` ficam de fora do vocabulário usado em NER e segmentação. Elas só existem no uso `mlm_delimitado`. Hapax de número CNJ não entra.

A decisão de seguir para janela ou para o acervo de 1.042.000 documentos exige queda relativa de fertilidade de pelo menos 0,10 no held-out, fora de `ids_treino.json`.

No recorte pareado, texto plano e os dois lados cased, o ciclo cased usa `vocab_stjiris`. A extensão `vocab_bertimbau_large` ficou aquém de 0,10. O WordPiece de `09_treinar_wordpiece.py` e a transferência de `10_transferir_embeddings.py` continuam o outro caminho. A pasta `stj_wordpiece_pje/` não realizou a transferência. As quatro taxas dessa extensão foram chamadas à mão e não estão no jsonl. O 1,3971 do `vocab.txt` medido com minúsculas permanece a taxa do WordPiece; a queda 0,3168 mistura vocabulário novo com perda de caixa e acento.

Outra trilha acrescenta termos ao BPE que o modelo já tem. Não é a troca pelo WordPiece do PJe, não é o experimento 03 e não reabre a transferência do experimento 05. Qwen é `Qwen/Qwen2.5-1.5B-Instruct`. RoBERTa é `rdenadai/BR_BERTo`. Um modelo por ponto. O `vocab.txt` do WordPiece não entra nesses modelos: os ids não coincidem, e o marcador de espaço e o corte em bytes não são o `##`.

O portão desta trilha é queda relativa de pelo menos 0,10 do BPE estendido contra o BPE original do mesmo modelo, no held-out, fora de `ids_treino.json`. A amostra de 20.000 documentos e 7.526.781 palavras em `fertilidade.json` registrou BERTimbau e STJ IRIS em 2,2186, o Qwen em 2,5178 e a RoBERTa em 2,8849. Essa comparação não é o portão. Sem a queda do BPE estendido, o acréscimo não segue para treino de linhas novas. O assentamento desses pesos fica na adaptação.

## Pontos

| arquivo | script |
|---|---|
| experimento_01.md | `novos_experimentos/base_comum/tokenizer/01_fertilidade_tokenizers.py` |
| experimento_02.md | `novos_experimentos/base_comum/tokenizer/02_candidatos_vocabulario.py` |
| experimento_03.md | `novos_experimentos/base_comum/tokenizer/03_estender_vocabulario.py` |
| experimento_04.md | `novos_experimentos/base_comum/tokenizer/09_treinar_wordpiece.py` |
| experimento_05.md | `novos_experimentos/base_comum/tokenizer/10_transferir_embeddings.py` |
| experimento_06.md | `novos_experimentos/base_comum/tokenizer/11_fertilidade_bpe_qwen.py` |
| experimento_07.md | `novos_experimentos/base_comum/tokenizer/12_fertilidade_bpe_roberta.py` |
| experimento_08.md | `novos_experimentos/base_comum/tokenizer/13_acrescentar_bpe_qwen.py` |
| experimento_09.md | `novos_experimentos/base_comum/tokenizer/14_acrescentar_bpe_roberta.py` |
