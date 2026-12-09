# Tokenizer — fechamento

O experimento `base_comum/tokenizer` fecha com dois WordPiece cased prontos para servir ao lado dos BERT, e com o original de 29.794 peças como controle. O detalhe numérico, a linha do tempo e o juízo do jsonl estão em [tokenizer/relatorio_finalizacao.md](tokenizer/relatorio_finalizacao.md). O confronto automático continua em [tokenizer/resumo.md](tokenizer/resumo.md). Este texto é o que a adaptação recebe.

## O que entra no próximo experimento

| uso | de onde sai | peças | unidades semânticas |
|---|---|---:|---:|
| STJ IRIS original | `tokenizadores/stj_iris/original/` ou `stjiris/bert-large-portuguese-cased-legal-mlm` | 29.794 | 25.884 |
| STJ IRIS estendido | `vocab_stjiris/` e `tokenizadores/stj_iris/expandido/tokenizer.json` | 67.212 | 40.885 |
| BERTimbau large original | `tokenizadores/bertimbau_large/original/` ou `neuralmind/bert-large-portuguese-cased` | 29.794 | 25.884 |
| BERTimbau large estendido | `vocab_bertimbau_large/` | 67.030 | 40.885 |
| BERTimbau base estendido | `vocab_bertimbau/` | 67.030, as mesmas peças do large | 40.885 |

Unidade semântica é a peça em minúscula e sem acento. O original tem 3.910 colisões de caixa e acento (13,12%). O STJ estendido tem 26.327 (39,17%). O BERTimbau estendido tem 26.145 (39,00%). As 37.418 peças novas do STJ e as 37.236 do BERTimbau são grafias de 15.001 formas que o WordPiece de base não tinha. Nenhuma peça acrescentada repete uma forma que o original já cobria. Base e large do BERTimbau compartilham as peças. Os pesos e a média dos subtokens são de cada modelo. O STJ difere em 53 formas de cada lado.

`do_lower_case` fica false nos dois. A primeira versão do experimento misturava um original cased com extensão e medida em minúsculas. Os passos 1.5 e 1.6 corrigiram isso: a palavra só entra se nenhuma grafia dela já existe no WordPiece, e cada grafia do texto é guardada. As marcas de seção não entram.

## Fertilidade que essa escolha carrega

No recorte de 1.042.000 documentos e 540.879.878 palavras, texto plano, os dois lados cased:

| tokenizador | tokens por palavra | queda contra o STJ 2,0566 |
|---|---:|---:|
| STJ original | 2,0566 | 0 |
| STJ estendido | 1,8305 | 0,1099 |
| BERTimbau large estendido | 1,9008 | 0,0758 |

O portão de 0,10 passa no STJ estendido. No BERTimbau large fica em 0,0758, e essa extensão não fica registrada como ganho de janela já demonstrado. Os dois assim mesmo entram no TAPT e no DAPT, ao lado do original, para o teste de desempenho do encoder. Esse teste não é a fertilidade.

O juízo automático do experimento continua noutro número: `tokens_por_palavra` 1,3971, registrada, e `queda_relativa` 0,3168, alcançada. Esse par é o WordPiece treinado do zero, medido em minúsculas, no held-out de 18.907 documentos. A hipótese 1,06 a 1,10 não foi atingida. A transferência desse `vocab.txt` para o STJ leu um `tokenizer.json` de 5 peças e gravou `copiados` 5, `novos` 0. Esse checkpoint não é o modelo que a adaptação deve carregar. O ciclo cased é `vocab_stjiris`.

No recorte menor, 20.000 documentos, as taxas cased são 2,2186 no original, 1,9410 no STJ estendido (queda 0,1251) e 2,0347 no BERTimbau large (queda 0,0829). Não há corrida depositada de 2.000 documentos.

## O que ficou de fora de propósito

Qwen e RoBERTa foram medidos no prefixo de 1.024.000. O BPE original fica mais longo que o BERT cased: Qwen2.5 em 2,3937 e RoBERTa em 2,5681, contra 2,0563. A RoBERTa com 200 termos chega a 2,3312 no mesmo prefixo. A diferença de 0,0922 está abaixo de 0,10 e não é held-out. O Qwen3 só tem protocolo, sem taxa. Estender o BPE não entra no serviço dos BERT.

O S5-nano (`maritaca-ai/S5-nano`) é outro modelo. Continued pretraining do Qwen3.5-4B, BPE de byte, cerca de 4,2 bilhões de parâmetros. Não recebe estes `tokenizer.json`. A nota `docs/viabilidade_dapt_slm.md` já trata a cópia do WordPiece como caminho sem lugar, e a fertilidade do S5 neste PJe não foi medida. Se a adaptação o incluir, o tokenizador é o dele.

## O que a adaptação ainda não tem

Os comandos atuais de `adaptacao/` apontam o STJ do hub e a amostra estratificada de 20.000. Eles não foram trocados por este fechamento. A comparação que o tokenizador entrega é original contra estendido, no mesmo encoder, uma família por vez. A cabeça `cls.predictions` não está nos checkpoints `vocab_*`: o arquivo é `BertModel`, e o aviso do `BertForMaskedLM` em `valida_token.py` é essa cabeça nascendo de novo. O MLM precisa treiná-la.

O passe de 1.042.000 documentos continua bloqueado até a cauda de NER estar medida, como `adaptacao/objetivo.md` já diz. O piloto de 20.000 não libera esse passe.
