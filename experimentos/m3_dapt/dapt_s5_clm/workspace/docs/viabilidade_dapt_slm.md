# Viabilidade de ajuste do S5-nano no subdomínio PJe

Data da leitura: 2026-11-09. Hardware de treino: RTX 5060 Ti, cerca de 15,5 GB, em `192.168.15.15`. O corpus citado é `resumo_experimentos/base_comum/adaptacao/corpos_125000/`, produzido por `novos_experimentos/base_comum/adaptacao/08_amostra_corpos.py`.

O performer de resumo e de NER abaixo segue o contrato dos chats [Datasets de experimento](7f0f450b-466c-4afa-8f39-389c2ddd1e77) e [Pontos de experimento](7dfd16c5-9e82-462f-9943-939df18d9cb9): piso das três frases, alvo prata, corte por processo e F1 só onde existe span ouro.

## Veredito

O interesse alto é servir o S5-nano em modo Instruct, sem mexer no peso, e comparar com o piso extrativo no mesmo conjunto. O interesse baixo é um segundo pré-treino causal nos 120.758 corpos. A Maritaca já fez continued pretraining e post-training em cima do Qwen3.5-4B. A Jurema, no jurídico brasileiro, ganhou na OAB por ajuste supervisionado de perguntas e respostas, não por mais texto cru de tribunal.

Se o Instruct perder para as três primeiras frases do corpo, o passo seguinte é fine-tuning supervisionado corpo → ementa ou tópico síntese, em LoRA bf16, a partir do checkpoint BF16. Esse passo usa só os documentos que têm alvo prata e que caem no bloco de treino do corte por processo. Não usa o JSONL inteiro.

Para NER de polo, advogado e magistrado, o corpo sozinho é a superfície errada: esses spans estão no cabeçalho e na assinatura. Para NB e protocolo INSS, não há ouro. O número possível é taxa de JSON válido mais auditoria manual. Não é o F1 do NER-08.

Acrescentar peças ao BPE só depois de medir a fertilidade neste mesmo `corpos.jsonl`. Sem queda medida, o vocabulário de 248.320 peças fica como está.

## O que a OAB do S5-nano mede

O card [maritaca-ai/S5-nano](https://huggingface.co/maritaca-ai/S5-nano) descreve um modelo de cerca de 4,2 bilhões de parâmetros de texto, construído por continued pretraining e depois post-training do Qwen3.5-4B. Janela nativa de 262.144 tokens. Dois modos: Think, que é o padrão e raciocina antes de responder, e Instruct, com `enable_thinking: false`.

OAB-Bench no card são 210 questões discursivas, edições 39 a 44, sete áreas, 42 provas. A nota é a média por prova convertida para escala 0–100 (média × 10). Fonte: o próprio card, lido em 2026-11-09.

| Modo | S5-nano | Qwen3.5-4B |
|---|---:|---:|
| Think, OAB-Bench | 82,00 | 45,88 |
| Instruct, OAB-Bench | 73,94 | 45,24 |
| Think, Magis-Bench | 50,41 | 13,97 |
| Instruct, Magis-Bench | 41,10 | 17,32 |
| Think, JSON estruturado | 97,33 | 96,64 |
| Instruct, JSON estruturado | 92,05 | 94,32 |
| Think, IFBench estrito | 42,67 | 49,67 |
| Instruct, IFBench estrito | 27,33 | 30,67 |
| Think, LongBench v2 | 49,70 | 54,08 |
| Instruct, LongBench v2 | 44,73 | 42,54 |
| Think, média nativa BR | 83,74 | 72,49 |
| Instruct, média nativa BR | 74,65 | 66,22 |

O modo que entra no resumo do PJe é o Instruct. A nota 82 é o modo Think. Os dois não se somam num único desempenho.

Esses números não se comparam com a OAB do Jurema-7B. O card [Jurema-br/Jurema-7B](https://huggingface.co/Jurema-br/Jurema-7B) reporta acurácia em questões objetivas: Qwen2.5-7B-Instruct 0,5326 e Jurema-7B 0,6679 no conjunto OAB deles, e 0,5765 para 0,6840 no recorte 2023. BLUEX quase não moveu: 0,6412 para 0,6426. Outra prova, outra escala, outro modelo.

O leaderboard público de [maritaca-ai/oab-bench](https://huggingface.co/datasets/maritaca-ai/oab-bench) usa juiz e escala próprios (modelos de fronteira na casa de 6 a 9). O 82,00 do card não é uma linha dessa tabela.

## Versões e o que cada uma aceita

Coleção: [maritaca-ai/s5-nano](https://huggingface.co/collections/maritaca-ai/s5-nano). Tamanhos publicados no card BF16 e no repositório GGUF.

| Versão | Tamanho | Uso neste ciclo | Ajuste de peso |
|---|---|---|---|
| `maritaca-ai/S5-nano` BF16 | 9,3 GB no card de serving; o GGUF BF16 é 8,7 GB | Base de qualquer LoRA | Única versão de onde sair um adaptador |
| `maritaca-ai/S5-nano-FP8` | 5,7 GB, E4M3, escala por bloco 128×128 | Leitura do performer na 5060 Ti, que tem FP8 nativo | Inferência. Embeddings, visão e projeções pequenas continuam em BF16 |
| GGUF Q8_0 | 4,6 GB | Leitura em llama.cpp | Não recebe LoRA do ciclo |
| GGUF Q4_K_M | 2,8 GB, com imatrix | Leitura menor | Não recebe LoRA do ciclo |
| GGUF BF16 | 8,7 GB | Conferência lossless em llama.cpp | Não é o checkpoint de treino |

No performer, texto só: `--language-model-only` e `--max-model-len` reduzido. A torre de visão e a janela de 262 mil tokens não cabem no experimento e não ajudam ementa. O card recomenda FP8 em Ada, Hopper e Blackwell. A 5060 Ti é Blackwell.

Treino, se o performer perder: LoRA em bf16 a partir do BF16, sequência 2048, batch 1, acúmulo alto, uma época, rank baixo. O guia da Unsloth para a família Qwen3.5 pede `transformers` v5 e estima cerca de 10 GB para LoRA bf16 do 4B. O mesmo guia desaconselha QLoRA 4-bit nessa família por erro de quantização acima do usual ([Unsloth, Qwen3.5 fine-tune](https://unsloth.ai/docs/models/qwen3.5/fine-tune)). O treinador atual do repositório é nf4 do Qwen2.5. Ele não é o caminho do S5-nano.

Há tutorial de terceiro que carrega Qwen3.5-4B em nf4. Isso não altera a recomendação: o guia do mantenedor da trilha Qwen3.5 pede bf16, e um fine-tune público de ferramenta em Qwen3.5-4B com LoRA caiu 8,3 pontos no BFCL (87,3% para 79,0%) numa época ([tooltuned-qwen-3.5-4b](https://huggingface.co/sukhrobnurali/tooltuned-qwen-3.5-4b)). Ajuste supervisionado nesta arquitetura move a tarefa e pode piorar a tarefa vizinha.

## Técnicas, no cenário PJe

| Caminho | O que faz com o S5-nano | Vantagem neste corpus | Risco | Interesse |
|---|---|---|---|---|
| Instruct sem treino | Gera ementa e JSON com o peso publicado | A OAB discursiva já subiu de 45,24 para 73,94 no modo que vamos usar. JSON Think passa em 97,33 | Think gasta contexto e não é comparável às três frases. Instruct já perde do Qwen3.5-4B em JSON (92,05 contra 94,32) e em IFBench | Primeiro passo. É o performer |
| Fine-tuning supervisionado | LoRA bf16, perda só nos tokens da ementa ou do tópico síntese | É o análogo da Jurema: o ganho jurídico deles veio de Q&A supervisionado. O alvo prata já está escrito na peça | Exige o corte por processo. Sem alvo, o exemplo não entra. Pode cair a obediência a formato, como no BFCL citado | Só se o performer perder para as três frases |
| DAPT / pré-treino causal no `corpos.jsonl` | Mais uma época de linguagem no corpo cru | 370 milhões de caracteres de corpo, com sentença, acórdão e decisão em cerca de três quartos dos caracteres | A Maritaca já fez esse tipo de passe. Cheng et al. (ICLR 2024, arXiv:2309.09530) mostram que continuar a ler texto cru piora seguir instrução. O IFBench do S5 já está abaixo do Qwen3.5-4B | Baixo, e só depois de o SFT também perder |
| TAPT de encoder (BC-06) | MLM nas vistas de NER do BERTimbau | Serve o encoder e a cauda POLO_ATIVO, ADVOGADO, MAGISTRADO | Não transfere para o BPE nem para o S5-nano | Nenhum para este modelo |
| Transferência de WordPiece PJe | Copiar `vocab.txt` para o S5 | Nenhuma. O S5 é BPE de byte, 248.320 peças, cabeça de saída amarrada | Apaga a matriz lexical do post-training | Nenhum |
| Acrescentar peças ao BPE | `add_tokens` só se a string ainda não for um token, linha nova = média dos ids antigos | Pode encurtar NB, siglas e fórmulas do corpo se a fertilidade cair de fato | Média de subpalavras é um vetor fraco. FP8 e GGUF teriam de ser reexportados. O léxico de polo e OAB está no cabeçalho, fora desta amostra | Só com fertilidade medida e queda relevante |
| Qwen2.5-3B (RES-03) | QLoRA nf4 já escrito no ciclo | Cabe no treinador atual. É a ablação se o 1,5B perder o piso | Parte de um Instruct sem o post-training jurídico da Maritaca. Exige `--confirmar` e fica atrás do 1,5B no desenho | Manter como ablação do Qwen2.5, não como substituto do S5 |
| Qwen3.5-4B cru | A base antes da Maritaca | É treinável em LoRA bf16 na mesma placa | OAB Instruct 45,24 contra 73,94 do S5. Um passe nos 120 mil corpos não recria o corpus com que a Maritaca chegou aos 73,94 | Baixo enquanto o S5 BF16 puder ser a base do LoRA |

Gururangan et al. (ACL 2020, *Don’t Stop Pretraining*) separam adaptação de domínio e adaptação de tarefa. O miolo do PJe-TRF3 é domínio estreito dentro de um modelo que já foi empurrado para o direito brasileiro. O que ainda falta é a tarefa: recuperar a ementa e marcar entidade sem ouro. Isso é supervisionado, no recorte que tem rótulo.

## O corpus do script 08

Manifesto de 2026-11-09, critério `proporcional_com_piso`, semente 42, piso 20, corpo mínimo de 200 caracteres.

| Grandeza | Valor |
|---|---:|
| JSON lidos | 1.041.566 |
| Teto pedido | 125.000 |
| Corpos aceitos | 120.758 |
| Vagas não preenchidas | 4.242 |
| Caracteres de corpo | 370.105.153 |
| Caracteres da peça segmentada | 445.216.574 |
| Divergência nome × `tipo_documento` | 37 |
| Arquivo | `corpos.jsonl`, 414 MB |

A cota segue a fração de arquivos de cada tipo. Ato ordinatório fica com 32.966 linhas (27,3% da amostra, 26,4% da origem). Despacho, certidão, decisão, sentença e acórdão acompanham a origem dentro de cerca de um ponto percentual. O piso de 20 só levanta tipo que a conta inteira deixaria quase de fora, e nunca passa da quantidade existente.

As 4.242 faltas estão concentradas. Despacho de inspeção tinha cota 5.958 e ficaram 1.923. Certidões de correição, inspeção, traslado, decurso e autoinspeção ficaram entre 0 e 3. O filtro de 200 caracteres tirou fórmula curta. Isso ajuda o texto da decisão.

A cota conta documento. O texto conta outra coisa. Sentença, acórdão e decisão são cerca de 27% das linhas e perto de três quartos dos caracteres. Ato, despacho e certidão são 67% das linhas e cerca de 17% dos caracteres. Mediana do corpo: sentença 6.610 caracteres, acórdão 10.426, decisão 1.926, ato ordinatório 474. Média e quartil estão no manifesto e não pesam a cota.

### Trato que o retreino precisa antes de qualquer peso

1. Tirar todo processo cujo SHA-256 caia em validação ou teste. A função já está em `scripts_experimentos/_comum/splits.py`: 80/10/10 pelos 20 dígitos do CNJ. O `corpos.jsonl` atual mistura os três blocos. Treinar nele e medir no teste do resumo vaza processo.
2. Gravar `ids_treino.json` dos ids que de fato entrarem. Sem isso não há documento fora do treino para repetir a fertilidade.
3. Empacotar por token na hora do treino. Uma linha por documento gasta passo em ato de 474 caracteres e completa 2048 com padding. O texto da decisão só domina se o batch for por token.
4. Para o resumo, juntar o corpo ao alvo prata. O montador `scripts_experimentos/resumo/01_montar_dataset_resumo.py` só aceita ementa de acórdão, entre 40 e 2.500 caracteres, ou o bloco «Tópico síntese do julgado» de sentença. Ato, despacho e certidão não têm esse alvo e não entram no SFT. O JSONL de 120 mil linhas, sozinho, não é dataset de resumo.
5. Para NB e protocolo INSS, fazer um conjunto pequeno auditado à parte. Não misturar esse rótulo no pré-treino causal.
6. Manter a proporção por tipo se a pergunta for «parece o juizado». Rebalancear por token se a pergunta for «o passo de gradiente cai na decisão». Temperatura 2 achataria o ato e deixaria de representar o acervo. Não é o critério que gerou esta pasta.

O ChatML de `segmentados/datasets_treino/chatml/` pede para reescrever a peça com marcas de seção. Não é fonte deste ajuste.

## Performer, antes de adaptar

Um fator por leitura. O peso publicado contra o piso, no mesmo id, no bloco de teste do corte por processo. Modo Instruct (`enable_thinking: false`, temperatura 0,7, `top_p` 0,8, `top_k` 20, `presence_penalty` 1,5), como a tabela do card. Think fica de fora desta comparação: é outro fator e a nota 82 não se transfere.

Servir `maritaca-ai/S5-nano-FP8` com `--language-model-only` e contexto curto. O BF16 fica guardado para um eventual LoRA.

### Resumo

Contrato já escrito em `docs/experimentos/resumo/prata/`.

| Peça | Regra |
|---|---|
| Entrada | Só o corpo |
| Piso RES-01 | As três primeiras frases do corpo, sem treino |
| Alvo | Ementa, ou «Tópico síntese do julgado». «Em síntese» no meio do relatório não entra |
| Métrica | F1 de unigrama e de bigrama. ROUGE-1, ROUGE-2 e ROUGE-L só se `rouge_score` estiver instalado |
| Decisão | O modelo precisa passar o piso no mesmo conjunto. A expectativa do ciclo é `f1_unigrama` maior que o experimento 01 |
| Fora | WordPiece do BERT, Pegasus e LongT5 como peso desta placa, Qwen 14B |

O 1,5B (RES-02) e o 3B (RES-03) continuam a grade Qwen2.5. O S5-nano não ocupa o lugar deles enquanto não houver jsonl. Se o S5 Instruct ganhar do piso, a grade Qwen2.5 de resumo deixa de ser o caminho principal e o DAPT não abre.

### NER no corpo

| Pergunta | Ouro | Número que os chats definem | O que o S5 pode reportar agora |
|---|---|---|---|
| POLO_ATIVO, ADVOGADO, MAGISTRADO | Sim, nas vistas cabeça e cauda | F1 de span. Meio ponto (0,005) na cauda não é efeito prático | Nada de útil no corpo isolado. O chat de datasets separou cabeça e cauda porque a janela do corpo perde esses papéis |
| Papel processual no LeNER | Não há mapa | F1 de papel perto de zero. Recall de menção é outro número. `PESSOA` não vira `POLO_ATIVO` | Não usar LeNER como juiz do S5 |
| Resíduo do encoder | Sim, na fatia que o encoder errou | Qwen emite JSON. JSON inválido ou offset ausente vira lista vazia. O script não inventa offset | O mesmo contrato, se um dia houver ouro. O resíduo só abre depois do F1 do encoder na mesma fatia |
| NB, protocolo INSS e entidade fora do tagset | Não | Os chats não definem F1 sem span | Taxa de JSON que valida no esquema, mais auditoria de dezenas de peças. Fluência não é acerto |

Pedir ao S5 «ache o NB» sem ouro produz texto convincente. O card jurídico avisa alucinação de fato e de norma no Jurema; o mesmo risco vale aqui, com um modelo que escreve peça de OAB. A auditoria humana é o performer dessa pergunta. Um F1 inventado contra expressão regular não substitui ouro.

## BPE

| Pergunta | Leitura |
|---|---|
| Dá para carregar o WordPiece de 35.768 peças | Não. Marcador `##` e o BPE de byte não são o mesmo corte. A cabeça de 248.320 está amarrada à saída |
| Onde medir | No `corpos.jsonl`, palavras por `split`, tokens com `add_special_tokens=False`, o mesmo documento nos dois lados |
| Quando acrescentar | Só se a queda relativa contra o tokenizador atual do S5 for material. O portão 0,10 do ciclo foi escrito para o WordPiece do BERTimbau. Num BPE de 248 mil peças, alguns milhares de termos do corpo dificilmente movem a taxa nesse tanto |
| Como inicializar | Média dos ids que o BPE atual usa para cortar a string. A string só entra se ainda não for um token único |
| O que deixar de fora | Número no formato CNJ, marcas `[CABECALHO]`, `[CORPO]`, `[ASSINATURA_RODAPE]`, e termo cuja contagem no texto empacotado fique abaixo de um piso |
| Efeito colateral | A linha nova é um vetor sem treino. No modelo amarrado, isso mexe na entrada e na saída. O ganho de OAB está nessa matriz. FP8 e GGUF não absorvem a linha: seria outro export |
| Amostra | Contar no texto concatenado. Contar um voto por documento promove a fórmula curta do ato («intime-se», «cumpra-se») e esconde o vocabulário da sentença longa. Polo, OAB e advogado quase não estão neste arquivo |

Fertilidade do S5-nano neste PJe ainda não foi medida. Até esse JSON existir, não há evidência de que o BPE seja o gargalo do resumo nem do NB.

## Efeitos colaterais de ajustar mesmo assim

| Efeito | Por que aparece neste modelo |
|---|---|
| Piora ao seguir instrução | O post-training já deixou o IFBench abaixo do Qwen3.5-4B nos dois modos. Outro passe de texto cru empurra na direção do artigo da ICLR 2024 |
| JSON de NER menos estável | No Instruct, o S5 já passa menos JSON que o Qwen3.5-4B (92,05 contra 94,32). SFT de ementa pode mover essa taxa de novo |
| Texto longo | No Think, LongBench v2 do S5 (49,70) fica abaixo do Qwen3.5-4B (54,08). Sentença tipo A tem mediana de 15.983 caracteres. O performer usa contexto curto de propósito |
| Modo Think ligado por engano | O padrão do card é pensar. A comparação com três frases deixa de ser a mesma tarefa |
| VRAM | LoRA bf16 do 4B fica na casa dos 10 GB em sequência curta. A janela de 262 mil não é configuração desta placa. Visão carregada ocupa memória sem entrar no texto |
| Vazamento | O JSONL atual inclui processo de teste. Qualquer número depois de treinar nele não responde ao contrato dos dois chats |
| Entidade sem ouro | O modelo escreve NB e protocolo com a mesma fluência da peça de exame. Sem auditoria, o ajuste parece ter funcionado |
| Qwen3.5-4B no lugar do S5 | Recomeça 28 pontos abaixo na OAB Instruct e gasta o corpus para reaprender direito brasileiro genérico |

## Ordem

1. Performer Instruct em FP8, no teste por processo, contra as três frases, com F1 de unigrama e bigrama. NER fechado continua no encoder. NER aberto no corpo fica na auditoria de JSON, em dezenas de peças, sem F1.
2. Se o resumo ganhar do piso, o peso permanece o publicado. O corpus de 120 mil corpos fica como censo e como base de contagem do BPE, não como treino.
3. Se perder, SFT LoRA bf16 no BF16, uma época, só ementa e tópico síntese, só processos de treino, perda só na resposta. Repetir o mesmo performer.
4. Medir fertilidade do BPE no corpo. Acrescentar peça só com queda material, e reexportar não entra no ciclo enquanto o número não existir.
5. DAPT no corpo cru, ou trocar a base pelo Qwen3.5-4B ou pelo Qwen2.5-3B, só se o SFT também ficar abaixo do piso. O 3B já tem ponto condicional no ciclo Qwen2.5 e não herda o post-training do S5.

## Fontes

- Card e modos: [huggingface.co/maritaca-ai/S5-nano](https://huggingface.co/maritaca-ai/S5-nano). FP8 e GGUF na mesma coleção.
- OAB-Bench, outra escala: [huggingface.co/datasets/maritaca-ai/oab-bench](https://huggingface.co/datasets/maritaca-ai/oab-bench).
- Jurema-7B, SFT de Q&A sobre Qwen2.5-7B-Instruct: [huggingface.co/Jurema-br/Jurema-7B](https://huggingface.co/Jurema-br/Jurema-7B).
- LoRA bf16 e ressalva ao QLoRA 4-bit na família Qwen3.5: [unsloth.ai/docs/models/qwen3.5/fine-tune](https://unsloth.ai/docs/models/qwen3.5/fine-tune).
- Queda de tarefa vizinha num LoRA de Qwen3.5-4B: [huggingface.co/sukhrobnurali/tooltuned-qwen-3.5-4b](https://huggingface.co/sukhrobnurali/tooltuned-qwen-3.5-4b).
- Gururangan et al., *Don’t Stop Pretraining*, ACL 2020.
- Cheng et al., *Adapting Large Language Models via Reading Comprehension*, ICLR 2024, arXiv:2309.09530.
- Contrato local: `docs/experimentos/resumo/prata/`, `docs/experimentos/ner/finetune/`, `docs/experimentos/ner/residuo/`, `scripts_experimentos/_comum/splits.py`, manifesto `corpos_125000`.
