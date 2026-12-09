# Objetivo

Adaptar o encoder ao acervo sem misturar essa adaptação com o vocabulário nem com o fine-tuning.

A amostra estratificada (experimento 01) é a massa do piloto. O profiling do acervo, a cota por temperatura e a ordem do dataset de pré-treino contínuo e de pós-treino ficam em `docs/experimentos/base_comum/dataset_creator/`. Esta pasta treina. Não reabre o profiling.

Um fator muda por comparação. A adaptação de 1.042.000 documentos continua bloqueada até a cauda de C-NER-01 a C-NER-04 estar medida.

## Entrada que o tokenizer entrega

O tokenizer fechou. O que esta adaptação compara, no STJ IRIS e no BERTimbau, é o WordPiece original contra o estendido da mesma família. Os comandos dos pontos abaixo não foram trocados: o experimento 02 continua no STJ do hub, uma época, amostra do experimento 01. A troca de tokenizador é o fator da comparação, uma família por vez, e ainda não é um ponto novo.

| encoder | original | estendido | peças estendidas | fertilidade no recorte de 1.042.000 |
|---|---|---|---:|---|
| STJ IRIS large | `stjiris/bert-large-portuguese-cased-legal-mlm` | `resumo_experimentos/base_comum/tokenizer/vocab_stjiris/` | 67.212 | 1,8305 contra 2,0566, queda 0,1099 |
| BERTimbau large | `neuralmind/bert-large-portuguese-cased` | `vocab_bertimbau_large/` | 67.030 | 1,9008 contra o mesmo 2,0566, queda 0,0758 |
| BERTimbau base | `neuralmind/bert-base-portuguese-cased` | `vocab_bertimbau/` | 67.030, as peças do large | a taxa 1,9008 é a do large |

`do_lower_case` fica false. O vetor das peças novas é a média dos subtokens do modelo que as recebeu. Carregar o tokenizer do STJ no BERTimbau mistura famílias: há 53 formas normalizadas de cada lado que não coincidem. Os checkpoints `vocab_*` são `BertModel`. A cabeça `cls.predictions` não está no arquivo. O MLM a treina do zero. O aviso do `BertForMaskedLM` em `valida_token.py` é esse nascimento, não um vocabulário corrompido.

O S5-nano (`maritaca-ai/S5-nano`) entra, se entrar, em trilha própria. É continued pretraining do Qwen3.5-4B e não recebe `vocab_stjiris` nem `vocab_bertimbau`. `docs/viabilidade_dapt_slm.md` já marca a cópia do WordPiece como caminho sem lugar e registra que a fertilidade do S5 neste PJe não foi medida. O experimento 04 desta pasta continua o pré-treino causal do Qwen, com `--confirmar`, e não é o treinador do S5. Qwen e RoBERTa também ficam com o BPE que já têm: a extensão de BPE no experimento de tokenização não passou do portão de 0,10.

O 1,3971 do jsonl do tokenizer é o WordPiece em minúsculas. Não é a taxa dos arquivos desta tabela. O relatório está em `docs/experimentos/base_comum/tokenizer.md`.

## Pontos

| arquivo | script |
|---|---|
| experimento_01.md | `novos_experimentos/base_comum/dataset_creator/04_amostra_estratificada.py` — retorno continua aqui |
| experimento_02.md | `novos_experimentos/base_comum/adaptacao/05_dapt_mlm.py` |
| experimento_03.md | `novos_experimentos/base_comum/adaptacao/06_tapt_mlm.py` |
| experimento_04.md | `novos_experimentos/base_comum/adaptacao/07_pretreino_causal_qwen.py` |
| experimento_05.md | `novos_experimentos/base_comum/adaptacao/08_amostra_corpos.py` |
| experimento_06.md | `novos_experimentos/base_comum/adaptacao/09_montar_corpus_tapt.py` — depósito `corpus_dapt_{N}/` |
