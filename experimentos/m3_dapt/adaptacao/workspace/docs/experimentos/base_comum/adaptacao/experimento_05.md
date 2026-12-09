# BC-07 — TAPT segmentado: corpo do JSON, não o texto plano

Dois insumos descrevem o mesmo acervo. O TAPT segmentado lê o JSON em `segmentados/json` (campo `secoes`) e mascará só o `corpo`. O texto em `textos_limpos_total` é o controle que não separa zona. O tokenizer é o segundo fator, na mesma família, sobre o mesmo JSONL de corpos.

O passe nos 1.042.000 continua bloqueado até a cauda de C-NER-01 a C-NER-04. O piloto cabe numa amostra de corpos. Roda no servidor `192.168.15.15`.

## O que os dois exemplos gastam de máscara

A certidão segmentada tem 952 caracteres no total dos spans:

| zona | caracteres | fatia | o que o MLM veria |
|---|---:|---:|---|
| cabeçalho | 497 | 52% | brasão, vara, classe, CNJ, polos, advogados, OAB |
| corpo | 191 | 20% | o ato: trânsito em julgado, data, nome e cargo |
| assinatura | 264 | 28% | carimbo repetido, URL `.seam`, id, hash, `Imprimir`, `Gerar PDF` |

No texto plano dessa peça, cerca de quatro em cada cinco tokens mascarados caem no timbre e no carimbo. A sentença longa do outro exemplo inverte a conta: o corpo é quase o documento inteiro, e as duas fontes convergem. A diferença está nas peças curtas, que são a maioria dos arquivos (ato, despacho, certidão).

O rodapé ainda duplica o que o corpo já fechou. Na certidão, `LUIZ HENRIQUE CANDIDO` / `Analista Judiciário` está no corpo; o carimbo repete o nome, a hora, e acrescenta a URL e os botões. Mascarar isso ensina o encoder a completar formulário.

O cabeçalho tem as duas metades. As quatro primeiras linhas (`PODER JUDICIÁRIO` até a vara) se repetem para o mesmo juízo. Da classe processual para baixo estão `EXEQUENTE`, OAB e `INSS`, que o NER usa. Misturar o timbre inteiro, na mesma proporção do corpo, faz o MLM das peças curtas decorar o ofício.

## Corte

1. Fonte: `segmentados/json`, seção `secoes.corpo`. Sem as marcas `[CABECALHO]`, `[CORPO]` e `[ASSINATURA_RODAPE]`. O NER e a segmentação leem texto sem essas marcas; o MLM que as visse mudaria a distribuição na hora do ajuste fino.
2. Fora do MLM: `assinatura_rodape` inteira.
3. Cabeçalho: não entra neste ponto. Se um ponto futuro quiser o léxico dos polos, a entrada é só da linha da classe para baixo, num JSONL separado, com cota menor que a do corpo. Não se soma 1:1 com o corpo.
4. Corpos curtos se empacotam até 512 com `[SEP]`, que é o que `mlm.empacotar` já faz. O corpo desta certidão tem 191 caracteres. O piso `--min-chars 200` de `08_amostra_corpos.py` descarta exatamente esse ato. No piloto segmentado o piso fica em 40 caracteres, para pular vazio e manter a certidão.
5. O texto plano permanece o corpus do DAPT já definido no experimento 02 (amostra estratificada de `textos_limpos_total`). Não é a entrada do TAPT segmentado.

## Tokenizer, um fator de cada vez

A massa de corpos é a mesma. Mudam o checkpoint e o tokenizer, sempre da mesma família.

| lado | o que carrega | fertilidade já medida em 1.042.000 | palavras em 512 tokens |
|---|---|---:|---:|
| padrão | `stjiris/bert-large-portuguese-cased-legal-mlm` | 2,0566 | cerca de 249 |
| estendido | `resumo_experimentos/base_comum/tokenizer/vocab_stjiris/` | 1,8305 (queda 0,1099) | cerca de 280 |

O estendido do STJ passou o portão de 0,10. O do BERTimbau large ficou em 0,0758 e não entra neste ponto. Carregar o tokenizer de uma família no encoder da outra mistura as 53 formas que não coincidem.

O arquivo `vocab_stjiris` é `BertModel`: a cabeça `cls.predictions` nasce no primeiro passo. O STJ do hub já traz essa cabeça. A perda do passo 0 não compara vocabulário. A comparação é a perda depois do aquecimento, e o F1 de NER na mesma vista, com o mesmo ajuste fino.

O ganho de janela do estendido aparece no corpo longo (sentença, acórdão). Na certidão de 191 caracteres os dois tokenizers cabem folgados em 512; empacotar vários corpos curtos é o que enche a sequência.

## Comando do piloto

No servidor de treino, com a pasta de JSON já montada em `/datasets/dados_experimentos/segmentados/json`:

```bash
python3 novos_experimentos/base_comum/adaptacao/08_amostra_corpos.py \
  --origem /datasets/dados_experimentos/segmentados/json \
  --saida /srv/refator/trabalho_tcc_deep/resumo_experimentos/base_comum/adaptacao/corpos_piloto \
  --limite 20000 --minimo 20 --min-chars 40

python3 novos_experimentos/base_comum/adaptacao/05_dapt_mlm.py \
  --entrada /srv/refator/trabalho_tcc_deep/resumo_experimentos/base_comum/adaptacao/corpos_piloto/corpos.jsonl \
  --saida /volume/sdb1/checkpoints_tcc/tapt_corpo_stj \
  --executar
```

A segunda corrida troca só `--modelo` para o diretório `vocab_stjiris` e grava noutro checkpoint. O ajuste fino que lê esses diretórios é o do NER, três colunas: sem MLM, DAPT no texto plano, TAPT no corpo.
