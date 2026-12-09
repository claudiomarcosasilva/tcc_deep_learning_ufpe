# BC-18 — Dataset de CPT

O profiling já escolheu a temperatura. Este ponto materializa o texto. Não treina. O script é `05_montar_dataset.py`.

Cada linha sai de um JSON de `/datasets/dados_experimentos/segmentados/json`, aberto pelo `nome_do_arquivo` do perfil. O perfil das quatro corridas é `adaptacao/corpus_dapt/corpus_deduplicado/profiling_corpus.jsonl`. O corpo permanece. No DAPT a ordem das seções é cabeçalho, corpo, assinatura. No TAPT, 70% seguem essa ordem, 15% permutam as seções e 15% ficam só com o corpo quando ele tem pelo menos 30 palavras. TAPT não foi gravado.

A cota usa `temperatura` de `perfil_classes.json`. Há piso 1 quando o tamanho pedido comporta uma peça de cada grupo, e teto `n_medido`. Classe de um arquivo cujo nome carrega seis dígitos ou começa por `id` entra em `_outros_cauda_longa` antes da conta. Dentro do grupo o sorteio é por `peso_intra`. Da 16ª peça com a mesma tripla `(tipo, palavras_gt3, unicas_gt3)`, o peso vai a 5%. A escrita intercala os grupos. Não é a ordem do `profiling_corpus.jsonl`. A mesma semente não aninha os três cortes: cada tamanho recalcula a cota e sorteia de novo.

MLM e CLM receberiam o mesmo `text`. As quatro corridas são MLM, com `wwm` verdadeiro. CLM não foi gravado. Tier 1 e 2 saem com `uso_janela` `empacotar`. Tier 3 e 4 saem com `cabeca_cauda_miolo`. Este arquivo não fatia os 512 tokens.

## O que foi gravado

As quatro corridas usam semente 42, vista `canonico`, piso 1, 115 grupos de cota, 0 faltantes e 0 sem corpo. `experimento_04.jsonl` tem uma linha por corrida. A última, `2026-11-28T09:14:25Z`, é a de 25.000 documentos. É essa linha que o acompanhamento compara. `tipos_no_dataset` é 115 nas quatro.

| pasta | pedido | gravado | retorno |
|---|---:|---:|---|
| `dapt_mlm_150000` | 150.000 | 150.000 | `2026-11-28T08:57:38Z` |
| `dapt_mlm_455953` | 1.060.000 | 455.953 | `2026-11-28T09:11:29Z` |
| `dapt_mlm_50000` | 50.000 | 50.000 | `2026-11-28T09:12:55Z` |
| `dapt_mlm_25000` | 25.000 | 25.000 | `2026-11-28T09:14:25Z` |

O pedido de 1.060.000 esbarra no teto do perfil, que tem 455.953 documentos. O `manifesto.json` de `dapt_mlm_455953` ainda nomeia o arquivo como `dapt_mlm_1060000/corpus.jsonl`. A pasta com esse nome não está no depósito. O arquivo presente é `dapt_mlm_455953/corpus.jsonl`.

No acervo gravado, as maiores cotas são `_despacho` 108.742, `_decisao` 82.151, `_sentenca` 68.608, `_atoordinatorio` 66.524, `_certidao` 59.650 e `_acordao` 32.038. Vários tipos raros ficam em 1. `_outros_cauda_longa` fica em 25 nos quatro cortes.

FT e RL continuam parados. O segmentado não traz rótulo nem par de preferência.

## Comando

```bash
python3 novos_experimentos/base_comum/dataset_creator/05_montar_dataset.py \
  --perfil /srv/refator/trabalho_tcc_deep/resumo_experimentos/base_comum/adaptacao/corpus_dapt/corpus_deduplicado/profiling_corpus.jsonl \
  --classes /srv/refator/trabalho_tcc_deep/resumo_experimentos/base_comum/adaptacao/corpus_dapt/corpus_deduplicado/perfil_classes.json \
  --origem /datasets/dados_experimentos/segmentados/json \
  --saida /srv/refator/trabalho_tcc_deep/resumo_experimentos/base_comum/dataset_creator \
  --fase dapt --proposito mlm --tamanho 150000 --seed 42 --confirmar
```

Troque `--tamanho` por `50000`, `25000` ou `1060000`. No Demiurgo a sonda usa `profiling_corpus_mini.jsonl` e tamanho até 20.000.
