# BC-01 — Fertilidade dos tokenizers

Mede tokens por palavra no texto plano, com `add_special_tokens=False`. O cálculo está em `scripts_experimentos/preparacao_modelo/02_benchmark_fertilidade.py`. O `01_fertilidade_tokenizers.py` dispara esse script e, nessa chamada, grava o retorno em `experimento_01.jsonl`. O mesmo script aceita chamada à mão: lê só `*.txt` na raiz de `--textos` e grava `fertilidade.json` em `--saida`.

| Campo | Valor |
|---|---|
| Script | `novos_experimentos/base_comum/tokenizer/01_fertilidade_tokenizers.py` |
| Cálculo | `scripts_experimentos/preparacao_modelo/02_benchmark_fertilidade.py` |
| Modelos do ponto | BERTimbau-base e STJ IRIS large |
| Host do cálculo | `192.168.15.15` |
| Saída do ponto | `fertilidade.json` na raiz do depósito |

```bash
python3 novos_experimentos/base_comum/tokenizer/01_fertilidade_tokenizers.py \
  --textos /datasets/dados_experimentos/textos_limpos_total \
  --saida /srv/refator/trabalho_tcc_deep/resumo_experimentos/base_comum/tokenizer \
  --limite 20000 --executar
```

Qwen e RoBERTa entram com `--incluir-qwen` e `--incluir-roberta`. Essas flags são ablação e não medem a extensão cased.

## Fertilidade da extensão, fora do jsonl

Quatro corridas foram chamadas à mão, sem `gravar()`. Não sobrescreveram o `fertilidade.json` da raiz. Os dois lados são cased. A queda é `(taxa_stj − taxa) / taxa_stj`.

No recorte de 1.042.000 documentos e 540.879.878 palavras, o STJ original ficou em 2,0566, `vocab_stjiris` em 1,8305 (queda 0,1099) e `vocab_bertimbau_large` em 1,9008 (queda 0,0758). Arquivos: `acervo_1024000/fertilidade_stj_estendido/fertilidade.json` e `acervo_1024000/fertilidade_bertimbau_estendido/fertilidade.json`. Em 512 tokens esse recorte cabe 249 palavras no STJ original, 280 em `vocab_stjiris` e 269 em `vocab_bertimbau_large`. O 2,0566 é este recorte. O 2,0563 já depositado é o prefixo de 1.024.000 documentos.

No recorte de 20.000 documentos e 7.526.781 palavras, o STJ original ficou em 2,2186, `vocab_stjiris` em 1,9410 (queda 0,1251) e `vocab_bertimbau_large` em 2,0347 (queda 0,0829). A taxa 2,2186 confere com a fertilidade já conhecida desse prefixo. Arquivos: `fertilidade_stj_estendido/fertilidade.json` e `fertilidade_bertimbau_estendido/fertilidade.json`.

O portão de 0,10, neste recorte pareado, passa em `vocab_stjiris` e fica aquém em `vocab_bertimbau_large`. O ciclo cased usa `vocab_stjiris`. Essas taxas não substituem o 1,3971 do `vocab.txt` do experimento 04, medido com minúsculas. A queda 0,3168 mistura vocabulário novo com perda de caixa e acento. Sem linha no jsonl, o juízo de `queda_relativa` não se move com estes números.
