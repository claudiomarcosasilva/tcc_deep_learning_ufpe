# M2 — Destaques

- Expansão lexical *cased* de `29.794` para `67.212` tokens (`STJ-IRIS`, `+37.418`) e `67.030` (`BERTimbau-large`, `+37.236`), reduzindo a fertilidade de `2,0566` para `1,8305` subtokens/palavra (`-10,99%`) e elevando a capacidade útil das janelas de `512` tokens.
- Deduplicação estrutural `Drain + TF-IDF` intra-classe (`06_deduplicacao_tfidf_template.py`) reduziu `1.041.566` documentos para **`455.953`** (`2,28×`, `139` tipos, `104.254` `CNJ-20`), elevando o `IEOT` BERT-512 de `0,6619` (`33,81%` padding) para `0,7242` (`27,58%`) e Qwen 8k/16k para `0,2079` / `0,1099`.
- Subamostragens estratificadas por *water-filling* + Maiores Restos de Hamilton em `dataset_creator/dapt_mlm_{250000..25000}` preservaram **`139/139` tipos** (`TV_tipo = 0,000403` em `150k` e `0,003850` em `25k` vs. deduplicada).
- Materialização de `8` *shards* binários `np.memmap` (`bucket_000..007`, `.bin`, `.len`, `.spans`, `.meta.json`) com `TV_tipo` entre `0,00075` e `0,00093` e zero vazamento entre treino e validação por `processo_id`.
