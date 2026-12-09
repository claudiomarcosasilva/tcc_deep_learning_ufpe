# NER-13 — Buckets binários `np.memmap` de NER BIOES por família

Execução concluída no Neuron (`192.168.15.15`) em **2026-11-30T12:22:42Z** (`600,38 s` totais para os 3 modelos), pré-tokenizando os splits de `resumo_experimentos/ner/bioes_cnj20/` (`train_balanceado.jsonl`, `validation.jsonl`, `test.jsonl`) no contrato de buckets binários `np.memmap`.

## Parâmetros e contrato

| Campo | Valor |
|---|---|
| ID de retorno | `NER-13` (`resumo_experimentos/ner/dataset_bioes_cnj20/experimento_02.jsonl`) |
| Script | `novos_experimentos/base_comum/dataset_creator/dataset_creator_bert_ner.py` |
| Entrada | `/srv/refator/trabalho_tcc_deep/resumo_experimentos/ner/bioes_cnj20/` (`train_sha256: e727560a56cdf3b1...`, `val_sha256: 4fa2f361997fc6ac...`) |
| Saída | `/srv/refator/trabalho_tcc_deep/resumo_experimentos/ner/bioes_buckets/<modelo>/` (`7,7 GB` totais) |
| Packing / Spillover | `doc_sentences_stride` (`max_length = 512`, `stride = 64`), sem packing entre documentos e sem descarte de cauda |
| Agrupamento | `por_comprimento` (8 buckets no treino, 4 em validação e 4 em teste), compatível com Dynamic Padding múltiplo de 8 |
| Alinhamento / Rótulos | `40` tags BIOES (`"O" = 0`); 1º subtoken da palavra rotulado, continuações em `-100` |
| Integridade física | `integridade_bytes_ok = true` em todos os shards (`.bin`, `.len`, `.labels`, `.word_ids`, `.doc_idx`, `.win_idx`) |

## Comparativo dos 3 conjuntos depositados (`164.843` docs por modelo)

| Modelo (`vocab_size`) | Disco | Treino (`109.007` docs) | Validação (`27.824` docs) | Teste (`28.012` docs) | Duração | Redução vs. original (`29.794`) |
|---|---:|---:|---:|---:|---:|---|
| `stjiris_desotimizado` (`29.794`) | 2,7 GB | 365.700 jan · 166.296.212 tok | 72.718 jan · 32.197.954 tok | 71.345 jan · 31.506.285 tok | 252,50 s | baseline (`0%`) |
| `bertimbau_large` (`67.030`) | 2,5 GB | 341.589 jan · 153.853.284 tok | 67.840 jan · 29.610.873 tok | 66.599 jan · 28.973.331 tok | 196,70 s | **−6,62% janelas** · **−7,64% tokens** |
| `stjiris` (`67.212`) | 2,5 GB | 332.550 jan · 148.771.402 tok | 66.045 jan · 28.486.830 tok | 64.865 jan · 27.858.227 tok | 151,18 s | **−9,08% janelas** · **−10,82% tokens** |

## Distribuição por comprimento nos 8 buckets de treino (`bucket_000`..`bucket_007`)

| Bucket | `stjiris_desotimizado` (`min`–`max`, fill) | `bertimbau_large` (`min`–`max`, fill) | `stjiris` (`min`–`max`, fill) |
|---|---|---|---|
| `bucket_000` | 45.713 jan · `67–324` (`0,3664`) | 42.699 jan · `67–311` (`0,3754`) | 41.569 jan · `67–299` (`0,3768`) |
| `bucket_001` | 45.713 jan · `324–453` (`0,7617`) | 42.699 jan · `311–422` (`0,7142`) | 41.569 jan · `299–405` (`0,6834`) |
| `bucket_002` | 45.713 jan · `453–512` (`0,9771`) | 42.699 jan · `422–512` (`0,9479`) | 41.569 jan · `405–512` (`0,9299`) |
| `bucket_003`..`bucket_007` | `512–512` (`1,0000`) | `512–512` (`1,0000`) | `512–512` (`1,0000`) |

