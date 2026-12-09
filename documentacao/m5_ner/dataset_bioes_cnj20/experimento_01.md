# NER-12 — Reunificação BIOES por CNJ-20 e balanceamento do treino

Execução concluída no Neuron (`192.168.15.15`) em **2026-11-30T08:29:36Z** (`109,74 s`), reunificando os 216 arquivos de `/datasets/dados_experimentos/ner/bioes/segregados` e reconstruindo os splits sem colisão nos 20 primeiros dígitos do CNJ (`cnj20`).

## Parâmetros e linhagem

| Campo | Valor |
|---|---|
| ID de retorno | `NER-12` (`resumo_experimentos/ner/dataset_bioes_cnj20/experimento_01.jsonl`) |
| Script | `novos_experimentos/ner/finetune/01_reorganizar_bioes_cnj20.py` |
| Origem / Fonte | `/datasets/dados_experimentos/ner/bioes` (`segregados`, 216 arquivos) |
| Saída de dados | `/srv/refator/trabalho_tcc_deep/resumo_experimentos/ner/bioes_cnj20/` (`4,1 GB`) |
| Seed / Frações | `seed = 42` · `0,80 / 0,10 / 0,10` (Stratified Group Split por `cnj20`) |
| Balanceamento do treino | `deduplicar_treino = true` · `cap_cnj_treino = 3` · `alpha_tipo = 0,5` · `ordem_treino = intercalada` |
| SHA-256 `mapa_cnj20_splits.json` | `899ee7ac39f06031e323faea024c5f609ad01de8b5b61f68ecf007b2cfbc8089` |

## Garantias e auditoria da Passada 1

- **Documentos indexados:** `279.323` (`0` duplicados por `id`, `0` desalinhamentos `len(tokens) != len(ner_tags)`).
- **Processos CNJ-20 únicos no NER:** `75.310`.
- **Cruzamento com profiling:** `138.242` hits em `corpus_deduplicado`, `140.954` hits em `corpus_total`, `127` em fallback (`0,05%`).
- **Transições BIOES ilegais:** `0` (`{}`).
- **Colisões CNJ-20 entre splits (`train∩val`, `train∩test`, `val∩test`, `livres∩ner`):** `0` em todos os pares.
- **Tags observadas em `validation`/`test` ausentes em `train_balanceado`:** `[]` (`0`).

## Comparação dos splits gerados

| Split | Documentos | CNJ-20 únicos | Deduplicados | `> 400` tokens | `> 510` tokens | Tipos | Entropia tipos | Tags BIOES |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `train_completo.jsonl` | 223.487 | 60.248 | 49,51% | 31,19% | 24,17% | 62 | 0,5440 | 40 |
| `train_balanceado.jsonl` | 109.007 | 53.078 | 66,09% | 43,41% | 34,37% | 59 | 0,5578 | 40 |
| `validation.jsonl` | 27.824 | 7.531 | 49,71% | 31,56% | 24,62% | 36 | 0,6308 | 39 |
| `test.jsonl` | 28.012 | 7.531 | 49,09% | 30,78% | 23,75% | 42 | 0,6008 | 39 |

No `train_balanceado.jsonl`, a distribuição de `faixa_curriculum` ficou em `dificil = 43.528`, `intermediario = 39.130` e `facil = 26.349`, mantendo cobertura integral das 11 entidades (inclusive `VALOR_CAUSA = 15.106`, `TERCEIRO = 20.186`, `ORGAO_JULGADOR = 23.662` e `PRAZO = 40.102`).

## Artefatos depositados (`resumo_experimentos/ner/bioes_cnj20/`)

| Arquivo | Tamanho | Papel |
|---|---:|---|
| `train_completo.jsonl` | 2,1 GB | Controle integral sem colisão CNJ-20 |
| `train_balanceado.jsonl` | 1,4 GB | Treino principal deduplicado e balanceado |
| `validation.jsonl` | 271 MB | Validação natural (`7.531` CNJ-20 inéditos) |
| `test.jsonl` | 266 MB | Teste cego natural (`7.531` CNJ-20 inéditos) |
| `ids_cnj20_livres.jsonl` | 51 MB | `128.243` docs deduplicados em `34.235` CNJ-20 fora do NER |
| `mapa_cnj20_splits.json` | 2,6 MB | Mapa canônico `cnj20 → split` para parear `span/` |
| `manifesto_bioes_cnj20.json` | 8,3 KB | Estatísticas, parâmetros, garantias e SHA-256 |

