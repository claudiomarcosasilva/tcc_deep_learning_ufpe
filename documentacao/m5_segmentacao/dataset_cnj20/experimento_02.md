# SEG-D02 — Buckets binários `np.memmap` de segmentação (3 estados)

Pré-tokeniza os splits gerados pelo `SEG-D01` para os encoders **`stjiris`**, **`bertimbau_large`** e **`stjiris_desotimizado`**, gerando os shards em `resumo_experimentos/segmentacao/buckets_cnj20/<modelo>/`.

## Contrato e derivação dos rótulos

- **Tokenização limpa (`return_offsets_mapping=True`):** texto plano sem marcas artificiais, janelas de `max_length = 512` e `stride = 64`, sem packing entre documentos.
- **3 estados de região + `-100` nos especiais:**
  - `0` (`CABECALHO`) quando `char_start < fronteira_corpo`;
  - `1` (`CORPO`) quando `fronteira_corpo <= char_start < fronteira_assinatura`;
  - `2` (`ASSINATURA`) quando `char_start >= fronteira_assinatura`;
  - `-100` para `[CLS]`, `[SEP]` e `[PAD]`.
- **Arquivos por shard `bucket_NNN` (`buckets_treino/`, `buckets_validacao/`, `buckets_teste/`):** `.bin`, `.len`, `.labels`, `.char_starts`, `.char_ends`, `.doc_idx`, `.win_idx`, `.tem_fronteira` e `.meta.json`, acompanhados de `docs_meta.jsonl`, `label_map.json` e `receita_manifesto.json`.
- **Compatibilidade arquitetural:** permite treinar classificador de 3 estados (com cabeça auxiliar opcional de *Label Shift* inspirada em Malik et al., NLLP/EMNLP 2022) e aplicar **Viterbi Monotônico** (`0 → 1 → 2`) na inferência devolvendo offsets exatos em caracteres.

## Execução

Ver instruções em [fluxo_ativacao.md](fluxo_ativacao.md). Pendente de execução integral no Neuron (`192.168.15.15`) com `--confirmar`.

