# M2 — Desdobramento 5: Pré-Tokenização Offline e Arquitetura de Shards Binários (`np.memmap`)

Este documento formaliza a arquitetura de persistência e leitura adotada em [`novos_experimentos/base_comum/dataset_creator/`](../../../experimentos/m2_dataset/dataset_creator/workspace/novos_experimentos/base_comum/dataset_creator/_motor_buckets_dataset.py) e seus consumidores em M3, M4 e M5: o padrão de **Pré-Tokenização Offline com *Shards* Binários Mapeados em Memória** (*Offline Pre-Tokenized Sharded Binary Memory-Mapped Dataset*), estendido para **Unidades Intercambiáveis de Complexidade e Currículo Embarcados** e ***Virtual Epoch Schedules*** (`.npy`).

---

## 1. Visão Executiva — Fabricação Offline vs. Consumo Online

Na esteira tradicional baseada em arquivos `.jsonl` (texto UTF-8), cada rodada ou época de treinamento obriga a CPU a reabrir milhões de linhas JSON, decodificar strings, executar o tokenizador WordPiece/BPE, gerenciar janelas deslizantes e empacotar sequências — gerando gargalo de I/O e ociosidade de GPU.

A arquitetura do projeto divide rigidamente esse ciclo em dois momentos segregados:

```mermaid
flowchart LR
    subgraph F1 ["Momento 1: Fabricacao Offline Unica (M2 - dataset_creator)"]
        IN["Corpus + profiling_corpus.jsonl + Taxonomia"] --> SPLIT["Isolamento zero leakage por processo_id + TVD"]
        SPLIT --> TOK["Tokenizacao + Packing (.spans) + Alinhamento BIOES/Chars"]
        TOK --> BIN["Shards Atomicos np.memmap (.bin, .len, .spans, .meta.json)"]
        BIN --> AUD["validar_round_trip_memmap + receita_manifesto.json + schedules (.npy)"]
    end

    subgraph F2 ["Momento 2: Consumo Online Multi-Periodo (M3 / M4 / M5)"]
        AUD --> MM["Abertura Zero-Copy via np.memmap (sem RAM residente)"]
        MM --> COLL["Collator Online (RoBERTa Dynamic Masking / Viterbi / Classificacao)"]
        COLL --> GPU["Treino DAPT, TAPT, NER, Classificacao e Segmentacao"]
    end
```

Nesse desenho, não se transportam arquivos `.jsonl` gigantescos para os laços de treino em épocas ou meses distintos: cada `bucket_NNN` funciona como uma **unidade binária fechada e intercambiável de complexidade**, já auditada e pronta para alimentar qualquer experimento subsequente.

---

## 2. Genealogia e Inspirações Arquiteturais

A engenharia implementada no repositório sintetiza quatro pilares consolidados da literatura e da indústria de LLMs, acrescentando uma camada própria para o domínio jurídico:

| Pilar / Referência | O Que Foi Herdado no Projeto | Onde Aparece no Código |
|---|---|---|
| **1. MosaicML Streaming (`MDS` — *Mosaic Data Shard*)** | Desacoplamento offline/online; *shards* binários auto-contidos acompanhados de manifesto de índice (`index.json`); leitura sob demanda sem estourar RAM; retomada determinística no meio da época (*mid-epoch resumability*) e *data mixing* flexível entre fluxos | `receita_manifesto.json` + `<bucket>.meta.json` em [`_motor_buckets_dataset.py`](../../../experimentos/m2_dataset/dataset_creator/workspace/novos_experimentos/base_comum/dataset_creator/_motor_buckets_dataset.py#L2114) |
| **2. MosaicBERT (Portes et al., NeurIPS 2023) & Krell et al. (2021)** | Eliminação do desperdício quadrático $O(L^2)$ em `[PAD]` por *Sequence Packing* sem atenção cruzada entre documentos empacotados na mesma janela (`MAX_SPANS_POR_JANELA = 24`) | Matriz `<bucket>.spans` `[n_janelas, 24, 2]` `int32` em [`_motor_buckets_dataset.py`](../../../experimentos/m2_dataset/dataset_creator/workspace/novos_experimentos/base_comum/dataset_creator/_motor_buckets_dataset.py#L1337-L1445) |
| **3. Megatron-LM (Shoeybi et al., 2019; Narayanan et al., SC 2021) / GPT-NeoX** | Armazenamento contíguo de `input_ids` em binário puro (`uint16` / `int32`) e matriz de comprimentos para fatiamento *zero-copy* via `np.memmap` apoiado no *page cache* do sistema operacional | `<bucket>.bin` + `<bucket>.len` com promoção automática `uint16 -> int32` acima de `65.535` tokens ([`_motor_buckets_dataset.py`](../../../experimentos/m2_dataset/dataset_creator/workspace/novos_experimentos/base_comum/dataset_creator/_motor_buckets_dataset.py#L1325-L1333)) |
| **4. PyArrow IPC & RoBERTa *Dynamic Masking* (Liu et al., 2019)** | Suporte opcional a `.arrow` colunar e preservação do mascaramento estocástico `[MASK]` **em tempo de *collator*** (nunca congelado no disco) para evitar repetição de máscaras entre épocas | Flags `--formato {bin,arrow,ambos}` e *collator* dinâmico em [`treinar_dapt_bert.py`](../../../experimentos/m3_dapt/dapt_bert/workspace/novos_experimentos/base_comum/dapt_bert/treinar_dapt_bert.py) |

### O Diferencial Autoral do TCC sobre `MDS` e `Megatron-LM`

Nem o `MDS` padrão da MosaicML nem o `.bin/.idx` do `Megatron-LM` embarcam estratificação jurídica nem currículos prontos por *shard*. A extensão autoral construída em `dataset_creator/` acrescenta cinco propriedades:

1. **Invariância `TVD` e complexidade embarcadas por *shard*:** cada `bucket_NNN` já nasce balanceado contra a massa deduplicada (`TV_tipo` entre `0,00075` e `0,00093`) e registra no `.meta.json` `score_dificuldade`, Guiraud médio, `n_warmup` e hash `sha256`.
2. **Isolamento físico `zero leakage` por `processo_id`:** o particionamento `buckets_treino/`, `buckets_validacao/` e `buckets_teste/` impede matematicamente que peças do mesmo processo CNJ cruzem splits.
3. **Desacoplamento físico × lógico com *Virtual Epoch Schedules* (`.npy`):** em [`dataset_creator_bert_cls.py`](../../../experimentos/m2_dataset/dataset_creator/workspace/novos_experimentos/base_comum/dataset_creator/dataset_creator_bert_cls.py#L4-L10), os tensores pesados existem em **uma única cópia física**, enquanto 4 currículos distintos (`disperso_equilibrado`, `curriculo_ppl_suave`, `fases_clean_first`, `curriculo_ppl_com_cap_md5`) são apenas vetores leves `epoca_E.npy` (`int32`) de índices permutados.
4. **Escrita atômica + auditoria *round-trip* antes de alocar GPU:** todos os binários nascem em `.<nome>.<pid>.tmp`, trocam via `os.replace` e são reabertos por [`validar_round_trip_memmap`](../../../experimentos/m2_dataset/dataset_creator/workspace/novos_experimentos/base_comum/dataset_creator/_motor_buckets_dataset.py#L1564) antes do encerramento da geração.
5. **Leitor agnóstico a *framework*:** [`base_comum/dapt_bert/nucleo.py`](../../../experimentos/m3_dapt/dapt_bert/workspace/novos_experimentos/base_comum/dapt_bert/nucleo.py) lê `tokenizer.json` e `np.memmap` sem importar `torch` nem `transformers`, funcionando inclusive em ambientes leves ou heterogêneos.

---

## 3. Anatomia dos Contratos Binários por Tarefa no Repositório

| Tarefa / Gerador | Arquivos por Shard (`bucket_NNN`) | Tipos e Dimensões Típicas | Particularidades Embarcadas e Consumidor |
|---|---|---|---|
| **MLM / CLM** ([`_motor_buckets_dataset.py`](../../../experimentos/m2_dataset/dataset_creator/workspace/novos_experimentos/base_comum/dataset_creator/_motor_buckets_dataset.py), [`bert_mlm`](../../../experimentos/m2_dataset/dataset_creator/workspace/novos_experimentos/base_comum/dataset_creator/dataset_creator_bert_mlm.py), [`qwen_clm`](../../../experimentos/m2_dataset/dataset_creator/workspace/novos_experimentos/base_comum/dataset_creator/dataset_creator_qwen_clm.py), [`causal`](../../../experimentos/m2_dataset/dataset_creator/workspace/novos_experimentos/base_comum/dataset_creator/dataset_creator_causal.py)) | `.bin`, `.len`, `.spans`, `.meta.json` + `receita_manifesto.json` | `.bin`: `uint16` (`vocab<=65.535`) ou `int32`; `.len`: `int32`; `.spans`: `int32[n, 24, 2]` | Packing `[CLS]...[SEP]` (MLM) ou `EOS` (CLM) sem atenção cruzada. Consumido por [`treinar_dapt_bert.py`](../../../experimentos/m3_dapt/dapt_bert/workspace/novos_experimentos/base_comum/dapt_bert/treinar_dapt_bert.py) e [`treinar_tapt_bert.py`](../../../experimentos/m4_tapt/tapt_classificacao/workspace/novos_experimentos/classificacao/tapt/treinar_tapt_bert.py) |
| **NER BIOES** ([`dataset_creator_bert_ner.py`](../../../experimentos/m2_dataset/dataset_creator/workspace/novos_experimentos/base_comum/dataset_creator/dataset_creator_bert_ner.py)) | `.bin`, `.len`, `.labels`, `.word_ids`, `.doc_idx`, `.win_idx`, `.meta.json` | `.bin`/`.word_ids`/`.doc_idx`: `int32`; `.labels`/`.win_idx`: `int16` | `stride=64`, **sem *packing* inter-docs** e sem descarte de *spillover* curto; rótulo no 1º subtoken (`-100` nos demais). Consumido por [`06_treinar_avaliar_ner_bioes.py`](../../../experimentos/m5_ner/finetune/workspace/novos_experimentos/ner/finetune/06_treinar_avaliar_ner_bioes.py) |
| **Classificação + *Schedules*** ([`dataset_creator_bert_cls.py`](../../../experimentos/m2_dataset/dataset_creator/workspace/novos_experimentos/base_comum/dataset_creator/dataset_creator_bert_cls.py)) | `.bin`, `.len`, `.labels`, `.ppl`, `.rank_ppl`, `.flags` + `schedules/<nome>/epoca_E.npy` | `.ppl`/`.rank_ppl`: `float32`; `.flags`: `uint8[n, 4]`; `epoca_E.npy`: `int32` | 1 cópia física servindo 4 estratégias curriculares virtuais (`rank_ppl<=0,70`, *cap* MD5 etc.). Consumido por [`02_treinar_avaliar_cls_tipo_fino.py`](../../../experimentos/m5_classificacao/tipo_fino/workspace/novos_experimentos/classificacao/tipo_fino/02_treinar_avaliar_cls_tipo_fino.py) |
| **Segmentação Tripartite** ([`02_gerar_buckets_segmentacao.py`](../../../experimentos/m5_segmentacao/dataset_cnj20/workspace/novos_experimentos/segmentacao/dataset_segmentacao_cnj20/02_gerar_buckets_segmentacao.py)) | *Shards* `np.memmap` + `char_starts`, `char_ends`, `doc_idx`, `win_idx`, `tem_fronteira`, `docs_meta_{split}.jsonl` | Texto plano (`512`, `stride=64`); estados `0` (`CABECALHO`), `1` (`CORPO`), `2` (`ASSINATURA`), `-100` | Preserva offsets em caracteres para decodificação **Viterbi Monotônico (`0 → 1 → 2`)**. Consumido por [`05_treinar_avaliar_segmentacao.py`](../../../experimentos/m5_segmentacao/finetune/workspace/novos_experimentos/segmentacao/finetune/05_treinar_avaliar_segmentacao.py) |

---

## 4. Seis Vantagens Operacionais e Trade-offs de Engenharia

### Vantagens para Uso Multi-Período, Treinos Menores e *Smokes*

1. **Saturação de GPU e leitura *zero-copy*:** o kernel mapeia páginas diretamente do disco (`np.memmap`) sob demanda, praticamente zerando o consumo de RAM residente e removendo o gargalo de *parsing*/tokenização na CPU.
2. **Buckets como unidades intercambiáveis de escala e currículo:** como cada bucket preserva a mistura estratificada da massa deduplicada, um *smoke test* usa apenas `bucket_000`, um treino intermediário lê 2 ou 4 buckets, e uma troca de currículo reordena os índices `000..007` ou `epoca_E.npy` **sem tocar nos textos originais**.
3. **Amortização de custo entre meses e ablações:** limpeza, `Drain + TF-IDF`, alinhamento BIOES/`char_starts` e *packing* são pagos uma única vez; ablações posteriores de *learning rate*, *LoRA*, *dropout* ou múltiplas *seeds* reutilizam exatamente os mesmos binários.
4. **Determinismo, *checksums* e retomada exata (*Resumability*):** com contagem fixa por bucket e `sha256` em `receita_manifesto.json`, interromper e retomar um treino no passo `(bucket, janela)` é imediato e reprodutível.
5. **Proteção estrutural contra *Data Leakage* e corrupção silenciosa:** a separação por `processo_id` fica selada fisicamente na geração, e `validar_round_trip_memmap` garante antes do treino que os IDs gravados decodificam corretamente.
6. **Densidade de armazenamento e desacoplamento de biblioteca:** arrays binários eliminam chaves JSON repetidas de milhões de registros e permitem inspecionar *shards* em Python puro + NumPy ([`nucleo.py`](../../../experimentos/m3_dapt/dapt_bert/workspace/novos_experimentos/base_comum/dapt_bert/nucleo.py)).

### Trade-offs Explícitos (e Como Foram Resolvidos)

- **Acoplamento `(tokenizador, max_length)`:** um conjunto de `.bin` é válido apenas para o vocabulário e a janela que o geraram. Por isso, o pipeline materializa árvores paralelas por família (`stjiris_desotimizado` `29.794`, `bertimbau_large` `67.030`, `stjiris` `67.212`), sempre sob `dtype=int32` quando `vocab_size > 65.535`.
- **Preservação do mascaramento dinâmico no MLM:** nunca se pré-calculam posições `[MASK]` nos arquivos `.bin`; o sorteio aleatório dos `15%` de tokens mascarados continua ocorrendo dinamicamente no *collator* durante o treino (RoBERTa *Dynamic Masking*).

---

## 5. Referências Bibliográficas

- **Krell, M. M., Kosec, M., Perez, S. P., & Fitzgibbon, A. (2021).** *Efficient Sequence Packing without Cross-Contamination*. arXiv:2107.02027.
- **Liu, Y., et al. (2019).** *RoBERTa: A Robustly Optimized BERT Pretraining Approach* (Dynamic Masking, `doc-sentences` vs. `full-sentences`). arXiv:1907.11692.
- **MosaicML (2022–2024).** *MosaicML StreamingDataset (`MDS` — Mosaic Data Shard Format): Deterministic Mid-Epoch Resumability and Zero-Copy Sharded Mixing*.
- **Narayanan, D., Shoeybi, M., Casper, J., LeGresley, P., Patwary, M., Korthikanti, V., et al. (2021).** *Efficient Large-Scale Language Model Training on GPU Clusters Using Megatron-LM*. SC '21, ACM.
- **Portes, J., et al. (2023).** *MosaicBERT: A Bidirectional Encoder Optimized for Fast Pretraining*. NeurIPS, vol. 36.
- **Shoeybi, M., Patwary, M., Puri, R., LeGresley, P., Casper, J., & Catanzaro, B. (2019).** *Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism*. arXiv:1909.08053.
