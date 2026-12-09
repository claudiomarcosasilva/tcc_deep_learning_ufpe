# Mapa do repositório UFPE

Checkout em `/srv/refator/tcc_deep_learning_ufpe`. A fonte da entrega, só leitura, é `/srv/refator/trabalho_tcc_deep/docs/relatorio_entrega_final/`, snapshot 2026-12-09. Não há pasta `docs/` neste checkout e nenhuma foi criada.

Uma linha por pasta da raiz.

| Pasta | Frente |
|---|---|
| `README.md` | porta de entrada; reescrever |
| `documentacao/` | protocolo dos experimentos e, depois da cópia, o relatório da entrega |
| `estatisticas/` | números congelados, até 12 MB, árvore m2_… a m6_ |
| `experimentos/` | 24 workspaces da entrega reproduzível, M2 a M6 |
| `experimentos_previos/` | trilha inicial 01_coleta, 02_ner_pseudo_label, 03_segmentacao_estrutura, 04_extracao_texto_limpo, 05_treino_micromodelos |
| `experimentos_base/` | dois notebooks antigos de Pegasus; fora da entrega |
| `cargas/` | código do snapshot inicial; manter; não é a porta de entrada |
| `configurador/` | código do snapshot inicial; manter; não é a porta de entrada |
| `parsers/` | código do snapshot inicial; manter; não é a porta de entrada |
| `parser_documentos/` | código do snapshot inicial; manter; não é a porta de entrada |
| `servicos/` | código do snapshot inicial; manter; não é a porta de entrada |
| `processamento/` | código do snapshot inicial; manter; não é a porta de entrada |
| `profiling/` | código do snapshot inicial; manter; não é a porta de entrada |
| `profiling_estrutura/` | código do snapshot inicial; manter; não é a porta de entrada |
| `dataset/` | código do snapshot inicial; manter; não é a porta de entrada |
| `dicionario_insumo/` | código do snapshot inicial; manter; não é a porta de entrada |
| `corpus_processado/` | código do snapshot inicial; manter; não é a porta de entrada |
| `trata_amostra_documento/` | código do snapshot inicial; manter; não é a porta de entrada |
| `relatorios_documentos_judiciais/` | código do snapshot inicial; manter; não é a porta de entrada |
| `prepara_projeto/` | código do snapshot inicial; manter; não é a porta de entrada |

`documentacao/cadernos/` já tinha os notebooks de análise e permanece. A cópia trouxe `documentacao/relatorios_entrega/notebooks/` porque [00_indice.md](relatorios_entrega/00_indice.md) aponta para `notebooks/telemetria_geral.ipynb` e `notebooks/indice_materiais_colab.ipynb`. `documentacao/cadernos/completo.jsonl` não foi copiado.

## PDF já presentes

Os quatro PDF soltos na raiz de `documentacao/relatorios_entrega/` foram conferidos com `sha256sum` antes de apagar qualquer um. Os quatro hashes coincidem com a fonte. Nenhum recebeu o sufixo `_ja_na_ufpe`.

| Arquivo | sha256 | Onde ficou |
|---|---|---|
| `relatorio_consolidado.pdf` | `1b36409e0088ede88184cea90acba6c050103e3b05232e64f8c750b8af7bd276` | raiz de `relatorios_entrega/`, que é o lugar na fonte |
| `nota_tecnica_sintetica_tcc_imp.pdf` | `b8a84cd47f4376944963f85be08a21545c74af418a3da12fc7a74bba7fb8e056` | raiz de `relatorios_entrega/`, que é o lugar na fonte |
| `nota_tecnica_expandida_tcc.pdf` | `c4f6802becbf2af6b4d57b2366bca2f78522e0593b99c339173b858529a6709c` | raiz de `relatorios_entrega/`, que é o lugar na fonte |
| `relatorio_final_tcc_ieee.pdf` | `b72a643aaec127c3ffbf89e10c36d594963d6df20c295a835a9fb2534839f529` | apagado da raiz depois da cópia; o mesmo hash está em `entrega_final_ieee/relatorio_final_tcc_ieee.pdf` |

A árvore foi copiada com `rsync -a` a partir de `docs/relatorio_entrega_final/`. Entraram também `nota_tecnica_sintetica_tcc.pdf` e `entrega_final_ieee/relatorio_final_tcc_imp.pdf`, que faltavam. Nada de `docs/` fora dessa pasta foi copiado.

## Links trocados por texto

Cada link markdown cujo alvo era `docs/relatorios_tcc_entregas/`, `docs/melhorar/`, `docs/relatorio_incremental*.tex` ou `docs/experimentos/` virou texto, sem URL, com a frase «a fonte ficou no repositório de laboratório». Os alvos não foram copiados.

Arquivos alterados em `documentacao/relatorios_entrega/`:

- `00_indice.md`
- `referencias_tecnicas.md`
- `relatorio_consolidado.md`
- `m2_retokenizacao_dataset/00_refundacao_corpus_ner_segmentacao_e_pipeline.md`
- `m2_retokenizacao_dataset/01_retokenizacao_e_expansao_vocabulario.md`
- `m2_retokenizacao_dataset/evidencias.md`
- `m3_dapt_fundacao/01_arquitetura_dapt_mlm_e_inicializacao_embeddings.md`
- `m3_dapt_fundacao/02_comparativo_modelos_dinamica_2_epocas_e_efetividade.md`
- `m3_dapt_fundacao/03_artefatos_fundacao_e_reuso_em_cascata.md`
- `m3_dapt_fundacao/evidencias.md`
- `m3_dapt_fundacao/relatorio.md`
- `m4_taps/02_mudanca_doc_sentences_treino_tapt_e_impacto_cls.md`
- `m4_taps/03_dispensa_tapt_ner_segmentacao_e_matriz_ramos.md`
- `m4_taps/evidencias.md`
- `m4_taps/gate.md`
- `m4_taps/relatorio.md`
- `m5_finetune_testes/01_finetune_segmentacao_e_ner.md`
- `m5_finetune_testes/02_finetune_classificacao_e_resumo.md`
- `m5_finetune_testes/04_analise_profunda_segmentacao_viterbi_buckets_e_ablacoes.md`
- `m5_finetune_testes/06_analise_profunda_classificacao_ppl_tapt_e_60_classes.md`
- `m5_finetune_testes/evidencias.md`

Em `00_indice.md`, a seção Fontes também diz que os incrementais IEEE e o diário não foram copiados.

## Nomes visíveis

`transf_experimentos`, `transf_doc` e `transf_estatisticas` não aparecem em `README.md`, `experimentos/README.md`, `documentacao/LEIA.md`, `documentacao/CONSOLIDADO.md` nem nos README de fase. O título de `experimentos/README.md` é «Experimentos da entrega» e a frase de resultados aponta para `../estatisticas/`. `hosts.py`, `protocolo.py` e argparse não foram abertos nem alterados.

## Pendência de caminhos

Os 24 `hosts.py` ainda escolhem disco por hostname; vários scripts usam o default `/datasets/dados_experimentos` ou `$TCC_REPO/resumo_experimentos/<categoria antiga>/`; o depósito do código não é a árvore `m2_…`/`m5_…` de `estatisticas/`. O contrato previsto, ainda não aplicado, é `TCC_REPO`, `TCC_ACERVO` e `TCC_DEPOSITO`.

## O que este checkout ainda não é

Os pesos e os buckets não vieram. Os scripts ainda têm default em `/datasets` e em `resumo_experimentos/<categoria antiga>/`. O README antigo descrevia um repositório que este checkout não é mais.
