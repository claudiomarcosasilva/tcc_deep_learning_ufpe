# Resumo

Considerações e status do ciclo de classificação por **tipo fino funcional** (`taxonomia_v1`, `60` classes em `secoes.corpo`). O bloco entre os marcadores é reescrito automaticamente por `python3 novos_experimentos/base_comum/atualizar_acompanhamento.py`.

## Confronto com as expectativas

<!-- confronto:inicio -->
| id_metrica | variante | expectativa | retorno | juízo | fonte |
|---|---|---|---|---|---|
| f1_macro | stjiris_tapt | informativa | 0.811451 | registrada | m5_classificacao/tipo_fino/treino_completo_5060/stjiris_tapt/relatorio_experimento.json → `avaliacao_teste.globais.f1_macro` |
| f1_macro | stjiris_desotimizado | informativa | 0.805095 | registrada | m5_classificacao/tipo_fino/treino_completo_5060/stjiris_desotimizado/relatorio_experimento.json → `avaliacao_teste.globais.f1_macro` |
| f1_macro_md5_inedito | stjiris_tapt | informativa | 0.721295 | registrada | m5_classificacao/tipo_fino/treino_completo_5060/stjiris_tapt/relatorio_experimento.json → `avaliacao_teste.por_md5.md5_inedito.f1_macro` |
| f1_macro_md5_inedito | stjiris_desotimizado | informativa | 0.717143 | registrada | m5_classificacao/tipo_fino/treino_completo_5060/stjiris_desotimizado/relatorio_experimento.json → `avaliacao_teste.por_md5.md5_inedito.f1_macro` |
| f1_weighted | stjiris_tapt | informativa | 0.83956 | registrada | m5_classificacao/tipo_fino/treino_completo_5060/stjiris_tapt/relatorio_experimento.json → `avaliacao_teste.globais.f1_weighted` |
| f1_weighted | stjiris_desotimizado | informativa | 0.833662 | registrada | m5_classificacao/tipo_fino/treino_completo_5060/stjiris_desotimizado/relatorio_experimento.json → `avaliacao_teste.globais.f1_weighted` |
| accuracy | stjiris_tapt | informativa | 0.840932 | registrada | m5_classificacao/tipo_fino/treino_completo_5060/stjiris_tapt/relatorio_experimento.json → `avaliacao_teste.globais.accuracy` |
| accuracy | stjiris_desotimizado | informativa | 0.835017 | registrada | m5_classificacao/tipo_fino/treino_completo_5060/stjiris_desotimizado/relatorio_experimento.json → `avaliacao_teste.globais.accuracy` |
<!-- confronto:fim -->

## Considerações atuais

- **Pré-treino TAPT concluído (`modelo_tapt_stj`):** `2` épocas sobre `47.538` janelas (`secoes.corpo`, `doc_sentences`, `cabeca_cauda=512`, zero leakage com `val/teste`) na RTX 5060 Ti em `83,3 min` (`pico VRAM = 9,274 GiB`), reduzindo a perplexidade de validação de `2,1831` para **`1,9735`**.
- **Perfil estrutural das 60 etiquetas gerado (`experimento_00_perfil.md`):** `198.755` documentos de treino mapeados por raridade ($N_c, P_c$), estereotipia ($T_c/N_c$), dispersão PJe ($N_{\text{eff}}$), origem do rótulo (cabeça direta, alias homologado, cauda reconvergida) e pesos de cauda longa; pronto para enriquecimento com a pseudo-perplexidade (`--calcular-ppl`) no Neuron antes da montagem dos buckets e do fine-tuning supervisionado.
- **Buckets binários e schedules gerados:** conjuntos `stjiris` (`67.212`), `bertimbau_large` (`67.030`) e `stjiris_desotimizado` (`29.794`) concluídos com `0` faltantes e economia de `~97,6%` no padding via *Mega-Batch Length Bucketing*.
- **Sondagens comparativas concluídas na RTX 5060 Ti ([`comparacao_modelos_sondagem.md`](comparacao_modelos_sondagem.md)):**
  - *Sondagem 1 (`15k × 1 época`, `235` passos, `grad_ckpt=True`):* `stjiris_tapt` liderou (`F1 = 0,3983` / `0,5139` c/ LA) acima de `stjiris_dapt` (`0,3920`), `bertimbau_dapt` (`0,3778`) e `stjiris_desotimizado` (`0,3479`), evidenciando maior *sample efficiency* inicial dos modelos `67k` e TAPT.
  - *Sondagem XL (`40k × 2 épocas`, `1.250` passos, `val/teste=6.000`, `batch=16×4`, `grad_ckpt=False`):* throughput saltou `+39%` (`52,40 docs/s`, `ETA 3ép = 196,9 min` na 5060 Ti) e os 4 modelos convergiram para empate técnico (`F1 Teste 0,7114–0,7206`; média `Val+Teste 0,7194–0,7240`): `stjiris_tapt` liderou a validação (`0,7334`), `stjiris_dapt` liderou a média `Val+Teste` (`0,7240`) e o teste com LA (`0,7198`), `bertimbau_dapt` teve o menor `ECE` (`0,0241`), e `stjiris_desotimizado` liderou o teste bruto (`0,7206`, gap `Val−Teste` de apenas `+0,36 pp` e `-0,57 GiB` VRAM).
- **Treinos completos concluídos na RTX 5060 Ti (`198.755` treino / `24.851` teste cego — [`relatorio_final_classificacao_tipo_fino.md`](relatorio_final_classificacao_tipo_fino.md)):**
  - **`stjiris_tapt` (`67,2k`, `4` épocas, `251,2 min`, `53,24 docs/s`):** **`F1-Macro = 0,8115`**, **`Accuracy = 0,8409`**, **`Top-3 Acc = 0,9575`**, **`PR-AUC = 0,8617`**, **`md5_inedito = 0,7213`**, `cauda = 0,6905`, **`truncado >512 = 0,7004`**, **`0 / 60` classes zeradas**.
  - **`stjiris_desotimizado` (`29,8k`, `3` épocas, `194,8 min`, `51,65 docs/s`):** `F1-Macro = 0,8051`, `Accuracy = 0,8350`, `Top-3 Acc = 0,9556`, `PR-AUC = 0,8574`, `md5_inedito = 0,7171`, `cauda = 0,6753`, `truncado >512 = 0,6489`, `ECE = 0,0294` (`0,0238` c/ LA `τ=0,25`), `0 / 60` classes zeradas.
- **Conclusão ablativa (`stjiris_tapt − stjiris_desotimizado`):** ganho líquido de **`+0,64 pp` global** (acima de $\Delta > 0,005$), **`45 × 14` vitórias por classe** (`1` empate), **`+0,89 pp` no passo pareado `9.318` (ep 3.0)**, **`+1,52 pp` na cauda reconvergida** e **`+5,15 pp` em peças longas truncadas `>512`**, validando o ciclo DAPT organizado + vocabulário `67k` + TAPT + currículo PPL. *(Opcionais futuros caso haja interesse em ampliar a matriz completa: `stjiris_dapt` e `bertimbau_dapt` em `EPOCAS=3`.)*
