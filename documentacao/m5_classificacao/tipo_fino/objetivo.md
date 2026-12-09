# Objetivo

Classificar o **tipo fino funcional do ato processual** diretamente a partir do conteúdo textual limpo de **`secoes.corpo`** (sem cabeçalho nem assinatura), usando o modelo **STJ IRIS Large adaptado (DAPT + TAPT)** com entrada `cabeca_cauda` (`512` tokens) sobre a **`taxonomia_v1`** (`60` classes finais: `57` atos canônicos homologados + `3` buckets residuais `despacho_outros`, `certidao_outros`, `decisao_outros`; com visão paralela de `57` classes puras).

Todos os splits (`treino / val / teste`, proporção `80/10/10`) são estritamente particionados por `processo_id` (`90.338` processos únicos, zero vazamento entre splits e zero sobreposição com o corpus do TAPT).

## Pontos

| arquivo | script / artefato | papel |
|---|---|---|
| `experimento_00_perfil.md` | `novos_experimentos/classificacao/tipo_fino/perfil_etiquetas_finetuning.py` | Perfil estrutural, institucional, de origem do rótulo e **pseudo-perplexidade (PPL)** das 60 etiquetas (`121.735/121.735` MD5s cobertos = `100%`). |
| — *(buckets)* | `novos_experimentos/base_comum/dataset_creator/dataset_creator_bert_cls.py` | Gerador de shards `np.memmap` (`cabeca_cauda=512`) e 4 *schedules* virtuais por época (`disperso_equilibrado`, `curriculo_ppl_suave`, `fases_clean_first`, `curriculo_ppl_com_cap_md5`). |
| `experimento_01.md` | `resumo_experimentos/classificacao/workspace_tapt_l40/saida/modelo_tapt_stj/` | Fine-tuning supervisionado em 2 estágios (`STJ IRIS DAPT+TAPT` + currículo por PPL + recalibração cRT / *logit adjustment*) e ablações no conjunto `teste_60`. |
| — *(legado)* | `novos_experimentos/classificacao/tipo_fino/03_finetune_tipo_fino.py` | Wrapper histórico da fase de 44 rótulos brutos de nome de arquivo (`--rotulo tipo` / BERTimbau Base); substituído pela taxonomia funcional `taxonomia_v1`. |
