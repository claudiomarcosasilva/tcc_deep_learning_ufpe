# Fluxo de Treino TAPT BERT (`secoes.corpo`)

Treino Task-Adaptive Pretraining (MLM dinâmico + Whole Word Masking, sem NSP) partindo do checkpoint pós-DAPT [modelo_stj](../../../resumo_experimentos/base_comum/dapt_bert/modelo_stj/) (`BertForMaskedLM`, `vocab=67.212`) sobre os buckets `doc_sentences` gerados em [tapt_stj_mlm](../../../resumo_experimentos/classificacao/tapt_stj_mlm/).

## 1. Contrato do dataset e hiperparâmetros

- **Entrada:** `secoes.corpo`, empacotamento `doc_sentences` (1 documento por janela, `cabeca_cauda`, `max_length=512`), zero vazamento em `processos_val_teste.txt`.
- **Volume medido no manifesto (`receita_manifesto.json`):**
  - Treino: `47.538` janelas (`13.958.001` tokens úteis por época, preenchimento médio `57,35%`).
  - Validação: `2.327` janelas (`686.306` tokens úteis).
- **Treino padrão recomendado:** `2` épocas, lote efetivo `64` (`743` passos/época, `1.486` passos totais), `lr=1e-5` (cosseno até `0`), `warmup=148` passos, `prob_mascara=0.15`, `gradient_checkpointing` ligado, `bf16` automático quando suportado pela GPU.

## 2. Estimativa calibrada de tempo por GPU

Referência medida no DAPT do mesmo `STJ IRIS` (`bert-large`, `vocab=67.212`, lote efetivo `64`, `bf16`): `18.747` tokens úteis/s e pico de `19,77 GiB` VRAM (no batch `32` + grad checkpointing).

| GPU | VRAM | Configuração sugerida (lote 64) | Tempo 1 época (13,96M tok) | Tempo 2 épocas (27,92M tok) | Observação |
| --- | :---: | --- | :---: | :---: | --- |
| **NVIDIA L40 / L40S** | 48 GB | `--batch 16 --accum 4` | **~7–13 min** | **~15–25 min** | Cabe com folga; com `--sem-grad-checkpointing` (~26–30 GiB) cai para ~12–18 min em 2 épocas. |
| **RTX 5060 Ti** | 16 GB | `--batch 8 --accum 8` ou `4×16` | ~25–45 min | **~50 min–1h30** | Viável localmente após validar no smoke. |
| **RTX 5060** | 8 GB | `--batch 2 --accum 32` (`adamw` / `adafactor`) | ~40–75 min (se couber) | **~1h20–2h30** | Justo na VRAM (`vocab=67.212` + AdamW ~6–8 GiB). Validar no smoke antes. |

## 3. Passo 1 — Smoke na RTX 5060 (antes de alugar L40)

Monte o workspace autônomo (usa hardlinks para não gastar disco extra):

```bash
python3 /srv/refator/trabalho_tcc_deep/novos_experimentos/classificacao/tapt/montar_workspace_tapt.py
```

Depois, na máquina com a **RTX 5060**:

```bash
cd /srv/refator/trabalho_tcc_deep/resumo_experimentos/classificacao/workspace_tapt_l40
bash scripts/conferir.sh
bash scripts/rodar_smoke_5060.sh
```

O `smoke_tapt_5060.py` testa perfis crescentes (`8×8`, `4×16`, `2×32`, `1×64`, `2×32 adafactor`), mede `pico_vram_gib`, `tokens_uteis_por_segundo` e projeta o ETA exato de 1 e 2 épocas em `saida/smoke_5060/smoke_5060_relatorio.{json,md}`.

## 4. Passo 2 — Treino na máquina L40 (48 GB)

Se o smoke indicar `USAR_L40` (ou se quiser velocidade máxima):

```bash
# Copie apenas o workspace enxuto (~1,62 GiB)
scp -r /srv/refator/trabalho_tcc_deep/resumo_experimentos/classificacao/workspace_tapt_l40 \
  usuario@IP_L40:/workspace/tapt

# Na L40:
cd /workspace/tapt
bash scripts/conferir.sh
tmux new -s tapt
bash scripts/rodar_tapt_l40.sh
```

Para retomar após interrupção, basta repetir `bash scripts/rodar_tapt_l40.sh` (carrega o último checkpoint completo em `checkpoints/tapt_l40/`). O modelo TAPT final fica em `saida/modelo_tapt_stj/`.
