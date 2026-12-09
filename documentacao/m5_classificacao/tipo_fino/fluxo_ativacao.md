> Registro original da ordem de execução no servidor `192.168.15.15`. Para rodar de forma autônoma, use [`COMO_RODAR.md`](../../../transf_experimentos/m5_classificacao/tipo_fino/workspace/COMO_RODAR.md) do workspace.

# Fluxo de ativação — tipo fino (`taxonomia_v1`)

## 1. Ambiente real de execução

Os passos pesados em GPU rodam no servidor **Neuron (`192.168.15.15`)** dentro da virtualenv `/srv/virtual_env/tcc`. O **Demiurgo-dev (`192.168.15.27`, 6 GB)** executa apenas preparação leve (`--sem-gpu`, splits, auditoria e atualização de docs).

| Peça | Valor verificado |
|---|---|
| Host GPU (`Neuron`) | `192.168.15.15` — **NVIDIA GeForce RTX 5060 Ti** (`15,48 GiB` VRAM, `bf16` suportado) |
| Python (Neuron) | `/srv/virtual_env/tcc/bin/python3` |
| Repositório (`REPO`) | `/srv/refator/trabalho_tcc_deep` |
| Leitura de textos JSON | `/datasets/dados_experimentos/json_deduplicado` *(somente leitura no Neuron)* |
| Depósito de saídas | `/srv/refator/trabalho_tcc_deep/resumo_experimentos/classificacao/tipo_fino/` *(34 GB livres)* |

Regras de segurança de disco:
- **Nunca** gravar checkpoints, cache ou saídas em `dados_experimentos`, `/datasets` ou `/volume/sdb2`.
- **Nunca** sobrescrever `rotulos/templates_labels.json` nem `taxonomia_v1/splits/`.

Conferência rápida no Neuron:
```bash
/srv/virtual_env/tcc/bin/python3 -c "import torch, transformers; print(torch.__version__, torch.cuda.get_device_name(0), torch.cuda.is_bf16_supported())"
```

---

## 2. Pipeline ponta-a-ponta (estado atual)

### Concluído ✅
1. **Deduplicação e rotulagem (`taxonomia_v1`):** `250.000` documentos rotulados e reclassificados (`122.087` templates), propagados para `taxonomia_v1/reclassificacao_cauda/documentos_rotulados.jsonl`.
2. **Split estratificado sem vazamento:** `novos_experimentos/classificacao/gerar_split_processo.py` gerou `splits/{treino,val,teste}_{60,57}.jsonl` e `processos_val_teste.txt` (`17.963` processos isolados).
3. **Buckets TAPT + Treino TAPT MLM:** `tapt_stj_mlm` (`47.538` janelas treino, `2.327` val) treinado em `83,3 min` na RTX 5060 Ti até `PPL val = 1,9735` em `resumo_experimentos/classificacao/workspace_tapt_l40/saida/modelo_tapt_stj/`.
4. **Perfil estrutural + PPL completa das 60 etiquetas (`--calcular-ppl`):** `121.735 / 121.735` MD5s calculados na RTX 5060 Ti (`100%` cobertura; escada monotônica `cabeca_direta=2,330` → `cabeca_alias=2,530` → `cauda_reconvergida=2,843` → `*_outros=3,318`), salvos em `resumo_experimentos/classificacao/tipo_fino/perfil_etiquetas/`.

5. **Buckets binários `np.memmap` + 4 *schedules* virtuais gerados:** `cls_buckets/{stjiris,bertimbau_large,stjiris_desotimizado}` (`198.755 / 24.845 / 24.851` docs, `0` faltantes).
6. **Sondagem 1 (`smoke_5060`, `15k × 1 época`, `235` passos):** os 4 modelos avaliados (`stjiris_tapt` `0,3983` > `stjiris_dapt` `0,3920` > `bertimbau_dapt` `0,3778` > `stjiris_desotimizado` `0,3479`).
7. **Sondagem XL (`smoke_xl_duelo_5060`, `40k × 2 épocas`, `1.250` passos, `grad_ckpt=False`, `folga=1,25 GiB`):** os 4 modelos avaliados (`50,79–52,41 docs/s`, `F1 Teste 0,7114–0,7206`, `Média Val+Teste 0,7194–0,7240`). Detalhes lado a lado em [`comparacao_modelos_sondagem.md`](comparacao_modelos_sondagem.md).
8. **Treino completo `stjiris_tapt` (`treino_completo_5060/stjiris_tapt`, `198.755 × 4 épocas`, teste integral `24.851` docs):** concluído em `251,19 min` (`53,24 docs/s`, `VRAM = 14,44 GiB`) com **`F1-Macro = 0,8115`**, `Accuracy = 0,8409`, `Top-3 = 0,9575`, `md5_inedito = 0,7213` e `0/60` classes zeradas.
9. **Treino completo `stjiris_desotimizado` (`treino_completo_5060/stjiris_desotimizado`, `198.755 × 3 épocas`, teste integral `24.851` docs):** concluído em `194,81 min` (`51,65 docs/s`, `VRAM = 13,87 GiB`) com `F1-Macro = 0,8051`, `Accuracy = 0,8350`, `Top-3 = 0,9556`, `md5_inedito = 0,7171` e `0/60` classes zeradas. Análise consolidada e comparação de curvas em [`relatorio_final_classificacao_tipo_fino.md`](relatorio_final_classificacao_tipo_fino.md).

---

### Próximo passo opcional — Completar ablação `stjiris_dapt` / `bertimbau_dapt` (`198.755 × 3 épocas`)

> **Atenção ao disco:** antes de iniciar novos treinos completos com checkpoint (`~1,43 GiB`/modelo), verifique o espaço livre em `/srv/refator` (ex.: `df -h /srv/refator`; considere liberar `treino_completo_5060/back/` após conferência ou apontar `SAIDA_RAIZ` para outro volume).

1. **Conferência rápida sem GPU (`CONFERIR=1`, não cria pastas):**
```bash
CONFERIR=1 bash /srv/refator/trabalho_tcc_deep/novos_experimentos/classificacao/tipo_fino/rodar_treino_completo_5060.sh stjiris_dapt
```

2. **Disparar treino completo (`EPOCAS=3`, ~`3,3 h` por modelo, 1 modelo por vez):**
```bash
cd /srv/refator/trabalho_tcc_deep
nohup env EPOCAS=3 bash novos_experimentos/classificacao/tipo_fino/rodar_treino_completo_5060.sh stjiris_dapt \
  > resumo_experimentos/classificacao/tipo_fino/full_stjiris_dapt.log 2>&1 < /dev/null &
```

Acompanhar:
```bash
tail -f /srv/refator/trabalho_tcc_deep/resumo_experimentos/classificacao/tipo_fino/full_stjiris_dapt.log
```

*(Para `bertimbau_dapt`, substitua `stjiris_dapt` por `bertimbau_dapt`. Para apontar outro volume com folga de disco: `SAIDA_RAIZ=/caminho/com_espaco bash ...`.)*

---

### Passo seguinte — Acompanhamento de métricas (`docs/experimentos/classificacao/tipo_fino/`)

Após os treinos de fine-tuning gravarem seus retornos em `/srv/refator/trabalho_tcc_deep/resumo_experimentos/classificacao/tipo_fino/*.jsonl`, atualize `metricas.md`, `resultados.md` e o bloco de confronto de `resumo.md`:

```bash
python3 /srv/refator/trabalho_tcc_deep/novos_experimentos/base_comum/atualizar_acompanhamento.py
```
