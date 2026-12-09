# Smoke Test TAPT BERT — RTX 5060

- Janelas por época: `47,538` (`13,958,001` tokens úteis/época)
- Amostra do smoke: `128` janelas (`2` lotes de val)

| Perfil | Batch×Accum | Optim | Status | Pico VRAM (GiB) | Margem Livre (GiB) | Tok/s | ETA 2 ép (min) |
| --- | :---: | --- | --- | ---: | ---: | ---: | ---: |
| `b8_a8_adamw` | 8×8 | `adamw_torch_fused` | OK | 7.37 | 8.11 | 2,174 | 214.0 |

## Recomendação: `USAR_L40`

Coube na 5060 (`b8_a8_adamw`), mas o ETA para 2 épocas ficou em 214.02 min (> 180 min). Recomenda-se subir o workspace para a L40 (~15–25 min).
