#!/usr/bin/env python3
"""Gera perfil quantitativo por etiqueta e por documento para buckets de fine-tuning.

Cruza os splits congelados (`treino_60.jsonl`, `val_60.jsonl`, `teste_60.jsonl`),
metadados da `taxonomia_v1` (cabeça direta, alias homologado, cauda reconvergida,
retries de LLM), `profiling_corpus.jsonl` e (opcionalmente em GPU) a
pseudo-perplexidade (PPL) determinística calculada com o STJ IRIS pós-DAPT
(`modelo_stj`, evitando viés dos 47,5k documentos vistos no TAPT).

Saídas em `--saida-dir`:
  - `perfil_etiquetas_finetuning.json`
  - `perfil_etiquetas_finetuning.csv`
  - `docs_treino_com_complexidade.jsonl`
  - `ppl_por_md5.jsonl` (quando `--calcular-ppl` é usado)
"""

from __future__ import annotations


def _ligar_tcc():
    import sys
    from pathlib import Path as _Path
    for pai in _Path(__file__).resolve().parents:
        host = pai / "scripts_experimentos" / "_comum" / "hosts.py"
        if host.is_file():
            raiz = str(pai / "scripts_experimentos")
            if raiz not in sys.path:
                sys.path.insert(0, raiz)
            from _comum.hosts import acervo as _acervo, adiado as _adiado, deposito as _deposito
            return _acervo, _deposito, _adiado
    raise SystemExit("Defina a variável TCC_ACERVO.")


def acervo(*partes):
    return _ligar_tcc()[0](*partes)


def deposito(*partes):
    return _ligar_tcc()[1](*partes)


def adiado(fabrica):
    return _ligar_tcc()[2](fabrica)


import argparse
import csv
import json
import math
import os
import socket
import statistics
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO = Path(os.environ.get("TCC_REPO") or Path(__file__).resolve().parents[3])

DEFAULT_SPLITS_DIR = (
    adiado(lambda: deposito('m5_classificacao', 'preparacao', 'template_250000', 'agressivo', 'taxonomia_v1', 'splits'))
)
DEFAULT_TAXONOMIA_DIR = DEFAULT_SPLITS_DIR.parent
DEFAULT_LABELS_ORIGINAIS = (
    adiado(lambda: deposito('m5_classificacao', 'preparacao', 'template_250000', 'agressivo', 'rotulos', 'templates_labels.json'))
)
DEFAULT_PROFILING = (
    adiado(lambda: deposito('m2_dataset', 'dataset_creator', 'dapt_mlm_250000', 'profiling_corpus.jsonl'))
)
DEFAULT_ORIGEM_JSONS = adiado(lambda: acervo('json_deduplicado'))
DEFAULT_MODELO_PPL = adiado(lambda: deposito('m3_dapt', 'dapt_bert', 'modelo_stj'))
DEFAULT_SAIDA_DIR = (
    adiado(lambda: deposito('m5_classificacao', 'tipo_fino', 'perfil_etiquetas'))
)

BUCKETS_RESIDUAIS = ("despacho_outros", "certidao_outros", "decisao_outros")
RECOMPOSTAS_MANUAIS = frozenset(
    {
        "acordao_recurso_embargos",
        "conferencia_documental",
        "designacao_perito",
        "designacao_audiencia",
        "finalizacao_acao",
        "manifestacao_ciencia",
        "pericia_judicial",
        "resultado_pedido_tutela",
        "sentenca_extincao_homologacao",
        "sentenca_merito_beneficio",
        "termo_audiencia",
    }
)
MARCADORES_SECAO = ("[CABECALHO]", "[CORPO]", "[ASSINATURA_RODAPE]")
CAMINHOS_PROIBIDOS = ("dados_experimentos", "/datasets", "/volume/sdb2")


def em_demiurgo() -> bool:
    host = socket.gethostname().split(".")[0].lower()
    if host.startswith("demiurgo"):
        return True
    try:
        ip = socket.gethostbyname(socket.gethostname())
    except OSError:
        ip = ""
    return ip == "192.168.15.27"


def validar_destino_seguro(caminho: Path) -> None:
    resolvido = str(caminho.resolve())
    for proibido in CAMINHOS_PROIBIDOS:
        if proibido in resolvido:
            raise SystemExit(f"Destino proibido para gravação: {caminho}")


def gravar_json_atomico(caminho: Path, payload: Any) -> None:
    caminho.parent.mkdir(parents=True, exist_ok=True)
    tmp = caminho.with_name(f".{caminho.name}.{os.getpid()}.tmp")
    try:
        tmp.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        os.replace(tmp, caminho)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


def extrair_corpo_limpo(dados: dict[str, Any]) -> str:
    secoes = dados.get("secoes") or dados.get("textos")
    corpo = ""
    if isinstance(secoes, dict):
        val = secoes.get("corpo")
        if isinstance(val, str):
            corpo = val.strip()
    if not corpo and isinstance(dados.get("corpo"), str):
        corpo = dados["corpo"].strip()
    if not corpo and isinstance(dados.get("text"), str):
        corpo = dados["text"].strip()
    for marcador in MARCADORES_SECAO:
        if marcador in corpo:
            corpo = corpo.replace(marcador, "").strip()
    return corpo


def quantil(ordenado: list[float], q: float) -> float:
    if not ordenado:
        return 0.0
    if len(ordenado) == 1:
        return float(ordenado[0])
    pos = q * (len(ordenado) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    frac = pos - lo
    return float(ordenado[lo] * (1.0 - frac) + ordenado[hi] * frac)


def resumir_distribuicao(valores: list[float]) -> dict[str, Any] | None:
    if not valores:
        return None
    s = sorted(float(v) for v in valores)
    n = len(s)
    med = quantil(s, 0.50)
    p25 = quantil(s, 0.25)
    p75 = quantil(s, 0.75)
    return {
        "n_avaliados": n,
        "media": round(sum(s) / n, 4),
        "mediana": round(med, 4),
        "p10": round(quantil(s, 0.10), 4),
        "p25": round(p25, 4),
        "p75": round(p75, 4),
        "p90": round(quantil(s, 0.90), 4),
        "iqr": round(p75 - p25, 4),
        "std": round(statistics.pstdev(s) if n > 1 else 0.0, 4),
        "min": round(s[0], 4),
        "max": round(s[-1], 4),
    }


def entropia_shannon_bits(contagem: Counter[str]) -> float:
    tot = sum(contagem.values())
    if tot <= 0:
        return 0.0
    return -sum((v / tot) * math.log2(v / tot) for v in contagem.values() if v > 0)


def entropia_norm_natural(contagem: Counter[str]) -> float:
    tot = sum(contagem.values())
    if tot <= 0 or len(contagem) <= 1:
        return 0.0
    h = -sum((v / tot) * math.log(v / tot) for v in contagem.values() if v > 0)
    return h / math.log(len(contagem))


def carregar_ppl_cache(ppl_path: Path) -> dict[str, dict[str, Any]]:
    cache: dict[str, dict[str, Any]] = {}
    if not ppl_path.is_file():
        return cache
    with ppl_path.open("r", encoding="utf-8") as fh:
        for ln in fh:
            s = ln.strip()
            if not s:
                continue
            try:
                obj = json.loads(s)
            except json.JSONDecodeError:
                continue
            md5 = obj.get("md5")
            if isinstance(md5, str) and md5 and obj.get("ppl") is not None:
                cache[md5] = obj
    return cache


def calcular_ppl_em_gpu(
    *,
    md5_para_arquivo: dict[str, str],
    ppl_path: Path,
    modelo_dir: Path,
    origem_jsons: Path,
    k_passes: int,
    batch_size: int,
    max_length: int,
    limite_md5: int,
) -> dict[str, dict[str, Any]]:
    import torch
    import torch.nn.functional as F
    from transformers import AutoTokenizer, BertForMaskedLM

    if not origem_jsons.is_dir():
        raise SystemExit(f"Diretório de JSONs não encontrado: {origem_jsons}")
    if not modelo_dir.is_dir():
        raise SystemExit(f"Modelo para PPL não encontrado: {modelo_dir}")

    ppl_map = carregar_ppl_cache(ppl_path)
    pendentes = [(md5, arq) for md5, arq in md5_para_arquivo.items() if md5 not in ppl_map]
    if limite_md5 > 0:
        pendentes = pendentes[:limite_md5]

    print(
        f"[ppl] total_md5={len(md5_para_arquivo):,} | em_cache={len(ppl_map):,} | "
        f"a_calcular={len(pendentes):,} | k_passes={k_passes} | batch={batch_size}",
        flush=True,
    )
    if not pendentes:
        return ppl_map

    tokenizer = AutoTokenizer.from_pretrained(
        modelo_dir, use_fast=True, do_lower_case=False, local_files_only=True
    )
    cls_id = int(tokenizer.cls_token_id)
    sep_id = int(tokenizer.sep_token_id)
    pad_id = int(tokenizer.pad_token_id)
    mask_id = int(tokenizer.mask_token_id)
    capacidade = max_length - 2
    n_cab = capacidade // 2
    n_cau = capacidade - n_cab

    itens_tokenizados: list[tuple[str, list[int], int]] = []
    faltantes = 0
    vazios = 0
    for idx, (md5, nome_arq) in enumerate(pendentes, 1):
        caminho = origem_jsons / nome_arq
        try:
            dados = json.loads(caminho.read_text(encoding="utf-8"))
        except Exception:
            faltantes += 1
            continue
        corpo = extrair_corpo_limpo(dados)
        if not corpo:
            vazios += 1
            continue
        ids_brutos = tokenizer(corpo, add_special_tokens=False, truncation=False)["input_ids"]
        if not ids_brutos:
            vazios += 1
            continue
        n_orig = len(ids_brutos)
        if n_orig > capacidade:
            miolo = ids_brutos[:n_cab] + ids_brutos[-n_cau:]
        else:
            miolo = list(ids_brutos)
        ids = [cls_id] + miolo + [sep_id]
        itens_tokenizados.append((md5, ids, n_orig))
        if idx % 10_000 == 0:
            print(f"[ppl] tokenizados {idx:,}/{len(pendentes):,} templates...", flush=True)

    # Ordena por comprimento para minimizar padding por mini-lote
    itens_tokenizados.sort(key=lambda x: len(x[1]))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    usar_bf16 = bool(torch.cuda.is_available() and torch.cuda.is_bf16_supported())
    dtype_modelo = torch.bfloat16 if usar_bf16 else (torch.float16 if torch.cuda.is_available() else torch.float32)

    modelo = BertForMaskedLM.from_pretrained(modelo_dir, local_files_only=True)
    modelo.to(device=device, dtype=dtype_modelo)
    modelo.eval()

    ppl_path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    gravados = 0

    with ppl_path.open("a", encoding="utf-8") as out_fh, torch.inference_mode():
        for ini in range(0, len(itens_tokenizados), batch_size):
            lote = itens_tokenizados[ini : ini + batch_size]
            bs = len(lote)
            max_l = max(len(x[1]) for x in lote)

            base_ids = torch.full((bs, max_l), pad_id, dtype=torch.long)
            attn_mask = torch.zeros((bs, max_l), dtype=torch.long)
            comprimentos = []
            for row_i, (_m, ids, _orig) in enumerate(lote):
                comp = len(ids)
                comprimentos.append(comp)
                base_ids[row_i, :comp] = torch.tensor(ids, dtype=torch.long)
                attn_mask[row_i, :comp] = 1

            base_ids = base_ids.to(device, non_blocking=True)
            attn_mask = attn_mask.to(device, non_blocking=True)
            nll_por_doc = torch.zeros(bs, dtype=torch.float64, device=device)
            toks_por_doc = torch.zeros(bs, dtype=torch.long, device=device)

            pos_idx = torch.arange(max_l, device=device).unsqueeze(0)
            len_tensor = torch.tensor(comprimentos, device=device).unsqueeze(1)
            conteudo_mask = (pos_idx >= 1) & (pos_idx < (len_tensor - 1))

            for k in range(k_passes):
                eval_mask = conteudo_mask & (((pos_idx - 1) % k_passes) == k)
                if not bool(eval_mask.any()):
                    continue
                inp = base_ids.clone()
                inp[eval_mask] = mask_id
                labels = torch.full_like(base_ids, -100)
                labels[eval_mask] = base_ids[eval_mask]

                if torch.cuda.is_available():
                    with torch.autocast("cuda", dtype=dtype_modelo):
                        logits = modelo(input_ids=inp, attention_mask=attn_mask).logits
                else:
                    logits = modelo(input_ids=inp, attention_mask=attn_mask).logits

                per_tok_nll = F.cross_entropy(
                    logits.float().view(-1, logits.size(-1)),
                    labels.view(-1),
                    ignore_index=-100,
                    reduction="none",
                ).view(bs, max_l)

                nll_por_doc += per_tok_nll.sum(dim=1).double()
                toks_por_doc += eval_mask.sum(dim=1)

            nll_cpu = nll_por_doc.cpu().tolist()
            toks_cpu = toks_por_doc.cpu().tolist()

            for (md5, ids, n_orig), nll_s, n_tok in zip(lote, nll_cpu, toks_cpu):
                n_tok_i = max(1, int(n_tok))
                loss_med = float(nll_s) / n_tok_i
                ppl_val = math.exp(min(loss_med, 40.0))
                reg_ppl = {
                    "md5": md5,
                    "nll_media": round(loss_med, 6),
                    "ppl": round(ppl_val, 4),
                    "tokens_avaliados": n_tok_i,
                    "tokens_janela": len(ids),
                    "tokens_originais": n_orig,
                    "k_passes": k_passes,
                }
                out_fh.write(json.dumps(reg_ppl, ensure_ascii=False) + "\n")
                ppl_map[md5] = reg_ppl
                gravados += 1

            out_fh.flush()
            if (ini // batch_size + 1) % 25 == 0 or (ini + bs) >= len(itens_tokenizados):
                dt = max(1e-3, time.perf_counter() - t0)
                rate = gravados / dt
                eta_min = ((len(itens_tokenizados) - gravados) / max(rate, 1e-6)) / 60.0
                print(
                    f"[ppl] {gravados:,}/{len(itens_tokenizados):,} templates ({rate:.1f} tpls/s, "
                    f"ETA={eta_min:.1f} min, faltantes={faltantes}, vazios={vazios})",
                    flush=True,
                )

    return ppl_map


def classificar_arquetipo(
    *,
    grupo_taxonomia: str,
    n_docs_treino: int,
    t_sobre_n: float,
    num_efetivo_pje: float,
) -> str:
    if grupo_taxonomia == "residual_outros_3":
        return "atipica_residual"
    if n_docs_treino < 1000 and t_sobre_n < 0.25:
        return "rara_tipica"
    if t_sobre_n < 0.25 and num_efetivo_pje < 2.5:
        return "tipica_padronizada"
    if num_efetivo_pje >= 3.0:
        return "dispersa_polimorfica"
    if t_sobre_n >= 0.65:
        return "heterogenea_redacional"
    return "intermediaria"


def recomendar_estrategia_bucket(
    *,
    arquetipo: str,
    n_docs_treino: int,
    cap_md5: int,
    pct_cauda: float,
    ppl_mediana: float | None,
) -> str:
    partes = []
    if arquetipo == "tipica_padronizada":
        partes.append(f"Cap por md5={cap_md5} para evitar memorização de boilerplate")
    elif arquetipo == "rara_tipica":
        partes.append("Poucos exemplos e baixa diversidade; preservar no treino e calibrar em cRT")
    elif arquetipo == "dispersa_polimorfica":
        partes.append("Multimodal no PJe; usar entrada cabeca_cauda sem penalizar diversidade")
    elif arquetipo == "heterogenea_redacional":
        partes.append("Texto livre (sem cap de md5); foco no Estágio 1 + label_smoothing=0.05")
    elif arquetipo == "atipica_residual":
        partes.append("Classe residual; avaliar limiar de confiança/rejeição vs 57 puras")
    else:
        partes.append(f"Equilibrada (cap md5={cap_md5 or 'livre'})")

    if pct_cauda >= 50.0:
        partes.append(f"alta cauda ({pct_cauda:.1f}%): aplicar currículo clean-first na Época 1")
    if n_docs_treino < 1000:
        partes.append("suporte menor (<1k docs): candidata forte a ganho no cRT/logit adjustment")
    if ppl_mediana is not None and ppl_mediana >= 2.5:
        partes.append(f"PPL elevada ({ppl_mediana:.2f})")
    return "; ".join(partes)


def carregar_origens_taxonomia(
    taxonomia_dir: Path,
    labels_originais_path: Path,
) -> tuple[dict[str, list[str]], set[str], set[str], dict[str, str]]:
    c57_raw = json.loads((taxonomia_dir / "classes_canonicas_57.json").read_text(encoding="utf-8"))
    origens_por_classe: dict[str, list[str]] = {}
    for item in c57_raw:
        et = str(item.get("etiqueta_canonica") or "").strip()
        if not et:
            continue
        origs = [str(e["etiqueta"]) for e in (item.get("etiquetas_origem") or []) if e.get("etiqueta")]
        origens_por_classe[et] = origs

    cauda_recl = json.loads(
        (taxonomia_dir / "reclassificacao_cauda" / "cauda_reclassificada.json").read_text(encoding="utf-8")
    )
    cauda_set = set(cauda_recl.keys())

    retry_md5s: set[str] = set()
    metrics_path = taxonomia_dir / "reclassificacao_cauda" / "cauda_metrics.jsonl"
    if metrics_path.is_file():
        with metrics_path.open("r", encoding="utf-8") as fh:
            for ln in fh:
                s = ln.strip()
                if not s:
                    continue
                try:
                    d = json.loads(s)
                except json.JSONDecodeError:
                    continue
                if d.get("invalid_retry") and d.get("md5"):
                    retry_md5s.add(str(d["md5"]))

    labels_orig = json.loads(labels_originais_path.read_text(encoding="utf-8"))
    return origens_por_classe, cauda_set, retry_md5s, labels_orig


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Gera perfil quantitativo por etiqueta (e PPL opcional) para buckets de fine-tuning."
    )
    parser.add_argument("--splits-dir", type=Path, default=DEFAULT_SPLITS_DIR)
    parser.add_argument("--taxonomia-dir", type=Path, default=DEFAULT_TAXONOMIA_DIR)
    parser.add_argument("--labels-originais", type=Path, default=DEFAULT_LABELS_ORIGINAIS)
    parser.add_argument("--profiling", type=Path, default=DEFAULT_PROFILING)
    parser.add_argument("--origem-jsons", type=Path, default=DEFAULT_ORIGEM_JSONS)
    parser.add_argument("--modelo-ppl", type=Path, default=DEFAULT_MODELO_PPL)
    parser.add_argument("--saida-dir", type=Path, default=DEFAULT_SAIDA_DIR)
    parser.add_argument("--ppl-jsonl", type=Path, default=None)
    parser.add_argument("--calcular-ppl", action="store_true", help="Calcula PPL via GPU (Neuron / 5060 Ti).")
    parser.add_argument("--sem-gpu", action="store_true", help="Gera o perfil sem rodar GPU (usa cache PPL se houver).")
    parser.add_argument("--k-passes", type=int, default=4, help="Passes stride-masking na PPL (padrão 4 = 100%% dos tokens).")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--limite-md5", type=int, default=0, help="Limite de MD5s no --calcular-ppl (0 = todos).")
    parser.add_argument("--forcar-demiurgo", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    validar_destino_seguro(args.saida_dir)

    if args.calcular_ppl and em_demiurgo() and not args.forcar_demiurgo:
        raise SystemExit(
            "No Demiurgo-dev use --sem-gpu. Para calcular pseudo-perplexidade em GPU, rode no Neuron:\n"
            "/srv/virtual_env/tcc/bin/python3 "
            "novos_experimentos/classificacao/tipo_fino/perfil_etiquetas_finetuning.py --calcular-ppl"
        )

    l2id_60 = json.loads((args.splits_dir / "label2id_60.json").read_text(encoding="utf-8"))["label2id"]
    l2id_57 = json.loads((args.splits_dir / "label2id_57.json").read_text(encoding="utf-8"))["label2id"]
    origens_por_classe, cauda_set, retry_md5s, labels_orig = carregar_origens_taxonomia(
        args.taxonomia_dir, args.labels_originais
    )

    # 1. Ler splits (treino_60, val_60, teste_60)
    splits_dados: dict[str, list[dict[str, Any]]] = {}
    nomes_nos_splits: set[str] = set()
    md5_para_arquivo: dict[str, str] = {}

    for nome_split in ("treino", "val", "teste"):
        arq = args.splits_dir / f"{nome_split}_60.jsonl"
        if not arq.is_file():
            raise SystemExit(f"Split não encontrado: {arq}")
        regs: list[dict[str, Any]] = []
        with arq.open("r", encoding="utf-8") as fh:
            for ln in fh:
                s = ln.strip()
                if not s:
                    continue
                r = json.loads(s)
                regs.append(r)
                nomes_nos_splits.add(r["nome_do_arquivo"])
                md5 = r.get("md5")
                if isinstance(md5, str) and md5 and md5 not in md5_para_arquivo:
                    md5_para_arquivo[md5] = r["nome_do_arquivo"]
        splits_dados[nome_split] = regs

    # 2. Carregar / calcular PPL por MD5
    ppl_path = args.ppl_jsonl or (args.saida_dir / "ppl_por_md5.jsonl")
    if args.calcular_ppl:
        ppl_map = calcular_ppl_em_gpu(
            md5_para_arquivo=md5_para_arquivo,
            ppl_path=ppl_path,
            modelo_dir=args.modelo_ppl,
            origem_jsons=args.origem_jsons,
            k_passes=max(2, args.k_passes),
            batch_size=max(1, args.batch_size),
            max_length=max(32, args.max_length),
            limite_md5=max(0, args.limite_md5),
        )
    else:
        ppl_map = carregar_ppl_cache(ppl_path)

    # 3. Ler profiling_corpus.jsonl filtrado pelos splits
    prof_por_arquivo: dict[str, tuple[float, float, int]] = {}
    if args.profiling.is_file():
        with args.profiling.open("r", encoding="utf-8") as fh:
            for ln in fh:
                s = ln.strip()
                if not s:
                    continue
                obj = json.loads(s)
                nome = obj.get("nome_do_arquivo")
                if nome in nomes_nos_splits:
                    tok = float(obj.get("tokens_estimados_mlm") or obj.get("tokens_estimados") or 0.0)
                    gui = float(obj.get("guiraud_doc") or 0.0)
                    pal = int(obj.get("palavras_corpo") or obj.get("palavras_totais") or 0)
                    prof_por_arquivo[nome] = (tok, gui, pal)

    # 4. Acumular estatísticas de treino (sem vazamento) e auditoria de val/teste
    cls_docs_treino: Counter[str] = Counter()
    cls_procs_treino: dict[str, set[str]] = defaultdict(set)
    cls_tpls_treino: dict[str, Counter[str]] = defaultdict(Counter)
    cls_pje_treino: dict[str, Counter[str]] = defaultdict(Counter)
    cls_origens_doc: dict[str, Counter[str]] = defaultdict(Counter)
    cls_retries_cauda: dict[str, set[str]] = defaultdict(set)
    cls_tokens: dict[str, list[float]] = defaultdict(list)
    cls_guiraud: dict[str, list[float]] = defaultdict(list)
    cls_longos: Counter[str] = Counter()
    cls_ppl_treino: dict[str, list[float]] = defaultdict(list)
    cls_ppl_cabeca: dict[str, list[float]] = defaultdict(list)
    cls_ppl_cauda: dict[str, list[float]] = defaultdict(list)
    tipos_pje_globais: set[str] = set()
    md5_freq_treino: Counter[str] = Counter()
    md5_treino_por_classe: dict[str, set[str]] = defaultdict(set)

    treino_docs_enriquecidos: list[dict[str, Any]] = []

    for r in splits_dados["treino"]:
        c = r["label"]
        md5 = r["md5"]
        pid = r["processo_id"]
        tpje = r["tipo_documento_pje"]
        nome = r["nome_do_arquivo"]

        if md5 in cauda_set:
            origem = "cauda_reconvergida"
        elif labels_orig.get(md5) == c:
            origem = "cabeca_direta"
        else:
            origem = "cabeca_alias"

        cls_docs_treino[c] += 1
        cls_procs_treino[c].add(pid)
        cls_tpls_treino[c][md5] += 1
        md5_freq_treino[md5] += 1
        md5_treino_por_classe[c].add(md5)
        cls_pje_treino[c][tpje] += 1
        tipos_pje_globais.add(tpje)
        cls_origens_doc[c][origem] += 1
        if md5 in retry_md5s:
            cls_retries_cauda[c].add(md5)

        prof = prof_por_arquivo.get(nome)
        tok_est = prof[0] if prof else None
        gui_val = prof[1] if prof else None
        if tok_est is not None and tok_est > 0:
            cls_tokens[c].append(tok_est)
            if tok_est > 512.0:
                cls_longos[c] += 1
        if gui_val is not None and gui_val > 0:
            cls_guiraud[c].append(gui_val)

        ppl_entry = ppl_map.get(md5)
        ppl_val = float(ppl_entry["ppl"]) if ppl_entry else None
        if ppl_val is not None:
            cls_ppl_treino[c].append(ppl_val)
            if origem == "cauda_reconvergida":
                cls_ppl_cauda[c].append(ppl_val)
            else:
                cls_ppl_cabeca[c].append(ppl_val)

        treino_docs_enriquecidos.append(
            {
                "nome_do_arquivo": nome,
                "processo_id": pid,
                "tipo_documento_pje": tpje,
                "md5": md5,
                "label": c,
                "label_id": r["label_id"],
                "origem_rotulo": origem,
                "invalid_retry_cauda": md5 in retry_md5s,
                "tokens_estimados_mlm": round(tok_est, 1) if tok_est is not None else None,
                "guiraud_doc": round(gui_val, 4) if gui_val is not None else None,
                "ppl": ppl_val,
            }
        )

    # Auditoria em val e teste (contagens, taxa md5 inédito, PPL de val/teste)
    eval_stats: dict[str, dict[str, Counter[str]]] = {
        "val": {"docs": Counter(), "ineditos": Counter()},
        "teste": {"docs": Counter(), "ineditos": Counter()},
    }
    eval_ppl: dict[str, dict[str, list[float]]] = {
        "val": defaultdict(list),
        "teste": defaultdict(list),
    }
    for sp in ("val", "teste"):
        for r in splits_dados[sp]:
            c = r["label"]
            md5 = r["md5"]
            eval_stats[sp]["docs"][c] += 1
            if md5 not in md5_treino_por_classe[c] and md5 not in md5_freq_treino:
                eval_stats[sp]["ineditos"][c] += 1
            if md5 in ppl_map:
                eval_ppl[sp][c].append(float(ppl_map[md5]["ppl"]))

    # 5. Calcular pesos globais de classe e métricas por etiqueta
    total_treino = sum(cls_docs_treino.values())
    todas_etiquetas = sorted(l2id_60.keys())
    n_min = min(cls_docs_treino[c] for c in todas_etiquetas)
    n_max = max(cls_docs_treino[c] for c in todas_etiquetas)
    denom_vol = max(1e-9, math.log(n_max) - math.log(n_min))
    max_h_pje_bits = math.log2(max(2, len(tipos_pje_globais)))

    raw_g025 = {c: cls_docs_treino[c] ** (-0.25) for c in todas_etiquetas}
    raw_g050 = {c: cls_docs_treino[c] ** (-0.50) for c in todas_etiquetas}
    mean_g025 = sum(raw_g025.values()) / len(todas_etiquetas)
    mean_g050 = sum(raw_g050.values()) / len(todas_etiquetas)

    etiquetas_out: dict[str, dict[str, Any]] = {}
    arquetipos_cnt: Counter[str] = Counter()

    for c in todas_etiquetas:
        n = cls_docs_treino[c]
        p = len(cls_procs_treino[c])
        t = len(cls_tpls_treino[c])
        t_sobre_n = t / max(1, n)

        tpl_mais_comuns = cls_tpls_treino[c].most_common(5)
        top1_share = tpl_mais_comuns[0][1] / n
        top5_share = sum(v for _, v in tpl_mais_comuns) / n
        singletons_docs = sum(1 for v in cls_tpls_treino[c].values() if v == 1)
        pct_singletons = (singletons_docs / n) * 100.0
        h_tpl_norm = entropia_norm_natural(cls_tpls_treino[c])

        h_pje_bits = entropia_shannon_bits(cls_pje_treino[c])
        eff_pje = 2.0 ** h_pje_bits
        h_pje_norm_global = min(1.0, h_pje_bits / max_h_pje_bits)
        pje_top3 = cls_pje_treino[c].most_common(3)
        pje_dom, pje_dom_cnt = pje_top3[0]

        n_cab_dir = cls_origens_doc[c]["cabeca_direta"]
        n_cab_ali = cls_origens_doc[c]["cabeca_alias"]
        n_cau = cls_origens_doc[c]["cauda_reconvergida"]
        pct_cab_dir = 100.0 * n_cab_dir / n
        pct_cab_ali = 100.0 * n_cab_ali / n
        pct_cauda = 100.0 * n_cau / n

        tok_ord = sorted(cls_tokens[c])
        gui_ord = sorted(cls_guiraud[c])

        grupo_tax = "residual_outros_3" if c in BUCKETS_RESIDUAIS else (
            "principal_57_recomposta" if c in RECOMPOSTAS_MANUAIS else "principal_57"
        )
        arquetipo = classificar_arquetipo(
            grupo_taxonomia=grupo_tax,
            n_docs_treino=n,
            t_sobre_n=t_sobre_n,
            num_efetivo_pje=eff_pje,
        )
        arquetipos_cnt[arquetipo] += 1

        r_vol = 1.0 - (math.log(n) - math.log(n_min)) / denom_vol
        idx_estrutural = (
            0.35 * (n_cau / n)
            + 0.25 * r_vol
            + 0.25 * min(1.0, t_sobre_n)
            + 0.15 * h_pje_norm_global
        )

        cap_sugerido = 15 if t_sobre_n < 0.25 else (30 if t_sobre_n < 0.50 else 0)
        ppl_resumo_tr = resumir_distribuicao(cls_ppl_treino[c])
        ppl_med = ppl_resumo_tr["mediana"] if ppl_resumo_tr else None
        ppl_cab_res = resumir_distribuicao(cls_ppl_cabeca[c])
        ppl_cau_res = resumir_distribuicao(cls_ppl_cauda[c])
        ppl_val_res = resumir_distribuicao(eval_ppl["val"][c])
        ppl_tes_res = resumir_distribuicao(eval_ppl["teste"][c])

        n_val = eval_stats["val"]["docs"][c]
        n_tes = eval_stats["teste"]["docs"][c]
        pct_in_val = 100.0 * eval_stats["val"]["ineditos"][c] / max(1, n_val)
        pct_in_tes = 100.0 * eval_stats["teste"]["ineditos"][c] / max(1, n_tes)

        origs = origens_por_classe.get(c, [])
        if c in BUCKETS_RESIDUAIS:
            origs = [c]

        etiquetas_out[c] = {
            "etiqueta": c,
            "label_id_60": l2id_60[c],
            "label_id_57": l2id_57.get(c),
            "grupo_taxonomia": grupo_tax,
            "recomposta_manualmente": c in RECOMPOSTAS_MANUAIS,
            "etiquetas_origem_count": len(origs),
            "etiquetas_origem": origs,
            "arquetipo": arquetipo,
            "n_docs_treino": n,
            "pct_docs_treino": round(100.0 * n / total_treino, 3),
            "n_processos_treino": p,
            "n_templates_treino": t,
            "n_docs_val": n_val,
            "n_docs_teste": n_tes,
            "pct_md5_inedito_val": round(pct_in_val, 2),
            "pct_md5_inedito_teste": round(pct_in_tes, 2),
            "razao_templates_por_doc": round(t_sobre_n, 4),
            "top1_template_share": round(top1_share, 4),
            "top5_template_share": round(top5_share, 4),
            "pct_docs_em_singletons": round(pct_singletons, 2),
            "entropia_templates_norm": round(h_tpl_norm, 4),
            "n_tipos_pje": len(cls_pje_treino[c]),
            "num_efetivo_tipos_pje": round(eff_pje, 3),
            "entropia_pje_bits": round(h_pje_bits, 4),
            "tipo_pje_dominante": pje_dom,
            "pct_tipo_pje_dominante": round(100.0 * pje_dom_cnt / n, 2),
            "top3_tipos_pje": [
                {"tipo": k, "docs": v, "pct": round(100.0 * v / n, 2)} for k, v in pje_top3
            ],
            "origem_rotulo_treino": {
                "cabeca_direta_docs": n_cab_dir,
                "cabeca_alias_docs": n_cab_ali,
                "cauda_reconvergida_docs": n_cau,
                "pct_cabeca_direta": round(pct_cab_dir, 2),
                "pct_cabeca_alias": round(pct_cab_ali, 2),
                "pct_cauda_reconvergida": round(pct_cauda, 2),
                "templates_cauda_com_retry": len(cls_retries_cauda[c]),
            },
            "perfil_textual_treino": {
                "tokens_estimados_mediana": round(quantil(tok_ord, 0.50), 1) if tok_ord else None,
                "tokens_estimados_p90": round(quantil(tok_ord, 0.90), 1) if tok_ord else None,
                "pct_docs_longos_gt512": round(100.0 * cls_longos[c] / max(1, len(tok_ord)), 2)
                if tok_ord
                else None,
                "guiraud_mediana": round(quantil(gui_ord, 0.50), 3) if gui_ord else None,
            },
            "perplexidade": {
                "modelo_referencia": str(args.modelo_ppl) if ppl_map else None,
                "cobertura_docs_treino_pct": round(100.0 * len(cls_ppl_treino[c]) / n, 2),
                "treino": ppl_resumo_tr,
                "treino_cabeca_mediana": ppl_cab_res["mediana"] if ppl_cab_res else None,
                "treino_cauda_mediana": ppl_cau_res["mediana"] if ppl_cau_res else None,
                "val_mediana": ppl_val_res["mediana"] if ppl_val_res else None,
                "teste_mediana": ppl_tes_res["mediana"] if ppl_tes_res else None,
            },
            "indice_complexidade_estrutural": round(idx_estrutural, 4),
            "parametros_finetuning": {
                "peso_classe_suave_g025": round(raw_g025[c] / mean_g025, 4),
                "peso_classe_moderado_g050": round(raw_g050[c] / mean_g050, 4),
                "prior_log_prob": round(math.log(n / total_treino), 6),
                "cap_sugerido_por_md5_bucket": cap_sugerido,
                "recomendacao": recomendar_estrategia_bucket(
                    arquetipo=arquetipo,
                    n_docs_treino=n,
                    cap_md5=cap_sugerido,
                    pct_cauda=pct_cauda,
                    ppl_mediana=ppl_med,
                ),
            },
        }

    # 6. Calcular rank_pct_ppl_intraclasse e gravar docs_treino_com_complexidade.jsonl
    ppls_classe_ordenados: dict[str, list[float]] = {
        c: sorted(vals) for c, vals in cls_ppl_treino.items() if vals
    }

    def rank_pct_intraclasse(classe: str, val: float | None) -> float | None:
        if val is None or classe not in ppls_classe_ordenados:
            return None
        arr = ppls_classe_ordenados[classe]
        if len(arr) <= 1:
            return 0.5
        # busca binária simples para percentil intra-classe
        lo, hi = 0, len(arr) - 1
        while lo < hi:
            mid = (lo + hi) // 2
            if arr[mid] < val:
                lo = mid + 1
            else:
                hi = mid
        return round(lo / (len(arr) - 1), 4)

    args.saida_dir.mkdir(parents=True, exist_ok=True)
    docs_out_path = args.saida_dir / "docs_treino_com_complexidade.jsonl"
    tmp_docs = docs_out_path.with_name(f".{docs_out_path.name}.{os.getpid()}.tmp")
    try:
        with tmp_docs.open("w", encoding="utf-8") as fh:
            for item in treino_docs_enriquecidos:
                c = item["label"]
                enr = {
                    **item,
                    "n_docs_md5_treino": md5_freq_treino[item["md5"]],
                    "arquetipo_classe": etiquetas_out[c]["arquetipo"],
                    "rank_pct_ppl_intraclasse": rank_pct_intraclasse(c, item["ppl"]),
                }
                fh.write(json.dumps(enr, ensure_ascii=False) + "\n")
        os.replace(tmp_docs, docs_out_path)
    except Exception:
        tmp_docs.unlink(missing_ok=True)
        raise

    # 7. Ranking de complexidade (por PPL mediana se disponível 100%, senão estrutural)
    ranking = sorted(
        (
            {
                "etiqueta": c,
                "arquetipo": info["arquetipo"],
                "n_docs_treino": info["n_docs_treino"],
                "razao_templates_por_doc": info["razao_templates_por_doc"],
                "num_efetivo_tipos_pje": info["num_efetivo_tipos_pje"],
                "pct_cauda_reconvergida": info["origem_rotulo_treino"]["pct_cauda_reconvergida"],
                "ppl_mediana": info["perplexidade"]["treino"]["mediana"]
                if info["perplexidade"]["treino"]
                else None,
                "indice_complexidade_estrutural": info["indice_complexidade_estrutural"],
            }
            for c, info in etiquetas_out.items()
        ),
        key=lambda x: -(
            x["ppl_mediana"] if x["ppl_mediana"] is not None else x["indice_complexidade_estrutural"]
        ),
    )

    payload_json = {
        "_metadados": {
            "criado_em": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "splits_dir": str(args.splits_dir),
            "taxonomia_dir": str(args.taxonomia_dir),
            "n_etiquetas": len(etiquetas_out),
            "n_docs_treino": total_treino,
            "n_docs_val": len(splits_dados["val"]),
            "n_docs_teste": len(splits_dados["teste"]),
            "n_templates_unicos_splits": len(md5_para_arquivo),
            "ppl_disponivel_md5s": len(ppl_map),
            "ppl_cobertura_global_pct": round(100.0 * len(ppl_map) / max(1, len(md5_para_arquivo)), 2),
            "modelo_ppl": str(args.modelo_ppl) if ppl_map else None,
            "arquetipos_contagem": dict(sorted(arquetipos_cnt.items())),
        },
        "etiquetas": etiquetas_out,
        "ranking_complexidade": ranking,
    }
    json_out_path = args.saida_dir / "perfil_etiquetas_finetuning.json"
    gravar_json_atomico(json_out_path, payload_json)

    # 8. Gravar CSV tabular resumido
    csv_out_path = args.saida_dir / "perfil_etiquetas_finetuning.csv"
    tmp_csv = csv_out_path.with_name(f".{csv_out_path.name}.{os.getpid()}.tmp")
    campos_csv = [
        "etiqueta",
        "label_id_60",
        "grupo_taxonomia",
        "recomposta_manualmente",
        "etiquetas_origem_count",
        "arquetipo",
        "n_docs_treino",
        "pct_docs_treino",
        "n_processos_treino",
        "n_templates_treino",
        "razao_templates_por_doc",
        "top5_template_share",
        "pct_docs_em_singletons",
        "n_tipos_pje",
        "num_efetivo_tipos_pje",
        "tipo_pje_dominante",
        "pct_tipo_pje_dominante",
        "pct_cabeca_direta",
        "pct_cabeca_alias",
        "pct_cauda_reconvergida",
        "tokens_estimados_mediana",
        "pct_docs_longos_gt512",
        "guiraud_mediana",
        "ppl_mediana",
        "ppl_p90",
        "ppl_cabeca_mediana",
        "ppl_cauda_mediana",
        "pct_md5_inedito_val",
        "pct_md5_inedito_teste",
        "indice_complexidade_estrutural",
        "peso_classe_suave_g025",
        "peso_classe_moderado_g050",
        "prior_log_prob",
        "cap_sugerido_por_md5_bucket",
    ]
    try:
        with tmp_csv.open("w", encoding="utf-8", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=campos_csv)
            w.writeheader()
            for c in todas_etiquetas:
                e = etiquetas_out[c]
                ppl_tr = e["perplexidade"]["treino"] or {}
                w.writerow(
                    {
                        "etiqueta": c,
                        "label_id_60": e["label_id_60"],
                        "grupo_taxonomia": e["grupo_taxonomia"],
                        "recomposta_manualmente": e["recomposta_manualmente"],
                        "etiquetas_origem_count": e["etiquetas_origem_count"],
                        "arquetipo": e["arquetipo"],
                        "n_docs_treino": e["n_docs_treino"],
                        "pct_docs_treino": e["pct_docs_treino"],
                        "n_processos_treino": e["n_processos_treino"],
                        "n_templates_treino": e["n_templates_treino"],
                        "razao_templates_por_doc": e["razao_templates_por_doc"],
                        "top5_template_share": e["top5_template_share"],
                        "pct_docs_em_singletons": e["pct_docs_em_singletons"],
                        "n_tipos_pje": e["n_tipos_pje"],
                        "num_efetivo_tipos_pje": e["num_efetivo_tipos_pje"],
                        "tipo_pje_dominante": e["tipo_pje_dominante"],
                        "pct_tipo_pje_dominante": e["pct_tipo_pje_dominante"],
                        "pct_cabeca_direta": e["origem_rotulo_treino"]["pct_cabeca_direta"],
                        "pct_cabeca_alias": e["origem_rotulo_treino"]["pct_cabeca_alias"],
                        "pct_cauda_reconvergida": e["origem_rotulo_treino"]["pct_cauda_reconvergida"],
                        "tokens_estimados_mediana": e["perfil_textual_treino"]["tokens_estimados_mediana"],
                        "pct_docs_longos_gt512": e["perfil_textual_treino"]["pct_docs_longos_gt512"],
                        "guiraud_mediana": e["perfil_textual_treino"]["guiraud_mediana"],
                        "ppl_mediana": ppl_tr.get("mediana"),
                        "ppl_p90": ppl_tr.get("p90"),
                        "ppl_cabeca_mediana": e["perplexidade"]["treino_cabeca_mediana"],
                        "ppl_cauda_mediana": e["perplexidade"]["treino_cauda_mediana"],
                        "pct_md5_inedito_val": e["pct_md5_inedito_val"],
                        "pct_md5_inedito_teste": e["pct_md5_inedito_teste"],
                        "indice_complexidade_estrutural": e["indice_complexidade_estrutural"],
                        "peso_classe_suave_g025": e["parametros_finetuning"]["peso_classe_suave_g025"],
                        "peso_classe_moderado_g050": e["parametros_finetuning"]["peso_classe_moderado_g050"],
                        "prior_log_prob": e["parametros_finetuning"]["prior_log_prob"],
                        "cap_sugerido_por_md5_bucket": e["parametros_finetuning"]["cap_sugerido_por_md5_bucket"],
                    }
                )
        os.replace(tmp_csv, csv_out_path)
    except Exception:
        tmp_csv.unlink(missing_ok=True)
        raise

    print(
        f"[perfil_etiquetas] 60 etiquetas | treino={total_treino:,} | "
        f"ppl_md5={len(ppl_map):,}/{len(md5_para_arquivo):,} -> {json_out_path}",
        flush=True,
    )
    print(f"[perfil_etiquetas] Arquetipos: {dict(sorted(arquetipos_cnt.items()))}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
