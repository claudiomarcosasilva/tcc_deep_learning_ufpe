#!/usr/bin/env python3
"""Dataset Creator TAPT (MLM) para classificação de `secoes.corpo` (STJ IRIS / BERT).

Espelha o contrato binário de `novos_experimentos/base_comum/dataset_creator/dataset_creator_bert_mlm.py`
(compatível com `CorpusBuckets` de `dapt_bert/nucleo.py` e `treinar_dapt_bert.py`), mas focado
em Task-Adaptive Pretraining (TAPT) para classificação:
  1. Mistura/reduz `profiling_corpus.jsonl` via `misturador_tapt.py` (long tail,
     cap por `md5`, documentos longos e exclusão de validação/teste);
  2. Extrai estritamente `secoes.corpo` (sem cabeçalho nem assinatura);
  3. Empacota estritamente em `doc_sentences` (1 documento por janela, zero atenção cruzada);
  4. Aplica estratégias dedicadas para documentos longos (`cabeca_cauda`,
     `cabeca_cauda_mais_miolo`, `sliding_limitado`).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

_AQUI = Path(__file__).resolve().parent
_BASE_COMUM = _AQUI.parent.parent / "base_comum"
_DATASET_CREATOR = _BASE_COMUM / "dataset_creator"
for _p in (str(_AQUI), str(_BASE_COMUM), str(_DATASET_CREATOR)):
    if _p not in sys.path:
        sys.path.insert(1, _p)

from _motor_buckets_dataset import (  # noqa: E402
    LIMITE_SONDA,
    MODOS_AGRUPAMENTO,
    MODOS_ORGANIZACAO,
    ConfigArquitetura,
    _extrair_ids_especiais,
    _fatiar_doc_longo,
    carregar_tokenizador,
    construir_buckets,
    dividir_treino_validacao_por_processo,
    gravar_bucket_stream,
    gravar_json_atomico,
    gravar_jsonl_atomico,
    resolver_dtype_binario,
    resolver_origem_jsons,
    sha256_arquivo,
    validar_round_trip_memmap,
)
from misturador_tapt import (  # noqa: E402
    ESTRATEGIAS_TAPT,
    executar_mistura_tapt,
    localizar_mapa_md5_auto,
    resolver_profiling_e_massa,
    validar_destino_seguro,
)
from protocolo import REPO, em_demiurgo  # noqa: E402


def _hosts():
    import sys

    raiz = str(REPO / "scripts_experimentos")
    if raiz not in sys.path:
        sys.path.insert(0, raiz)
    from _comum.hosts import acervo, deposito, deposito_workspace

    return acervo, deposito, deposito_workspace


ORIGEM_MINI_PADRAO = REPO / "dados_experimentos_mini" / "segmentados" / "json"

ESTRATEGIAS_DOC_LONGO: tuple[str, ...] = (
    "cabeca_cauda",
    "cabeca_cauda_mais_miolo",
    "sliding_limitado",
)
MARCADORES_PROIBIDOS = ("[CABECALHO]", "[CORPO]", "[ASSINATURA_RODAPE]")

CONFIG_TAPT_BERT_MLM = ConfigArquitetura(
    nome="tapt_bert_mlm",
    titulo="Dataset Creator TAPT MLM — secoes.corpo (Classificação)",
    eh_mlm=True,
    max_length_padrao=512,
    stride_padrao=64,
    tolerancia_sobra_padrao=0.15,
    tolerancia_spillover_padrao=0.03,
    campo_tokens_perfil="tokens_estimados_mlm",
    adicionar_bos_padrao=False,
)


# ---------------------------------------------------------------------------
# Validação de ambiente, extração de corpo e fatiamento TAPT
# ---------------------------------------------------------------------------

def validar_ambiente_tapt(
    origem_jsons: Path,
    saida: Path,
    limit: int,
    apenas_misturar: bool,
    confirmar: bool,
    ignorar_trava_demiurgo: bool = False,
) -> bool:
    validar_destino_seguro(saida)
    resolvido_saida = str(saida.resolve())
    eh_tmp = resolvido_saida == "/tmp" or resolvido_saida.startswith("/tmp/")
    eh_mini_origem = (
        "dados_experimentos_mini" in str(origem_jsons)
        or str(origem_jsons).startswith("/tmp")
    )
    eh_sonda = eh_mini_origem or (0 < limit <= LIMITE_SONDA)

    if em_demiurgo() and not apenas_misturar and not ignorar_trava_demiurgo:
        if not eh_mini_origem and (limit == 0 or limit > LIMITE_SONDA):
            if "dados_experimentos" in str(origem_jsons) or str(origem_jsons).startswith("/datasets"):
                raise SystemExit(
                    "No Demiurgo-dev use --apenas-misturar, --origem dados_experimentos_mini "
                    "ou --limit <= 20000. A tokenização integral fica no Neuron (192.168.15.15)."
                )

    if not eh_sonda and not eh_tmp and not confirmar:
        raise SystemExit(
            "Execução acima de 20.000 documentos (ou limit=0) fora de /tmp exige --confirmar."
        )
    return eh_sonda


def extrair_corpo_tapt(dados: dict[str, Any], min_palavras: int = 10) -> str | None:
    """Extrai exclusivamente `secoes.corpo`, limpando eventuais marcadores residuais."""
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

    if not corpo:
        return None
    for marcador in MARCADORES_PROIBIDOS:
        if marcador in corpo:
            corpo = corpo.replace(marcador, "").strip()
    if not corpo:
        return None
    if min_palavras > 0 and len(corpo.split()) < min_palavras:
        return None
    return corpo


def _fatiar_tapt_doc_longo(
    ids_doc: list[int],
    capacidade_miolo: int,
    estrategia_doc_longo: str,
    proporcao_cabeca: float,
    max_janelas_doc_longo: int,
    min_tokens_miolo: int,
    stride: int,
    tolerancia_spillover: float,
    min_spillover_tokens: int,
) -> tuple[list[list[int]], int, bool]:
    """Fatia um documento para `doc_sentences` TAPT; retorna `(fatias, caudas_descartadas, foi_truncado)`."""
    n = len(ids_doc)
    if n <= capacidade_miolo:
        return [ids_doc], 0, False

    prop = min(0.85, max(0.15, float(proporcao_cabeca)))
    n_cab = max(1, min(capacidade_miolo - 1, int(round(capacidade_miolo * prop))))
    n_cau = capacidade_miolo - n_cab
    janela_cc = ids_doc[:n_cab] + ids_doc[-n_cau:]

    if estrategia_doc_longo == "cabeca_cauda":
        return [janela_cc], 0, True

    if estrategia_doc_longo == "cabeca_cauda_mais_miolo":
        fatias = [janela_cc]
        miolo = ids_doc[n_cab : n - n_cau]
        n_extras = max(0, max_janelas_doc_longo - 1)
        if n_extras > 0 and len(miolo) >= min_tokens_miolo:
            if len(miolo) <= capacidade_miolo:
                fatias.append(miolo)
            else:
                passo_miolo = (len(miolo) - capacidade_miolo) / max(1, n_extras)
                for k in range(n_extras):
                    ini = int(round(k * passo_miolo))
                    fatias.append(miolo[ini : ini + capacidade_miolo])
        return fatias, 0, True

    # sliding_limitado
    fatias_sl, desc = _fatiar_doc_longo(
        ids_doc=ids_doc,
        capacidade_miolo=capacidade_miolo,
        stride=stride,
        tolerancia_spillover=tolerancia_spillover,
        min_spillover_tokens=min_spillover_tokens,
    )
    if max_janelas_doc_longo > 0 and len(fatias_sl) > max_janelas_doc_longo:
        if max_janelas_doc_longo == 1:
            return [fatias_sl[0]], desc, True
        indices = [0]
        if max_janelas_doc_longo > 2:
            interior = max_janelas_doc_longo - 2
            for k in range(1, interior + 1):
                idx = int(round(k * (len(fatias_sl) - 1) / (interior + 1)))
                if idx not in indices and idx < len(fatias_sl) - 1:
                    indices.append(idx)
        indices.append(len(fatias_sl) - 1)
        return [fatias_sl[i] for i in indices], desc, True
    return fatias_sl, desc, False


def iter_janelas_tapt_doc(
    docs_bucket: list[dict[str, Any]],
    origem_jsons: Path,
    tokenizer: Any,
    especiais: dict[str, int | None],
    max_length: int,
    min_palavras_corpo: int,
    estrategia_doc_longo: str,
    proporcao_cabeca: float,
    max_janelas_doc_longo: int,
    min_tokens_miolo: int,
    stride: int,
    tolerancia_spillover: float,
    min_spillover_tokens: int,
    stats_out: dict[str, Any],
) -> Iterator[dict[str, Any]]:
    """Materializa, tokeniza `secoes.corpo` e emite janelas `doc_sentences` (1 doc por janela)."""
    cls_id = int(especiais["cls_id"])
    sep_id = int(especiais["sep_id"])
    capacidade_miolo = max_length - 2
    if capacidade_miolo < 8:
        raise SystemExit(f"max_length={max_length} curto demais.")

    stats_out.update(
        {
            "docs_lidos": 0,
            "docs_faltantes": 0,
            "docs_sem_corpo": 0,
            "docs_longos_fatiados": 0,
            "janelas_emitidas": 0,
            "tokens_uteis_totais": 0,
            "caudas_descartadas_por_spillover": 0,
            "janelas_multidoc": 0,
        }
    )

    for reg in docs_bucket:
        arq = origem_jsons / reg["nome_do_arquivo"]
        try:
            with arq.open("r", encoding="utf-8") as handle:
                dados = json.load(handle)
        except Exception:
            stats_out["docs_faltantes"] += 1
            continue

        corpo = extrair_corpo_tapt(dados, min_palavras=min_palavras_corpo)
        if corpo is None:
            stats_out["docs_sem_corpo"] += 1
            continue

        enc = tokenizer(corpo, add_special_tokens=False, truncation=False)
        ids_doc = list(enc["input_ids"])
        if not ids_doc:
            stats_out["docs_sem_corpo"] += 1
            continue

        stats_out["docs_lidos"] += 1
        if len(ids_doc) > capacidade_miolo:
            stats_out["docs_longos_fatiados"] += 1

        fatias, desc, _trunc = _fatiar_tapt_doc_longo(
            ids_doc=ids_doc,
            capacidade_miolo=capacidade_miolo,
            estrategia_doc_longo=estrategia_doc_longo,
            proporcao_cabeca=proporcao_cabeca,
            max_janelas_doc_longo=max_janelas_doc_longo,
            min_tokens_miolo=min_tokens_miolo,
            stride=stride,
            tolerancia_spillover=tolerancia_spillover,
            min_spillover_tokens=min_spillover_tokens,
        )
        stats_out["caudas_descartadas_por_spillover"] += desc

        for fatia in fatias:
            ids = [cls_id] + list(fatia[:capacidade_miolo]) + [sep_id]
            comp = len(ids)
            stats_out["janelas_emitidas"] += 1
            stats_out["tokens_uteis_totais"] += comp
            yield {
                "input_ids": ids,
                "length": comp,
                "spans": [[0, comp]],
                "tipo_documento": reg["classe_efetiva"],
                "dificuldade": float(reg["score_dificuldade"]),
                "n_documentos_na_janela": 1,
            }


def _normalizar_para_buckets(registros_mistura: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Garante todos os campos exigidos por `dividir_treino_validacao_por_processo` e `construir_buckets`."""
    normalizados: list[dict[str, Any]] = []
    for r in registros_mistura:
        tokens_est = float(
            r.get("tokens_estimados_mlm")
            or r.get("tokens_estimados")
            or (float(r.get("palavras_corpo") or r.get("palavras_totais") or 50) * 1.45)
        )
        guiraud = float(r.get("guiraud_doc") or 0.0)
        if guiraud <= 0.0:
            pg3 = float(r.get("palavras_gt3") or 0.0)
            ug3 = float(r.get("unicas_gt3") or 0.0)
            guiraud = ug3 / math.sqrt(pg3 + 1e-6) if pg3 > 0 else 1.0
        score_dif = r.get("score_dificuldade")
        if score_dif is None:
            score_dif = min(1.0, math.log1p(max(0.0, tokens_est)) / 10.0)

        item = dict(r)
        item["classe_efetiva"] = str(
            r.get("tapt_classe_alvo")
            or r.get("tipo_documento_agrupado")
            or r.get("tipo_documento")
            or "__sem_classe"
        )
        item["tokens_est"] = tokens_est
        item["guiraud_doc"] = guiraud
        item["score_dificuldade"] = float(score_dif)
        item["faixa_curriculum"] = str(r.get("faixa_curriculum") or "intermediario")
        item["classe_densidade"] = str(r.get("classe_densidade") or "medio")
        normalizados.append(item)
    return normalizados


# ---------------------------------------------------------------------------
# Orquestração principal
# ---------------------------------------------------------------------------

def executar_dataset_creator_tapt(
    args: argparse.Namespace,
    tokenizer_injetado: Any = None,
) -> dict[str, Any]:
    t0 = time.time()
    acervo, deposito, deposito_workspace = _hosts()
    if args.origem is None:
        args.origem = acervo("json_deduplicado")
    if args.deposito is None:
        args.deposito = deposito("m2_dataset", "dataset_creator")
    if args.tokenizador is None:
        args.tokenizador = str(deposito("m2_vocabulario", "tokenizer", "vocab_stjiris"))
    if args.saida is None:
        args.saida = deposito_workspace(Path(__file__))
    origem_jsons = Path(args.origem)
    if not args.apenas_misturar:
        origem_jsons = resolver_origem_jsons(origem_jsons)

    eh_sonda = validar_ambiente_tapt(
        origem_jsons=origem_jsons,
        saida=args.saida,
        limit=args.limit,
        apenas_misturar=args.apenas_misturar,
        confirmar=args.confirmar,
        ignorar_trava_demiurgo=(tokenizer_injetado is not None),
    )

    profiling_path, sufixo = resolver_profiling_e_massa(
        args.massa, args.profiling, dir_dataset_creator=args.deposito
    )
    mapa_md5 = args.mapa_md5
    if mapa_md5 is None and not args.sem_auto_mapa_md5:
        mapa_md5 = localizar_mapa_md5_auto(sufixo)

    pasta_saida = Path(args.saida)
    pasta_mistura = pasta_saida / "profiling_tapt"
    registros_mistura, relatorio_mistura = executar_mistura_tapt(
        profiling_path=profiling_path,
        saida_dir=pasta_mistura,
        limit=args.limit,
        estrategia=args.estrategia_tapt,
        alpha=args.alpha,
        max_docs_por_md5=args.max_docs_por_md5,
        limiar_tokens_longo=args.limiar_tokens_longo,
        limiar_classe_rara=args.limiar_classe_rara,
        fracao_longos=args.fracao_longos,
        peso_long_tail=args.peso_long_tail,
        peso_longos=args.peso_longos,
        peso_proporcional=args.peso_proporcional,
        min_palavras_corpo=args.min_palavras_corpo,
        mapa_md5_path=mapa_md5,
        labels_json_path=args.labels_json,
        campo_classe=args.campo_classe,
        excluir_processos_path=args.excluir_processos,
        excluir_arquivos_path=args.excluir_arquivos,
        seed=args.seed,
        gravar_arquivos=True,
    )

    if args.apenas_misturar:
        print(f"[tapt] Modo --apenas-misturar concluído em {pasta_mistura}")
        return {"modo": "apenas_misturar", "relatorio_mistura": relatorio_mistura}

    tokenizer = (
        tokenizer_injetado
        if tokenizer_injetado is not None
        else carregar_tokenizador(args.tokenizador, trust_remote_code=args.trust_remote_code)
    )
    especiais = _extrair_ids_especiais(tokenizer, CONFIG_TAPT_BERT_MLM, adicionar_bos=False)

    registros = _normalizar_para_buckets(registros_mistura)

    # Split treino/validação sem vazamento de `processo_id` (e de `tapt_md5` quando strict)
    docs_treino, docs_val, info_split = dividir_treino_validacao_por_processo(
        registros=registros,
        val_ratio=args.val_ratio,
        seed=args.seed,
    )

    md5_treino = {d["tapt_md5"] for d in docs_treino if d.get("tapt_md5")}
    val_removidos_md5 = 0
    if not args.permitir_md5_em_ambos_splits and md5_treino and docs_val:
        filtrada_val = [d for d in docs_val if not d.get("tapt_md5") or d["tapt_md5"] not in md5_treino]
        val_removidos_md5 = len(docs_val) - len(filtrada_val)
        if filtrada_val:
            docs_val = filtrada_val

    proc_treino = {d["processo_id"] for d in docs_treino}
    proc_val = {d["processo_id"] for d in docs_val}
    arqs_treino = {d["nome_do_arquivo"] for d in docs_treino}
    arqs_val = {d["nome_do_arquivo"] for d in docs_val}
    md5_val = {d["tapt_md5"] for d in docs_val if d.get("tapt_md5")}
    vazamento_processos = len(proc_treino & proc_val)
    vazamento_arquivos = len(arqs_treino & arqs_val)
    vazamento_md5 = len(md5_treino & md5_val)
    if vazamento_processos > 0 or vazamento_arquivos > 0:
        raise SystemExit(
            f"FALHA DE DATA LEAKAGE: processos={vazamento_processos}, arquivos={vazamento_arquivos}"
        )

    buckets_treino = construir_buckets(
        docs=docs_treino,
        num_buckets=args.num_buckets,
        agrupamento=args.agrupamento_buckets,
        organizacao=args.organizacao,
        seed=args.seed,
        prefixo="bucket",
    )
    buckets_val = (
        construir_buckets(
            docs=docs_val,
            num_buckets=max(1, min(2, args.num_buckets)),
            agrupamento="estratificados",
            organizacao="stratified_batching",
            seed=args.seed + 7919,
            prefixo="bucket_val",
        )
        if docs_val
        else []
    )

    salvar_indices = not args.sem_indices_virtuais

    def _processar_split(
        lista_buckets: list[tuple[str, list[dict[str, Any]], dict[str, Any]]],
        subpasta_nome: str,
    ) -> list[dict[str, Any]]:
        subpasta = pasta_saida / subpasta_nome
        subpasta.mkdir(parents=True, exist_ok=True)
        pasta_idx = pasta_saida / "indices" / subpasta_nome
        metas: list[dict[str, Any]] = []

        for nome_bkt, docs_bkt, resumo_bkt in lista_buckets:
            if salvar_indices:
                gravar_jsonl_atomico(pasta_idx / f"{nome_bkt}.jsonl", docs_bkt)

            stats_mat: dict[str, Any] = {}
            iterador = iter_janelas_tapt_doc(
                docs_bucket=docs_bkt,
                origem_jsons=origem_jsons,
                tokenizer=tokenizer,
                especiais=especiais,
                max_length=args.max_length,
                min_palavras_corpo=args.min_palavras_corpo,
                estrategia_doc_longo=args.estrategia_doc_longo,
                proporcao_cabeca=args.proporcao_cabeca,
                max_janelas_doc_longo=args.max_janelas_doc_longo,
                min_tokens_miolo=args.min_tokens_miolo,
                stride=args.stride,
                tolerancia_spillover=args.tolerancia_spillover,
                min_spillover_tokens=args.min_spillover_tokens,
                stats_out=stats_mat,
            )
            info_bin = gravar_bucket_stream(
                iterador_pacotes=iterador,
                pasta_buckets=subpasta,
                nome_bucket=nome_bkt,
                max_length=args.max_length,
                pad_token_id=int(especiais["pad_id"]),
                vocab_size=int(especiais["vocab_size"]),
                formato=args.formato,
                dtype_pref=args.dtype,
            )
            meta_bkt = {
                **resumo_bkt,
                **info_bin,
                "arquitetura": CONFIG_TAPT_BERT_MLM.nome,
                "fase": "tapt_classificacao_corpo",
                "wwm_compativel": True,
                "dynamic_masking_obrigatorio": True,
                "docs_lidos": stats_mat["docs_lidos"],
                "docs_faltantes": stats_mat["docs_faltantes"],
                "docs_sem_corpo": stats_mat["docs_sem_corpo"],
                "docs_longos_fatiados": stats_mat["docs_longos_fatiados"],
                "caudas_descartadas_por_spillover": stats_mat["caudas_descartadas_por_spillover"],
                "janelas_multidoc": stats_mat["janelas_multidoc"],
            }
            gravar_json_atomico(subpasta / f"{nome_bkt}.meta.json", meta_bkt)
            metas.append(meta_bkt)
            print(
                f"[tapt:{subpasta_nome}] {nome_bkt} | docs={meta_bkt['docs_lidos']:,} "
                f"| janelas={meta_bkt['n_janelas']:,} | longos={meta_bkt['docs_longos_fatiados']:,} "
                f"| preench={meta_bkt['taxa_preenchimento_media']:.2%}"
            )
        return metas

    metas_treino = _processar_split(buckets_treino, "buckets_treino")
    metas_val = _processar_split(buckets_val, "buckets_validacao")

    round_trip = validar_round_trip_memmap(
        pasta_buckets=pasta_saida / "buckets_treino",
        meta_buckets=metas_treino,
        tokenizer=tokenizer,
        n_amostras=5,
        seed=args.seed,
    )
    total_janelas_treino = sum(m["n_janelas"] for m in metas_treino)
    total_janelas_val = sum(m["n_janelas"] for m in metas_val)
    total_docs_lidos = sum(m["docs_lidos"] for m in metas_treino) + sum(m["docs_lidos"] for m in metas_val)
    total_tokens_uteis = sum(m.get("tokens_uteis_totais", 0) for m in metas_treino)
    preench_global_treino = (
        total_tokens_uteis / max(1, total_janelas_treino * args.max_length)
        if total_janelas_treino > 0
        else 0.0
    )
    integridade_global = all(m["integridade_bytes_ok"] for m in metas_treino + metas_val)

    manifesto = {
        "criado_em": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "arquitetura": CONFIG_TAPT_BERT_MLM.nome,
        "eh_mlm": True,
        "wwm_compativel": True,
        "dynamic_masking_obrigatorio": True,
        "modo_sonda": eh_sonda,
        "seed": args.seed,
        "tokenizador": {
            "referencia": str(args.tokenizador),
            "vocab_size": especiais["vocab_size"],
            "pad_token_id": especiais["pad_id"],
            "cls_token_id": especiais["cls_id"],
            "sep_token_id": especiais["sep_id"],
            "dtype_binario": resolver_dtype_binario(int(especiais["vocab_size"]), args.dtype).name,
        },
        "entradas": {
            "profiling_origem": str(profiling_path),
            "profiling_tapt": str(pasta_mistura / "profiling_tapt.jsonl"),
            "profiling_tapt_sha256": sha256_arquivo(pasta_mistura / "profiling_tapt.jsonl"),
            "origem_jsons": str(origem_jsons),
            "mapa_md5": str(mapa_md5) if mapa_md5 else None,
            "labels_json": str(args.labels_json) if args.labels_json else None,
        },
        "receita_tapt": {
            "secao_entrada": "secoes.corpo",
            "packing": "doc_sentences",
            "limit": args.limit,
            "estrategia_tapt": args.estrategia_tapt,
            "estrategia_doc_longo": args.estrategia_doc_longo,
            "proporcao_cabeca": args.proporcao_cabeca,
            "max_janelas_doc_longo": args.max_janelas_doc_longo,
            "min_tokens_miolo": args.min_tokens_miolo,
            "max_length": args.max_length,
            "stride": args.stride,
            "num_buckets": args.num_buckets,
            "organizacao": args.organizacao,
            "agrupamento_buckets": args.agrupamento_buckets,
            "val_ratio": args.val_ratio,
        },
        "relatorio_mistura": relatorio_mistura,
        "validacao_portoes": {
            "zero_leakage_processos_ok": vazamento_processos == 0,
            "zero_leakage_arquivos_ok": vazamento_arquivos == 0,
            "zero_leakage_md5_ok": vazamento_md5 == 0,
            "md5_em_comum": vazamento_md5,
            "val_removidos_por_md5": val_removidos_md5,
            "split_por_processo": info_split,
            "processos_treino": len(proc_treino),
            "processos_validacao": len(proc_val),
            "integridade_bytes_ok": integridade_global,
            "docs_lidos_total": total_docs_lidos,
            "total_janelas_treino": total_janelas_treino,
            "total_janelas_validacao": total_janelas_val,
            "janelas_multidoc_total": sum(m["janelas_multidoc"] for m in metas_treino + metas_val),
            "taxa_preenchimento_media_treino": round(preench_global_treino, 4),
            "spans_round_trip_ok": all(a.get("spans_ok") is not False for a in round_trip),
            "amostras_round_trip": round_trip,
        },
        "contrato_tapt_classificacao": {
            "objetivo": "MLM + Whole Word Masking (sem NSP)",
            "mlm_probability_recomendada": 0.15,
            "wwm": True,
            "empacotamento": "doc_sentences",
            "secao_entrada": "secoes.corpo",
            "estrategia_doc_longo": args.estrategia_doc_longo,
            "lr_recomendada": 1e-5,
            "epocas_recomendadas": "1-2",
        },
        "buckets_treino": metas_treino,
        "buckets_validacao": metas_val,
        "tempo_total_segundos": round(time.time() - t0, 2),
    }

    caminho_manifesto = pasta_saida / "receita_manifesto.json"
    gravar_json_atomico(caminho_manifesto, manifesto)
    print(
        f"[tapt_bert_mlm] concluido em {manifesto['tempo_total_segundos']}s | "
        f"janelas_treino={total_janelas_treino:,} | janelas_val={total_janelas_val:,} | "
        f"preenchimento={preench_global_treino:.2%} | manifesto={caminho_manifesto}"
    )
    if not integridade_global:
        raise SystemExit(f"Integridade de bytes falhou: {caminho_manifesto}")
    return manifesto


def construir_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Gera buckets binários/Arrow TAPT MLM (doc_sentences, secoes.corpo) "
            "para adaptação pré-classificação do STJ IRIS."
        )
    )
    parser.add_argument("--massa", default="250000", help="Ex: 250000, 200000 ou dapt_mlm_250000.")
    parser.add_argument("--profiling", type=Path, default=None, help="Sobrepõe --massa com caminho direto.")
    parser.add_argument("--origem", type=Path, default=None, help="Padrão: $TCC_ACERVO/json_deduplicado")
    parser.add_argument(
        "--deposito",
        type=Path,
        default=None,
        help="Massa de m2_dataset/dataset_creator. Padrão: $TCC_DEPOSITO/m2_dataset/dataset_creator.",
    )
    parser.add_argument("--tokenizador", default=None, help="Padrão: $TCC_DEPOSITO/m2_vocabulario/tokenizer/vocab_stjiris")
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--saida", type=Path, default=None, help="Padrão: $TCC_DEPOSITO/m4_tapt/tapt_classificacao")
    parser.add_argument("--limit", type=int, default=50_000, help="Orçamento TAPT (0 = todos).")

    # Parâmetros do misturador TAPT
    parser.add_argument("--estrategia-tapt", choices=ESTRATEGIAS_TAPT, default="long_tail_equilibrada")
    parser.add_argument("--alpha", type=float, default=None)
    parser.add_argument("--max-docs-por-md5", type=int, default=10)
    parser.add_argument("--limiar-tokens-longo", type=int, default=512)
    parser.add_argument("--limiar-classe-rara", type=int, default=500)
    parser.add_argument("--fracao-longos", type=float, default=0.50)
    parser.add_argument("--peso-long-tail", type=float, default=0.40)
    parser.add_argument("--peso-longos", type=float, default=0.30)
    parser.add_argument("--peso-proporcional", type=float, default=0.30)
    parser.add_argument("--min-palavras-corpo", type=int, default=10)
    parser.add_argument("--mapa-md5", type=Path, default=None)
    parser.add_argument("--sem-auto-mapa-md5", action="store_true")
    parser.add_argument("--labels-json", type=Path, default=None)
    parser.add_argument(
        "--campo-classe",
        choices=("auto", "tipo_agrupado", "tipo_bruto", "label_llm"),
        default="auto",
    )
    parser.add_argument("--excluir-processos", type=Path, default=None)
    parser.add_argument("--excluir-arquivos", type=Path, default=None)

    # Parâmetros específicos de doc_sentences / documentos longos / buckets
    parser.add_argument("--estrategia-doc-longo", choices=ESTRATEGIAS_DOC_LONGO, default="cabeca_cauda")
    parser.add_argument("--proporcao-cabeca", type=float, default=0.50)
    parser.add_argument("--max-janelas-doc-longo", type=int, default=2)
    parser.add_argument("--min-tokens-miolo", type=int, default=128)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--stride", type=int, default=64)
    parser.add_argument("--tolerancia-spillover", type=float, default=0.03)
    parser.add_argument("--min-spillover-tokens", type=int, default=32)
    parser.add_argument("--num-buckets", type=int, default=4)
    parser.add_argument("--organizacao", choices=MODOS_ORGANIZACAO, default="mista_adaptativa")
    parser.add_argument("--agrupamento-buckets", choices=MODOS_AGRUPAMENTO, default="estratificados")
    parser.add_argument("--val-ratio", type=float, default=0.05)
    parser.add_argument("--permitir-md5-em-ambos-splits", action="store_true")
    parser.add_argument("--formato", choices=("bin", "arrow", "ambos"), default="bin")
    parser.add_argument("--dtype", choices=("auto", "uint16", "int32"), default="auto")
    parser.add_argument("--sem-indices-virtuais", action="store_true")
    parser.add_argument("--apenas-misturar", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--confirmar", action="store_true")
    return parser


def main() -> int:
    args = construir_parser().parse_args()
    executar_dataset_creator_tapt(args=args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
