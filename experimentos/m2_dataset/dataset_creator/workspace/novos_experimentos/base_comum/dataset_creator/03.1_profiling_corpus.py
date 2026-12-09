#!/usr/bin/env python3
"""Agregador em streaming do profiling_corpus.jsonl (1M+ linhas ou pós-deduplicado).

Gera 3 arquivos analíticos independentes (Geral + Por Classe) com escrita atômica:
  1. bert_profiling.json          (janela 512, fatores.mlm, tokens_estimados_mlm)
  2. qwen_causal1_profiling.json  (janela 8192, fatores.causal1, tokens_estimados_clm)
  3. qwen_causal2_profiling.json  (janela 16384, fatores.causal2, tokens_estimados_clm)

Além das métricas originais (IEOT, DIUJ, matriz tier x densidade), calcula:
  - Diagnóstico de spillover (< 3% da janela ou < 16 tokens na última janela);
  - Projeção de ganho de packing (`doc_sentences` vs `full_sentences` / Krell Best-Fit);
  - Distribuição de Curriculum Learning (`facil`, `intermediario`, `dificil`, Guiraud médio);
  - Histograma de buckets de comprimento por arquitetura (pronto para receitas e batching);
  - Participação real de tokens (`share_tokens_corpus`) frente a documentos e janelas.

Retrocompatível com `profiling_corpus.jsonl` da versão 1.0 (BC-16) e da versão 2.0.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from collections import defaultdict
from pathlib import Path
from typing import Any

TAM_JAN_BERT = 512
TAM_J_CONTEXTO1 = 8192
TAM_J_CONTEXTO2 = 16384

FAIXAS_PREENCHIMENTO = ("0.00_0.25", "0.25_0.50", "0.50_0.75", "0.75_1.00")
FAIXAS_DENSIDADE = ("altissimo", "alto", "medio", "baixo")
FAIXAS_CURRICULUM = ("facil", "intermediario", "dificil")
TIERS_FATOR = ("1", "2", "3", "4")


def gravar_json_atomico(caminho: Path, payload: Any, indent: int = 2) -> None:
    caminho.parent.mkdir(parents=True, exist_ok=True)
    tmp = caminho.with_name(f".{caminho.name}.{os.getpid()}.tmp")
    try:
        with tmp.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=indent, ensure_ascii=False)
            handle.write("\n")
        os.replace(tmp, caminho)
    except Exception:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
        raise


def classificar_faixa_preenchimento(valor: float) -> str:
    if valor < 0.25:
        return "0.00_0.25"
    if valor < 0.50:
        return "0.25_0.50"
    if valor < 0.75:
        return "0.50_0.75"
    return "0.75_1.00"


def _bucket_padrao(tokens: float, passo: int) -> str:
    if tokens <= 0:
        return f"{0:05d}_{passo:05d}"
    idx = int(math.floor(tokens / passo))
    return f"{idx * passo:05d}_{(idx + 1) * passo:05d}"


def criar_bloco_acumulador() -> dict[str, Any]:
    return {
        "n_documentos": 0,
        "total_janelas": 0,
        "soma_tokens_estimados": 0.0,
        "soma_palavras_totais": 0,
        "soma_palavras_gt3": 0.0,
        "soma_unicas_gt3": 0.0,
        "soma_preenchimento": 0.0,
        "soma_preenchimento_ultima": 0.0,
        "docs_spillover_menor_3pct": 0,
        "soma_temp_documento": 0.0,
        "soma_info_ponderada": 0.0,  # unicas_gt3 * temperatura_documento
        "soma_guiraud_doc": 0.0,
        "soma_score_dificuldade": 0.0,
        "n_com_curriculum": 0,
        "n_elegiveis_so_corpo": 0,
        "temperatura_classe_ref": None,
        "fatores_tier": {t: 0 for t in TIERS_FATOR},
        "faixas_preenchimento": {f: 0 for f in FAIXAS_PREENCHIMENTO},
        "classes_densidade": {d: 0 for d in FAIXAS_DENSIDADE},
        "faixas_curriculum": {c: 0 for c in FAIXAS_CURRICULUM},
        "tier_por_densidade": {
            t: {d: 0 for d in FAIXAS_DENSIDADE} for t in TIERS_FATOR
        },
        "buckets_comprimento": defaultdict(lambda: [0, 0.0]),  # [count, soma_tokens]
    }


def atualizar_bloco(
    bloco: dict[str, Any],
    n_janelas: int,
    preenchimento: float,
    preenchimento_ultima: float,
    spillover_menor_3pct: bool,
    tier: int,
    tokens_est: float,
    palavras_tot: int,
    palavras_gt3: float,
    unicas_gt3: float,
    temp_doc: float,
    temp_classe: float | None,
    classe_dens: str,
    bucket_chave: str,
    guiraud_doc: float | None = None,
    score_dificuldade: float | None = None,
    faixa_curriculum: str | None = None,
    elegivel_so_corpo: bool | None = None,
) -> None:
    bloco["n_documentos"] += 1
    bloco["total_janelas"] += n_janelas
    bloco["soma_tokens_estimados"] += tokens_est
    bloco["soma_palavras_totais"] += palavras_tot
    bloco["soma_palavras_gt3"] += palavras_gt3
    bloco["soma_unicas_gt3"] += unicas_gt3
    bloco["soma_preenchimento"] += preenchimento
    bloco["soma_preenchimento_ultima"] += preenchimento_ultima
    if spillover_menor_3pct:
        bloco["docs_spillover_menor_3pct"] += 1
    bloco["soma_temp_documento"] += temp_doc
    bloco["soma_info_ponderada"] += unicas_gt3 * temp_doc

    if guiraud_doc is not None:
        bloco["soma_guiraud_doc"] += guiraud_doc
    if score_dificuldade is not None:
        bloco["soma_score_dificuldade"] += score_dificuldade
        bloco["n_com_curriculum"] += 1
    if faixa_curriculum in bloco["faixas_curriculum"]:
        bloco["faixas_curriculum"][faixa_curriculum] += 1
    if elegivel_so_corpo:
        bloco["n_elegiveis_so_corpo"] += 1

    if temp_classe is not None and bloco["temperatura_classe_ref"] is None:
        bloco["temperatura_classe_ref"] = temp_classe

    chave_tier = str(tier) if str(tier) in bloco["fatores_tier"] else "1"
    bloco["fatores_tier"][chave_tier] += 1

    faixa_p = classificar_faixa_preenchimento(preenchimento)
    bloco["faixas_preenchimento"][faixa_p] += 1

    if classe_dens in bloco["classes_densidade"]:
        bloco["classes_densidade"][classe_dens] += 1
        bloco["tier_por_densidade"][chave_tier][classe_dens] += 1

    b = bloco["buckets_comprimento"][bucket_chave]
    b[0] += 1
    b[1] += tokens_est


def consolidar_metricas(
    bloco: dict[str, Any],
    tam_janela: int,
    total_docs_global: int,
    total_janelas_global: int,
    total_tokens_global: float,
) -> dict[str, Any]:
    n_docs = max(1, bloco["n_documentos"])
    n_jan = max(1, bloco["total_janelas"])
    capacidade_bruta_tokens = n_jan * tam_janela

    # 1. Ocupação sem packing (doc-sentences)
    ieot = min(1.0, bloco["soma_tokens_estimados"] / max(1.0, capacidade_bruta_tokens))
    taxa_desperdicio_pad = max(0.0, 1.0 - ieot)
    fator_expansao_janelas = bloco["total_janelas"] / n_docs

    # 2. Projeção com packing contínuo (full-sentences / Krell Best-Fit, +1 separador/doc)
    tokens_com_sep = bloco["soma_tokens_estimados"] + bloco["n_documentos"]
    janelas_full_est = max(1, math.ceil(tokens_com_sep / max(1, tam_janela)))
    economia_packing_pct = max(0.0, (1.0 - (janelas_full_est / n_jan)) * 100.0)
    ieot_com_packing = min(1.0, tokens_com_sep / (janelas_full_est * tam_janela))

    # 3. Densidade de informação (DIUJ e Guiraud)
    diuj = bloco["soma_info_ponderada"] / n_jan
    densidade_lexical_media = bloco["soma_unicas_gt3"] / max(1.0, bloco["soma_palavras_gt3"])
    bits_informacao_shannon_aprox = (
        bloco["soma_unicas_gt3"] * densidade_lexical_media
    ) / n_jan

    dist_tiers = {
        k: {"contagem": v, "proporcao": round(v / n_docs, 6)}
        for k, v in bloco["fatores_tier"].items()
    }
    dist_faixas = {
        k: {"contagem": v, "proporcao": round(v / n_docs, 6)}
        for k, v in bloco["faixas_preenchimento"].items()
    }
    dist_densidade = {
        k: {"contagem": v, "proporcao": round(v / n_docs, 6)}
        for k, v in bloco["classes_densidade"].items()
    }
    dist_curriculum = {
        k: {"contagem": v, "proporcao": round(v / n_docs, 6)}
        for k, v in bloco["faixas_curriculum"].items()
    }
    dist_buckets = {
        chave: {
            "contagem": dados[0],
            "proporcao_docs": round(dados[0] / n_docs, 6),
            "tokens_estimados": round(dados[1], 1),
        }
        for chave, dados in sorted(bloco["buckets_comprimento"].items())
    }

    n_curr = bloco["n_com_curriculum"]
    resultado: dict[str, Any] = {
        "volume": {
            "n_documentos": bloco["n_documentos"],
            "share_documentos_corpus": round(bloco["n_documentos"] / max(1, total_docs_global), 6),
            "total_janelas_geradas": bloco["total_janelas"],
            "share_janelas_corpus": round(bloco["total_janelas"] / max(1, total_janelas_global), 6),
            "tokens_estimados_totais": round(bloco["soma_tokens_estimados"], 1),
            "share_tokens_corpus": round(
                bloco["soma_tokens_estimados"] / max(1.0, total_tokens_global), 6
            ),
            "palavras_totais": bloco["soma_palavras_totais"],
            "palavras_gt3_totais": round(bloco["soma_palavras_gt3"], 1),
            "n_elegiveis_so_corpo": bloco["n_elegiveis_so_corpo"],
        },
        "metrica_ocupacao_janelas": {
            "ieot_eficiencia_tensorial": round(ieot, 4),
            "taxa_desperdicio_padding": round(taxa_desperdicio_pad, 4),
            "preenchimento_medio_simples": round(bloco["soma_preenchimento"] / n_docs, 4),
            "preenchimento_ultima_janela_medio": round(bloco["soma_preenchimento_ultima"] / n_docs, 4),
            "fator_multiplicacao_janelas_por_doc": round(fator_expansao_janelas, 4),
            "tokens_uteis_por_janela": round(bloco["soma_tokens_estimados"] / n_jan, 2),
        },
        "metrica_packing_e_spillover": {
            "janelas_doc_sentences": bloco["total_janelas"],
            "janelas_full_sentences_estimadas": janelas_full_est,
            "economia_janelas_packing_pct": round(economia_packing_pct, 2),
            "ieot_projetado_com_packing": round(ieot_com_packing, 4),
            "docs_com_spillover_menor_3pct": bloco["docs_spillover_menor_3pct"],
            "proporcao_spillover_menor_3pct": round(bloco["docs_spillover_menor_3pct"] / n_docs, 6),
        },
        "metrica_densidade_informacao": {
            "diuj_densidade_info_util_por_janela": round(diuj, 4),
            "indice_vocabulario_ativo_por_janela": round(bits_informacao_shannon_aprox, 4),
            "densidade_lexical_gt3_media": round(densidade_lexical_media, 4),
            "temperatura_documento_media": round(bloco["soma_temp_documento"] / n_docs, 4),
            "guiraud_doc_medio": round(bloco["soma_guiraud_doc"] / n_docs, 4),
            "unicas_gt3_por_documento": round(bloco["soma_unicas_gt3"] / n_docs, 2),
        },
        "metrica_curriculum": {
            "score_dificuldade_medio": round(bloco["soma_score_dificuldade"] / n_curr, 4)
            if n_curr > 0
            else None,
            "distribuicao_faixas": dist_curriculum,
        },
        "distribuicao_fatores_janela": dist_tiers,
        "distribuicao_faixas_preenchimento_quartis": dist_faixas,
        "distribuicao_classe_densidade": dist_densidade,
        "distribuicao_buckets_comprimento": dist_buckets,
        "matriz_tier_vs_densidade": bloco["tier_por_densidade"],
    }

    if bloco["temperatura_classe_ref"] is not None:
        resultado["temperatura_classe_sorteio"] = round(bloco["temperatura_classe_ref"], 8)
        resultado["razao_pressao_janelas_vs_docs"] = round(
            resultado["volume"]["share_janelas_corpus"]
            / max(1e-9, resultado["volume"]["share_documentos_corpus"]),
            4,
        )
        resultado["razao_pressao_tokens_vs_docs"] = round(
            resultado["volume"]["share_tokens_corpus"]
            / max(1e-9, resultado["volume"]["share_documentos_corpus"]),
            4,
        )

    return resultado


def gerar_perfis_arquitetura(
    caminho_jsonl: Path,
    pasta_saida: Path | None = None,
) -> dict[str, str]:
    """Lê o profiling_corpus.jsonl em streaming e grava os 3 arquivos de perfil atomicamente."""
    if not caminho_jsonl.is_file():
        raise FileNotFoundError(f"Arquivo não encontrado: {caminho_jsonl}")

    if pasta_saida is None:
        pasta_saida = caminho_jsonl.parent
    pasta_saida.mkdir(parents=True, exist_ok=True)

    perfis: dict[str, dict[str, Any]] = {
        "bert": {
            "modelo_alvo": "BERT-Large / Encoder Bidirecional (MLM)",
            "tam_janela": TAM_JAN_BERT,
            "passo_bucket": 128,
            "campo_fator": "mlm",
            "arquivo_saida": pasta_saida / "bert_profiling.json",
            "geral": criar_bloco_acumulador(),
            "classes": defaultdict(criar_bloco_acumulador),
        },
        "causal1": {
            "modelo_alvo": "Qwen / S5-nano Causal LM (Contexto 1 - 8k)",
            "tam_janela": TAM_J_CONTEXTO1,
            "passo_bucket": 512,
            "campo_fator": "causal1",
            "arquivo_saida": pasta_saida / "qwen_causal1_profiling.json",
            "geral": criar_bloco_acumulador(),
            "classes": defaultdict(criar_bloco_acumulador),
        },
        "causal2": {
            "modelo_alvo": "Qwen / S5-nano Causal LM (Contexto 2 - 16k)",
            "tam_janela": TAM_J_CONTEXTO2,
            "passo_bucket": 1024,
            "campo_fator": "causal2",
            "arquivo_saida": pasta_saida / "qwen_causal2_profiling.json",
            "geral": criar_bloco_acumulador(),
            "classes": defaultdict(criar_bloco_acumulador),
        },
    }

    linhas_invalidas = 0

    with caminho_jsonl.open("r", encoding="utf-8") as handle:
        for linha_bruta in handle:
            linha_bruta = linha_bruta.strip()
            if not linha_bruta:
                continue
            try:
                reg = json.loads(linha_bruta)
            except json.JSONDecodeError:
                linhas_invalidas += 1
                continue

            tipo = str(reg.get("tipo_documento", "__sem_cat"))
            temp_classe = float(reg.get("temperatura_classe", 0.0))
            temp_doc = float(reg.get("temperatura_documento", 0.0))
            classe_dens = str(reg.get("classe_densidade", "baixo"))
            palavras_gt3 = float(reg.get("palavras_gt3", 0.0))
            unicas_gt3 = float(reg.get("unicas_gt3", 0.0))
            tokens_fallback = float(reg.get("tokens_estimados", 0.0))
            tokens_mlm = float(reg.get("tokens_estimados_mlm", tokens_fallback))
            tokens_clm = float(reg.get("tokens_estimados_clm", tokens_fallback))
            palavras_tot = int(reg.get("palavras_totais", 0))
            fatores = reg.get("fatores") or {}

            guiraud_doc = reg.get("guiraud_doc")
            if guiraud_doc is None and palavras_gt3 > 0:
                guiraud_doc = unicas_gt3 / math.sqrt(palavras_gt3)
            score_dif = reg.get("score_dificuldade")
            faixa_curr = reg.get("faixa_curriculum")
            eleg_so_corpo = reg.get("elegivel_so_corpo")

            # 1. BERT (MLM - 512)
            n_jan_bert = int(reg.get("numero_janelas_deslizantes", 1))
            preench_bert = float(reg.get("preenchimento_janela_deslizante", 0.0))
            preench_ult_bert = float(reg.get("preenchimento_ultima_janela_mlm", preench_bert))
            spill_bert = bool(reg.get("spillover_mlm_menor_3pct", False))
            tier_mlm = int(fatores.get("mlm", 1))
            bucket_bert = str(reg.get("bucket_mlm_128") or _bucket_padrao(tokens_mlm, 128))
            for alvo_bloco, tc in (
                (perfis["bert"]["geral"], None),
                (perfis["bert"]["classes"][tipo], temp_classe),
            ):
                atualizar_bloco(
                    alvo_bloco,
                    n_jan_bert, preench_bert, preench_ult_bert, spill_bert, tier_mlm,
                    tokens_mlm, palavras_tot, palavras_gt3, unicas_gt3, temp_doc, tc,
                    classe_dens, bucket_bert, guiraud_doc, score_dif, faixa_curr, eleg_so_corpo,
                )

            # 2. Qwen Causal 1 (8192)
            n_jan_c1 = int(reg.get("numero_janelas_contexto1", 1))
            preench_c1 = float(reg.get("preenchimento_janelas_contexto1", 0.0))
            preench_ult_c1 = float(reg.get("preenchimento_ultima_janela_clm1", preench_c1))
            spill_c1 = bool(reg.get("spillover_clm1_menor_3pct", False))
            tier_c1 = int(fatores.get("causal1", 1))
            bucket_c1 = str(reg.get("bucket_clm1_512") or _bucket_padrao(tokens_clm, 512))
            for alvo_bloco, tc in (
                (perfis["causal1"]["geral"], None),
                (perfis["causal1"]["classes"][tipo], temp_classe),
            ):
                atualizar_bloco(
                    alvo_bloco,
                    n_jan_c1, preench_c1, preench_ult_c1, spill_c1, tier_c1,
                    tokens_clm, palavras_tot, palavras_gt3, unicas_gt3, temp_doc, tc,
                    classe_dens, bucket_c1, guiraud_doc, score_dif, faixa_curr, eleg_so_corpo,
                )

            # 3. Qwen Causal 2 (16384)
            n_jan_c2 = int(reg.get("numero_janelas_contexto2", 1))
            preench_c2 = float(reg.get("preenchimento_janelas_contexto2", 0.0))
            preench_ult_c2 = float(reg.get("preenchimento_ultima_janela_clm2", preench_c2))
            spill_c2 = bool(reg.get("spillover_clm2_menor_3pct", False))
            tier_c2 = int(fatores.get("causal2", 1))
            bucket_c2 = str(reg.get("bucket_clm2_1024") or _bucket_padrao(tokens_clm, 1024))
            for alvo_bloco, tc in (
                (perfis["causal2"]["geral"], None),
                (perfis["causal2"]["classes"][tipo], temp_classe),
            ):
                atualizar_bloco(
                    alvo_bloco,
                    n_jan_c2, preench_c2, preench_ult_c2, spill_c2, tier_c2,
                    tokens_clm, palavras_tot, palavras_gt3, unicas_gt3, temp_doc, tc,
                    classe_dens, bucket_c2, guiraud_doc, score_dif, faixa_curr, eleg_so_corpo,
                )

    arquivos_gerados: dict[str, str] = {}

    for chave, config in perfis.items():
        tam_jan = config["tam_janela"]
        bloco_geral = config["geral"]
        total_docs = bloco_geral["n_documentos"]
        total_janelas = bloco_geral["total_janelas"]
        total_tokens = bloco_geral["soma_tokens_estimados"]

        geral_consolidado = consolidar_metricas(
            bloco_geral, tam_jan, total_docs, total_janelas, total_tokens
        )

        classes_ordenadas = sorted(
            config["classes"].items(),
            key=lambda item: (
                item[1]["temperatura_classe_ref"] or 0.0,
                item[1]["n_documentos"],
            ),
            reverse=True,
        )

        classes_consolidadas = {
            tipo: consolidar_metricas(
                bloco_classe, tam_jan, total_docs, total_janelas, total_tokens
            )
            for tipo, bloco_classe in classes_ordenadas
        }

        payload_final = {
            "schema_versao": "2.0",
            "arquitetura": config["modelo_alvo"],
            "tamanho_janela_tokens": tam_jan,
            "passo_bucket_tokens": config["passo_bucket"],
            "origem_jsonl": str(caminho_jsonl),
            "linhas_invalidas_ignoradas": linhas_invalidas,
            "n_classes_detectadas": len(classes_consolidadas),
            "legenda_fatores_tier": {
                "1": "Janela única sub-ocupada (preenchimento < 0.50) - alto padding / exige packing",
                "2": "Janela única densa (preenchimento >= 0.50) - ocupação ideal",
                "3": "Multi-janela moderada (2 a 5 janelas)",
                "4": "Estouro massivo (> 5 janelas) - exige corte seletivo ou long-context annealing",
            },
            "geral": geral_consolidado,
            "classes": classes_consolidadas,
        }

        caminho_out = config["arquivo_saida"]
        gravar_json_atomico(caminho_out, payload_final, indent=2)
        arquivos_gerados[chave] = str(caminho_out)

    return arquivos_gerados


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Gera bert_profiling.json, qwen_causal1_profiling.json e qwen_causal2_profiling.json"
    )
    parser.add_argument(
        "--entrada",
        type=Path,
        required=True,
        help="Caminho para o arquivo profiling_corpus.jsonl",
    )
    parser.add_argument(
        "--saida",
        type=Path,
        default=None,
        help="Pasta onde os 3 JSONs serão salvos (padrão: mesma pasta da entrada)",
    )
    args = parser.parse_args()
    gerados = gerar_perfis_arquitetura(args.entrada, args.saida)
    print(json.dumps(gerados, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
