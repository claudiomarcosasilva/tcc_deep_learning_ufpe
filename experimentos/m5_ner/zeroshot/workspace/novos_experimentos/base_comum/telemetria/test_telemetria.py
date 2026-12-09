#!/usr/bin/env python3
"""Contratos da telemetria. Não lê acervo nem grava no depósito."""

from __future__ import annotations

import json
import os
import math
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path

from .avaliacao import (
    auc_roc,
    avaliar_sequencias,
    brier,
    bloco_sem_sequencia,
    ece,
    entidades,
    metricas_estritas,
    metricas_parciais,
    transicoes_invalidas,
)
from .benchmark import medir_latencia, percentil
from .dataset import hash_e_splits, perfil_dataset
from .erros import RelatorioInvalido
from .manifesto import (
    ManifestoExperimento,
    destino_permitido,
    etapa_cpt,
    etapa_finetune,
    etapa_finetune_ausente,
    validar_relatorio,
)


def _one_hot(tag: str, rotulos: list[str]) -> list[float]:
    distribuicao = [0.0] * len(rotulos)
    distribuicao[rotulos.index(tag)] = 1.0
    return distribuicao


def _hardware() -> dict:
    return {
        "hostname": "teste",
        "os": "Linux-test",
        "python_version": "3.14.4",
        "frameworks": {
            "pytorch": "ausente",
            "transformers": "ausente",
            "cuda": "ausente",
            "cudnn": "ausente",
        },
        "cpu": {"model": "cpu-teste", "physical_cores": 2, "logical_threads": 4},
        "ram": {"total_gb": 16.0, "speed_mts": None},
        "gpu": {
            "device_name": "cpu",
            "vram_total_mb": 0.0,
            "compute_capability": "indisponivel",
            "gpu_count": 0,
            "precision_mode": "bf16",
            "attention_backend": "eager",
        },
    }


class TesteEntidades(unittest.TestCase):
    def test_bio_classico(self):
        self.assertEqual(
            entidades(["B-PER", "I-PER", "O", "B-LOC"]),
            [("PER", 0, 1), ("LOC", 3, 3)],
        )

    def test_bioes_fecha_no_e_e_no_s(self):
        self.assertEqual(entidades(["B-PER", "I-PER", "E-PER"]), [("PER", 0, 2)])
        self.assertEqual(entidades(["S-LOC"]), [("LOC", 0, 0)])

    def test_i_inicial_ainda_e_entidade_do_seqeval(self):
        self.assertEqual(entidades(["I-PER"]), [("PER", 0, 0)])

    def test_gramatica(self):
        self.assertEqual(transicoes_invalidas(["B-PER", "I-PER", "E-PER"], "BIOES"), 0)
        self.assertEqual(transicoes_invalidas(["I-PER"], "BIOES"), 1)
        self.assertEqual(transicoes_invalidas(["B-PER", "O"], "BIOES"), 1)
        self.assertEqual(transicoes_invalidas(["B-PER"], "BIOES"), 1)
        self.assertEqual(transicoes_invalidas(["B-PER", "I-ORG", "E-PER"], "BIOES"), 2)
        self.assertEqual(transicoes_invalidas(["B-PER", "I-PER", "O"], "BIO"), 0)
        self.assertEqual(transicoes_invalidas(["I-PER"], "BIO"), 1)
        self.assertEqual(transicoes_invalidas(["E-PER"], "BIO"), 1)


class TesteMetricas(unittest.TestCase):
    def test_micro_macro_e_weighted(self):
        documentos = [
            ([("A", 0, 1)], [("A", 0, 1)]),
            ([("A", 0, 0)], [("A", 0, 0)]),
            ([("B", 0, 0)], []),
        ]
        estritas, por_tipo = metricas_estritas(documentos)
        self.assertAlmostEqual(estritas["micro_precision"], 1.0)
        self.assertAlmostEqual(estritas["micro_recall"], 2.0 / 3.0)
        self.assertAlmostEqual(estritas["micro_f1"], 0.8)
        self.assertAlmostEqual(estritas["macro_f1"], 0.5)
        self.assertAlmostEqual(estritas["weighted_f1"], 2.0 / 3.0)
        self.assertEqual(por_tipo["A"]["support"], 2)
        self.assertEqual(por_tipo["B"]["support"], 1)

    def test_parcial_isola_a_fronteira(self):
        ouro = [("PER", 0, 1)]
        predito = [("PER", 0, 0)]
        parcial, tipo, fronteira = metricas_parciais([(ouro, predito)])
        self.assertAlmostEqual(parcial, 2.0 / 3.0)
        self.assertAlmostEqual(tipo, 1.0)
        self.assertAlmostEqual(fronteira["PER"], 1.0)
        estritas, _ = metricas_estritas([(ouro, predito)])
        self.assertEqual(estritas["micro_f1"], 0.0)

    def test_omissao_nao_e_erro_de_fronteira(self):
        _, _, fronteira = metricas_parciais([([("PER", 0, 1)], [])])
        self.assertEqual(fronteira["PER"], 0.0)

    def test_auc_ece_e_brier(self):
        self.assertEqual(auc_roc([0.9, 0.1], [1, 0]), 1.0)
        self.assertEqual(auc_roc([0.2, 0.8], [1, 0]), 0.0)
        self.assertEqual(auc_roc([0.6, 0.6], [1, 0]), 0.5)
        self.assertIsNone(auc_roc([0.9, 0.1], [1, 1]))
        self.assertEqual(ece([1.0, 1.0, 1.0, 1.0], [1, 1, 1, 1]), 0.0)
        self.assertEqual(ece([1.0, 1.0, 1.0, 1.0], [0, 0, 0, 0]), 1.0)
        self.assertEqual(brier([[0.0, 1.0], [1.0, 0.0]], [1, 0]), 0.0)
        self.assertEqual(brier([[1.0, 0.0]], [1]), 2.0)

    def test_i_ilegal_casa_no_seqeval_e_conta_na_gramatica(self):
        rotulos = ["O", "B-PER", "I-PER"]
        bloco = avaliar_sequencias(
            [["B-PER", "O"]],
            [["I-PER", "O"]],
            [[_one_hot("B-PER", rotulos), _one_hot("O", rotulos)]],
            rotulos,
            esquema="BIO",
            oov_unk_token_rate_test=0.0,
        )
        self.assertEqual(bloco["global_sequence_metrics_strict_seqeval"]["micro_f1"], 1.0)
        self.assertEqual(bloco["error_analysis_diagnostics"]["invalid_bioes_transitions_count"], 1)

    def test_fronteira_calibracao_e_matriz(self):
        rotulos = ["O", "B-PER", "I-PER"]
        ouro = ["B-PER", "I-PER", "O", "O"]
        predito = ["B-PER", "O", "O", "O"]
        bloco = avaliar_sequencias(
            [ouro],
            [predito],
            [[_one_hot(tag, rotulos) for tag in predito]],
            rotulos,
            esquema="BIO",
            oov_unk_token_rate_test=0.0,
        )
        self.assertEqual(bloco["global_sequence_metrics_strict_seqeval"]["micro_f1"], 0.0)
        self.assertAlmostEqual(
            bloco["global_sequence_metrics_relaxed_partial"]["partial_match_f1"],
            2.0 / 3.0,
        )
        self.assertEqual(
            bloco["global_sequence_metrics_relaxed_partial"]["type_match_ignoring_boundaries_f1"],
            1.0,
        )
        self.assertAlmostEqual(bloco["calibration_and_ranking"]["expected_calibration_error_ece"], 0.25)
        self.assertAlmostEqual(bloco["calibration_and_ranking"]["brier_score"], 0.5)
        self.assertEqual(bloco["per_class_metrics"]["PER"]["support"], 1)
        self.assertEqual(bloco["per_class_metrics"]["PER"]["boundary_error_rate"], 1.0)
        self.assertEqual(bloco["confusion_matrix"]["labels"], ["O", "PER"])
        self.assertEqual(bloco["confusion_matrix"]["raw_counts"], [[2, 0], [1, 1]])
        self.assertIsNone(bloco["error_analysis_diagnostics"]["errors_by_sequence_length_bucket"]["129_256_tokens_f1"])
        curva = bloco["curve_coordinates_downsampled"]
        self.assertEqual(len(curva["roc_curve_macro"]["fpr"]), 100)
        self.assertEqual(curva["roc_curve_macro"]["fpr"][0], 0.0)
        self.assertEqual(curva["roc_curve_macro"]["fpr"][-1], 1.0)
        self.assertEqual(curva["pr_curve_macro"]["recall"][-1], 1.0)

    def test_faixas_de_comprimento(self):
        rotulos = ["O", "B-PER", "I-PER"]
        curta_ouro = ["B-PER", "I-PER", "O", "O"]
        curta_pred = ["B-PER", "O", "O", "O"]
        media = ["B-PER"] + ["O"] * 199
        longa = ["B-PER"] + ["O"] * 399
        ouro = [curta_ouro, media, longa]
        predito = [curta_pred, media, longa]
        probs = [[_one_hot(tag, rotulos) for tag in tags] for tags in predito]
        bloco = avaliar_sequencias(
            ouro,
            predito,
            probs,
            rotulos,
            esquema="BIO",
            oov_unk_token_rate_test=0.0,
        )
        faixas = bloco["error_analysis_diagnostics"]["errors_by_sequence_length_bucket"]
        self.assertEqual(faixas["0_128_tokens_f1"], 0.0)
        self.assertEqual(faixas["129_256_tokens_f1"], 1.0)
        self.assertEqual(faixas["257_512_tokens_f1"], 1.0)

    def test_sem_entidade_nao_inventa_curva(self):
        rotulos = ["O", "B-PER"]
        with self.assertRaises(RelatorioInvalido):
            avaliar_sequencias(
                [["O", "O"]],
                [["O", "O"]],
                [[_one_hot("O", rotulos), _one_hot("O", rotulos)]],
                rotulos,
                esquema="BIO",
                oov_unk_token_rate_test=0.0,
            )


class TesteDataset(unittest.TestCase):
    def test_hash_contagens_e_fertilidade(self):
        with tempfile.TemporaryDirectory() as pasta:
            raiz = Path(pasta)
            linha = json.dumps(
                {"texto": "joao silva advogado", "spans": [{"start": 0, "end": 10, "label": "PESSOA"}]},
                ensure_ascii=False,
            )
            arquivos = {}
            for nome in ("train", "validation", "test"):
                caminho = raiz / f"{nome}.jsonl"
                caminho.write_text(linha + "\n", encoding="utf-8")
                arquivos[nome] = caminho
            assinatura, splits = hash_e_splits(arquivos)
            self.assertTrue(assinatura.startswith("md5:"))
            self.assertEqual(splits["test"], {"documents": 1, "tokens": 3, "entities": 1})
            outra = dict(arquivos)
            (raiz / "test.jsonl").write_text(linha + "\n" + linha + "\n", encoding="utf-8")
            assinatura_nova, _ = hash_e_splits(outra)
            self.assertNotEqual(assinatura, assinatura_nova)
            perfil = perfil_dataset(
                arquivos,
                dataset_name="ner_janela",
                tagging_scheme="BIO",
                tokenizer_name_or_path="bert-base",
                vocab_size=29794,
                max_seq_length=512,
                sliding_window_stride=64,
                sampling_method="uniform",
                bucketing="dynamic_padding",
                deduplication="none",
                tokenizar=lambda texto: [pedaco for palavra in texto.split() for pedaco in (palavra, palavra)],
            )
            self.assertEqual(perfil["tokenizer"]["subword_fertility_avg"], 2.0)
            self.assertEqual(perfil["splits"]["test"]["documents"], 2)

    def test_tokens_sem_texto_entram_na_fertilidade(self):
        with tempfile.TemporaryDirectory() as pasta:
            raiz = Path(pasta)
            linha = json.dumps(
                {"tokens": ["joao", "silva"], "ner_tags": ["B-PESSOA", "E-PESSOA"]},
                ensure_ascii=False,
            )
            arquivos = {}
            for nome in ("train", "validation", "test"):
                caminho = raiz / f"{nome}.jsonl"
                caminho.write_text(linha + "\n", encoding="utf-8")
                arquivos[nome] = caminho
            perfil = perfil_dataset(
                arquivos,
                dataset_name="bioes_menor",
                tagging_scheme="BIOES",
                tokenizer_name_or_path="legal-bert",
                vocab_size=29794,
                max_seq_length=512,
                sliding_window_stride=64,
                sampling_method="recorte_bioes_menor",
                bucketing="sem_balde",
                deduplication="nenhuma",
                tokenizar=lambda texto: texto.split(),
            )
            self.assertEqual(perfil["splits"]["test"]["tokens"], 2)
            self.assertEqual(perfil["splits"]["test"]["entities"], 1)
            self.assertEqual(perfil["tokenizer"]["subword_fertility_avg"], 1.0)


class TesteLatencia(unittest.TestCase):
    def test_percentil_e_batch_um(self):
        self.assertEqual(percentil([1, 2, 3, 4], 0.0), 1)
        self.assertEqual(percentil([1, 2, 3, 4], 0.5), 2.5)
        self.assertEqual(percentil([1, 2, 3, 4], 1.0), 4)
        chamadas = []
        medicao = medir_latencia(chamadas.append, [1, 2, 3, 4], aquecimento=1)
        self.assertEqual(chamadas, [1, 2, 3, 4])
        self.assertEqual(medicao["batch_size_eval"], 1)
        self.assertLessEqual(medicao["latency_p50_ms"], medicao["latency_p95_ms"])
        self.assertLessEqual(medicao["latency_p95_ms"], medicao["latency_p99_ms"])
        self.assertGreater(medicao["throughput_docs_per_sec"], 0.0)


class TesteRelatorio(unittest.TestCase):
    def _manifesto(self, avaliacao: dict, *, fino: dict) -> ManifestoExperimento:
        manifesto = ManifestoExperimento.abrir(
            experiment_id="exp_014_bert_bio",
            experiment_group="ablation_cpt_vs_tag_scheme",
            random_seed=42,
            notes="Fronteira BIO contra BIOES, mesma semente e o mesmo split.",
            precision_mode="bf16",
            attention_backend="eager",
            fixar=False,
            hardware=_hardware(),
            git_commit_hash="a" * 40,
        )
        manifesto.inicio = datetime(2026, 11, 21, 6, 0, tzinfo=timezone.utc)
        manifesto.definir_dataset(
            {
                "dataset_name": "ner_janela",
                "dataset_version_hash": "md5:" + "b" * 32,
                "tagging_scheme": "BIO",
                "tokenizer": {
                    "name_or_path": "bert-base",
                    "vocab_size": 100,
                    "max_seq_length": 512,
                    "sliding_window_stride": 64,
                    "subword_fertility_avg": 1.4,
                },
                "treatment_strategy": {
                    "sampling_method": "uniform",
                    "bucketing": "dynamic_padding",
                    "deduplication": "none",
                },
                "splits": {
                    "train": {"documents": 10, "tokens": 100, "entities": 20},
                    "validation": {"documents": 4, "tokens": 40, "entities": 8},
                    "test": {"documents": 4, "tokens": 40, "entities": 8},
                },
            }
        )
        manifesto.definir_treino(
            etapa_cpt(enabled=False, base_model="", objective="MLM"),
            fino,
        )
        manifesto.registrar_passo(
            epoch=1.0,
            step=10,
            train_loss=0.4,
            val_loss=0.5,
            learning_rate=2e-5,
            val_macro_f1=0.7,
            val_micro_f1=0.8,
        )
        manifesto.registrar_eficiencia(
            peak_vram_allocated_mb=14000.0,
            peak_vram_reserved_mb=15000.0,
            avg_tokens_per_second=3200.0,
            avg_samples_per_second=12.0,
        )
        manifesto.registrar_inferencia(
            {
                "latency_p50_ms": 8.0,
                "latency_p95_ms": 14.0,
                "latency_p99_ms": 21.0,
                "throughput_docs_per_sec": 40.0,
            },
            model_disk_size_mb=420.0,
            total_parameters=110_000_000,
            trainable_parameters=1_200_000,
        )
        manifesto.registrar_avaliacao(avaliacao)
        return manifesto

    def _span(self) -> dict:
        rotulos = ["O", "B-PER", "I-PER"]
        ouro = ["B-PER", "I-PER", "O", "O"]
        predito = ["B-PER", "O", "O", "O"]
        return avaliar_sequencias(
            [ouro],
            [predito],
            [[_one_hot(tag, rotulos) for tag in predito]],
            rotulos,
            esquema="BIO",
            oov_unk_token_rate_test=0.0,
        )

    def test_grava_valida_e_nao_deixa_temporario(self):
        with tempfile.TemporaryDirectory() as pasta:
            destino = Path(pasta) / "experiment_report.json"
            fino = etapa_finetune(
                task="token_classification",
                head_architecture="Linear_plus_CRF",
                epochs=3,
                per_device_batch_size=4,
                gradient_accumulation_steps=8,
                learning_rate_encoder=2e-5,
                learning_rate_head=1e-4,
                loss_function="crf_nll",
                early_stopping_patience=2,
                best_checkpoint_step=10,
                best_checkpoint_epoch=1.0,
            )
            manifesto = self._manifesto(self._span(), fino=fino)
            fim = datetime(2026, 11, 21, 6, 30, tzinfo=timezone.utc)
            manifesto.persistir(destino, fim=fim)
            self.assertFalse(Path(str(destino) + ".tmp").exists())
            recarregado = json.loads(destino.read_text(encoding="utf-8"))
            validar_relatorio(recarregado)
            self.assertEqual(recarregado["experiment_metadata"]["total_wall_time_seconds"], 1800.0)
            self.assertEqual(recarregado["computational_profiling"]["inference_benchmark_test_set"]["batch_size_eval"], 1)
            texto = destino.read_text(encoding="utf-8")
            manifesto.historia.clear()
            with self.assertRaises(RelatorioInvalido):
                manifesto.persistir(destino, fim=fim)
            self.assertEqual(destino.read_text(encoding="utf-8"), texto)

    def test_rodada_de_linguagem_deixa_o_span_nulo(self):
        with tempfile.TemporaryDirectory() as pasta:
            destino = Path(pasta) / "experiment_report.json"
            avaliacao = bloco_sem_sequencia(mlm_or_clm_eval_loss=2.0, perplexity=math.exp(2.0))
            manifesto = self._manifesto(
                avaliacao,
                fino=etapa_finetune_ausente(task="causal_sft", head_architecture="LoRA_CausalHead"),
            )
            manifesto.stage_1 = etapa_cpt(
                enabled=True,
                base_model="bert-base",
                objective="MLM",
                mask_probability=0.15,
                corpus_size_docs=1000,
                epochs=1,
                effective_batch_size=32,
                learning_rate=1e-4,
                lr_scheduler="linear",
                warmup_steps=10,
                weight_decay=0.01,
            )
            manifesto.historia[0]["val_macro_f1"] = None
            manifesto.historia[0]["val_micro_f1"] = None
            manifesto.historia[0]["cpt_perplexity"] = math.exp(2.0)
            manifesto.persistir(destino, fim=datetime(2026, 11, 21, 6, 5, tzinfo=timezone.utc))
            recarregado = json.loads(destino.read_text(encoding="utf-8"))
            self.assertIsNone(recarregado["evaluation_metrics_test_set"]["global_sequence_metrics_strict_seqeval"]["micro_f1"])
            self.assertAlmostEqual(recarregado["evaluation_metrics_test_set"]["cpt_intrinsic_metrics"]["perplexity"], math.exp(2.0))

    def test_medida_ausente_fica_null(self):
        with tempfile.TemporaryDirectory() as pasta:
            destino = Path(pasta) / "experiment_report.json"
            avaliacao = bloco_sem_sequencia(mlm_or_clm_eval_loss=0.5, perplexity=None)
            manifesto = self._manifesto(
                avaliacao,
                fino=etapa_finetune_ausente(task="token_classification_ner", head_architecture="Linear"),
            )
            manifesto.stage_1 = etapa_cpt(
                enabled=True,
                base_model="bert-large",
                objective="MLM",
                mask_probability=None,
                corpus_size_docs=1000,
                epochs=1,
                effective_batch_size=16,
                learning_rate=5e-5,
                lr_scheduler="linear",
                warmup_steps=10,
                weight_decay=0.0,
            )
            manifesto.historia[0]["val_macro_f1"] = None
            manifesto.historia[0]["val_micro_f1"] = None
            manifesto.dataset["dataset_version_hash"] = None
            manifesto.dataset["tokenizer"]["sliding_window_stride"] = None
            manifesto.dataset["tokenizer"]["subword_fertility_avg"] = None
            for nome in ("train", "validation", "test"):
                manifesto.dataset["splits"][nome]["tokens"] = None
                manifesto.dataset["splits"][nome]["entities"] = None
            manifesto.dataset["splits"]["test"]["documents"] = None
            manifesto.eficiencia["peak_vram_allocated_mb"] = None
            manifesto.eficiencia["peak_vram_reserved_mb"] = None
            manifesto.eficiencia["avg_samples_per_second"] = None
            for chave in ("latency_p50_ms", "latency_p95_ms", "latency_p99_ms", "throughput_docs_per_sec"):
                manifesto.inferencia[chave] = None
            manifesto.persistir(destino, fim=datetime(2026, 11, 21, 6, 5, tzinfo=timezone.utc))
            dados = json.loads(destino.read_text(encoding="utf-8"))
            validar_relatorio(dados)
            self.assertIsNone(dados["computational_profiling"]["training_efficiency"]["peak_vram_allocated_mb"])
            self.assertIsNone(dados["dataset_and_preprocessing_profile"]["tokenizer"]["subword_fertility_avg"])
            dados["computational_profiling"]["inference_benchmark_test_set"]["latency_p50_ms"] = 1.0
            with self.assertRaises(RelatorioInvalido):
                validar_relatorio(dados)

    def test_inferencia_sem_ajuste_grava_f1_e_deixa_o_treino_nulo(self):
        with tempfile.TemporaryDirectory() as pasta:
            destino = Path(pasta) / "experiment_report.json"
            manifesto = ManifestoExperimento.abrir(
                experiment_id="NER-10",
                experiment_group="zeroshot",
                random_seed=42,
                notes="Zero-shot. A cabeça não é ajustada.",
                precision_mode="bf16",
                attention_backend="sdpa",
                fixar=False,
                hardware=_hardware(),
                git_commit_hash="a" * 40,
            )
            manifesto.inicio = datetime(2026, 11, 21, 6, 0, tzinfo=timezone.utc)
            manifesto.definir_dataset(self._manifesto(self._span(), fino=etapa_finetune_ausente(
                task="token_classification_ner",
                head_architecture="Linear",
            )).dataset)
            manifesto.definir_treino(
                etapa_cpt(enabled=False, base_model="", objective="MLM"),
                etapa_finetune_ausente(task="token_classification_ner", head_architecture="Linear"),
            )
            manifesto.registrar_eficiencia(
                peak_vram_allocated_mb=100.0,
                peak_vram_reserved_mb=120.0,
                avg_tokens_per_second=None,
                avg_samples_per_second=None,
            )
            manifesto.registrar_inferencia(
                {
                    "latency_p50_ms": 8.0,
                    "latency_p95_ms": 14.0,
                    "latency_p99_ms": 21.0,
                    "throughput_docs_per_sec": 40.0,
                },
                model_disk_size_mb=420.0,
                total_parameters=110_000_000,
                trainable_parameters=0,
            )
            manifesto.registrar_avaliacao(self._span())
            fim = datetime(2026, 11, 21, 6, 5, tzinfo=timezone.utc)
            manifesto.persistir(destino, fim=fim)
            dados = json.loads(destino.read_text(encoding="utf-8"))
            validar_relatorio(dados)
            self.assertFalse(dados["training_pipeline_config"]["stage_1_cpt"]["enabled"])
            self.assertIsNone(dados["training_pipeline_config"]["stage_1_cpt"]["epochs"])
            self.assertIsNone(dados["training_pipeline_config"]["stage_2_finetuning"]["epochs"])
            self.assertEqual(dados["training_dynamics_history"], [])
            eficiencia = dados["computational_profiling"]["training_efficiency"]
            self.assertIsNone(eficiencia["avg_tokens_per_second"])
            self.assertIsNone(eficiencia["avg_samples_per_second"])
            self.assertIsNone(eficiencia["total_tflops_estimated"])
            self.assertIsNone(eficiencia["energy_consumption_kwh_est"])
            self.assertIsNotNone(dados["evaluation_metrics_test_set"]["global_sequence_metrics_strict_seqeval"]["micro_f1"])
            intrinseco = dados["evaluation_metrics_test_set"]["cpt_intrinsic_metrics"]
            self.assertIsNone(intrinseco["mlm_or_clm_eval_loss"])
            self.assertIsNone(intrinseco["perplexity"])
            self.assertIsNone(intrinseco["token_top1_accuracy"])
            dados["computational_profiling"]["training_efficiency"]["total_tflops_estimated"] = 1.0
            with self.assertRaises(RelatorioInvalido):
                validar_relatorio(dados)
            manifesto.stage_2 = etapa_finetune_ausente(task="causal_sft", head_architecture="LoRA_CausalHead")
            with self.assertRaises(RelatorioInvalido):
                manifesto.persistir(destino, fim=fim)
            self.assertEqual(
                json.loads(destino.read_text(encoding="utf-8"))["training_pipeline_config"]["stage_2_finetuning"]["task"],
                "token_classification_ner",
            )

    def test_nan_e_null_indevido_e_caminho_proibido(self):
        with tempfile.TemporaryDirectory() as pasta:
            destino = Path(pasta) / "experiment_report.json"
            manifesto = self._manifesto(
                self._span(),
                fino=etapa_finetune(
                    task="token_classification",
                    head_architecture="Linear",
                    epochs=1,
                    per_device_batch_size=1,
                    gradient_accumulation_steps=1,
                    learning_rate_encoder=2e-5,
                    loss_function="cross_entropy",
                    early_stopping_patience=1,
                    best_checkpoint_step=1,
                    best_checkpoint_epoch=1,
                ),
            )
            fim = datetime(2026, 11, 21, 6, 1, tzinfo=timezone.utc)
            manifesto.persistir(destino, fim=fim)
            dados = json.loads(destino.read_text(encoding="utf-8"))
            dados["training_dynamics_history"][0]["train_loss"] = float("nan")
            with self.assertRaises(RelatorioInvalido):
                validar_relatorio(dados)
            dados = json.loads(destino.read_text(encoding="utf-8"))
            dados["evaluation_metrics_test_set"]["global_sequence_metrics_strict_seqeval"]["micro_f1"] = None
            with self.assertRaises(RelatorioInvalido):
                validar_relatorio(dados)
        with self.assertRaises(RelatorioInvalido):
            destino_permitido(Path("/tmp/docs/experiment_report.json"))
        with self.assertRaises(RelatorioInvalido):
            destino_permitido(Path("/datasets/experiment_report.json"))
        with self.assertRaises(RelatorioInvalido):
            destino_permitido(Path("/volume/sdb2/experiment_report.json"))

    def test_exemplo_leve(self):
        exemplo = json.loads(
            """
            {
              "experiment_metadata": {
                "experiment_id": "exp_014_bert_large_wwm_bioes_crf",
                "timestamp_start": "2026-11-21T03:00:00-03:00",
                "timestamp_end": "2026-11-21T05:42:18-03:00",
                "total_wall_time_seconds": 9738.4,
                "random_seed": 42,
                "deterministic_cudnn": true,
                "git_commit_hash": "a8f92c1",
                "experiment_group": "ablation_cpt_vs_tag_scheme",
                "notes": "CPT com WWM (vocabulário 67k) seguido de Fine-Tuning NER em esquema BIOES + CRF"
              },
              "hardware_and_environment_profile": {
                "hostname": "neuron",
                "os": "Ubuntu 26.04 LTS (Kernel 6.x)",
                "python_version": "3.13.2",
                "frameworks": {
                  "pytorch": "2.12.0+cu130",
                  "transformers": "4.48.0",
                  "cuda": "13.0",
                  "cudnn": "9.5"
                },
                "cpu": {"model": "AMD Ryzen 7 5700X", "physical_cores": 8, "logical_threads": 16},
                "ram": {"total_gb": 48.0, "speed_mts": 2400},
                "gpu": {
                  "device_name": "NVIDIA GeForce RTX 5060 Ti",
                  "vram_total_mb": 16384,
                  "compute_capability": "12.0",
                  "gpu_count": 1,
                  "precision_mode": "bf16",
                  "attention_backend": "sdpa"
                }
              },
              "dataset_and_preprocessing_profile": {
                "dataset_name": "pje_trf3_ner_segmentacao",
                "dataset_version_hash": "md5:9f86d081884c7d659a2feaa0c55ad015",
                "tagging_scheme": "BIOES",
                "tokenizer": {
                  "path": "/srv/refator/trabalho_tcc_deep/resumo_experimentos/base_comum/tokenizer/vocab_stjiris",
                  "vocab_size": 67212,
                  "max_seq_length": 512,
                  "sliding_window_stride": 128,
                  "subword_fertility_avg": 1.18
                },
                "treatment_strategy": {
                  "sampling_method": "temperature_sampling_t0.7_guiraud_balanced",
                  "bucketing": "stratified_length_bucketing",
                  "deduplication": "exact_and_minhash_lsh_0.85"
                },
                "splits": {
                  "train": {"documents": 220000, "tokens": 98500000, "entities": 890412},
                  "validation": {"documents": 27500, "tokens": 12300000, "entities": 111200},
                  "test": {"documents": 27500, "tokens": 12450000, "entities": 112050}
                }
              },
              "training_pipeline_config": {
                "stage_1_cpt": {
                  "enabled": true,
                  "base_model": "stjiris/bert-large-portuguese-cased-legal-mlm",
                  "objective": "MLM_Whole_Word_Masking",
                  "mask_probability": 0.15,
                  "corpus_size_docs": 1041565,
                  "epochs": 2,
                  "effective_batch_size": 64,
                  "learning_rate": 3e-5,
                  "lr_scheduler": "cosine",
                  "warmup_steps": 1500,
                  "weight_decay": 0.01
                },
                "stage_2_finetuning": {
                  "task": "token_classification_ner",
                  "head_architecture": "Linear_plus_CRF",
                  "frozen_layers": 0,
                  "epochs": 5,
                  "per_device_batch_size": 16,
                  "gradient_accumulation_steps": 2,
                  "learning_rate_encoder": 2e-5,
                  "learning_rate_head": 1e-3,
                  "loss_function": "crf_negative_log_likelihood",
                  "early_stopping_patience": 2,
                  "best_checkpoint_step": 18450,
                  "best_checkpoint_epoch": 3.4
                }
              },
              "computational_profiling": {
                "training_efficiency": {
                  "peak_vram_allocated_mb": 14120.5,
                  "peak_vram_reserved_mb": 15200.0,
                  "avg_tokens_per_second": 18450.2,
                  "avg_samples_per_second": 42.1,
                  "total_tflops_estimated": 412.8,
                  "energy_consumption_kwh_est": 0.68
                },
                "inference_benchmark_test_set": {
                  "batch_size_eval": 1,
                  "latency_p50_ms": 14.2,
                  "latency_p95_ms": 19.8,
                  "latency_p99_ms": 24.5,
                  "throughput_docs_per_sec": 68.4,
                  "model_disk_size_mb": 1340.2,
                  "trainable_parameters": 354120448
                }
              },
              "training_dynamics_history": [
                {
                  "epoch": 1,
                  "step": 5400,
                  "train_loss": 0.412,
                  "val_loss": 0.289,
                  "cpt_perplexity": 4.82,
                  "val_macro_f1": 0.841,
                  "val_micro_f1": 0.879,
                  "learning_rate": 1.9e-5
                },
                {
                  "epoch": 2,
                  "step": 10800,
                  "train_loss": 0.198,
                  "val_loss": 0.215,
                  "cpt_perplexity": null,
                  "val_macro_f1": 0.885,
                  "val_micro_f1": 0.912,
                  "learning_rate": 1.4e-5
                }
              ],
              "evaluation_metrics_test_set": {
                "cpt_intrinsic_metrics": {
                  "mlm_eval_loss": 1.572,
                  "perplexity": 4.82,
                  "mlm_top1_accuracy": 0.684
                },
                "global_sequence_metrics_strict_seqeval": {
                  "micro_precision": 0.9214,
                  "micro_recall": 0.9188,
                  "micro_f1": 0.9201,
                  "macro_precision": 0.8940,
                  "macro_recall": 0.8875,
                  "macro_f1": 0.8907,
                  "weighted_f1": 0.9195
                },
                "global_sequence_metrics_relaxed_partial": {
                  "partial_match_f1": 0.9542,
                  "type_match_ignoring_boundaries_f1": 0.9610
                },
                "calibration_and_ranking": {
                  "roc_auc_macro_ovr": 0.9845,
                  "pr_auc_macro": 0.9312,
                  "expected_calibration_error_ece": 0.0184,
                  "brier_score": 0.0412
                },
                "per_class_metrics": {
                  "LEGISLACAO": {
                    "support": 32400,
                    "precision": 0.945,
                    "recall": 0.951,
                    "f1": 0.948,
                    "pr_auc": 0.972,
                    "boundary_error_rate": 0.021
                  },
                  "JURISPRUDENCIA": {
                    "support": 18200,
                    "precision": 0.882,
                    "recall": 0.869,
                    "f1": 0.875,
                    "pr_auc": 0.910,
                    "boundary_error_rate": 0.054
                  }
                },
                "confusion_matrix": {
                  "labels": ["O", "LEGISLACAO", "JURISPRUDENCIA"],
                  "normalized_by_true_row": [
                    [0.985, 0.008, 0.007],
                    [0.031, 0.951, 0.018],
                    [0.089, 0.042, 0.869]
                  ],
                  "raw_counts": [
                    [985000, 8000, 7000],
                    [1004, 30812, 584],
                    [1620, 764, 15816]
                  ]
                },
                "curve_coordinates_downsampled": {
                  "roc_curve_macro": {
                    "fpr": [0.0, 0.01, 0.05, 0.1, 0.5, 1.0],
                    "tpr": [0.0, 0.78, 0.92, 0.96, 0.99, 1.0]
                  },
                  "pr_curve_macro": {
                    "recall": [0.0, 0.2, 0.5, 0.8, 0.95, 1.0],
                    "precision": [1.0, 0.98, 0.96, 0.93, 0.85, 0.12]
                  }
                },
                "error_analysis_diagnostics": {
                  "invalid_bioes_transitions_count": 0,
                  "oov_unk_token_rate_test": 0.0004,
                  "errors_by_sequence_length_bucket": {
                    "0_128_tokens_f1": 0.938,
                    "129_256_tokens_f1": 0.924,
                    "257_512_tokens_f1": 0.901
                  }
                }
              }
            }
            """
        )
        validar_relatorio(exemplo)


class TesteAmbiente(unittest.TestCase):
    def test_hardware_e_commit(self):
        from .ambiente import hash_commit, perfil_hardware

        perfil = perfil_hardware(precision_mode="bf16", attention_backend="eager")
        self.assertIn(perfil["gpu"]["precision_mode"], {"bf16"})
        self.assertGreater(perfil["ram"]["total_gb"], 0)
        raiz_git = Path(os.environ.get("TCC_REPO") or Path(__file__).resolve().parents[3])
        if not (raiz_git / ".git").exists():
            self.skipTest("Execucao isolada sem repositorio Git.")
        self.assertEqual(len(hash_commit(raiz_git)), 40)


if __name__ == "__main__":
    unittest.main()
