"""Pacote de dataset, amostragem e exportação para treino."""

from dataset.corpus_item import CorpusItem, EntidadeNER
from dataset.amostragem import (
    extrair_tipo_documento,
    selecionar_amostra_balanceada,
    gerar_perfil_amostras,
    materializar_micro_dataset,
)
from dataset.exportador_ner import (
    alinhar_spans_no_texto,
    converter_para_bio,
    exportar_corpus_item_para_hf_json,
)

__all__ = [
    "CorpusItem",
    "EntidadeNER",
    "extrair_tipo_documento",
    "selecionar_amostra_balanceada",
    "gerar_perfil_amostras",
    "materializar_micro_dataset",
    "alinhar_spans_no_texto",
    "converter_para_bio",
    "exportar_corpus_item_para_hf_json",
]
