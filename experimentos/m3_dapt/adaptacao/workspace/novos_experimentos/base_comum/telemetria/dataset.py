"""Hash e contagens dos splits, em uma leitura, sem guardar o arquivo."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from .erros import RelatorioInvalido


SPLITS = ("train", "validation", "test")
ESQUEMAS = ("BIO", "BIOES", "COMPLETION_ONLY")


def _texto(registro: dict) -> str:
    bruto = registro.get("texto")
    if bruto is None:
        bruto = registro.get("text")
    if isinstance(bruto, str) and bruto != "":
        return bruto
    tokens = registro.get("tokens")
    if isinstance(tokens, list) and tokens:
        return " ".join(str(item) for item in tokens)
    return bruto if isinstance(bruto, str) else ""


def _tokens(registro: dict) -> int:
    lista = registro.get("tokens")
    if isinstance(lista, list):
        return len(lista)
    return len(_texto(registro).split())


def _entidades(registro: dict) -> int:
    spans = registro.get("spans")
    if isinstance(spans, list):
        return len(spans)
    for chave in ("labels", "tags", "ner_tags"):
        rotulos = registro.get(chave)
        if isinstance(rotulos, list):
            return sum(1 for rotulo in rotulos if isinstance(rotulo, str) and rotulo[:2] in {"B-", "S-"})
    return 0


def _varrer(caminho: Path, digest: "hashlib._Hash") -> dict:
    documentos = 0
    tokens = 0
    entidades = 0
    with caminho.open("rb") as handle:
        for numero, bruto in enumerate(handle, start=1):
            digest.update(bruto)
            linha = bruto.strip()
            if not linha:
                continue
            try:
                registro = json.loads(linha)
            except json.JSONDecodeError as erro:
                raise RelatorioInvalido(f"{caminho}:{numero}: JSON inválido.") from erro
            if not isinstance(registro, dict):
                raise RelatorioInvalido(f"{caminho}:{numero}: a linha não é um objeto.")
            documentos += 1
            tokens += _tokens(registro)
            entidades += _entidades(registro)
    digest.update(b"\0")
    return {"documents": documentos, "tokens": tokens, "entities": entidades}


def hash_e_splits(arquivos: dict[str, Path]) -> tuple[str, dict]:
    """MD5 dos bytes na ordem train, validation, test, com um separador entre arquivos.

    O separador evita que a fronteira entre dois splits desapareça na concatenação.
    `tokens` é a contagem de espaços em branco, ou o comprimento de `tokens` quando
    a linha já traz a lista. `entities` vem de `spans`, senão de rótulos `B-`/`S-`.
    """

    faltando = [nome for nome in SPLITS if nome not in arquivos]
    if faltando:
        raise RelatorioInvalido(f"Splits ausentes: {', '.join(faltando)}.")
    digest = hashlib.md5()
    splits = {}
    for nome in SPLITS:
        caminho = Path(arquivos[nome])
        if not caminho.is_file():
            raise RelatorioInvalido(f"Split {nome} não é arquivo: {caminho}.")
        splits[nome] = _varrer(caminho, digest)
    return "md5:" + digest.hexdigest(), splits


def fertilidade_teste(caminho: Path, tokenizar) -> float:
    """Subtokens por palavra no teste. A média é o quociente dos totais, como no BC de fertilidade.

    `tokenizar` devolve os ids sem os tokens especiais. A média por documento
    daria o mesmo peso a uma certidão e a um acórdão.
    """

    palavras = 0
    subtokens = 0
    with caminho.open(encoding="utf-8") as handle:
        for numero, linha in enumerate(handle, start=1):
            linha = linha.strip()
            if not linha:
                continue
            try:
                registro = json.loads(linha)
            except json.JSONDecodeError as erro:
                raise RelatorioInvalido(f"{caminho}:{numero}: JSON inválido.") from erro
            texto = _texto(registro)
            n_palavras = len(texto.split())
            if n_palavras == 0:
                continue
            ids = tokenizar(texto)
            if isinstance(ids, dict):
                ids = ids.get("input_ids", [])
            palavras += n_palavras
            subtokens += len(ids)
    if palavras == 0:
        raise RelatorioInvalido(f"O teste {caminho} não tem palavra para a fertilidade.")
    return subtokens / palavras


def perfil_dataset(
    arquivos: dict[str, Path],
    *,
    dataset_name: str,
    tagging_scheme: str,
    tokenizer_name_or_path: str,
    vocab_size: int,
    max_seq_length: int,
    sliding_window_stride: int,
    sampling_method: str,
    bucketing: str,
    deduplication: str,
    subword_fertility_avg: float | None = None,
    tokenizar=None,
) -> dict:
    """Monta o bloco `dataset_and_preprocessing_profile` a partir dos três splits."""

    if tagging_scheme not in ESQUEMAS:
        raise RelatorioInvalido(f"tagging_scheme deve ser um de {ESQUEMAS}.")
    if vocab_size < 1 or max_seq_length < 1 or sliding_window_stride < 0:
        raise RelatorioInvalido("vocab_size, max_seq_length e stride incoerentes.")
    assinatura, splits = hash_e_splits(arquivos)
    if subword_fertility_avg is None:
        if tokenizar is None:
            raise RelatorioInvalido("Informe tokenizar ou subword_fertility_avg.")
        subword_fertility_avg = fertilidade_teste(Path(arquivos["test"]), tokenizar)
    if subword_fertility_avg <= 0:
        raise RelatorioInvalido("subword_fertility_avg tem de ser positiva.")
    return {
        "dataset_name": dataset_name,
        "dataset_version_hash": assinatura,
        "tagging_scheme": tagging_scheme,
        "tokenizer": {
            "name_or_path": tokenizer_name_or_path,
            "vocab_size": int(vocab_size),
            "max_seq_length": int(max_seq_length),
            "sliding_window_stride": int(sliding_window_stride),
            "subword_fertility_avg": float(subword_fertility_avg),
        },
        "treatment_strategy": {
            "sampling_method": sampling_method,
            "bucketing": bucketing,
            "deduplication": deduplication,
        },
        "splits": splits,
    }
