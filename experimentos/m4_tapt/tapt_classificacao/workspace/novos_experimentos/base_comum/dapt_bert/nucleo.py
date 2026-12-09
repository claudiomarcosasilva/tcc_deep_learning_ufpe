"""Leitura dos buckets do dataset_creator e utilitários do DAPT BERT.

Não importa torch nem transformers. O treino em `treinar_dapt_bert.py`
acrescenta o collator, o resize e o laço. Assim o módulo abre em Python 3.11 a 3.14
mesmo numa máquina sem GPU.
"""

from __future__ import annotations

import json
import math
import random
from pathlib import Path
from typing import Any

import numpy as np

MAX_SPANS_PADRAO = 24
SIGMA_RUIDO = 0.01


def ler_vocab_tokenizer_json(pasta: Path) -> dict[str, int]:
    """Lê o vocabulário de um `tokenizer.json` sem carregar o tokenizador."""
    caminho = Path(pasta)
    if caminho.is_file():
        arquivo = caminho
    else:
        arquivo = caminho / "tokenizer.json"
    if not arquivo.is_file():
        raise FileNotFoundError(f"tokenizer.json não encontrado em {pasta}")
    bruto = json.loads(arquivo.read_text(encoding="utf-8"))
    modelo = bruto.get("model") or {}
    vocab = dict(modelo.get("vocab") or bruto.get("vocab") or {})
    for item in bruto.get("added_tokens") or []:
        conteudo = item.get("content")
        indice = item.get("id")
        if isinstance(conteudo, str) and isinstance(indice, int):
            vocab[conteudo] = indice
    if not vocab:
        raise ValueError(f"Vocabulário vazio em {arquivo}")
    return vocab


def tamanho_vocab(vocab: dict[str, int]) -> int:
    return max(vocab.values()) + 1


def validar_pasta_dataset(pasta: Path) -> dict[str, Any]:
    """Confere o manifesto. Se faltar, devolve a instrução para gerar o dataset."""
    pasta = Path(pasta)
    manifesto_caminho = pasta / "receita_manifesto.json"
    if not manifesto_caminho.is_file():
        raise FileNotFoundError(
            "Não há receita_manifesto.json em "
            f"{pasta}. Gere os buckets antes do treino, por exemplo:\n"
            "python3 novos_experimentos/base_comum/dataset_creator/dataset_creator_bert_mlm.py \\\n"
            "  --tokenizador <PASTA_DO_TOKENIZADOR> \\\n"
            "  --pasta-profiling <PASTA_DO_PROFILING> \\\n"
            "  --origem-jsons /datasets/dados_experimentos/json_deduplicado \\\n"
            f"  --saida {pasta} \\\n"
            "  --num-documentos 0 --fase dapt --organizacao mista_adaptativa \\\n"
            "  --num-buckets 8 --max-length 512 --tolerancia-sobra 0.15 --confirmar"
        )
    manifesto = json.loads(manifesto_caminho.read_text(encoding="utf-8"))
    if not manifesto.get("buckets_treino"):
        raise ValueError(f"O manifesto em {manifesto_caminho} não tem buckets_treino.")
    return manifesto


class _Bucket:
    """Um shard `.bin` + `.len` + `.spans` aberto sob demanda."""

    def __init__(self, pasta: Path, nome: str) -> None:
        self.pasta = Path(pasta)
        self.nome = nome
        meta_caminho = self.pasta / f"{nome}.meta.json"
        if not meta_caminho.is_file():
            raise FileNotFoundError(f"Metadado do bucket ausente: {meta_caminho}")
        self.meta = json.loads(meta_caminho.read_text(encoding="utf-8"))
        self.n_janelas = int(self.meta["n_janelas"])
        self.max_length = int(self.meta["max_length"])
        self.dtype = np.dtype(self.meta["dtype"])
        self.max_spans = int(self.meta.get("max_spans_por_janela", MAX_SPANS_PADRAO))
        self._bin = str(self.pasta / self.meta["arquivo_bin"])
        self._len = str(self.pasta / self.meta["arquivo_len"])
        spans = self.meta.get("arquivo_spans")
        self._spans = str(self.pasta / spans) if spans else None
        self._mm_ids = None
        self._mm_len = None
        self._mm_spans = None

    def __getstate__(self) -> dict[str, Any]:
        estado = dict(self.__dict__)
        estado["_mm_ids"] = None
        estado["_mm_len"] = None
        estado["_mm_spans"] = None
        return estado

    def _abrir(self) -> None:
        if self._mm_ids is not None:
            return
        self._mm_ids = np.memmap(
            self._bin, dtype=self.dtype, mode="r", shape=(self.n_janelas, self.max_length)
        )
        self._mm_len = np.memmap(self._len, dtype=np.int32, mode="r", shape=(self.n_janelas,))
        if self._spans and Path(self._spans).is_file():
            self._mm_spans = np.memmap(
                self._spans,
                dtype=np.int32,
                mode="r",
                shape=(self.n_janelas, self.max_spans, 2),
            )

    def janela(self, indice: int) -> dict[str, Any]:
        self._abrir()
        comp = int(self._mm_len[indice])
        ids = np.array(self._mm_ids[indice, :comp], dtype=np.int64, copy=True)
        if self._mm_spans is not None:
            bruto = self._mm_spans[indice]
            spans = [(int(a), int(b)) for a, b in bruto if int(a) >= 0 and int(b) > int(a)]
        else:
            spans = []
        if not spans and comp > 0:
            spans = [(0, comp)]
        return {"input_ids": ids, "length": comp, "spans": spans}


class CorpusBuckets:
    """Dataset de índice inteiro sobre os buckets de um split.

    A ordem global é a ordem do manifesto: bucket_000 por completo, depois
    bucket_001, e assim por diante. A mistura entre épocas fica no amostrador.
    """

    def __init__(self, pasta: Path, split: str = "treino") -> None:
        self.pasta = Path(pasta)
        self.split = split
        self.manifesto = validar_pasta_dataset(self.pasta)
        chave = "buckets_treino" if split == "treino" else "buckets_validacao"
        sub = self.pasta / chave
        self.buckets: list[_Bucket] = []
        for item in self.manifesto.get(chave) or []:
            if int(item.get("n_janelas", 0)) <= 0:
                continue
            nome = str(item["nome_bucket"])
            self.buckets.append(_Bucket(sub, nome))
        self.offsets: list[int] = []
        acum = 0
        for bucket in self.buckets:
            self.offsets.append(acum)
            acum += bucket.n_janelas
        self._total = acum

    def __len__(self) -> int:
        return self._total

    def __getitem__(self, indice: int) -> dict[str, Any]:
        if indice < 0 or indice >= self._total:
            raise IndexError(indice)
        lo, hi = 0, len(self.offsets) - 1
        while lo <= hi:
            meio = (lo + hi) // 2
            if self.offsets[meio] <= indice:
                lo = meio + 1
            else:
                hi = meio - 1
        qual = max(0, hi)
        local = indice - self.offsets[qual]
        return self.buckets[qual].janela(local)


def indices_epoca(n: int, epoca: int, semente: int, misturar: bool) -> list[int]:
    """Época 0 segue os buckets. Épocas seguintes embaralham as janelas.

    Gururangan et al. (2020) percorrem o domínio cerca de uma vez. A partir da
    segunda época, a ordem fixa repetiria o mesmo curriculum e facilita o
    esquecimento do que ficou para o fim. O embaralhamento é global e reprodutível.
    """
    if n <= 0:
        return []
    if epoca <= 0 or not misturar:
        return list(range(n))
    ordem = list(range(n))
    random.Random(semente + int(epoca)).shuffle(ordem)
    return ordem


def grupos_palavra(
    ids: np.ndarray,
    continua: np.ndarray,
    inicio: int,
    fim: int,
    especiais: set[int],
) -> list[list[int]]:
    """Agrupa subpalavras WordPiece (`##`) sem cruzar a fronteira do span."""
    grupos: list[list[int]] = []
    atual: list[int] = []
    limite = min(fim, int(ids.shape[0]))
    for i in range(max(0, inicio), limite):
        tok = int(ids[i])
        if tok in especiais or tok < 0 or tok >= int(continua.shape[0]):
            if atual:
                grupos.append(atual)
                atual = []
            continue
        if bool(continua[tok]) and atual:
            atual.append(i)
        else:
            if atual:
                grupos.append(atual)
            atual = [i]
    if atual:
        grupos.append(atual)
    return grupos


def mascara_blocos_e_posicoes(
    spans: list[tuple[int, int]],
    comprimento: int,
    max_length: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Máscara [L, L] com 1 só dentro de cada documento, e posições 0..L-1.

    A posição não reinicia em cada span: os spans depois do primeiro não trazem
    um [CLS] próprio, e o BERT pré-treinado usa a posição absoluta da janela.
    O isolamento fica na máscara (Krell et al., 2021), não num [CLS] inventado.
    """
    mascara = np.zeros((max_length, max_length), dtype=np.float32)
    posicoes = np.zeros(max_length, dtype=np.int64)
    if comprimento <= 0:
        return mascara, posicoes
    uteis = min(comprimento, max_length)
    posicoes[:uteis] = np.arange(uteis, dtype=np.int64)
    pares = spans or [(0, uteis)]
    for inicio, fim in pares:
        a = max(0, min(int(inicio), uteis))
        b = max(a, min(int(fim), uteis))
        if b > a:
            mascara[a:b, a:b] = 1.0
    return mascara, posicoes


def vetor_token_novo(
    matriz_base: np.ndarray,
    ids_subtokens: list[int],
    rng: np.random.Generator,
    sigma_frac: float = SIGMA_RUIDO,
) -> np.ndarray:
    """Média dos subtokens antigos, ou média global com ruído pequeno.

    Tai et al. (2020) e a inicialização por subpalavra (Hewitt, 2021;
    Minixhofer et al., 2022) colocam o token novo na vizinhança dos pedaços
    que o tokenizador anterior usava. Termo sem nenhum pedaço conhecido recebe
    a média da matriz e uma gaussiana de desvio `sigma_frac * std(matriz)`.
    """
    if matriz_base.ndim != 2 or matriz_base.shape[0] == 0:
        raise ValueError("A matriz de embeddings de origem está vazia.")
    validos = [i for i in ids_subtokens if 0 <= int(i) < matriz_base.shape[0]]
    if validos:
        return matriz_base[validos].mean(axis=0).astype(matriz_base.dtype, copy=False)
    media = matriz_base.mean(axis=0)
    sigma = float(matriz_base.std()) * float(sigma_frac)
    ruido = rng.normal(0.0, sigma if sigma > 0 else 1e-4, size=matriz_base.shape[1])
    return (media + ruido).astype(matriz_base.dtype, copy=False)


def plano_expansao(
    vocab_base: dict[str, int],
    vocab_expandido: dict[str, int],
) -> dict[str, Any]:
    """Conta tokens novos sem carregar o modelo."""
    base = set(vocab_base)
    novos = sorted(tok for tok in vocab_expandido if tok not in base)
    return {
        "vocab_base": tamanho_vocab(vocab_base),
        "vocab_expandido": tamanho_vocab(vocab_expandido),
        "tokens_novos": len(novos),
        "amostra_tokens_novos": novos[:8],
    }


def prefixo_de_ids_estavel(vocab_base: dict[str, int], vocab_expandido: dict[str, int]) -> bool:
    """Verdadeiro quando o token de cada id antigo é o mesmo nos dois vocabulários."""
    inv_base = {indice: tok for tok, indice in vocab_base.items()}
    inv_exp = {indice: tok for tok, indice in vocab_expandido.items()}
    n = tamanho_vocab(vocab_base)
    for indice in range(n):
        if inv_base.get(indice) != inv_exp.get(indice):
            return False
    return True


def semente_lote(semente: int, worker: int, epoca: int, chamada: int) -> int:
    """Mistura quatro inteiros numa semente de 32 bits.

    Soma simples colide: worker 2 e chamada 3 produzem o mesmo valor que
    worker 0 e chamada 5. Cada worker e cada lote precisam de uma máscara
    própria, senão o fork do DataLoader repete o mesmo sorteio.
    """
    x = (int(semente) + 0x9E3779B9) & 0xFFFFFFFF
    for parte in (int(worker), int(epoca), int(chamada)):
        x ^= (parte + 0x9E3779B9 + ((x << 6) & 0xFFFFFFFF) + (x >> 2)) & 0xFFFFFFFF
    return int(x)


def lr_cosseno(step: int, total_steps: int, warmup_steps: int, lr_pico: float) -> float:
    """Learning rate do cosseno com warmup, o mesmo formato do Trainer.

    Sobe linearmente até o pico e desce em cosseno até zero no último passo.
    """
    total = max(1, int(total_steps))
    warmup = max(0, int(warmup_steps))
    atual = max(0, int(step))
    pico = float(lr_pico)
    if atual < warmup:
        return pico * float(atual) / float(max(1, warmup))
    progresso = float(atual - warmup) / float(max(1, total - warmup))
    return pico * max(0.0, 0.5 * (1.0 + math.cos(math.pi * progresso)))


def amostra_lr_cosseno(
    total_steps: int,
    warmup_steps: int,
    lr_pico: float,
    n: int = 12,
) -> list[dict[str, float]]:
    """Pontos da curva planejada, do passo 0 até o passo final em zero."""
    total = max(1, int(total_steps))
    warmup = max(0, min(int(warmup_steps), total))
    marcas = {0, total}
    if warmup < total:
        marcas.add(warmup)
    amostras = max(2, int(n))
    for i in range(amostras):
        marcas.add(int(round(i * total / (amostras - 1))))
    pontos = []
    for step in sorted(marcas):
        pontos.append(
            {
                "step": int(step),
                "learning_rate": round(lr_cosseno(step, total, warmup, lr_pico), 10),
            }
        )
    return pontos


def compilar_hiperparametros(
    config_modelo: dict[str, Any],
    n_janelas_treino: int,
    batch_size: int,
    grad_accum: int,
    epocas: int,
    vocab_estendido: bool,
    n_tokens_novos: int = 0,
    lr_manual: float | None = None,
    n_gpus: int = 1,
    mult_embeddings: float = 1.0,
) -> dict[str, Any]:
    """Pico de LR, warmup e cosseno a partir do modelo e do lote efetivo.

    BERT-large usa 2.5e-5 no lote de referência 64. O pico escala com a raiz
    quadrada do lote e para no teto da arquitetura. Um processo, uma GPU:
    `n_gpus` só entra quando o lançamento é de fato distribuído.
    O multiplicador de embeddings fica em 1, salvo pedido explícito. A média
    dos subtokens já posiciona as linhas novas; um LR maior mexeria também
    nas linhas antigas, que compartilham o mesmo tensor.
    """
    hidden = int(config_modelo.get("hidden_size", 768))
    grande = hidden >= 1024
    gpus = max(1, int(n_gpus))
    lote = max(1, int(batch_size))
    accum = max(1, int(grad_accum))
    n_epocas = max(1, int(epocas))
    batch_efetivo = lote * accum * gpus
    janelas = max(0, int(n_janelas_treino))
    passos_por_epoca = max(1, (janelas + batch_efetivo - 1) // batch_efetivo)
    total_steps = passos_por_epoca * n_epocas

    lr_ref = 2.5e-5 if grande else 5e-5
    teto_lr = 4e-5 if grande else 1e-4
    fator_batch = (batch_efetivo / 64.0) ** 0.5
    lr_calculado = lr_ref * fator_batch
    lr_sugerido = min(lr_calculado, teto_lr)
    lr_final = float(lr_manual) if lr_manual is not None else lr_sugerido
    mult = float(mult_embeddings) if float(mult_embeddings) > 0 else 1.0

    if total_steps <= 1:
        warmup_steps = 0
    elif total_steps < 3000:
        warmup_steps = min(total_steps - 1, max(50, int(total_steps * 0.10)))
    else:
        warmup_steps = min(total_steps - 1, min(1000, max(200, int(total_steps * 0.06))))

    if grande and batch_efetivo < 64:
        aviso = (
            f"Lote efetivo {batch_efetivo}. Em uma GPU de até 40 GB comece com "
            "batch 8 e accum 8 (lote 64), checkpoint de gradiente ligado."
        )
    elif grande and batch_efetivo == 64:
        aviso = (
            "Lote efetivo 64, o referencial do BERT-large. "
            "Checkpoint de gradiente ligado cabe em até 40 GB."
        )
    elif grande:
        aviso = (
            f"Lote efetivo {batch_efetivo}. O teto de {teto_lr:.1e} limita o pico "
            "do BERT-large. Mantenha o checkpoint de gradiente ligado até a sonda de memória."
        )
    else:
        aviso = f"BERT-base com lote efetivo {batch_efetivo}."

    return {
        "arquitetura": "large" if grande else "base",
        "hidden_size": hidden,
        "n_gpus": gpus,
        "batch_efetivo": batch_efetivo,
        "passos_por_epoca": passos_por_epoca,
        "total_steps": total_steps,
        "b_ref": 64,
        "fator_batch": round(fator_batch, 6),
        "learning_rate_referencia": lr_ref,
        "learning_rate_calculado": round(lr_calculado, 8),
        "teto_learning_rate": teto_lr,
        "learning_rate_sugerido": round(lr_sugerido, 8),
        "learning_rate": round(lr_final, 8),
        "lr_manual": None if lr_manual is None else float(lr_manual),
        "teto_aplicado": lr_manual is None and lr_calculado > teto_lr + 1e-15,
        "mult_embeddings": mult,
        "learning_rate_embeddings": round(lr_final * mult, 8),
        "n_tokens_novos": int(n_tokens_novos),
        "vocab_estendido": bool(vocab_estendido),
        "warmup_steps": int(warmup_steps),
        "lr_scheduler_type": "cosine",
        "lr_minimo": 0.0,
        "weight_decay": 0.01,
        "sugestao_gpu_40gb": {
            "gpus": 1,
            "batch": 8,
            "accum": 8,
            "workers": 4,
            "checkpoint_gradiente": True,
        },
        "aviso_lote": aviso,
        "amostra_learning_rate": amostra_lr_cosseno(total_steps, warmup_steps, lr_final),
    }


def area_sob_curva(pontos: list[tuple[float, float]]) -> dict[str, float]:
    """Área trapezoidal da curva (x, y). Não é AUC de classificação."""
    ordenados = sorted((float(x), float(y)) for x, y in pontos)
    if not ordenados:
        return {"auc": 0.0, "auc_por_unidade_x": 0.0, "x0": 0.0, "x1": 0.0}
    auc = 0.0
    for (x0, y0), (x1, y1) in zip(ordenados, ordenados[1:]):
        if x1 > x0:
            auc += (x1 - x0) * (y0 + y1) / 2.0
    span = ordenados[-1][0] - ordenados[0][0]
    media = auc / span if span > 0 else ordenados[-1][1]
    return {
        "auc": auc,
        "auc_por_unidade_x": media,
        "x0": ordenados[0][0],
        "x1": ordenados[-1][0],
    }
