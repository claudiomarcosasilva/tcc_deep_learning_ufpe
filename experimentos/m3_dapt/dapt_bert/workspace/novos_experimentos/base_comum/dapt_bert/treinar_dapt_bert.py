#!/usr/bin/env python3
"""DAPT BERT a partir dos buckets do dataset_creator.

O dataset já está tokenizado em `buckets_treino/` e `buckets_validacao/`.
Este script não relê os JSONs. Se `receita_manifesto.json` não existir,
a mensagem aponta o comando do `dataset_creator_bert_mlm.py`.

Exemplo numa GPU de até 40 GB (Neuron, RunCrate, RunPod). O learning rate
sai do compilador. Checkpoint de gradiente ligado. Lote efetivo 64:

    python3 novos_experimentos/base_comum/dapt_bert/treinar_dapt_bert.py \
      --tokenizador /srv/refator/trabalho_tcc_deep/resumo_experimentos/base_comum/tokenizer/vocab_stjiris \
      --tokenizador-base /srv/refator/trabalho_tcc_deep/resumo_experimentos/base_comum/tokenizer/tokenizadores/stj_iris/original \
      --modelo /srv/refator/trabalho_tcc_deep/resumo_experimentos/base_comum/tokenizer/vocab_stjiris \
      --dataset /srv/refator/trabalho_tcc_deep/resumo_experimentos/base_comum/dataset_creator/cache_bert_mlm_dapt_adaptativa \
      --cache-checkpoint /srv/refator/trabalho_tcc_deep/resumo_experimentos/base_comum/dapt_bert/checkpoints_stj \
      --saida /srv/refator/trabalho_tcc_deep/resumo_experimentos/base_comum/dapt_bert/modelo_stj \
      --vocab-estendido --epocas 1 --batch 8 --accum 8 --workers 4 --executar

`--conferir` só lê manifesto, config e vocabulário e imprime o plano. Não carrega pesos nem exige torch.
O passo a passo de implantação está em `FLUXO_TREINO.md`.
"""

from __future__ import annotations

import argparse
import csv
import inspect
import json
import math
import multiprocessing as mp
import os
import signal
import socket
import sys
import time
from pathlib import Path
from typing import Any

_AQUI = Path(__file__).resolve().parent
if str(_AQUI) not in sys.path:
    sys.path.insert(0, str(_AQUI))

from nucleo import (  # noqa: E402
    CorpusBuckets,
    area_sob_curva,
    compilar_hiperparametros,
    grupos_palavra,
    indices_epoca,
    ler_vocab_tokenizer_json,
    mascara_blocos_e_posicoes,
    plano_expansao,
    prefixo_de_ids_estavel,
    semente_lote,
    tamanho_vocab,
    validar_pasta_dataset,
    vetor_token_novo,
)

PASSOS_CHECKPOINT = 500


def em_demiurgo() -> bool:
    host = socket.gethostname().split(".")[0].lower()
    if host.startswith("demiurgo"):
        return True
    try:
        ip = socket.gethostbyname(socket.gethostname())
    except OSError:
        ip = ""
    return ip == "192.168.15.27"


def configurar_multiprocessamento() -> None:
    """Python 3.14 no Linux passou o default do DataLoader para um start method que copia o processo."""
    if sys.version_info >= (3, 14) and sys.platform.startswith("linux"):
        if mp.get_start_method(allow_none=True) != "fork":
            try:
                mp.set_start_method("fork", force=True)
            except RuntimeError:
                pass


def _chaves_safetensors(pasta: Path) -> list[str] | None:
    caminho = Path(pasta) / "model.safetensors"
    if not caminho.is_file():
        return None
    with caminho.open("rb") as handle:
        tamanho = int.from_bytes(handle.read(8), "little")
        cabecalho = json.loads(handle.read(tamanho))
    return [chave for chave in cabecalho if chave != "__metadata__"]


def _tem_cabeca_mlm(pasta: Path) -> bool:
    chaves = _chaves_safetensors(pasta)
    if chaves is None:
        config = json.loads((Path(pasta) / "config.json").read_text(encoding="utf-8"))
        arquiteturas = config.get("architectures") or []
        return any("MaskedLM" in str(nome) for nome in arquiteturas)
    return any(chave.startswith("cls.predictions") for chave in chaves)


def _gravar_json(caminho: Path, payload: dict[str, Any]) -> None:
    caminho.parent.mkdir(parents=True, exist_ok=True)
    tmp = caminho.with_name(f".{caminho.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, caminho)


def _major_transformers() -> int:
    try:
        import transformers
    except Exception:
        return 5
    texto = str(getattr(transformers, "__version__", "5"))
    cabeca = texto.split(".", 1)[0]
    return int(cabeca) if cabeca.isdigit() else 5


class CollatorMlBlocos:
    """MLM dinâmico com whole-word masking e atenção em bloco.

    O mascaramento acontece aqui, não no shard (Liu et al., 2019).
    Palavras WordPiece entram juntas (##). A máscara [L, L] impede que um
    documento empacotado atenda a outro (Krell et al., 2021).
    """

    def __init__(
        self,
        tokenizer: Any,
        probabilidade: float = 0.15,
        semente: int = 0,
        epoca: Any = None,
        tokens: Any = None,
    ) -> None:
        import numpy as np

        self.np = np
        self.tokenizer = tokenizer
        self.probabilidade = float(probabilidade)
        self.semente = int(semente)
        self.epoca = epoca
        self.tokens = tokens
        self._chamadas = 0
        self.mask_id = int(tokenizer.mask_token_id)
        self.vocab = int(len(tokenizer))
        especiais = {
            int(tokenizer.cls_token_id),
            int(tokenizer.sep_token_id),
            int(tokenizer.pad_token_id),
            self.mask_id,
        }
        unk = getattr(tokenizer, "unk_token_id", None)
        if unk is not None:
            especiais.add(int(unk))
        self.especiais = {i for i in especiais if i is not None and i >= 0}
        self.continua = np.zeros(self.vocab, dtype=bool)
        for peca, indice in tokenizer.get_vocab().items():
            if isinstance(peca, str) and peca.startswith("##") and 0 <= int(indice) < self.vocab:
                self.continua[int(indice)] = True
        self._transformers_major = _major_transformers()

    def _gerador(self) -> Any:
        """Um gerador novo por lote. O estado não é herdado no fork dos workers."""
        self._chamadas += 1
        worker = 0
        try:
            from torch.utils.data import get_worker_info

            info = get_worker_info()
            if info is not None:
                worker = int(info.id)
        except Exception:
            worker = 0
        epoca = 0 if self.epoca is None else int(self.epoca.value)
        return self.np.random.default_rng(semente_lote(self.semente, worker, epoca, self._chamadas))

    def __call__(self, lote: list[dict[str, Any]]) -> dict[str, Any]:
        import torch

        np = self.np
        rng = self._gerador()
        if self.tokens is not None:
            with self.tokens.get_lock():
                self.tokens.value += sum(int(item["length"]) for item in lote)
        maior = max(int(item["length"]) for item in lote)
        ids_lote = []
        rotulos_lote = []
        mascaras = []
        posicoes = []
        for item in lote:
            ids = np.array(item["input_ids"], dtype=np.int64, copy=True)
            comp = int(item["length"])
            spans = [(int(a), int(b)) for a, b in item["spans"]]
            rotulos = np.full(maior, -100, dtype=np.int64)
            grupos: list[list[int]] = []
            for inicio, fim in spans:
                grupos.extend(grupos_palavra(ids, self.continua, inicio, fim, self.especiais))
            n_palavras = len(grupos)
            n_mascara = int(round(n_palavras * self.probabilidade)) if n_palavras else 0
            if n_mascara > 0:
                escolhas = rng.choice(n_palavras, size=min(n_mascara, n_palavras), replace=False)
                for qual in np.atleast_1d(escolhas):
                    sorteio = float(rng.random())
                    for pos in grupos[int(qual)]:
                        original = int(ids[pos])
                        rotulos[pos] = original
                        if sorteio < 0.8:
                            ids[pos] = self.mask_id
                        elif sorteio < 0.9:
                            ids[pos] = int(rng.integers(0, self.vocab))
            bloco, pos = mascara_blocos_e_posicoes(spans, comp, maior)
            entrada = np.full(maior, int(self.tokenizer.pad_token_id), dtype=np.int64)
            entrada[:comp] = ids[:comp]
            ids_lote.append(entrada)
            rotulos_lote.append(rotulos)
            mascaras.append(bloco)
            posicoes.append(pos)
        return {
            "input_ids": torch.tensor(np.stack(ids_lote), dtype=torch.long),
            "attention_mask": self._mascara_atencao(np.stack(mascaras)),
            "position_ids": torch.tensor(np.stack(posicoes), dtype=torch.long),
            "labels": torch.tensor(np.stack(rotulos_lote), dtype=torch.long),
        }

    def _mascara_atencao(self, pilha: Any) -> Any:
        """Máscara de bloco no formato que o Transformers instalado aceita.

        A série 5 trata máscara 2D/3D como padding e combina com `and` bit a bit.
        Float nesse caminho quebra na GPU (`bitwise_and_cuda` não existe para Float).
        Uma máscara 4D bool é devolvida como está: True atende, False bloqueia.
        A série 4 ainda espera 3D com 1 no que pode atender.
        """
        import torch

        if self._transformers_major >= 5:
            return torch.tensor(pilha > 0, dtype=torch.bool).unsqueeze(1)
        return torch.tensor(pilha, dtype=torch.float32)


def _carregar_bert_mlm(pasta: Path) -> tuple[Any, str]:
    from transformers import AutoConfig, AutoModel, BertForMaskedLM

    config = AutoConfig.from_pretrained(pasta)
    if getattr(config, "model_type", "") != "bert":
        raise SystemExit(f"O config em {pasta} não é BERT (model_type={config.model_type}).")
    if _tem_cabeca_mlm(pasta):
        modelo = BertForMaskedLM.from_pretrained(pasta)
        origem = "pesos_mlm_carregados"
    else:
        modelo = BertForMaskedLM(config)
        encoder = AutoModel.from_pretrained(pasta)
        modelo.bert.load_state_dict(encoder.state_dict(), strict=False)
        del encoder
        origem = "encoder_bertmodel_cabeca_mlm_nova"
    modelo.config.use_cache = False
    return modelo, origem


def _aplicar_expansao(modelo: Any, tokenizer: Any, tokenizer_base: Any, semente: int) -> dict[str, Any]:
    """Redimensiona a tabela e inicializa só as linhas que o vocabulário antigo não tinha."""
    import numpy as np
    import torch

    vocab_base = tokenizer_base.get_vocab()
    vocab_exp = tokenizer.get_vocab()
    estavel = prefixo_de_ids_estavel(vocab_base, vocab_exp)
    n_exp = len(tokenizer)
    entrada = modelo.get_input_embeddings()
    snapshot = entrada.weight.detach().cpu().clone()
    if int(entrada.weight.shape[0]) != n_exp:
        _resize_embeddings(modelo, n_exp)
    peso = modelo.get_input_embeddings().weight
    matriz = snapshot.float().numpy()
    rng = np.random.default_rng(semente)
    unk = tokenizer_base.unk_token
    por_subtoken = 0
    por_ruido = 0
    reescritos_conhecidos = 0
    with torch.no_grad():
        for peca, indice in vocab_exp.items():
            if peca in vocab_base:
                if not estavel:
                    origem = int(vocab_base[peca])
                    if origem < snapshot.shape[0]:
                        peso[int(indice)].copy_(snapshot[origem].to(peso.device))
                        reescritos_conhecidos += 1
                continue
            pecas = tokenizer_base.tokenize(peca)
            ids = [
                int(vocab_base[parte])
                for parte in pecas
                if parte in vocab_base and parte != unk
            ]
            vetor = vetor_token_novo(matriz, ids, rng)
            peso[int(indice)].copy_(torch.as_tensor(vetor, device=peso.device, dtype=peso.dtype))
            if ids:
                por_subtoken += 1
            else:
                por_ruido += 1
        vies = getattr(getattr(modelo, "cls", None), "predictions", None)
        if vies is not None and getattr(vies, "bias", None) is not None:
            if int(vies.bias.shape[0]) == n_exp:
                for peca, indice in vocab_exp.items():
                    if peca not in vocab_base:
                        vies.bias[int(indice)] = 0
        if hasattr(modelo, "tie_weights"):
            modelo.tie_weights()
    return {
        "prefixo_de_ids_estavel": estavel,
        "linhas_embeddings": int(peso.shape[0]),
        "inicializados_por_media_de_subtokens": por_subtoken,
        "inicializados_por_media_global_e_ruido": por_ruido,
        "tokens_conhecidos_realinhados": reescritos_conhecidos,
        "sigma_ruido": 0.01,
    }


def _resize_embeddings(modelo: Any, n: int) -> None:
    """Cresce a tabela sem a média automática do transformers.

    As linhas novas são reescritas em seguida pela média dos subtokens.
    `mean_resizing=True` calcularia essa média só para descartá-la.
    """
    fn = modelo.resize_token_embeddings
    try:
        nomes = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        nomes = {}
    if "mean_resizing" in nomes:
        fn(n, mean_resizing=False)
        return
    try:
        fn(n, mean_resizing=False)
    except TypeError:
        fn(n)


def _otimizador_dois_grupos(modelo: Any, lr: float, lr_embeddings: float, weight_decay: float = 0.01) -> Any:
    """AdamW com LR próprio para embeddings e cabeça MLM.

    Bias e LayerNorm ficam com weight decay 0, como o Trainer já faz no grupo único.
    O mesmo tensor amarrado (embedding e decoder) entra uma vez só.
    """
    import torch
    from torch import nn
    from transformers.trainer_pt_utils import get_parameter_names

    com_decay = set(get_parameter_names(modelo, [nn.LayerNorm]))
    com_decay = {nome for nome in com_decay if "bias" not in nome}
    vistos: set[int] = set()
    listas: dict[str, list[Any]] = {
        "encoder_decay": [],
        "encoder_nodecay": [],
        "emb_decay": [],
        "emb_nodecay": [],
    }
    for nome, param in modelo.named_parameters():
        if not param.requires_grad or id(param) in vistos:
            continue
        vistos.add(id(param))
        emb = ("word_embeddings" in nome) or ("cls.predictions" in nome)
        if emb and nome in com_decay:
            chave = "emb_decay"
        elif emb:
            chave = "emb_nodecay"
        elif nome in com_decay:
            chave = "encoder_decay"
        else:
            chave = "encoder_nodecay"
        listas[chave].append(param)
    especificacao = [
        {"params": listas["encoder_decay"], "lr": lr, "weight_decay": weight_decay},
        {"params": listas["encoder_nodecay"], "lr": lr, "weight_decay": 0.0},
        {"params": listas["emb_decay"], "lr": lr_embeddings, "weight_decay": weight_decay},
        {"params": listas["emb_nodecay"], "lr": lr_embeddings, "weight_decay": 0.0},
    ]
    especificacao = [grupo for grupo in especificacao if grupo["params"]]
    if torch.cuda.is_available():
        try:
            return torch.optim.AdamW(especificacao, fused=True)
        except (TypeError, RuntimeError):
            pass
    return torch.optim.AdamW(especificacao)


def _ultimo_checkpoint(pasta: Path) -> Path | None:
    if not pasta.is_dir():
        return None
    achados = []
    for item in pasta.iterdir():
        if not item.is_dir() or not item.name.startswith("checkpoint-"):
            continue
        sufixo = item.name.split("-", 1)[1]
        if not sufixo.isdigit():
            continue
        pesos = (item / "model.safetensors").is_file() or (item / "pytorch_model.bin").is_file()
        estado = (item / "trainer_state.json").is_file()
        if pesos and estado:
            achados.append((int(sufixo), item))
    if not achados:
        return None
    achados.sort()
    return achados[-1][1]


def _instalar_sinal(trainer: Any, relatorio: Any) -> None:
    ocupado = {"valor": False}

    def handler(signum: int, _frame: Any) -> None:
        if ocupado["valor"]:
            raise SystemExit(128 + int(signum))
        ocupado["valor"] = True
        print(f"Sinal {signum}. Gravando checkpoint em {trainer.args.output_dir}.", flush=True)
        try:
            if relatorio is not None:
                relatorio.fechar(parcial=True, desenhar=True)
        except Exception as exc:
            print(f"Falha ao gravar o relatório: {exc}", flush=True)
        try:
            if trainer.optimizer is not None:
                try:
                    trainer._save_checkpoint(trainer.model, trial=None)
                except TypeError:
                    trainer._save_checkpoint(trainer.model)
            else:
                trainer.save_model()
        except Exception as exc:
            print(f"Falha ao gravar o checkpoint: {exc}", flush=True)
        raise SystemExit(128 + int(signum))

    for nome in ("SIGTERM", "SIGHUP", "SIGINT"):
        codigo = getattr(signal, nome, None)
        if codigo is None:
            continue
        # nohup deixa SIGHUP ignorado. Reinstalar o handler desfaria isso
        # e a queda do SSH encerraria o treino.
        if signal.getsignal(codigo) == signal.SIG_IGN:
            continue
        signal.signal(codigo, handler)


def _argumentos_treino(pedidos: dict[str, Any]) -> Any:
    from transformers import TrainingArguments

    assinatura = inspect.signature(TrainingArguments.__init__)
    nomes = set(assinatura.parameters)
    if "eval_strategy" not in nomes and "evaluation_strategy" in nomes and "eval_strategy" in pedidos:
        pedidos["evaluation_strategy"] = pedidos.pop("eval_strategy")
    filtrados = {chave: valor for chave, valor in pedidos.items() if chave in nomes}
    return TrainingArguments(**filtrados)


def _ler_jsonl(caminho: Path) -> list[dict[str, Any]]:
    if not caminho.is_file():
        return []
    linhas = []
    for bruta in caminho.read_text(encoding="utf-8").splitlines():
        bruta = bruta.strip()
        if not bruta:
            continue
        try:
            item = json.loads(bruta)
        except json.JSONDecodeError:
            continue
        if isinstance(item, dict):
            linhas.append(item)
    return linhas


def _deduplicar_pontos(linhas: list[dict[str, Any]]) -> list[dict[str, Any]]:
    ultimo: dict[tuple[Any, ...], dict[str, Any]] = {}
    ordem: list[tuple[Any, ...]] = []
    for item in linhas:
        chave = (item.get("step"), item.get("fase"), "val" if "eval_loss" in item else "treino")
        if chave not in ultimo:
            ordem.append(chave)
        ultimo[chave] = item
    return [ultimo[chave] for chave in ordem]


def _desenhar_curvas(pontos: list[dict[str, Any]], caminho: Path) -> bool:
    treino = [p for p in pontos if "loss" in p]
    if len(treino) < 2:
        return False
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return False
    passos = [int(p["step"]) for p in treino]
    perdas = [float(p["loss"]) for p in treino]
    lrs = [float(p["learning_rate"]) for p in treino if "learning_rate" in p]
    passos_lr = [int(p["step"]) for p in treino if "learning_rate" in p]
    figura, eixos = plt.subplots(2, 1, figsize=(8, 6), sharex=True)
    eixos[0].plot(passos, perdas, color="#1f4e79")
    eixos[0].set_ylabel("loss")
    eixos[0].set_title("Loss de treino")
    if passos_lr:
        eixos[1].plot(passos_lr, lrs, color="#b85c38")
    eixos[1].set_ylabel("learning rate")
    eixos[1].set_xlabel("passo")
    eixos[1].set_title("Queda do learning rate")
    figura.tight_layout()
    caminho.parent.mkdir(parents=True, exist_ok=True)
    figura.savefig(caminho, dpi=120)
    plt.close(figura)
    return True


class _RelatorioCurvas:
    """Grava a curva de loss, a queda do LR e a área sob a curva de treino."""

    def __init__(self, pasta: Path, plano: dict[str, Any], tokens: Any) -> None:
        self.pasta = Path(pasta)
        self.plano = plano
        self.tokens = tokens
        self.fase = "treino"
        self.t0 = time.perf_counter()
        self.tokens_no_inicio = 0
        self.pico_vram = 0
        self.perplexidade_inicial: float | None = None
        self.jsonl = self.pasta / "curvas_treino.jsonl"

    def on_log(self, logs: dict[str, Any] | None, state: Any) -> None:
        if not logs:
            return
        ponto: dict[str, Any] = {"step": int(getattr(state, "global_step", 0) or 0), "fase": self.fase}
        epoca = getattr(state, "epoch", None)
        if epoca is not None:
            ponto["epoch"] = float(epoca)
        for chave in ("loss", "grad_norm", "learning_rate", "eval_loss", "eval_runtime", "train_loss", "train_runtime"):
            valor = logs.get(chave)
            if isinstance(valor, bool) or valor is None:
                continue
            if isinstance(valor, (int, float)):
                ponto[chave] = float(valor)
        if "eval_loss" in ponto:
            ponto["perplexidade"] = float(math.exp(min(ponto["eval_loss"], 40.0)))
        self._vram()
        self.pasta.mkdir(parents=True, exist_ok=True)
        with self.jsonl.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(ponto, ensure_ascii=False) + "\n")
            handle.flush()
        self.fechar(parcial=True)

    def marcar_inicio_treino(self) -> None:
        self.t0 = time.perf_counter()
        self.tokens_no_inicio = 0 if self.tokens is None else int(self.tokens.value)
        self.fase = "treino"

    def _vram(self) -> None:
        try:
            import torch

            if torch.cuda.is_available():
                self.pico_vram = max(self.pico_vram, int(torch.cuda.max_memory_allocated()))
        except Exception:
            return

    def fechar(self, parcial: bool = False, desenhar: bool | None = None) -> dict[str, Any]:
        pontos = _deduplicar_pontos(_ler_jsonl(self.jsonl))
        treino = [p for p in pontos if "loss" in p]
        curva = area_sob_curva([(p["step"], p["loss"]) for p in treino])
        lrs = [float(p["learning_rate"]) for p in treino if "learning_rate" in p]
        vals = [p for p in pontos if "perplexidade" in p and p.get("fase") != "inicio"]
        inicio = [p for p in pontos if p.get("fase") == "inicio" and "perplexidade" in p]
        decorrido = max(1e-6, time.perf_counter() - self.t0)
        tokens = 0 if self.tokens is None else int(self.tokens.value)
        tokens_treino = max(0, tokens - self.tokens_no_inicio)
        resumo = {
            "parcial": parcial,
            "plano": self.plano,
            "n_pontos": len(pontos),
            "auc_loss": curva["auc"],
            "auc_loss_por_passo": curva["auc_por_unidade_x"],
            "learning_rate_maximo_observado": max(lrs) if lrs else None,
            "learning_rate_final_observado": lrs[-1] if lrs else None,
            "queda_learning_rate": (max(lrs) - lrs[-1]) if lrs else None,
            "perplexidade_inicial": self.perplexidade_inicial if self.perplexidade_inicial is not None else (inicio[-1]["perplexidade"] if inicio else None),
            "perplexidade_validacao": vals[-1]["perplexidade"] if vals else None,
            "eval_loss_validacao": vals[-1].get("eval_loss") if vals else None,
            "tokens_uteis": tokens_treino,
            "tokens_uteis_por_segundo": tokens_treino / decorrido,
            "pico_vram_bytes": self.pico_vram,
            "pico_vram_gib": self.pico_vram / (1024 ** 3) if self.pico_vram else 0.0,
            "pontos": pontos,
        }
        _gravar_json(self.pasta / "relatorio_treino.json", resumo)
        self._csv(pontos)
        png = self.pasta / "curvas_treino.png"
        quer_png = (not parcial) if desenhar is None else bool(desenhar)
        tem_png = _desenhar_curvas(pontos, png) if quer_png else False
        self._markdown(resumo, tem_png)
        return resumo

    def _csv(self, pontos: list[dict[str, Any]]) -> None:
        caminho = self.pasta / "curvas_treino.csv"
        campos = ["step", "epoch", "fase", "loss", "learning_rate", "grad_norm", "eval_loss", "perplexidade"]
        tmp = caminho.with_name(f".{caminho.name}.{os.getpid()}.tmp")
        with tmp.open("w", encoding="utf-8", newline="") as handle:
            escritor = csv.DictWriter(handle, fieldnames=campos, extrasaction="ignore")
            escritor.writeheader()
            for ponto in pontos:
                escritor.writerow(ponto)
        os.replace(tmp, caminho)

    def _markdown(self, resumo: dict[str, Any], tem_png: bool) -> None:
        plano = self.plano or {}
        linhas = [
            "# Relatório do DAPT BERT",
            "",
            f"- Arquitetura: {plano.get('arquitetura')} (`hidden_size` {plano.get('hidden_size')}).",
            f"- Lote efetivo: {plano.get('batch_efetivo')}. Passos previstos: {plano.get('total_steps')}.",
            f"- Learning rate de pico: {plano.get('learning_rate')}. Embeddings: {plano.get('learning_rate_embeddings')}.",
            f"- Warmup: {plano.get('warmup_steps')} passos. Scheduler: {plano.get('lr_scheduler_type')} até {plano.get('lr_minimo')}.",
            f"- Área sob a curva de loss (loss × passo, não é AUC de classificação): {resumo['auc_loss']:.6g}.",
            f"- Loss média ao longo dos passos: {resumo['auc_loss_por_passo']:.6g}.",
            f"- Learning rate máximo observado: {resumo['learning_rate_maximo_observado']}.",
            f"- Learning rate no último ponto: {resumo['learning_rate_final_observado']}.",
            f"- Queda do learning rate: {resumo['queda_learning_rate']}.",
            f"- Perplexidade inicial: {resumo['perplexidade_inicial']}.",
            f"- Perplexidade de validação: {resumo['perplexidade_validacao']}.",
            f"- Tokens úteis por segundo: {resumo['tokens_uteis_por_segundo']:.4g}.",
            f"- Pico de VRAM: {resumo['pico_vram_gib']:.3f} GiB.",
            "",
        ]
        if tem_png:
            linhas.append("Figura: `curvas_treino.png` (loss e queda do learning rate).")
            linhas.append("")
        linhas.append("Série completa: `curvas_treino.csv`.")
        linhas.append("")
        linhas.append("| passo | loss | learning rate |")
        linhas.append("| ---: | ---: | ---: |")
        treino = [p for p in resumo["pontos"] if "loss" in p]
        if len(treino) > 16:
            indice = [int(round(i * (len(treino) - 1) / 15)) for i in range(16)]
            amostra = [treino[i] for i in sorted(set(indice))]
        else:
            amostra = treino
        for ponto in amostra:
            lr = ponto.get("learning_rate", "")
            linhas.append(f"| {ponto.get('step')} | {ponto.get('loss'):.6g} | {lr} |")
        _gravar_json_texto(self.pasta / "relatorio_treino.md", "\n".join(linhas) + "\n")


def _gravar_json_texto(caminho: Path, texto: str) -> None:
    caminho.parent.mkdir(parents=True, exist_ok=True)
    tmp = caminho.with_name(f".{caminho.name}.{os.getpid()}.tmp")
    tmp.write_text(texto, encoding="utf-8")
    os.replace(tmp, caminho)


def conferir(args: argparse.Namespace) -> dict[str, Any]:
    manifesto = validar_pasta_dataset(args.dataset)
    config_caminho = args.modelo / "config.json"
    if not config_caminho.is_file():
        raise SystemExit(f"config.json ausente em {args.modelo}")
    if not (args.modelo / "model.safetensors").is_file() and not (args.modelo / "pytorch_model.bin").is_file():
        raise SystemExit(f"Não há model.safetensors nem pytorch_model.bin em {args.modelo}")
    config = json.loads(config_caminho.read_text(encoding="utf-8"))
    vocab_treino = ler_vocab_tokenizer_json(args.tokenizador)
    n_treino = tamanho_vocab(vocab_treino)
    n_modelo = int(config.get("vocab_size", 0))
    receita = manifesto.get("receita") or {}
    janelas = sum(int(item.get("n_janelas", 0)) for item in manifesto.get("buckets_treino") or [])
    janelas_val = sum(int(item.get("n_janelas", 0)) for item in manifesto.get("buckets_validacao") or [])
    relatorio: dict[str, Any] = {
        "dataset": str(args.dataset),
        "janelas_treino": janelas,
        "janelas_validacao": janelas_val,
        "max_length_manifesto": receita.get("max_length"),
        "max_position_embeddings": config.get("max_position_embeddings"),
        "vocab_tokenizador": n_treino,
        "vocab_config_modelo": n_modelo,
        "checkpoint_tem_cabeca_mlm": _tem_cabeca_mlm(args.modelo),
        "vocab_estendido": bool(args.vocab_estendido),
        "epocas": args.epocas,
        "batch": args.batch,
        "accum": args.accum,
        "workers": args.workers,
        "checkpoint_gradiente": not args.sem_grad_checkpointing,
        "mistura_apos_primeira_epoca": args.epocas > 1 and not args.sem_mistura,
        "host_demiurgo": em_demiurgo(),
    }
    n_novos = 0
    if args.vocab_estendido:
        if args.tokenizador_base is None:
            raise SystemExit("--vocab-estendido exige --tokenizador-base com o vocabulário anterior à expansão.")
        vocab_base = ler_vocab_tokenizer_json(args.tokenizador_base)
        relatorio["expansao"] = plano_expansao(vocab_base, vocab_treino)
        relatorio["prefixo_de_ids_estavel"] = prefixo_de_ids_estavel(vocab_base, vocab_treino)
        n_novos = int(relatorio["expansao"]["tokens_novos"])
    elif n_modelo != n_treino:
        raise SystemExit(
            f"O modelo tem vocab_size {n_modelo} e o tokenizador tem {n_treino}. "
            "Passe --vocab-estendido e --tokenizador-base para resize com inicialização informada."
        )
    max_pos = int(config.get("max_position_embeddings") or 0)
    max_janela = int(receita.get("max_length") or max_pos)
    if max_pos and max_janela > max_pos:
        raise SystemExit(
            f"A janela do manifesto ({max_janela}) passa de max_position_embeddings ({max_pos})."
        )
    janelas_plano = janelas if args.limite_janelas <= 0 else min(janelas, args.limite_janelas)
    relatorio["plano"] = compilar_hiperparametros(
        config,
        janelas_plano,
        args.batch,
        args.accum,
        args.epocas,
        bool(args.vocab_estendido),
        n_tokens_novos=n_novos,
        lr_manual=args.lr,
        n_gpus=1,
        mult_embeddings=args.mult_embeddings,
    )
    print(json.dumps(relatorio, ensure_ascii=False, indent=2))
    return relatorio


def executar(args: argparse.Namespace) -> None:
    import numpy as np
    import torch
    from torch.utils.data import Sampler
    from transformers import AutoTokenizer, Trainer, TrainerCallback

    configurar_multiprocessamento()
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    try:
        torch.set_float32_matmul_precision("high")
    except Exception:
        pass

    relatorio = conferir(args)
    tokenizer = AutoTokenizer.from_pretrained(
        args.tokenizador, use_fast=True, do_lower_case=False, local_files_only=True
    )
    if tokenizer.mask_token_id is None or tokenizer.cls_token_id is None or tokenizer.sep_token_id is None:
        raise SystemExit("O tokenizador BERT precisa de CLS, SEP e MASK.")
    modelo, origem_pesos = _carregar_bert_mlm(args.modelo)
    init_info: dict[str, Any] = {"aplicada": False}
    if args.vocab_estendido:
        tokenizer_base = AutoTokenizer.from_pretrained(
            args.tokenizador_base, use_fast=True, do_lower_case=False, local_files_only=True
        )
        init_info = _aplicar_expansao(modelo, tokenizer, tokenizer_base, args.seed)
        init_info["aplicada"] = True
    elif modelo.get_input_embeddings().num_embeddings != len(tokenizer):
        raise SystemExit(
            "Tamanho do embedding difere do tokenizador. Use --vocab-estendido para não "
            "inicializar as linhas novas com ruído puro."
        )

    class _Corte:
        def __init__(self, base: Any, n: int) -> None:
            self.base = base
            self.n = min(n, len(base))

        def __len__(self) -> int:
            return self.n

        def __getitem__(self, indice: int) -> dict[str, Any]:
            return self.base[indice]

    treino: Any = CorpusBuckets(args.dataset, "treino")
    if args.limite_janelas > 0:
        treino = _Corte(treino, args.limite_janelas)
    if len(treino) < 1:
        raise SystemExit("O split de treino não tem janelas.")
    validacao = CorpusBuckets(args.dataset, "validacao")
    tem_val = len(validacao) > 0 and args.limite_janelas <= 0
    misturar = args.epocas > 1 and not args.sem_mistura
    plano = relatorio["plano"]
    # Valor compartilhado: os workers do DataLoader leem a época da máscara
    # mesmo com persistent_workers. O amostrador lê o mesmo relógio.
    epoca = mp.Value("i", 0)
    tokens = mp.Value("q", 0)

    class AmostradorEpocas(Sampler[int]):
        def __init__(self, n: int, semente: int, mistura: bool) -> None:
            self.n = n
            self.semente = semente
            self.mistura = mistura

        def __iter__(self):
            return iter(indices_epoca(self.n, int(epoca.value), self.semente, self.mistura))

        def __len__(self) -> int:
            return self.n

    class _Treinador(Trainer):
        def _get_train_sampler(self, train_dataset=None):  # type: ignore[override]
            base = train_dataset if train_dataset is not None else self.train_dataset
            return AmostradorEpocas(len(base), args.seed, misturar)

        def create_optimizer(self):  # type: ignore[override]
            if self.optimizer is not None:
                return self.optimizer
            if abs(float(plano["mult_embeddings"]) - 1.0) < 1e-12:
                return super().create_optimizer()
            self.optimizer = _otimizador_dois_grupos(
                self.model,
                lr=float(plano["learning_rate"]),
                lr_embeddings=float(plano["learning_rate_embeddings"]),
                weight_decay=float(plano["weight_decay"]),
            )
            return self.optimizer

    curvas = _RelatorioCurvas(args.saida, plano, tokens)

    class _SincronizaEpoca(TrainerCallback):
        def on_epoch_begin(self, argumentos, estado, controle, **kwargs):  # type: ignore[no-untyped-def]
            bruto = getattr(estado, "epoch", None)
            if bruto is None:
                return
            epoca.value = int(float(bruto))

        def on_train_begin(self, argumentos, estado, controle, **kwargs):  # type: ignore[no-untyped-def]
            curvas.marcar_inicio_treino()

        def on_log(self, argumentos, estado, controle, logs=None, **kwargs):  # type: ignore[no-untyped-def]
            curvas.on_log(logs, estado)

    usar_bf16 = bool(torch.cuda.is_available() and torch.cuda.is_bf16_supported())
    usar_fp16 = bool(torch.cuda.is_available() and not usar_bf16)
    pedidos = {
        "output_dir": str(args.cache_checkpoint),
        "num_train_epochs": args.epocas,
        "per_device_train_batch_size": args.batch,
        "per_device_eval_batch_size": args.batch,
        "gradient_accumulation_steps": args.accum,
        "learning_rate": float(plano["learning_rate"]),
        "weight_decay": float(plano["weight_decay"]),
        "warmup_steps": int(plano["warmup_steps"]),
        "lr_scheduler_type": plano["lr_scheduler_type"],
        "max_grad_norm": 1.0,
        "bf16": usar_bf16,
        "fp16": usar_fp16,
        "gradient_checkpointing": not args.sem_grad_checkpointing,
        "gradient_checkpointing_kwargs": {"use_reentrant": False},
        "eval_strategy": "epoch" if tem_val else "no",
        "save_strategy": "steps",
        "save_steps": args.save_steps,
        "save_total_limit": 2,
        "save_safetensors": True,
        "logging_steps": min(50, args.save_steps),
        "logging_first_step": True,
        "dataloader_num_workers": args.workers,
        "dataloader_pin_memory": bool(torch.cuda.is_available()),
        "dataloader_persistent_workers": args.workers > 0,
        "seed": args.seed,
        "report_to": "none",
        "remove_unused_columns": False,
        "optim": "adamw_torch_fused" if torch.cuda.is_available() else "adamw_torch",
    }
    if args.workers > 0:
        pedidos["dataloader_prefetch_factor"] = 4
    treinamento = _argumentos_treino(pedidos)
    collator = CollatorMlBlocos(
        tokenizer,
        probabilidade=args.prob_mascara,
        semente=args.seed,
        epoca=epoca,
        tokens=tokens,
    )
    trainer = _Treinador(
        model=modelo,
        args=treinamento,
        train_dataset=treino,
        eval_dataset=validacao if tem_val else None,
        data_collator=collator,
        callbacks=[_SincronizaEpoca()],
    )
    _instalar_sinal(trainer, curvas)
    ultimo = _ultimo_checkpoint(args.cache_checkpoint)
    if ultimo is not None:
        estado_previo = json.loads((ultimo / "trainer_state.json").read_text(encoding="utf-8"))
        epoca.value = int(float(estado_previo.get("epoch") or 0))
        print(f"Retomando de {ultimo} na época {int(epoca.value)}.", flush=True)
    receita = {
        "origem_pesos": origem_pesos,
        "inicializacao_embeddings": init_info,
        "conferencia": relatorio,
        "mistura_apos_primeira_epoca": misturar,
        "prob_mascara": args.prob_mascara,
        "bf16": usar_bf16,
        "fp16": usar_fp16,
        "checkpoint_gradiente": not args.sem_grad_checkpointing,
        "save_steps": args.save_steps,
        "numpy": np.__version__,
    }
    _gravar_json(args.saida / "receita_treino.json", receita)
    print(
        f"Janelas de treino: {len(treino)}. Validação de época: {len(validacao) if tem_val else 0}. "
        f"LR {plano['learning_rate']}. Warmup {plano['warmup_steps']} passos. "
        f"Cosseno até 0 em {plano['total_steps']} passos. Lote efetivo {plano['batch_efetivo']}.",
        flush=True,
    )
    print(plano["aviso_lote"], flush=True)
    if misturar:
        print("Época 1 na ordem dos buckets. Da época 2 em diante as janelas são embaralhadas.", flush=True)
    else:
        print("Ordem dos buckets preservada em todas as épocas.", flush=True)
    if args.avaliar_inicio > 0 and len(validacao) > 0:
        n_inicio = min(len(validacao), args.avaliar_inicio * args.batch)
        anterior = trainer.eval_dataset
        trainer.eval_dataset = _Corte(validacao, n_inicio)
        curvas.fase = "inicio"
        saida_eval = trainer.evaluate()
        trainer.eval_dataset = anterior
        curvas.fase = "treino"
        perda = saida_eval.get("eval_loss") if isinstance(saida_eval, dict) else None
        if perda is not None:
            curvas.perplexidade_inicial = float(math.exp(min(float(perda), 40.0)))
            print(f"Perplexidade inicial ({n_inicio} janelas): {curvas.perplexidade_inicial:.4f}", flush=True)
    trainer.train(resume_from_checkpoint=str(ultimo) if ultimo is not None else None)
    trainer.save_model(str(args.saida))
    tokenizer.save_pretrained(args.saida)
    fechado = curvas.fechar(parcial=False)
    receita["concluido"] = True
    receita["auc_loss"] = fechado["auc_loss"]
    receita["auc_loss_por_passo"] = fechado["auc_loss_por_passo"]
    receita["queda_learning_rate"] = fechado["queda_learning_rate"]
    receita["perplexidade_inicial"] = fechado["perplexidade_inicial"]
    receita["perplexidade_validacao"] = fechado["perplexidade_validacao"]
    receita["tokens_uteis_por_segundo"] = fechado["tokens_uteis_por_segundo"]
    receita["pico_vram_gib"] = fechado["pico_vram_gib"]
    _gravar_json(args.saida / "receita_treino.json", receita)
    print(f"Modelo final em {args.saida}", flush=True)
    print(f"Curvas em {args.saida / 'relatorio_treino.md'}", flush=True)


def construir_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="DAPT BERT sobre buckets do dataset_creator.")
    parser.add_argument("--tokenizador", type=Path, required=True, help="Pasta do tokenizador usado nos buckets.")
    parser.add_argument("--modelo", type=Path, required=True, help="Pasta com config.json e model.safetensors.")
    parser.add_argument("--dataset", type=Path, required=True, help="Pasta --saida do dataset_creator_bert_mlm.")
    parser.add_argument("--cache-checkpoint", type=Path, required=True, help="Checkpoints intermediários a cada N passos.")
    parser.add_argument("--saida", type=Path, required=True, help="Pasta do modelo final.")
    parser.add_argument("--tokenizador-base", type=Path, default=None, help="Vocabulário anterior, obrigatório com --vocab-estendido.")
    parser.add_argument("--vocab-estendido", action="store_true", help="Resize e inicialização informada dos tokens novos.")
    parser.add_argument("--epocas", type=int, default=1)
    parser.add_argument("--sem-mistura", action="store_true", help="Não embaralha as janelas a partir da segunda época.")
    parser.add_argument("--batch", type=int, default=2, help="Lote por passo. Em GPU de até 40 GB use 8.")
    parser.add_argument("--accum", type=int, default=8, help="Acumulação. Com batch 8, 8 dá lote efetivo 64.")
    parser.add_argument("--lr", type=float, default=None, help="Pico do learning rate. Omita para o compilador calcular.")
    parser.add_argument("--mult-embeddings", type=float, default=1.0, help="LR dos embeddings e da cabeça MLM, em múltiplos do pico. Padrão 1.")
    parser.add_argument("--sem-grad-checkpointing", action="store_true", help="Desliga o checkpoint de gradiente. Só depois da sonda de VRAM.")
    parser.add_argument("--prob-mascara", type=float, default=0.15)
    parser.add_argument("--save-steps", type=int, default=PASSOS_CHECKPOINT)
    parser.add_argument("--workers", type=int, default=2, help="Workers do DataLoader. Em GPU alugada use 4.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limite-janelas", type=int, default=0, help="Corta o treino nas N primeiras janelas e não avalia a época inteira.")
    parser.add_argument("--avaliar-inicio", type=int, default=0, help="Lotes de validação antes do treino, para a perplexidade inicial. 0 desliga.")
    parser.add_argument("--conferir", action="store_true", help="Só valida pastas, vocabulário e o plano de hiperparâmetros.")
    parser.add_argument("--executar", action="store_true", help="Roda o treino. Sem esta flag o script não altera pesos.")
    return parser


def main() -> None:
    args = construir_parser().parse_args()
    if args.epocas < 1:
        raise SystemExit("--epocas começa em 1.")
    if args.batch < 1 or args.accum < 1:
        raise SystemExit("--batch e --accum começam em 1.")
    if args.mult_embeddings <= 0:
        raise SystemExit("--mult-embeddings é um multiplicador positivo.")
    if args.workers < 0 or args.avaliar_inicio < 0 or args.limite_janelas < 0:
        raise SystemExit("--workers, --avaliar-inicio e --limite-janelas começam em 0.")
    if args.save_steps < 1:
        raise SystemExit("--save-steps começa em 1.")
    if args.conferir and not args.executar:
        conferir(args)
        return
    if not args.executar:
        construir_parser().print_help()
        print("\nUse --conferir para validar as pastas ou --executar para treinar.")
        return
    if em_demiurgo():
        raise SystemExit(
            "O Demiurgo-dev não roda este DAPT (GPU de 6 GB). "
            "--conferir funciona aqui. O treino fica no Neuron ou numa GPU alugada (RunCrate, RunPod)."
        )
    executar(args)


if __name__ == "__main__":
    main()
