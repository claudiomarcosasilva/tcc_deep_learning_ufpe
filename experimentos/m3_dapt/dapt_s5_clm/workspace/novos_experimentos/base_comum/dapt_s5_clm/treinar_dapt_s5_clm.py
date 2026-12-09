#!/usr/bin/env python3
"""DAPT causal do S5-nano a partir dos buckets do dataset_creator_qwen_clm.

O dataset já está tokenizado. Este script não relê os JSONs e não baixa o
peso em `--conferir`. `--executar` baixa `maritaca-ai/S5-nano` se ainda não
estiver no cache, treina LoRA em bf16 e grava o modelo fundido em `--saida`.

A visão fica congelada e fora da GPU. Os embeddings amarrados não recebem
adaptador. O packing do manifesto tem de ser `doc_sentences`: o DeltaNet não
zera o estado com máscara de atenção.

Exemplo na L40 (48 GB), uma época, lote efetivo 32:

    python3 novos_experimentos/base_comum/dapt_s5_clm/treinar_dapt_s5_clm.py \
      --dataset /srv/refator/trabalho_tcc_deep/resumo_experimentos/base_comum/dataset_creator/buckets_s5_clm_4k \
      --tokenizador maritaca-ai/S5-nano \
      --modelo maritaca-ai/S5-nano \
      --cache-checkpoint /srv/refator/trabalho_tcc_deep/resumo_experimentos/base_comum/dapt_s5_clm/checkpoints \
      --saida /srv/refator/trabalho_tcc_deep/resumo_experimentos/base_comum/dapt_s5_clm/modelo \
      --epocas 1 --batch 1 --accum 32 --workers 4 --confirmar --executar

`--conferir` só lê o manifesto e imprime o plano. Não carrega pesos.
"""

from __future__ import annotations

import argparse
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
    FRACA_MIN_LR,
    CorpusBuckets,
    amarracao_pedida_config,
    area_sob_curva,
    compilar_hiperparametros,
    contrato_clm,
    eh_visao,
    indices_epoca,
    ler_config_local,
    lr_ibrahim,
    validar_pasta_dataset,
    vocab_do_config,
)

PASSOS_CHECKPOINT = 500
FOLHAS_FORA = {"embed_tokens", "lm_head", "wte", "wpe"}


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
    if sys.version_info >= (3, 14) and sys.platform.startswith("linux"):
        if mp.get_start_method(allow_none=True) != "fork":
            try:
                mp.set_start_method("fork", force=True)
            except RuntimeError:
                pass


def recusar_destino(caminho: Path) -> None:
    texto = str(Path(caminho).resolve())
    for proibido in ("dados_experimentos", "/datasets", "/volume/sdb2"):
        if proibido in texto:
            raise SystemExit(
                f"Destino proibido ({caminho}). Grave em resumo_experimentos/ ou na pasta de cache da GPU."
            )


def _gravar_json(caminho: Path, payload: dict[str, Any]) -> None:
    caminho.parent.mkdir(parents=True, exist_ok=True)
    temporario = caminho.with_suffix(caminho.suffix + ".tmp")
    temporario.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(temporario, caminho)


def _argumentos_treino(pedidos: dict[str, Any]) -> Any:
    from transformers import TrainingArguments

    assinatura = inspect.signature(TrainingArguments.__init__)
    nomes = set(assinatura.parameters)
    if "eval_strategy" not in nomes and "evaluation_strategy" in nomes and "eval_strategy" in pedidos:
        pedidos["evaluation_strategy"] = pedidos.pop("eval_strategy")
    filtrados = {chave: valor for chave, valor in pedidos.items() if chave in nomes}
    return TrainingArguments(**filtrados)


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
        estado = (item / "trainer_state.json").is_file()
        pesos = (item / "adapter_model.safetensors").is_file() or (item / "model.safetensors").is_file()
        if pesos and estado:
            achados.append((int(sufixo), item))
    if not achados:
        return None
    achados.sort()
    return achados[-1][1]


class _RelatorioCurvas:
    def __init__(self, pasta: Path, plano: dict[str, Any], tokens: Any) -> None:
        self.pasta = Path(pasta)
        self.plano = plano
        self.tokens = tokens
        self.pontos: list[dict[str, Any]] = []
        self.inicio = time.time()
        self.perplexidade_inicial: float | None = None
        self.perplexidade_validacao: float | None = None
        self.fase = "treino"

    def on_log(self, logs: dict[str, Any] | None, estado: Any) -> None:
        if not logs:
            return
        ponto: dict[str, Any] = {
            "step": int(getattr(estado, "global_step", 0) or 0),
            "fase": self.fase,
        }
        if "loss" in logs:
            ponto["loss"] = float(logs["loss"])
        if "eval_loss" in logs:
            ponto["eval_loss"] = float(logs["eval_loss"])
            self.perplexidade_validacao = float(math.exp(min(float(logs["eval_loss"]), 40.0)))
            ponto["perplexidade"] = self.perplexidade_validacao
        if "learning_rate" in logs:
            ponto["learning_rate"] = float(logs["learning_rate"])
        if len(ponto) > 2:
            self.pontos.append(ponto)
            self._anexar(ponto)

    def _anexar(self, ponto: dict[str, Any]) -> None:
        self.pasta.mkdir(parents=True, exist_ok=True)
        with (self.pasta / "curvas_treino.jsonl").open("a", encoding="utf-8") as saida:
            saida.write(json.dumps(ponto, ensure_ascii=False) + "\n")

    def fechar(self, parcial: bool) -> dict[str, Any]:
        perdas = [(p["step"], p["loss"]) for p in self.pontos if "loss" in p]
        lrs = [p["learning_rate"] for p in self.pontos if "learning_rate" in p]
        area = area_sob_curva(perdas)
        queda = None
        if len(lrs) >= 2 and lrs[0] > 0:
            queda = (lrs[0] - lrs[-1]) / lrs[0]
        decorrido = max(1e-6, time.time() - self.inicio)
        tokens = int(self.tokens.value) if self.tokens is not None else 0
        pico = None
        try:
            import torch

            if torch.cuda.is_available():
                pico = round(torch.cuda.max_memory_allocated() / (1024**3), 3)
        except Exception:
            pico = None
        resumo = {
            "parcial": parcial,
            "auc_loss": area["auc"],
            "auc_loss_por_passo": area["auc_por_unidade_x"],
            "queda_learning_rate": queda,
            "perplexidade_inicial": self.perplexidade_inicial,
            "perplexidade_validacao": self.perplexidade_validacao,
            "tokens_uteis_por_segundo": tokens / decorrido,
            "pico_vram_gib": pico,
            "passos_registrados": len(self.pontos),
        }
        _gravar_json(self.pasta / "relatorio_treino.json", resumo)
        linhas = [
            "# Relatório do DAPT S5-nano",
            "",
            f"- Área sob a curva de loss: {area['auc']:.6f}",
            f"- Queda do learning rate: {queda if queda is not None else 'sem dois pontos'}",
            f"- Perplexidade inicial: {self.perplexidade_inicial}",
            f"- Perplexidade de validação: {self.perplexidade_validacao}",
            f"- Tokens úteis por segundo: {resumo['tokens_uteis_por_segundo']:.2f}",
            f"- Pico de VRAM (GiB): {pico}",
            "",
            "A área é o trapézio da loss de treino ao longo dos passos. Não é AUC de classificação.",
        ]
        caminho_md = self.pasta / "relatorio_treino.md"
        temporario = caminho_md.with_suffix(".md.tmp")
        self.pasta.mkdir(parents=True, exist_ok=True)
        temporario.write_text("\n".join(linhas) + "\n", encoding="utf-8")
        os.replace(temporario, caminho_md)
        return resumo


def _instalar_sinal(trainer: Any, relatorio: _RelatorioCurvas) -> None:
    ocupado = {"valor": False}

    def handler(signum: int, _frame: Any) -> None:
        if ocupado["valor"]:
            raise SystemExit(128 + int(signum))
        ocupado["valor"] = True
        print(f"Sinal {signum}. Gravando checkpoint em {trainer.args.output_dir}.", flush=True)
        try:
            relatorio.fechar(parcial=True)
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
        if signal.getsignal(codigo) == signal.SIG_IGN:
            continue
        signal.signal(codigo, handler)


class CollatorCausal:
    """Uma janela, um documento. Padding à direita. Perda causal, pad em -100."""

    def __init__(self, pad_id: int, tokens: Any) -> None:
        self.pad_id = int(pad_id)
        self.tokens = tokens

    def __call__(self, exemplos: list[dict[str, Any]]) -> dict[str, Any]:
        import torch

        if not exemplos:
            raise ValueError("Lote vazio.")
        for exemplo in exemplos:
            spans = exemplo.get("spans") or []
            if len(spans) > 1:
                raise SystemExit(
                    "Janela com mais de um documento. O estado do DeltaNet vazaria. "
                    "O manifesto precisa de packing doc_sentences."
                )
        maior = max(int(exemplo["input_ids"].shape[0]) for exemplo in exemplos)
        lote = len(exemplos)
        ids = torch.full((lote, maior), self.pad_id, dtype=torch.long)
        mascara = torch.zeros((lote, maior), dtype=torch.long)
        rotulos = torch.full((lote, maior), -100, dtype=torch.long)
        uteis = 0
        for i, exemplo in enumerate(exemplos):
            bruto = exemplo["input_ids"]
            n = int(bruto.shape[0])
            if n < 2:
                continue
            faixa = torch.as_tensor(bruto, dtype=torch.long)
            ids[i, :n] = faixa
            mascara[i, :n] = 1
            rotulos[i, :n] = faixa
            uteis += n
        if self.tokens is not None:
            with self.tokens.get_lock():
                self.tokens.value += int(uteis)
        return {"input_ids": ids, "attention_mask": mascara, "labels": rotulos}


def conferir(args: argparse.Namespace) -> dict[str, Any]:
    recusar_destino(args.saida)
    if args.cache_checkpoint is not None:
        recusar_destino(args.cache_checkpoint)
    manifesto = validar_pasta_dataset(args.dataset)
    contrato = contrato_clm(manifesto)
    treino = CorpusBuckets(args.dataset, "treino")
    validacao = CorpusBuckets(args.dataset, "validacao")
    if len(treino) < 1:
        raise SystemExit("O split de treino não tem janelas.")
    amostra = treino[0]
    if len(amostra.get("spans") or []) > 1:
        raise SystemExit("A primeira janela tem mais de um span. O packing não isolou o documento.")
    config = ler_config_local(args.modelo)
    vocab_modelo = vocab_do_config(config)
    if vocab_modelo is not None and contrato["vocab_size"] > vocab_modelo:
        raise SystemExit(
            f"O tokenizador do manifesto tem {contrato['vocab_size']} peças e o config tem {vocab_modelo}."
        )
    alpha = args.alpha if args.alpha is not None else args.rank * 2
    n_janelas = min(len(treino), args.limite_janelas) if args.limite_janelas > 0 else len(treino)
    plano = compilar_hiperparametros(
        n_janelas_treino=n_janelas,
        batch_size=args.batch,
        grad_accum=args.accum,
        epocas=args.epocas,
        lr_manual=args.lr,
        rank=args.rank,
        alpha=alpha,
        usar_relora=not args.sem_relora,
        aquecimento_relora=args.aquecimento_relora,
    )
    relatorio = {
        "dataset": str(args.dataset),
        "tokenizador": args.tokenizador,
        "modelo": args.modelo,
        "referencia_tokenizador_manifesto": contrato["referencia_tokenizador"],
        "contrato": contrato,
        "janelas_treino": len(treino),
        "janelas_validacao": len(validacao),
        "janelas_no_plano": n_janelas,
        "primeira_janela_tokens": int(amostra["length"]),
        "primeira_janela_spans": len(amostra.get("spans") or []),
        "config_local": config is not None,
        "vocab_config": vocab_modelo,
        "tie_word_embeddings_config": amarracao_pedida_config(config),
        "host_demiurgo": em_demiurgo(),
        "plano": plano,
    }
    print(json.dumps(relatorio, ensure_ascii=False, indent=2))
    return relatorio


def _kwargs_peso(flash: bool) -> list[dict[str, Any]]:
    import torch

    base = {"trust_remote_code": True, "low_cpu_mem_usage": True}
    atencao = ["flash_attention_2", "sdpa"] if flash else ["sdpa"]
    pedidos = []
    for nome in atencao:
        pedidos.append({**base, "attn_implementation": nome, "dtype": torch.bfloat16})
        pedidos.append({**base, "attn_implementation": nome, "torch_dtype": torch.bfloat16})
    return pedidos


def _carregar_modelo(nome: str, flash: bool) -> tuple[Any, str]:
    from transformers import AutoModelForCausalLM

    classes: list[tuple[str, Any]] = [("causal", AutoModelForCausalLM)]
    try:
        from transformers import AutoModelForImageTextToText

        classes.append(("vlm", AutoModelForImageTextToText))
    except ImportError:
        pass
    erros: list[str] = []
    for rotulo, classe in classes:
        for kwargs in _kwargs_peso(flash and rotulo == classes[0][0]):
            try:
                modelo = classe.from_pretrained(nome, **kwargs)
                return modelo, rotulo
            except Exception as exc:
                erros.append(f"{rotulo}: {type(exc).__name__}: {exc}")
                if "flash" in str(kwargs.get("attn_implementation")):
                    continue
                break
    raise SystemExit("Não carregou o modelo.\n" + "\n".join(erros[-6:]))


def _mover_linguagem(modelo: Any, device: Any) -> int:
    """Visão e merger ficam na CPU, sem gradiente. O resto vai para a GPU."""
    visao = 0
    for nome, parametro in modelo.named_parameters():
        if eh_visao(nome):
            parametro.requires_grad = False
            if parametro.device.type != "cpu":
                parametro.data = parametro.data.to("cpu")
            visao += int(parametro.numel())
        elif parametro.device != device:
            parametro.data = parametro.data.to(device)
    for nome, buffer in modelo.named_buffers():
        destino = "cpu" if eh_visao(nome) else device
        if buffer.device.type != getattr(destino, "type", "cpu") and str(buffer.device) != str(destino):
            buffer.data = buffer.data.to(destino)
    return visao


def _base_modelo(modelo: Any) -> Any:
    if hasattr(modelo, "get_base_model"):
        return modelo.get_base_model()
    return modelo


def _ponteiros_amarrados(modelo: Any) -> bool | None:
    base = _base_modelo(modelo)
    entrada = base.get_input_embeddings() if hasattr(base, "get_input_embeddings") else None
    saida = base.get_output_embeddings() if hasattr(base, "get_output_embeddings") else None
    if entrada is None or saida is None:
        return None
    return entrada.weight.data_ptr() == saida.weight.data_ptr()


def _exigir_amarra(modelo: Any, pedida: bool | None) -> bool | None:
    amarrados = _ponteiros_amarrados(modelo)
    if pedida is True and amarrados is False:
        raise SystemExit(
            "tie_word_embeddings está ligado e embed_tokens não é o mesmo tensor de lm_head. "
            "O LoRA não entra nessa matriz. Recarregue o checkpoint sem modules_to_save."
        )
    return amarrados


def _listar_alvos(modelo: Any) -> list[str]:
    import torch.nn as nn

    from nucleo import FOLHAS_LORA

    folhas = set(FOLHAS_LORA)
    alvos = []
    vistas: set[str] = set()
    for nome, modulo in modelo.named_modules():
        if not isinstance(modulo, nn.Linear):
            continue
        folha = nome.rsplit(".", 1)[-1]
        if eh_visao(nome):
            continue
        vistas.add(folha)
        if folha in FOLHAS_FORA or folha not in folhas:
            continue
        alvos.append(nome)
    if not alvos:
        raise SystemExit(
            "Nenhuma linear de linguagem entrou no LoRA. Folhas vistas: " + ", ".join(sorted(vistas))
        )
    return alvos


def _instalar_perda_em_blocos(modelo: Any, bloco: int = 512) -> int:
    """A perda causal padrão materializa os logits em fp32.

    Com o vocabulário de 248.320, batch 4 e janela 4096 isso pede 15,16 GiB
    de uma vez. Em blocos de 512 tokens o pico fica em cerca de 0,5 GiB.
    """
    import torch.nn.functional as F

    def perda(logits, labels, vocab_size=None, num_items_in_batch=None, ignore_index=-100, **kwargs):
        del vocab_size, kwargs
        plano_l = logits[..., :-1, :].reshape(-1, logits.size(-1))
        plano_y = labels[..., 1:].reshape(-1)
        soma = plano_l.new_zeros(())
        contagem = 0
        for inicio in range(0, plano_l.shape[0], bloco):
            fim = min(inicio + bloco, plano_l.shape[0])
            rotulo = plano_y[inicio:fim]
            n_validos = int(rotulo.ne(ignore_index).sum().item())
            if n_validos == 0:
                continue
            soma = soma + F.cross_entropy(
                plano_l[inicio:fim], rotulo, ignore_index=ignore_index, reduction="sum"
            )
            contagem += n_validos
        if num_items_in_batch is not None:
            return soma / num_items_in_batch
        return soma / max(contagem, 1)

    vistos: set[int] = set()
    instalados = 0
    candidatos = [modelo, _base_modelo(modelo)]
    interno = getattr(getattr(modelo, "base_model", None), "model", None)
    if interno is not None:
        candidatos.append(interno)
    for modulo in candidatos:
        if id(modulo) in vistos or not hasattr(modulo, "loss_function"):
            continue
        vistos.add(id(modulo))
        modulo.loss_function = perda
        instalados += 1
    if instalados == 0:
        raise SystemExit("O modelo não expõe loss_function. A perda em blocos não foi instalada.")
    return instalados


def _aplicar_lora(modelo: Any, alvos: list[str], rank: int, alpha: int, dropout: float) -> Any:
    from peft import LoraConfig, get_peft_model

    config = LoraConfig(
        r=int(rank),
        lora_alpha=int(alpha),
        lora_dropout=float(dropout),
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=alvos,
    )
    return get_peft_model(modelo, config)


def _fundir_e_reiniciar(modelo: Any) -> int:
    import torch.nn as nn
    from peft.tuners.lora import LoraLayer

    n = 0
    for modulo in modelo.modules():
        if not isinstance(modulo, LoraLayer):
            continue
        try:
            modulo.merge(safe_merge=True)
        except TypeError:
            modulo.merge()
        for nome in list(modulo.lora_A.keys()):
            nn.init.kaiming_uniform_(modulo.lora_A[nome].weight, a=math.sqrt(5))
            nn.init.zeros_(modulo.lora_B[nome].weight)
            n += 1
        if hasattr(modulo, "merged_adapters"):
            modulo.merged_adapters = []
        if hasattr(modulo, "merged"):
            modulo.merged = False
    return n


def _podar_momentos(optimizer: Any, fracao: float = 0.99) -> None:
    import torch

    for estado in optimizer.state.values():
        for chave in ("exp_avg", "exp_avg_sq"):
            tensor = estado.get(chave)
            if tensor is None or tensor.numel() == 0:
                continue
            plano = tensor.detach().abs().flatten()
            k = int(plano.numel() * fracao)
            if k <= 0 or k >= plano.numel():
                continue
            limite = torch.kthvalue(plano, k).values
            tensor.masked_fill_(tensor.abs() <= limite, 0)


class _AgendaSerrada:
    """Cosseno de Ibrahim com volta a zero por 50 passos depois de cada merge."""

    def __init__(self, base: Any, estado: dict[str, int], aquecimento: int) -> None:
        self.base = base
        self.estado = estado
        self.aquecimento = max(1, int(aquecimento))

    def step(self, epoch: int | None = None) -> None:
        if epoch is None:
            self.base.step()
        else:
            self.base.step(epoch)
        atual = int(getattr(self.base, "last_epoch", 0))
        teto = int(self.estado.get("ate", -1))
        if teto < atual:
            return
        faltam = teto - atual + 1
        fator = (self.aquecimento - faltam + 1) / float(self.aquecimento)
        fator = min(1.0, max(0.0, fator))
        for grupo in self.base.optimizer.param_groups:
            grupo["lr"] = float(grupo["lr"]) * fator

    def get_last_lr(self) -> list[float]:
        return self.base.get_last_lr()

    def state_dict(self) -> dict[str, Any]:
        return {"base": self.base.state_dict(), "ate": int(self.estado.get("ate", -1))}

    def load_state_dict(self, estado: dict[str, Any]) -> None:
        self.base.load_state_dict(estado["base"])
        self.estado["ate"] = int(estado.get("ate", -1))

    def __getattr__(self, nome: str) -> Any:
        return getattr(self.base, nome)


def executar(args: argparse.Namespace) -> None:
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    import torch
    from peft import PeftModel
    from torch.optim.lr_scheduler import LambdaLR
    from torch.utils.data import Sampler
    from transformers import AutoTokenizer, Trainer, TrainerCallback

    configurar_multiprocessamento()
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    try:
        torch.set_float32_matmul_precision("high")
    except Exception:
        pass

    relatorio = conferir(args)
    plano = relatorio["plano"]
    contrato = relatorio["contrato"]
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizador, trust_remote_code=True, use_fast=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = contrato["pad_token_id"]
    modelo, familia = _carregar_modelo(args.modelo, flash=not args.sem_flash)
    if hasattr(modelo, "config"):
        modelo.config.use_cache = False
    dispositivo = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    n_visao = _mover_linguagem(modelo, dispositivo)
    pedida = amarracao_pedida_config(ler_config_local(args.modelo))
    if pedida is None and hasattr(modelo, "config"):
        pedida = bool(getattr(modelo.config, "tie_word_embeddings", False))
        texto = getattr(modelo.config, "text_config", None)
        if texto is not None and getattr(texto, "tie_word_embeddings", False):
            pedida = True
    amarrados = _exigir_amarra(modelo, pedida)
    n_emb = int(modelo.get_input_embeddings().num_embeddings)
    maior_id = max(int(tokenizer.vocab_size), contrato["vocab_size"]) - 1
    vocab_tok = getattr(tokenizer, "get_vocab", lambda: {})()
    if vocab_tok:
        maior_id = max(maior_id, max(vocab_tok.values()))
    if maior_id >= n_emb:
        raise SystemExit(
            f"O maior id do tokenizador é {maior_id} e a matriz de embedding tem {n_emb} linhas. "
            "Não há resize: o BPE do S5 permanece o publicado."
        )
    alvos = _listar_alvos(modelo)
    modelo = _aplicar_lora(modelo, alvos, plano["rank"], plano["alpha"], float(args.dropout))
    n_perda = _instalar_perda_em_blocos(modelo)
    if hasattr(modelo, "enable_input_require_grads"):
        modelo.enable_input_require_grads()
    _exigir_amarra(modelo, pedida)
    if not args.sem_grad_checkpointing and hasattr(modelo, "gradient_checkpointing_enable"):
        modelo.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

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
    validacao = CorpusBuckets(args.dataset, "validacao")
    tem_val = len(validacao) > 0 and args.limite_janelas <= 0
    misturar = args.epocas > 1 and not args.sem_mistura
    epoca = mp.Value("i", 0)
    tokens = mp.Value("q", 0)
    estado_agenda = {"ate": -1}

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
        def _move_model_to_device(self, model, device):  # type: ignore[override]
            _mover_linguagem(model, device)

        def _get_train_sampler(self, train_dataset=None):  # type: ignore[override]
            base = train_dataset if train_dataset is not None else self.train_dataset
            return AmostradorEpocas(len(base), args.seed, misturar)

        def create_scheduler(self, num_training_steps: int, optimizer=None):  # type: ignore[override]
            opt = optimizer if optimizer is not None else self.optimizer
            pico = float(plano["learning_rate"])
            total = int(plano["total_steps"])
            warmup = int(plano["warmup_steps"])

            def fator(step: int) -> float:
                return lr_ibrahim(int(step), total, warmup, pico, FRACA_MIN_LR) / pico

            base = LambdaLR(opt, fator)
            self.lr_scheduler = _AgendaSerrada(base, estado_agenda, int(plano["aquecimento_relora"] or 1))
            return self.lr_scheduler

    curvas = _RelatorioCurvas(args.saida, plano, tokens)
    merges = set(int(p) for p in plano["passos_merge"])

    class _Sincroniza(TrainerCallback):
        def on_train_begin(self, argumentos, estado, controle, **kwargs):  # type: ignore[no-untyped-def]
            modelo_cb = kwargs.get("model")
            if modelo_cb is not None and torch.cuda.is_available():
                _mover_linguagem(modelo_cb, torch.device("cuda"))

        def on_epoch_begin(self, argumentos, estado, controle, **kwargs):  # type: ignore[no-untyped-def]
            bruto = getattr(estado, "epoch", None)
            if bruto is None:
                return
            epoca.value = int(float(bruto))

        def on_log(self, argumentos, estado, controle, logs=None, **kwargs):  # type: ignore[no-untyped-def]
            curvas.on_log(logs, estado)

        def on_step_end(self, argumentos, estado, controle, **kwargs):  # type: ignore[no-untyped-def]
            passo = int(getattr(estado, "global_step", 0) or 0)
            if passo not in merges:
                return
            modelo_cb = kwargs.get("model")
            otimizador = kwargs.get("optimizer")
            n = _fundir_e_reiniciar(modelo_cb)
            if otimizador is not None:
                _podar_momentos(otimizador)
            _exigir_amarra(modelo_cb, pedida)
            estado_agenda["ate"] = passo + int(plano["aquecimento_relora"])
            print(
                f"ReLoRA no passo {passo}: {n} adaptadores fundidos, "
                f"momentos podados, aquecimento de {plano['aquecimento_relora']} passos.",
                flush=True,
            )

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
        "warmup_steps": 0,
        "lr_scheduler_type": "constant",
        "max_grad_norm": 1.0,
        "bf16": usar_bf16,
        "fp16": usar_fp16,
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
    ligar_ckpt = not args.sem_grad_checkpointing
    kwargs_ckpt = {"use_reentrant": False}
    # transformers 5 ainda aceita o nome antigo e avisa que o novo é activation_checkpointing.
    from transformers import TrainingArguments

    nomes_treino = set(inspect.signature(TrainingArguments.__init__).parameters)
    if "activation_checkpointing" in nomes_treino:
        pedidos["activation_checkpointing"] = ligar_ckpt
        pedidos["activation_checkpointing_kwargs"] = kwargs_ckpt
    else:
        pedidos["gradient_checkpointing"] = ligar_ckpt
        pedidos["gradient_checkpointing_kwargs"] = kwargs_ckpt
    treinamento = _argumentos_treino(pedidos)
    trainer = _Treinador(
        model=modelo,
        args=treinamento,
        train_dataset=treino,
        eval_dataset=validacao if tem_val else None,
        data_collator=CollatorCausal(contrato["pad_token_id"], tokens),
        callbacks=[_Sincroniza()],
    )
    _instalar_sinal(trainer, curvas)
    ultimo = _ultimo_checkpoint(args.cache_checkpoint)
    if ultimo is not None:
        estado_previo = json.loads((ultimo / "trainer_state.json").read_text(encoding="utf-8"))
        epoca.value = int(float(estado_previo.get("epoch") or 0))
        print(f"Retomando de {ultimo} na época {int(epoca.value)}.", flush=True)
    receita = {
        "familia_carga": familia,
        "classe": type(_base_modelo(modelo)).__name__,
        "otimizacao": "lora_bf16",
        "qlora_4bit": False,
        "nota_qlora": (
            "QLoRA 4-bit não rodou. O guia da família Qwen3.5 desaconselha nf4. "
            "Este passe é LoRA em bf16."
        ),
        "parametros_visao_congelados": n_visao,
        "embeddings_amarrados": amarrados,
        "alvos_lora": len(alvos),
        "conferencia": relatorio,
        "mistura_apos_primeira_epoca": misturar,
        "bf16": usar_bf16,
        "fp16": usar_fp16,
        "checkpoint_gradiente": not args.sem_grad_checkpointing,
        "save_steps": args.save_steps,
    }
    _gravar_json(args.saida / "receita_treino.json", receita)
    print(
        f"Janelas de treino: {len(treino)}. Validação: {len(validacao) if tem_val else 0}. "
        f"LR {plano['learning_rate']} até {plano['lr_minimo']}. "
        f"Warmup {plano['warmup_steps']}. Passos {plano['total_steps']}. "
        f"LoRA r={plano['rank']} alpha={plano['alpha']} em {len(alvos)} lineares. "
        f"Perda causal em blocos de 512 ({n_perda}). "
        f"Visão congelada ({n_visao} parâmetros). Merges {plano['passos_merge']}.",
        flush=True,
    )
    print(
        f"Lote {args.batch}, acumulação {args.accum}, efetivo {plano['batch_efetivo']}. "
        f"Checkpoint de gradiente {'ligado' if ligar_ckpt else 'desligado'}.",
        flush=True,
    )
    if args.sem_grad_checkpointing and args.batch >= 4:
        print(
            "Batch 4 ou maior sem checkpoint de gradiente enche a L40 nas janelas longas. "
            "O aquecimento inicial cabe porque os primeiros documentos são curtos.",
            flush=True,
        )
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
    pasta_adaptador = args.saida / "adaptador"
    trainer.model.save_pretrained(pasta_adaptador)
    tokenizer.save_pretrained(args.saida)
    fundido = trainer.model
    if isinstance(trainer.model, PeftModel):
        fundido = trainer.model.merge_and_unload()
    if hasattr(fundido, "tie_weights") and pedida:
        fundido.tie_weights()
    _exigir_amarra(fundido, pedida)
    fundido.save_pretrained(args.saida)
    fechado = curvas.fechar(parcial=False)
    receita["concluido"] = True
    receita["auc_loss"] = fechado["auc_loss"]
    receita["queda_learning_rate"] = fechado["queda_learning_rate"]
    receita["perplexidade_inicial"] = fechado["perplexidade_inicial"]
    receita["perplexidade_validacao"] = fechado["perplexidade_validacao"]
    receita["tokens_uteis_por_segundo"] = fechado["tokens_uteis_por_segundo"]
    receita["pico_vram_gib"] = fechado["pico_vram_gib"]
    _gravar_json(args.saida / "receita_treino.json", receita)
    print(f"Adaptador em {pasta_adaptador}", flush=True)
    print(f"Modelo fundido em {args.saida}", flush=True)


def construir_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="DAPT causal do S5-nano sobre buckets CLM.")
    parser.add_argument("--dataset", type=Path, required=True, help="Pasta --saida do dataset_creator_qwen_clm.")
    parser.add_argument("--tokenizador", type=str, required=True, help="ID ou pasta. Use maritaca-ai/S5-nano.")
    parser.add_argument("--modelo", type=str, required=True, help="ID ou pasta dos pesos. Use maritaca-ai/S5-nano.")
    parser.add_argument("--saida", type=Path, required=True, help="Pasta do modelo final e do relatório.")
    parser.add_argument(
        "--cache-checkpoint",
        type=Path,
        default=None,
        help="Checkpoints do Trainer. Omissão grava em <saida>/checkpoints.",
    )
    parser.add_argument("--epocas", type=int, default=1)
    parser.add_argument("--batch", type=int, default=1, help="Lote por passo. Na L40 de 48 GB use 1.")
    parser.add_argument("--accum", type=int, default=32, help="Acumulação. Com batch 1, 32 dá lote efetivo 32.")
    parser.add_argument("--lr", type=float, default=None, help="Pico do adaptador. Omissão usa 1e-4.")
    parser.add_argument("--rank", type=int, default=64)
    parser.add_argument("--alpha", type=int, default=None, help="Escala do LoRA. Omissão usa 2× o rank.")
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save-steps", type=int, default=PASSOS_CHECKPOINT)
    parser.add_argument("--limite-janelas", type=int, default=0, help="Corta o treino nas N primeiras janelas.")
    parser.add_argument("--avaliar-inicio", type=int, default=0, help="Lotes de validação antes do treino. 0 desliga.")
    parser.add_argument("--aquecimento-relora", type=int, default=50, help="Passos de reaquecimento depois de cada merge.")
    parser.add_argument("--sem-relora", action="store_true", help="LoRA contínuo, sem merge no meio da passagem.")
    parser.add_argument("--sem-flash", action="store_true", help="Usa SDPA em vez de FlashAttention-2.")
    parser.add_argument("--sem-grad-checkpointing", action="store_true")
    parser.add_argument("--sem-mistura", action="store_true", help="Não embaralha as janelas a partir da segunda época.")
    parser.add_argument("--confirmar", action="store_true", help="Obrigatório com --executar no passe integral.")
    parser.add_argument("--conferir", action="store_true", help="Só valida o manifesto e imprime o plano.")
    parser.add_argument("--executar", action="store_true", help="Baixa o peso, se preciso, e treina.")
    return parser


def main() -> None:
    args = construir_parser().parse_args()
    if args.cache_checkpoint is None:
        args.cache_checkpoint = args.saida / "checkpoints"
    if args.epocas < 1 or args.batch < 1 or args.accum < 1 or args.rank < 1:
        raise SystemExit("--epocas, --batch, --accum e --rank começam em 1.")
    if args.alpha is not None and args.alpha < 1:
        raise SystemExit("--alpha começa em 1.")
    if args.dropout < 0 or args.workers < 0 or args.limite_janelas < 0 or args.avaliar_inicio < 0:
        raise SystemExit("--dropout, --workers, --limite-janelas e --avaliar-inicio começam em 0.")
    if args.save_steps < 1 or args.aquecimento_relora < 0:
        raise SystemExit("--save-steps começa em 1 e --aquecimento-relora em 0.")
    if args.lr is not None and args.lr <= 0:
        raise SystemExit("--lr é positivo.")
    if args.conferir and not args.executar:
        conferir(args)
        return
    if not args.executar:
        construir_parser().print_help()
        print("\nUse --conferir para o plano ou --executar para treinar.")
        return
    if args.limite_janelas <= 0 and not args.confirmar:
        raise SystemExit("O passe integral exige --confirmar.")
    if em_demiurgo():
        raise SystemExit(
            "O Demiurgo-dev não roda este DAPT (GPU de 6 GB). "
            "--conferir funciona aqui. O treino fica no Neuron ou numa GPU alugada."
        )
    executar(args)


if __name__ == "__main__":
    main()
