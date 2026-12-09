"""Uma época de modelo de linguagem mascarado, compartilhada pelo DAPT e pelo TAPT.

O corpus muda. A função não. DAPT lê a amostra estratificada do TRF3.
TAPT lê só o texto das vistas de treino do NER. Os dois gravam o encoder
em diretórios diferentes para o ajuste fino comparar.

O treino não segura o jsonl nem as janelas na RAM. Cada texto termina com
SEP dentro da janela. O checkpoint sai a cada bloco de passos e o mesmo
comando retoma do último `checkpoint-*`.
"""

from __future__ import annotations

import array
import json
import math
import multiprocessing as mp
import os
import random
import signal
import sys
from pathlib import Path

from protocolo import gravar, recusar_treino_no_demiurgo


VERSAO_EMPACOTE = 2
PASSOS_CHECKPOINT = 500


def configurar_multiprocessamento() -> None:
    """No Python 3.14+, restaura 'fork' no Linux para evitar cópia pesada via pickle nos workers do DataLoader."""
    if sys.version_info >= (3, 14) and sys.platform.startswith("linux"):
        if mp.get_start_method(allow_none=True) != "fork":
            try:
                mp.set_start_method("fork", force=True)
            except RuntimeError:
                pass


def iter_textos(caminho: Path, campo: str, limite: int):
    n = 0
    with caminho.open(encoding="utf-8") as handle:
        for linha in handle:
            linha = linha.strip()
            if not linha:
                continue
            registro = json.loads(linha)
            texto = registro.get(campo) or ""
            if isinstance(texto, str) and texto.strip():
                yield texto
                n += 1
                if limite and n >= limite:
                    return


def ler_textos(caminho: Path, campo: str, limite: int) -> list[str]:
    return list(iter_textos(caminho, campo, limite))


def iter_pacotes(tokenizer, textos, max_length: int):
    """Junta peças curtas até a janela. Cada arquivo termina com SEP.

    A janela é `[CLS] ... [SEP]`. O SEP do fim do arquivo entra no miolo
    quando ainda cabe. Se os tokens do arquivo fecham o miolo, o SEP que
    fecha a janela é o fim desse arquivo. O corte no meio do arquivo também
    fecha a janela com SEP; esse SEP não é o fim do arquivo, e o pedaço
    seguinte continua na janela nova.
    """

    cls_id = tokenizer.cls_token_id
    sep_id = tokenizer.sep_token_id
    if cls_id is None or sep_id is None:
        raise SystemExit("O tokenizer deste encoder não tem CLS/SEP. O MLM deste ponto é de BERT.")
    if max_length < 8:
        raise SystemExit("max_length curto demais para o MLM.")
    miolo_max = max_length - 2
    bloco: list[int] = []

    def emitir() -> dict | None:
        nonlocal bloco
        if not bloco:
            return None
        ids = [cls_id, *bloco]
        if ids[-1] != sep_id:
            ids.append(sep_id)
        if len(ids) > max_length:
            raise SystemExit("Janela de MLM passou de max_length.")
        bloco = []
        return {"input_ids": ids, "attention_mask": [1] * len(ids)}

    for texto in textos:
        ids_doc = tokenizer(texto, add_special_tokens=False, truncation=False)["input_ids"]
        if not ids_doc:
            continue
        pos = 0
        n = len(ids_doc)
        voltas = 0
        while pos < n:
            voltas += 1
            if voltas > n * 2 + 2:
                raise SystemExit("O empacotador não avançou no texto.")
            espaco = miolo_max - len(bloco)
            if espaco <= 0:
                pacote = emitir()
                if pacote:
                    yield pacote
                continue
            falta = n - pos
            if falta + 1 <= espaco:
                bloco.extend(ids_doc[pos:])
                bloco.append(sep_id)
                pos = n
            elif falta == espaco:
                bloco.extend(ids_doc[pos:])
                pos = n
                pacote = emitir()
                if pacote:
                    yield pacote
            else:
                bloco.extend(ids_doc[pos : pos + espaco])
                pos += espaco
                pacote = emitir()
                if pacote:
                    yield pacote
    pacote = emitir()
    if pacote:
        yield pacote


def empacotar(tokenizer, textos: list[str], max_length: int) -> list[dict]:
    """Junta peças curtas até a janela e parte a peça que não cabe."""

    return list(iter_pacotes(tokenizer, textos, max_length))


def _meta_cache(entrada: Path, campo: str, limite: int, max_length: int, tokenizer) -> dict:
    stat = entrada.stat()
    return {
        "versao": VERSAO_EMPACOTE,
        "campo": campo,
        "limite": int(limite or 0),
        "max_length": int(max_length),
        "entrada": str(entrada.resolve()),
        "tamanho": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
        "tokenizer": str(getattr(tokenizer, "name_or_path", "")),
        "vocab": len(tokenizer),
    }


def _cache_confere(pasta: Path, meta: dict) -> bool:
    arquivo = pasta / "meta.json"
    if not arquivo.is_file() or not (pasta / "pacotes.bin").is_file() or not (pasta / "pacotes.len").is_file():
        return False
    gravada = json.loads(arquivo.read_text(encoding="utf-8"))
    for chave, valor in meta.items():
        if gravada.get(chave) != valor:
            return False
    n_pacotes = int(gravada.get("n_pacotes") or 0)
    if n_pacotes <= 0:
        return False
    tamanho_ids = (pasta / "pacotes.bin").stat().st_size
    tamanho_len = (pasta / "pacotes.len").stat().st_size
    return tamanho_ids == n_pacotes * int(meta["max_length"]) * 4 and tamanho_len == n_pacotes * 4


def gravar_pacotes(tokenizer, entrada: Path, campo: str, limite: int, max_length: int, pasta: Path) -> dict:
    """Escreve as janelas em disco, uma de cada vez. Não acumula o corpus na RAM."""

    meta = _meta_cache(entrada, campo, limite, max_length, tokenizer)
    pasta.mkdir(parents=True, exist_ok=True)
    if _cache_confere(pasta, meta):
        return json.loads((pasta / "meta.json").read_text(encoding="utf-8"))

    binario = pasta / "pacotes.bin.tmp"
    comprimentos = pasta / "pacotes.len.tmp"
    n_textos = 0
    n_pacotes = 0
    with binario.open("wb") as ids_f, comprimentos.open("wb") as len_f:
        def textos():
            nonlocal n_textos
            for texto in iter_textos(entrada, campo, limite):
                n_textos += 1
                yield texto

        for pacote in iter_pacotes(tokenizer, textos(), max_length):
            ids = pacote["input_ids"]
            buf = array.array("i", ids)
            if buf.itemsize != 4:
                raise SystemExit("Este host não grava int de 4 bytes. O cache do MLM precisa disso.")
            if len(buf) < max_length:
                buf.extend([0] * (max_length - len(buf)))
            buf.tofile(ids_f)
            array.array("i", [len(ids)]).tofile(len_f)
            n_pacotes += 1
    if n_pacotes < 1:
        binario.unlink(missing_ok=True)
        comprimentos.unlink(missing_ok=True)
        raise SystemExit(f"Nenhuma janela de MLM. Textos lidos: {n_textos}.")
    os.replace(binario, pasta / "pacotes.bin")
    os.replace(comprimentos, pasta / "pacotes.len")
    meta["n_textos"] = n_textos
    meta["n_pacotes"] = n_pacotes
    (pasta / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return meta


class PacotesEmDisco:
    """Lê uma janela por índice. O arquivo fica em disco; o worker abre o descritor na primeira leitura."""

    def __init__(self, pasta: Path, linhas: array.array, max_length: int) -> None:
        self.pasta = str(pasta)
        self.linhas = linhas
        self.max_length = max_length
        self._arquivo = None
        self._comprimentos = array.array("i")
        with (Path(pasta) / "pacotes.len").open("rb") as handle:
            self._comprimentos.fromfile(handle, os.path.getsize(Path(pasta) / "pacotes.len") // 4)

    def __getstate__(self) -> dict:
        estado = dict(self.__dict__)
        estado["_arquivo"] = None
        return estado

    def __len__(self) -> int:
        return len(self.linhas)

    def __getitem__(self, indice: int) -> dict:
        linha = self.linhas[indice]
        comprimento = self._comprimentos[linha]
        if self._arquivo is None:
            self._arquivo = open(Path(self.pasta) / "pacotes.bin", "rb", buffering=0)
        self._arquivo.seek(linha * self.max_length * 4)
        bruto = self._arquivo.read(comprimento * 4)
        buf = array.array("i")
        buf.frombytes(bruto)
        return {"input_ids": list(buf), "attention_mask": [1] * comprimento}


def _fatiar(n_pacotes: int, seed: int) -> tuple[array.array, array.array]:
    ordem = list(range(n_pacotes))
    random.Random(seed).shuffle(ordem)
    corte = max(1, int(n_pacotes * 0.05))
    if n_pacotes - corte < 1:
        raise SystemExit("Amostra empacotada pequena demais para separar validação.")
    return array.array("q", ordem[:corte]), array.array("q", ordem[corte:])


def _checkpoint_inteiro(pasta: Path) -> bool:
    pesos = any(
        (pasta / nome).is_file()
        for nome in ("model.safetensors", "pytorch_model.bin", "adapter_model.safetensors")
    )
    otimizador = (pasta / "optimizer.pt").is_file() or (pasta / "optimizer.bin").is_file()
    return pesos and otimizador and (pasta / "trainer_state.json").is_file()


def _ultimo_checkpoint(pasta: Path) -> Path | None:
    if not pasta.is_dir():
        return None
    achados = []
    for item in pasta.iterdir():
        if not item.is_dir() or not item.name.startswith("checkpoint-"):
            continue
        sufixo = item.name.split("-", 1)[1]
        if sufixo.isdigit() and _checkpoint_inteiro(item):
            achados.append((int(sufixo), item))
    if not achados:
        return None
    achados.sort()
    return achados[-1][1]


def _epoca_gravada(checkpoint: Path) -> float | None:
    estado = checkpoint / "trainer_state.json"
    if not estado.is_file():
        return None
    bruto = json.loads(estado.read_text(encoding="utf-8"))
    if bruto.get("epoch") is None:
        return None
    return float(bruto["epoch"])


def _salvar_checkpoint(trainer) -> None:
    salvar = getattr(trainer, "_save_checkpoint", None)
    if salvar is None:
        trainer.save_model()
        return
    try:
        salvar(trainer.model, trial=None)
    except TypeError:
        salvar(trainer.model)


def _instalar_sinal(trainer) -> None:
    ocupado = {"valor": False}

    def handler(signum, _frame) -> None:
        if ocupado["valor"]:
            raise SystemExit(128 + int(signum))
        ocupado["valor"] = True
        print(f"Sinal {signum}. Gravando checkpoint em {trainer.args.output_dir}.", flush=True)
        try:
            _salvar_checkpoint(trainer)
        except Exception as exc:
            print(f"Falha ao gravar o checkpoint: {exc}", flush=True)
        raise SystemExit(128 + int(signum))

    for nome in ("SIGTERM", "SIGHUP"):
        codigo = getattr(signal, nome, None)
        if codigo is not None:
            signal.signal(codigo, handler)


def treinar_mlm(ponto: dict, args) -> None:
    recusar_treino_no_demiurgo()
    configurar_multiprocessamento()

    try:
        import torch
        from transformers import (
            AutoModelForMaskedLM,
            AutoTokenizer,
            DataCollatorForLanguageModeling,
            Trainer,
            TrainingArguments,
        )
    except ImportError:
        raise SystemExit("Rode no servidor de treino, com torch e transformers.")

    if not args.entrada.is_file():
        raise SystemExit(f"Entrada não encontrada: {args.entrada}")

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    tokenizer = AutoTokenizer.from_pretrained(args.modelo)
    pasta_cache = Path(args.saida) / "cache_mlm"
    meta = gravar_pacotes(tokenizer, args.entrada, args.campo, args.limite, args.max_length, pasta_cache)
    n_textos = int(meta["n_textos"])
    n_pacotes = int(meta["n_pacotes"])
    if n_textos < 8:
        raise SystemExit(f"MLM precisa de pelo menos 8 textos; a entrada tem {n_textos}.")
    validacao_idx, treino_idx = _fatiar(n_pacotes, args.seed)
    print(
        f"Janelas em disco: {n_pacotes} de {n_textos} textos. "
        f"SEP no fim de cada arquivo. Cache em {pasta_cache}.",
        flush=True,
    )

    save_steps = int(getattr(args, "save_steps", PASSOS_CHECKPOINT) or PASSOS_CHECKPOINT)
    saida = Path(args.saida)
    marca = saida / "versao_empacote.txt"
    ultimo = _ultimo_checkpoint(saida)
    if ultimo is not None:
        texto = marca.read_text(encoding="utf-8").strip() if marca.is_file() else ""
        if texto != str(VERSAO_EMPACOTE):
            raise SystemExit(
                "O checkpoint em --saida não foi feito por este empacotador. "
                "As janelas agora fecham cada arquivo com SEP, então essa corrida não retoma. "
                "Use um diretório novo em --saida."
            )
    else:
        saida.mkdir(parents=True, exist_ok=True)
        marca.write_text(str(VERSAO_EMPACOTE) + "\n", encoding="utf-8")
    epoca = _epoca_gravada(ultimo) if ultimo else None
    if epoca is not None and epoca + 1e-6 >= float(args.epochs):
        print(f"Treino já concluído em {ultimo}. O mesmo comando não repete a época.", flush=True)
        if not (Path(args.saida) / "protocolo.json").is_file():
            tokenizer.save_pretrained(args.saida)
            _registrar(ponto, args, "mlm_completo" if not args.usar_lora else "mlm_lora", n_textos, len(treino_idx), len(validacao_idx), str(ultimo))
        return

    if ultimo is not None:
        print(f"Retomando de {ultimo}.", flush=True)

    modelo = AutoModelForMaskedLM.from_pretrained(args.modelo)
    if modelo.get_input_embeddings().num_embeddings != len(tokenizer):
        modelo.resize_token_embeddings(len(tokenizer))

    modelo.config.use_cache = False
    modo = "mlm_completo"
    if args.usar_lora:
        from peft import LoraConfig, get_peft_model

        if hasattr(modelo, "enable_input_require_grads"):
            modelo.enable_input_require_grads()
        modelo = get_peft_model(
            modelo,
            LoraConfig(
                r=16,
                lora_alpha=32,
                lora_dropout=0.05,
                bias="none",
                target_modules=["query", "key", "value", "dense"],
                modules_to_save=["cls"],
            ),
        )
        modo = "mlm_lora"
    modelo.gradient_checkpointing_enable()

    passos_por_epoca = math.ceil(len(treino_idx) / max(1, args.batch * args.accum))
    total_passos = max(1, int(passos_por_epoca * args.epochs))
    passos_warmup = max(1, int(total_passos * 0.06))

    collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=True, mlm_probability=0.15)
    treinamento = TrainingArguments(
        output_dir=str(args.saida),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch,
        per_device_eval_batch_size=args.batch,
        gradient_accumulation_steps=args.accum,
        learning_rate=args.lr,
        warmup_steps=passos_warmup,
        bf16=True,
        fp16=False,
        gradient_checkpointing=True,
        eval_strategy="epoch",
        save_strategy="steps",
        save_steps=save_steps,
        save_total_limit=2,
        load_best_model_at_end=False,
        logging_steps=save_steps,
        dataloader_num_workers=8,
        dataloader_pin_memory=True,
        seed=args.seed,
        report_to="none",
    )
    trainer = Trainer(
        model=modelo,
        args=treinamento,
        train_dataset=PacotesEmDisco(pasta_cache, treino_idx, args.max_length),
        eval_dataset=PacotesEmDisco(pasta_cache, validacao_idx, args.max_length),
        data_collator=collator,
    )
    _instalar_sinal(trainer)
    print(
        f"Checkpoint a cada {save_steps} passos em {args.saida}/checkpoint-*. "
        "Se a sessão cair, repita o mesmo comando.",
        flush=True,
    )
    trainer.train(resume_from_checkpoint=str(ultimo) if ultimo is not None else None)
    _salvar_checkpoint(trainer)
    trainer.save_model(str(args.saida))
    tokenizer.save_pretrained(args.saida)
    _registrar(ponto, args, modo, n_textos, len(treino_idx), len(validacao_idx), str(ultimo) if ultimo else "")


def _registrar(ponto, args, modo: str, n_textos: int, n_treino: int, n_validacao: int, retomado_de: str) -> None:
    registro = dict(ponto)
    registro.update(
        {
            "modo": modo,
            "entrada": str(args.entrada),
            "campo": args.campo,
            "textos": n_textos,
            "pacotes_treino": n_treino,
            "pacotes_validacao": n_validacao,
            "seed": args.seed,
            "saida": str(args.saida),
            "sep_fim_de_arquivo": True,
            "save_steps": int(getattr(args, "save_steps", PASSOS_CHECKPOINT) or PASSOS_CHECKPOINT),
            "retomado_de": retomado_de,
        }
    )
    gravar(args.saida, registro)
