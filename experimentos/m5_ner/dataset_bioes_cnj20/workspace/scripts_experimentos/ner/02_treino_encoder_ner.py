#!/usr/bin/env python3
"""Fine-tuning de NER com encoder bidirecional na RTX 5060 Ti (15,5 GB).

Lê o JSONL produzido por `01_montar_dataset_ner.py` (campo `texto` + `spans`).
O padrão é BERTimbau-base com LoRA, bf16, sequência 512 e acúmulo de gradiente.
BERT-large entra com `--modelo stjiris/bert-large-portuguese-cased-legal-mlm`
e batch 1. O script recusa fp16.

Roda somente no servidor de treino. A saída padrão é `$TCC_DEPOSITO/<fase>/<experimento>/ner_encoder`.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))

from _comum.alinhamento import rotulos_bio, vocabulario_de_spans  # noqa: E402
from _comum.hosts import deposito_workspace  # noqa: E402
from _comum.jsonl_io import ler_jsonl  # noqa: E402


def _exigir_stack():
    try:
        import torch
        from transformers import (
            AutoModelForTokenClassification,
            AutoTokenizer,
            DataCollatorForTokenClassification,
            Trainer,
            TrainingArguments,
        )
    except ImportError:
        raise SystemExit("Rode no servidor de treino, com torch e transformers.")
    from peft import LoraConfig, get_peft_model

    return torch, AutoTokenizer, AutoModelForTokenClassification, DataCollatorForTokenClassification, Trainer, TrainingArguments, LoraConfig, get_peft_model


def main() -> None:
    parser = argparse.ArgumentParser(description="Treina encoder NER em bf16")
    parser.add_argument("--modelo", default="neuralmind/bert-base-portuguese-cased")
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument("--saida", type=Path, default=None, help="Padrão: $TCC_DEPOSITO/<fase>/<experimento>/ner_encoder")
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--epochs", type=float, default=3)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--accum", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limite", type=int, default=0)
    args = parser.parse_args()
    if args.saida is None:
        args.saida = deposito_workspace(Path(__file__), "ner_encoder")

    (
        torch,
        AutoTokenizer,
        AutoModelForTokenClassification,
        DataCollatorForTokenClassification,
        Trainer,
        TrainingArguments,
        LoraConfig,
        get_peft_model,
    ) = _exigir_stack()

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.set_float32_matmul_precision("high")

    treino = list(ler_jsonl(args.train))
    val = list(ler_jsonl(args.validation))
    if args.limite:
        treino = treino[: args.limite]
        val = val[: args.limite]
    label2id = vocabulario_de_spans(treino + val)
    id2label = {indice: rotulo for rotulo, indice in label2id.items()}

    tokenizer = AutoTokenizer.from_pretrained(args.modelo)

    def tokenizar(registro: dict) -> dict:
        cod = tokenizer(
            registro["texto"],
            truncation=True,
            max_length=args.max_length,
            return_offsets_mapping=True,
        )
        offsets = [(int(a), int(b)) for a, b in cod["offset_mapping"]]
        cod["labels"] = rotulos_bio(offsets, registro.get("spans") or [], label2id)
        cod.pop("offset_mapping")
        return cod

    class Lista(torch.utils.data.Dataset):
        def __init__(self, registros):
            self.itens = [tokenizar(registro) for registro in registros]

        def __len__(self):
            return len(self.itens)

        def __getitem__(self, indice):
            return self.itens[indice]

    modelo = AutoModelForTokenClassification.from_pretrained(
        args.modelo,
        num_labels=len(label2id),
        id2label=id2label,
        label2id=label2id,
    )
    modelo.config.use_cache = False
    if hasattr(modelo, "enable_input_require_grads"):
        modelo.enable_input_require_grads()
    modelo = get_peft_model(
        modelo,
        LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_r * 2,
            lora_dropout=0.05,
            bias="none",
            target_modules=["query", "key", "value", "dense"],
        ),
    )
    collator = DataCollatorForTokenClassification(tokenizer)
    treinamento = TrainingArguments(
        output_dir=str(args.saida),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch,
        per_device_eval_batch_size=args.batch,
        gradient_accumulation_steps=args.accum,
        learning_rate=args.lr,
        warmup_ratio=0.06,
        bf16=True,
        fp16=False,
        gradient_checkpointing=True,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        dataloader_num_workers=8,
        dataloader_pin_memory=True,
        seed=args.seed,
        report_to=[],
    )
    trainer = Trainer(
        model=modelo,
        args=treinamento,
        train_dataset=Lista(treino),
        eval_dataset=Lista(val),
        data_collator=collator,
    )
    trainer.train()
    trainer.save_model(str(args.saida))
    tokenizer.save_pretrained(args.saida)


if __name__ == "__main__":
    main()
