#!/usr/bin/env python3
"""Classifica a família da peça com encoder bidirecional.

Entrada curta (cabeçalho + início do corpo) e rótulo em `label`.
BERTimbau-base em bf16, batch maior que o NER porque a sequência é curta.
O manifesto do dataset traz `peso_inverso` por classe. Passe-o em `--pesos`
para a entropia cruzada ponderada. Sem esse argumento o treino usa peso igual.

Roda no servidor de treino.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))

from _comum.hosts import deposito_workspace  # noqa: E402
from _comum.jsonl_io import ler_jsonl  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Treina classificador de família documental")
    parser.add_argument("--modelo", default="neuralmind/bert-base-portuguese-cased")
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument("--saida", type=Path, default=None, help="Padrão: $TCC_DEPOSITO/<fase>/<experimento>/classificador")
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--epochs", type=float, default=3)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--limite", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--pesos", type=Path, default=None, help="manifesto.json com peso_inverso")
    args = parser.parse_args()
    if args.saida is None:
        args.saida = deposito_workspace(Path(__file__), "classificador")

    try:
        import torch
        from transformers import (
            AutoModelForSequenceClassification,
            AutoTokenizer,
            DataCollatorWithPadding,
            Trainer,
            TrainingArguments,
        )
    except ImportError:
        raise SystemExit("Rode no servidor de treino, com torch e transformers.")

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.set_float32_matmul_precision("high")

    treino = list(ler_jsonl(args.train))
    val = list(ler_jsonl(args.validation))
    if args.limite:
        treino, val = treino[: args.limite], val[: args.limite]
    rotulos = sorted({registro["label"] for registro in treino + val})
    label2id = {rotulo: indice for indice, rotulo in enumerate(rotulos)}
    id2label = {indice: rotulo for rotulo, indice in label2id.items()}
    tokenizer = AutoTokenizer.from_pretrained(args.modelo)

    class Lista(torch.utils.data.Dataset):
        def __init__(self, registros):
            self.itens = []
            for registro in registros:
                item = tokenizer(
                    registro["texto"],
                    truncation=True,
                    max_length=args.max_length,
                )
                item["labels"] = label2id[registro["label"]]
                self.itens.append(item)

        def __len__(self):
            return len(self.itens)

        def __getitem__(self, indice):
            return self.itens[indice]

    peso = None
    if args.pesos is not None:
        tabela = json.loads(args.pesos.read_text(encoding="utf-8")).get("peso_inverso") or {}
        peso = torch.tensor([float(tabela.get(rotulo, 1.0)) for rotulo in rotulos], dtype=torch.float32)

    modelo = AutoModelForSequenceClassification.from_pretrained(
        args.modelo,
        num_labels=len(rotulos),
        id2label=id2label,
        label2id=label2id,
    )
    treinamento = TrainingArguments(
        output_dir=str(args.saida),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch,
        per_device_eval_batch_size=args.batch,
        learning_rate=args.lr,
        warmup_ratio=0.06,
        bf16=True,
        fp16=False,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        dataloader_num_workers=8,
        dataloader_pin_memory=True,
        seed=args.seed,
        report_to=[],
    )
    class Treinador(Trainer):
        def __init__(self, *args_init, pesos_classe=None, **kwargs):
            super().__init__(*args_init, **kwargs)
            self.pesos_classe = pesos_classe

        def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
            rotulos = inputs.get("labels")
            saida = model(**inputs)
            perda = torch.nn.functional.cross_entropy(
                saida.logits,
                rotulos,
                weight=None if self.pesos_classe is None else self.pesos_classe.to(saida.logits.device),
            )
            return (perda, saida) if return_outputs else perda

    trainer = Treinador(
        model=modelo,
        args=treinamento,
        train_dataset=Lista(treino),
        eval_dataset=Lista(val),
        data_collator=DataCollatorWithPadding(tokenizer),
        pesos_classe=peso,
    )
    trainer.train()
    trainer.save_model(str(args.saida))
    tokenizer.save_pretrained(args.saida)
    (args.saida / "labels.json").write_text(json.dumps(label2id, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
