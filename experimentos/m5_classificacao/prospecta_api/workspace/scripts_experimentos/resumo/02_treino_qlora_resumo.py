#!/usr/bin/env python3
"""QLoRA do resumo prata (ementa ou tópico síntese) em Qwen 1.5B ou 3B.

A perda incide só nos tokens do resumo. O padrão cabe na RTX 5060 Ti:
Qwen2.5-1.5B-Instruct, 4-bit nf4, bf16, sequência 2048, batch 1,
acúmulo 16, FlashAttention-2. Qwen 7B fica para uma ablacao com
`--modelo Qwen/Qwen2.5-7B-Instruct` e `--max-length 2048`.

O texto de entrada já é o corpo, vindo de `01_montar_dataset_resumo.py`.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))

from _comum.hosts import deposito_workspace  # noqa: E402
from _comum.jsonl_io import ler_jsonl  # noqa: E402


PROMPT = (
    "Escreva um resumo curto do ato judicial abaixo, no estilo de uma ementa "
    "ou de um tópico síntese. Use somente o que está no texto.\n\n"
)


def main() -> None:
    parser = argparse.ArgumentParser(description="QLoRA de resumo no Qwen")
    parser.add_argument("--modelo", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument("--saida", type=Path, default=None, help="Padrão: $TCC_DEPOSITO/<fase>/<experimento>/resumo_qlora")
    parser.add_argument("--max-length", type=int, default=2048)
    parser.add_argument("--epochs", type=float, default=2)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limite", type=int, default=0)
    args = parser.parse_args()
    if args.saida is None:
        args.saida = deposito_workspace(Path(__file__), "resumo_qlora")

    try:
        import torch
        from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
        from transformers import (
            AutoModelForCausalLM,
            AutoTokenizer,
            BitsAndBytesConfig,
            Trainer,
            TrainingArguments,
        )
    except ImportError:
        raise SystemExit("Rode no servidor de treino, com torch, transformers, peft e bitsandbytes.")

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.set_float32_matmul_precision("high")

    tokenizer = AutoTokenizer.from_pretrained(args.modelo)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    quant = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )
    modelo = AutoModelForCausalLM.from_pretrained(
        args.modelo,
        quantization_config=quant,
        torch_dtype=torch.bfloat16,
        attn_implementation="flash_attention_2",
        device_map="auto",
    )
    modelo = prepare_model_for_kbit_training(modelo, use_gradient_checkpointing=True)
    modelo = get_peft_model(
        modelo,
        LoraConfig(
            r=32,
            lora_alpha=64,
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        ),
    )

    def tokenizar(registro: dict) -> dict:
        prefixo = PROMPT + registro["texto"].strip() + "\n\nResumo:\n"
        alvo = registro["resumo"].strip() + tokenizer.eos_token
        prefixo_ids = tokenizer(prefixo, add_special_tokens=False)["input_ids"]
        alvo_ids = tokenizer(alvo, add_special_tokens=False)["input_ids"]
        ids = (prefixo_ids + alvo_ids)[: args.max_length]
        corte = min(len(prefixo_ids), len(ids))
        labels = [-100] * corte + ids[corte:]
        return {
            "input_ids": ids,
            "attention_mask": [1] * len(ids),
            "labels": labels,
        }

    treino = list(ler_jsonl(args.train))
    val = list(ler_jsonl(args.validation))
    if args.limite:
        treino, val = treino[: args.limite], val[: args.limite]

    class Lista(torch.utils.data.Dataset):
        def __init__(self, registros):
            self.itens = [tokenizar(registro) for registro in registros]

        def __len__(self):
            return len(self.itens)

        def __getitem__(self, indice):
            return self.itens[indice]

    def collator(lote):
        maior = max(len(item["input_ids"]) for item in lote)
        pad = tokenizer.pad_token_id
        input_ids, mask, labels = [], [], []
        for item in lote:
            falta = maior - len(item["input_ids"])
            input_ids.append(item["input_ids"] + [pad] * falta)
            mask.append(item["attention_mask"] + [0] * falta)
            labels.append(item["labels"] + [-100] * falta)
        return {
            "input_ids": torch.tensor(input_ids),
            "attention_mask": torch.tensor(mask),
            "labels": torch.tensor(labels),
        }

    treinamento = TrainingArguments(
        output_dir=str(args.saida),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=1,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=16,
        learning_rate=args.lr,
        warmup_ratio=0.03,
        bf16=True,
        fp16=False,
        gradient_checkpointing=True,
        eval_strategy="epoch",
        save_strategy="epoch",
        logging_steps=20,
        dataloader_num_workers=8,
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
